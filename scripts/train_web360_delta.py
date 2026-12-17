"""Run the Mac WEB360 temporal training recipe on a single CUDA GPU."""

import argparse
import fcntl
import hashlib
import json
import math
import os
import random
import subprocess
import time
from pathlib import Path

import numpy as np
import torch
from diffusers import StableVideoDiffusionPipeline

from evaluate_web360_pilot import denoising_loss, generate, loss_for, prepare, save_variant
from split_web360 import read_rows, split_dataset
from stage_web360_pilot import FPS, FRAMES, HEIGHT, WIDTH, select_clips

SEED = 123
EPOCHS = 3
ACCUMULATION = 4
LEARNING_RATE = 1e-5
SPLIT_COUNTS = {"train": 1435, "validation": 339, "test": 340}
GENERATION = {"width": WIDTH, "height": HEIGHT, "frames": FRAMES, "fps": FPS, "seed": SEED}


def epoch_windows(clips, epoch, limit):
    order = clips.copy()
    random.Random(SEED + epoch - 1).shuffle(order)
    return [(clip, SEED + (epoch - 1) * len(order) + index)
            for index, clip in enumerate(order[:limit])]


def read_window(source, seed=None):
    start = 0
    if seed is not None:
        duration = float(subprocess.check_output([
            "ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
            "stream=duration", "-of", "csv=p=0", str(source),
        ], text=True).strip())
        count = int(duration * FPS + 0.5)
        if count < FRAMES:
            raise ValueError(f"{source} has only {count} resampled frames.")
        start = random.Random(seed).randrange(count - FRAMES + 1)
    raw = subprocess.check_output([
        "ffmpeg", "-v", "error", "-nostdin", "-i", str(source), "-map", "0:v:0",
        "-vf", f"fps={FPS},trim=start_frame={start},scale={WIDTH}:{HEIGHT}:flags=lanczos",
        "-frames:v", str(FRAMES), "-pix_fmt", "rgb24", "-threads:v", "1",
        "-f", "rawvideo", "pipe:1",
    ])
    if len(raw) != FRAMES * HEIGHT * WIDTH * 3:
        raise ValueError(f"{source} yielded fewer than {FRAMES} frames at offset {start}.")
    return np.frombuffer(raw, dtype=np.uint8).reshape(FRAMES, HEIGHT, WIDTH, 3).copy(), start


def load_pipeline(model):
    pipe = StableVideoDiffusionPipeline.from_pretrained(
        model, torch_dtype=torch.float16, variant="fp16", local_files_only=True,
    ).to("cuda")
    pipe.set_progress_bar_config(disable=True)
    return pipe


def fp32_temporal_inputs(module, args, kwargs):
    return (args[0].float(), *args[1:]), {
        key: value.float() if isinstance(value, torch.Tensor) and value.is_floating_point() else value
        for key, value in kwargs.items()
    }


def configure_training(pipe):
    pipe.unet.requires_grad_(False).eval()
    pipe.vae.float().requires_grad_(False).eval()
    pipe.image_encoder.requires_grad_(False).eval()
    for name, blocks in pipe.unet.named_modules():
        if name.endswith("temporal_transformer_blocks"):
            for block in blocks:
                block.float().requires_grad_(True)
                block.register_forward_pre_hook(fp32_temporal_inputs, with_kwargs=True)
                block.register_forward_hook(lambda _module, _inputs, output: output.half())
    pipe.unet.enable_gradient_checkpointing()
    parameters = {name: p for name, p in pipe.unet.named_parameters() if p.requires_grad}
    expected = {name for name, _ in pipe.unet.named_parameters() if "temporal_transformer_block" in name}
    if not expected or set(parameters) != expected:
        raise RuntimeError("Trainable parameters differ from the Mac temporal selector.")
    return parameters, torch.optim.AdamW(parameters.values(), lr=LEARNING_RATE, fused=False, foreach=False)


def atomic_save(path, state):
    temporary = path.with_suffix(".partial")
    with temporary.open("wb") as stream:
        torch.save(state, stream)
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(path)


def write_json(path, value):
    temporary = path.with_suffix(".partial")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def train_epoch(pipe, parameters, optimizer, videos, windows, epoch, updates, log_path):
    torch.cuda.reset_peak_memory_stats()
    with log_path.open("w", buffering=1) as log:
        for first in range(0, len(windows), ACCUMULATION):
            batch = windows[first:first + ACCUMULATION]
            optimizer.zero_grad(set_to_none=True)
            started = time.monotonic()
            records = []
            for clip, seed in batch:
                frames, start = read_window(videos / f"{clip}.mp4", seed)
                loss = denoising_loss(pipe.unet, prepare(pipe, frames, seed, FPS))
                value = loss.detach().item()
                if not math.isfinite(value):
                    raise FloatingPointError(f"Epoch {epoch}, clip {clip}: non-finite loss.")
                (loss / len(batch)).backward()
                records.append({"clip": clip, "seed": seed, "start_frame_at_8fps": start, "loss": value})
                del loss
            norm = torch.linalg.vector_norm(torch.stack([
                torch.linalg.vector_norm(parameter.grad) for parameter in parameters.values()
            ])).item()
            if not math.isfinite(norm):
                raise FloatingPointError(f"Epoch {epoch}, update {updates + 1}: non-finite gradient.")
            optimizer.step()
            torch.cuda.synchronize()
            updates += 1
            log.write(json.dumps({
                "epoch": epoch, "update": updates, "windows": records, "gradient_norm": norm,
                "seconds": time.monotonic() - started,
                "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
                "peak_reserved_bytes": torch.cuda.max_memory_reserved(),
            }, allow_nan=False) + "\n")
            print(f"Epoch {epoch}: window {first + len(batch)}/{len(windows)}, update {updates}, "
                  f"batch {len(batch)}, first clip {batch[0][0]}", flush=True)
    optimizer.zero_grad(set_to_none=True)
    return updates


@torch.no_grad()
def validate(pipe, model, parameters, videos, clips, output):
    started = time.monotonic()
    output.mkdir(exist_ok=True)
    references = {clip: read_window(videos / f"{clip}.mp4")[0] for clip in clips}
    losses = {clip: loss_for(pipe.unet, prepare(pipe, frames, SEED + 100 + i, FPS))
              for i, (clip, frames) in enumerate(references.items())}
    torch.cuda.empty_cache()
    inference = load_pipeline(model)
    inference.unet.load_state_dict({name: p.detach() for name, p in parameters.items()}, strict=False)
    previews = {clip: save_variant(output, clip, "tuned", generate(inference, frames, GENERATION), frames, FPS)
                for clip, frames in references.items()}
    torch.cuda.synchronize()
    write_json(output / "metrics.json", {
        "losses": losses, "previews": previews, "seconds": time.monotonic() - started,
    })


def run(args):
    manifest_path = args.audit / "split_manifest.csv"
    manifest = read_rows(manifest_path)
    expected = [{key: str(value) for key, value in row.items()} for row in split_dataset(args.audit)]
    if manifest != expected:
        raise ValueError("Manifest differs from the audited group split.")
    for split, count in SPLIT_COUNTS.items():
        if sum(row["split"] == split for row in manifest) != count:
            raise ValueError(f"Expected {count} clips in the {split} split.")
    train = [row["clip_id"] for row in manifest if row["split"] == "train"]
    validation = [row["clip_id"] for row in select_clips(manifest, "validation", 4, SEED)]
    videos = args.audit / "WEB360" / "videos_512x1024x100"
    for clip in train + validation:
        path = videos / f"{clip}.mp4"
        if not path.is_file() or not path.stat().st_size:
            raise ValueError(f"Missing or empty input: {path}")

    windows_per_epoch = 7 if args.preflight else len(train)
    epochs = 2 if args.preflight else EPOCHS
    updates_per_epoch = math.ceil(windows_per_epoch / ACCUMULATION)
    config = {
        "revision": args.revision, "image": args.image, "model": str(args.model.resolve()),
        "audit": str(args.audit.resolve()), "manifest_sha256": hashlib.sha256(manifest_path.read_bytes()).hexdigest(),
        "epochs": epochs, "windows_per_epoch": windows_per_epoch, "validation_clips": validation,
        "gradient_accumulation": ACCUMULATION, "learning_rate": LEARNING_RATE, **GENERATION,
    }
    config_path = args.output / "run.json"
    completed = updates = 0
    if args.resume:
        if json.loads(config_path.read_text()) != config:
            raise ValueError("Resume configuration differs from the original run.")
        checkpoints = sorted(args.output.glob("epoch-*.pt"))
        if not checkpoints:
            raise ValueError("No epoch checkpoint found to resume.")
        checkpoint = checkpoints[-1]
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        completed, updates = state["epoch"], state["updates"]
        if (not 1 <= completed <= epochs or updates != completed * updates_per_epoch
                or checkpoint.name != f"epoch-{completed:02d}.pt"):
            raise ValueError("Invalid epoch checkpoint position.")
    else:
        if config_path.exists():
            raise ValueError("Run already exists. Use --resume or a fresh output directory.")
        write_json(config_path, config)

    torch.manual_seed(SEED)
    pipe = load_pipeline(args.model)
    parameters, optimizer = configure_training(pipe)
    print(f"Training {sum(p.numel() for p in parameters.values()):,} temporal parameters on "
          f"{torch.cuda.get_device_name(0)}.", flush=True)
    if args.resume:
        if set(state["weights"]) != set(parameters):
            raise ValueError("Checkpoint temporal parameter names differ.")
        pipe.unet.load_state_dict(state["weights"], strict=False)
        optimizer.load_state_dict(state["optimizer"])
        torch.set_rng_state(state["cpu_rng"])
        torch.cuda.set_rng_state(state["cuda_rng"])
        del state

    if not args.preflight or args.resume:
        validation_root = args.output / "validation"
        validation_root.mkdir(exist_ok=True)
        if completed and not args.preflight and not (validation_root / f"epoch-{completed:02d}" / "metrics.json").is_file():
            validate(pipe, args.model, parameters, videos, validation, validation_root / f"epoch-{completed:02d}")

    # A preflight deliberately crosses an epoch boundary in two separate jobs.
    stop = (2 if args.resume else 1) if args.preflight else epochs
    for epoch in range(completed + 1, stop + 1):
        windows = epoch_windows(train, epoch, windows_per_epoch)
        print(f"Starting epoch {epoch} at clip {windows[0][0]} with seed {windows[0][1]}.", flush=True)
        updates = train_epoch(
            pipe, parameters, optimizer, videos, windows, epoch, updates,
            args.output / f"epoch-{epoch:02d}-updates.jsonl",
        )
        started = time.monotonic()
        atomic_save(args.output / f"epoch-{epoch:02d}.pt", {
            "epoch": epoch, "updates": updates,
            "weights": {name: p.detach().cpu() for name, p in parameters.items()},
            "optimizer": optimizer.state_dict(),
            "cpu_rng": torch.get_rng_state(), "cuda_rng": torch.cuda.get_rng_state(),
        })
        print(f"Epoch {epoch} checkpoint saved in {time.monotonic() - started:.1f}s.", flush=True)
        if not args.preflight or args.resume:
            validate(pipe, args.model, parameters, videos, validation, validation_root / f"epoch-{epoch:02d}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("audit", "model", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--revision", required=True)
    parser.add_argument("--image", required=True)
    parser.add_argument("--preflight", action="store_true")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if not torch.cuda.is_available():
        parser.error("This trainer needs a CUDA GPU.")
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / ".train.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(args)


if __name__ == "__main__":
    main()
