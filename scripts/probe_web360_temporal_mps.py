"""Measure the grouped WEB360 MPS temporal-training workload without running an epoch."""

import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import random
from statistics import median
import subprocess
import time

import numpy as np
from PIL import Image
import torch
from diffusers import StableVideoDiffusionPipeline

from finetune_svd_mac import (
    FPS, FRAMES, SEED, diagnostic_scores, generate, load_clip, loss_for, prepare,
    save_gif, select_clips, target_layers, temporal_fp32_inputs,
)

SIZE = (512, 256)
ACCUMULATION = 4


def load_pipeline(path):
    return StableVideoDiffusionPipeline.from_pretrained(
        path, dtype=torch.float16, variant="fp16", local_files_only=True,
    ).to("mps")


def training_window(audit, clip, seed):
    source = audit / "WEB360" / "videos_512x1024x100" / f"{clip}.mp4"
    duration = float(subprocess.check_output([
        "ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
        "stream=duration", "-of", "csv=p=0", str(source)
    ], text=True).strip())
    # FFmpeg's fps filter rounds the ending timestamp to the nearest output frame.
    count = int(duration * FPS + 0.5)
    if count < FRAMES:
        raise ValueError(f"{clip} has only {count} resampled frames.")
    start = random.Random(seed).randrange(count - FRAMES + 1)
    width, height = SIZE
    raw = subprocess.check_output([
        "ffmpeg", "-v", "error", "-nostdin", "-i", str(source), "-map", "0:v:0",
        "-vf", f"fps={FPS},trim=start_frame={start},scale={width}:{height}:flags=lanczos",
        "-frames:v", str(FRAMES), "-pix_fmt", "rgb24", "-threads:v", "1",
        "-f", "rawvideo", "pipe:1",
    ])
    return np.frombuffer(raw, dtype=np.uint8).reshape(FRAMES, height, width, 3).copy(), start


def state_digest(parameters):
    digest = hashlib.sha256()
    for name, tensor in parameters.items():
        digest.update(name.encode())
        digest.update(tensor.detach().cpu().contiguous().numpy().data)
    return digest.hexdigest()


def configure_training(pipe):
    pipe.unet.requires_grad_(False).eval()
    pipe.vae.float().requires_grad_(False).eval()
    pipe.image_encoder.requires_grad_(False).eval()
    blocks = target_layers(pipe.unet, "temporal")
    blocks.float().requires_grad_(True)
    for block in blocks:
        block.register_forward_pre_hook(temporal_fp32_inputs, with_kwargs=True)
        block.register_forward_hook(lambda module, inputs, output: output.half())
    pipe.unet.enable_gradient_checkpointing()
    selected = {
        name: param for name, param in pipe.unet.named_parameters()
        if "temporal_transformer_block" in name
    }
    actual = {name for name, param in pipe.unet.named_parameters() if param.requires_grad}
    if not selected or actual != set(selected):
        raise RuntimeError("Trainable parameters differ from train_svd.py's temporal selector.")
    opt = torch.optim.AdamW(selected.values(), lr=1e-5, fused=False, foreach=False)
    return selected, opt


@torch.no_grad()
def validate(pipe, audit, output, clips, trained):
    started = time.perf_counter()
    frames_by_clip = {clip: load_clip(audit, clip, SIZE) for clip in clips}
    losses = {
        clip: float(loss_for(pipe.unet, prepare(pipe, frames, SEED + 100 + i)))
        for i, (clip, frames) in enumerate(frames_by_clip.items())
    }
    if not all(math.isfinite(value) for value in losses.values()):
        raise FloatingPointError("Non-finite validation loss.")
    torch.mps.synchronize()
    loss_seconds = time.perf_counter() - started

    generation_started = time.perf_counter()
    generation_pipe = load_pipeline(trained)
    generation_pipe.set_progress_bar_config(disable=True)
    generation_pipe.unet.load_state_dict({
        name: value.detach() for name, value in pipe.unet.named_parameters()
        if "temporal_transformer_block" in name
    }, strict=False)
    del pipe
    scores = {}
    for clip, reference in frames_by_clip.items():
        frames = generate(generation_pipe, Image.fromarray(reference[0]), SIZE, 16)
        save_gif(output / f"{clip}-probe.gif", frames)
        scores[clip] = diagnostic_scores(frames / 255)
    torch.mps.synchronize()
    return {
        "clips": clips, "losses": losses, "generation_scores": scores,
        "denoising_loss_seconds": loss_seconds, "generation_seconds": time.perf_counter() - generation_started,
        "total_seconds": time.perf_counter() - started, "denoising_steps_per_clip": 16,
    }


def run_probe(args):
    startup_start = time.perf_counter()
    args.output.mkdir(parents=True, exist_ok=False)
    validation = select_clips(args.audit, 1, 4)["validation"]
    with (args.audit / "split_manifest.csv").open(newline="") as stream:
        order = [row["clip_id"] for row in csv.DictReader(stream) if row["split"] == "train"]
    if len(order) != 1435:
        raise ValueError("Expected 1,435 training clips in the frozen manifest.")
    random.Random(SEED).shuffle(order)
    torch.manual_seed(SEED)
    pipe = load_pipeline(args.model)
    parameters, optimizer = configure_training(pipe)
    torch.mps.synchronize()
    startup_seconds = time.perf_counter() - startup_start
    print(f"Startup {startup_seconds:.2f}s. Temporal parameters: {sum(p.numel() for p in parameters.values()):,}", flush=True)
    updates, windows = [], []
    timed_start = None
    n_windows = ACCUMULATION + args.windows
    for i, clip in enumerate(order[:n_windows]):
        if i % ACCUMULATION == 0:
            optimizer.zero_grad(set_to_none=True)
            torch.mps.synchronize()
            if i == ACCUMULATION:
                timed_start = time.perf_counter()
        start = time.perf_counter()
        frames, offset = training_window(args.audit, clip, SEED + i)
        example = prepare(pipe, frames, SEED + i)
        loss = loss_for(pipe.unet, example)
        (loss / ACCUMULATION).backward()
        value = float(loss.detach())
        if not math.isfinite(value):
            raise FloatingPointError(f"Non-finite loss for clip {clip}.")
        del loss, example
        if (i + 1) % ACCUMULATION == 0:
            gradient = float(torch.linalg.vector_norm(torch.stack([
                torch.linalg.vector_norm(param.grad) for param in parameters.values()
            ])))
            if not math.isfinite(gradient):
                raise FloatingPointError(f"Non-finite gradient at window {i + 1}.")
            optimizer.step()
            updates.append({"last_window": i + 1, "gradient_norm": gradient})
        torch.mps.synchronize()
        record = {"window": i + 1, "clip": clip, "start_frame_at_8fps": offset, "loss": value,
                  "seconds": time.perf_counter() - start, "warmup": i < ACCUMULATION,
                  "mps_driver_bytes": torch.mps.driver_allocated_memory(),
                  "mps_tensor_bytes": torch.mps.current_allocated_memory()}
        windows.append(record)
        print(json.dumps(record), flush=True)
    timed_seconds = time.perf_counter() - timed_start
    optimizer.zero_grad(set_to_none=True)
    torch.mps.empty_cache()
    checkpoint_start = time.perf_counter()
    state = {
        "weights": {name: param.detach().cpu() for name, param in parameters.items()},
        "optimizer": optimizer.state_dict(), "cpu_rng": torch.get_rng_state(),
        "mps_rng": torch.mps.get_rng_state(),
        "position": {"epoch": 0, "next_window": n_windows, "updates": len(updates)},
    }
    path = args.output / "probe-checkpoint.pt"
    with path.open("xb") as stream:
        torch.save(state, stream)
        stream.flush()
        os.fsync(stream.fileno())
    checkpoint_seconds = time.perf_counter() - checkpoint_start
    digest = state_digest(state["weights"])
    del state, optimizer, parameters
    torch.mps.empty_cache()
    print(f"Checkpoint written in {checkpoint_seconds:.2f}s. Running four-clip validation.", flush=True)
    measured = [window for window in windows if not window["warmup"]]
    report = {
        "startup_seconds": startup_seconds, "timed_seconds": timed_seconds,
        "measured_windows": len(measured), "seconds_per_window": timed_seconds / len(measured),
        "median_window_seconds": median(w["seconds"] for w in measured),
        "checkpoint_seconds": checkpoint_seconds, "weight_sha256": digest,
        "checkpoint_bytes": path.stat().st_size, "windows": windows, "updates": updates,
    }
    report_path = args.output / "timings.json"
    report_path.write_text(json.dumps(report, indent=2) + "\n")
    report["validation"] = validate(pipe, args.audit, args.output, validation, args.model)
    report_path.write_text(json.dumps(report, indent=2) + "\n")


def verify_reload(args):
    started = time.perf_counter()
    path = args.output / "timings.json"
    report = json.loads(path.read_text())
    checkpoint = torch.load(args.output / "probe-checkpoint.pt", map_location="cpu", weights_only=True)
    if state_digest(checkpoint["weights"]) != report["weight_sha256"]:
        raise ValueError("Checkpoint weight digest did not round-trip.")
    pipe = load_pipeline(args.model)
    parameters, optimizer = configure_training(pipe)
    pipe.unet.load_state_dict(checkpoint["weights"], strict=False)
    optimizer.load_state_dict(checkpoint["optimizer"])
    torch.set_rng_state(checkpoint["cpu_rng"])
    torch.mps.set_rng_state(checkpoint["mps_rng"])
    updates = len(report["updates"])
    assert checkpoint["position"] == {"epoch": 0, "next_window": len(report["windows"]), "updates": updates}
    assert len(optimizer.state) == len(parameters)
    assert all(int(state["step"]) == updates for state in optimizer.state.values())
    assert torch.equal(torch.get_rng_state(), checkpoint["cpu_rng"])
    assert torch.equal(torch.mps.get_rng_state(), checkpoint["mps_rng"])
    assert state_digest(parameters) == report["weight_sha256"]
    torch.mps.synchronize()
    report["reload"] = {"passed": True, "seconds": time.perf_counter() - started,
                        "position": checkpoint["position"]}
    path.write_text(json.dumps(report, indent=2) + "\n")
    print(f"Fresh-process reload passed in {report['reload']['seconds']:.2f}s.", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audit", type=Path, default=Path("downloads/web360-audit"))
    parser.add_argument("--model", type=Path, default=Path("downloads/svd-base"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--windows", type=int, choices=range(20, 41, ACCUMULATION), default=20)
    parser.add_argument("--reload", action="store_true")
    args = parser.parse_args()
    if not torch.backends.mps.is_available():
        parser.error("This probe requires the PyTorch MPS device.")
    if args.reload:
        verify_reload(args)
    else:
        run_probe(args)


if __name__ == "__main__":
    main()
