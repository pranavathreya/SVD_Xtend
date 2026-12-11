"""Fine-tune selected SVD UNet layers on grouped WEB360 clips."""

import argparse
import csv
from contextlib import nullcontext
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time

import numpy as np
from PIL import Image
from safetensors.torch import load_file, save_file
import torch
from diffusers import StableVideoDiffusionPipeline

from panorama_padding import circular_panorama_padding
from split_web360 import split_dataset

FRAMES, FPS = 8, 8
PRESETS = {
    "smoke": ((256, 128), 10, 5, 2),
    "probe": ((512, 256), 4, 2, 2),
    "pilot": ((512, 256), 40, 20, 4),
}
SEED = 123


def select_clips(audit, train_count, validation_count):
    with (audit / "split_manifest.csv").open(newline="") as source:
        manifest = list(csv.DictReader(source))
    expected = [{key: str(value) for key, value in row.items()} for row in split_dataset(audit)]
    if manifest != expected:
        raise ValueError("Manifest differs from the audited group split.")
    selected = {}
    for split, count in (("train", train_count), ("validation", validation_count)):
        seen = set()
        selected[split] = []
        rows = sorted(
            (row for row in manifest if row["split"] == split),
            key=lambda row: hashlib.sha256(f"{SEED}/{row['clip_id']}".encode()).digest(),
        )
        for row in rows:
            if row["group_id"] in seen:
                continue
            seen.add(row["group_id"])
            selected[split].append(row["clip_id"])
            if len(seen) == count:
                break
        if len(seen) != count:
            raise ValueError(f"Insufficient independent audited groups for {split}.")
    return selected


def load_clip(audit, clip, size):
    width, height = size
    source = audit / "WEB360" / "videos_512x1024x100" / f"{clip}.mp4"
    raw = subprocess.check_output([
        "ffmpeg", "-v", "error", "-nostdin", "-i", str(source), "-map", "0:v:0",
        "-vf", f"fps={FPS},scale={width}:{height}:flags=lanczos",
        "-frames:v", str(FRAMES), "-pix_fmt", "rgb24", "-threads:v", "1",
        "-f", "rawvideo", "pipe:1",
    ])
    return np.frombuffer(raw, dtype=np.uint8).reshape(FRAMES, height, width, 3).copy()


@torch.no_grad()
def prepare(pipe, frames, seed):
    rng = torch.Generator().manual_seed(seed)
    dtype = pipe.unet.dtype
    pixels = torch.from_numpy(frames).permute(0, 3, 1, 2).float() / 127.5 - 1
    cond_noise = torch.randn(pixels[:1].shape, generator=rng)
    target = pipe.vae.encode(pixels.to("mps")).latent_dist.mode().unsqueeze(0)
    target = target * pipe.vae.config.scaling_factor
    condition = pipe.vae.encode((pixels[:1] + 0.02 * cond_noise).to("mps")).latent_dist.mode()
    condition = condition.unsqueeze(0).expand(-1, FRAMES, -1, -1, -1)
    embedding = pipe._encode_image(Image.fromarray(frames[0]), torch.device("mps"), 1, False)
    sigma = torch.exp(0.7 + 1.6 * torch.randn((), generator=rng)).to("mps")
    noise = torch.randn(target.shape, generator=rng).to("mps")
    noisy = target + noise * sigma
    denom = (sigma.square() + 1).sqrt()
    model_input = torch.cat((noisy / denom, condition), dim=2).to(dtype)
    time_ids = torch.tensor([[FPS - 1, 127, 0.02]], device="mps", dtype=dtype)
    return model_input, (0.25 * sigma.log()).reshape(1), embedding, time_ids, noisy, target, sigma, denom


def loss_for(unet, example):
    model_input, timestep, embedding, time_ids, noisy, target, sigma, denom = example
    predicted = unet(model_input, timestep, encoder_hidden_states=embedding, added_time_ids=time_ids).sample.float()
    denoised = noisy / denom.square() - predicted * sigma / denom
    return ((denoised - target).square() * (1 + sigma.square()) / sigma.square()).mean()


def target_layers(unet, target):
    if target == "output":
        return unet.conv_out
    blocks = [
        block for name, container in unet.named_modules()
        if name.endswith("temporal_transformer_blocks")
        for block in container
    ]
    if not blocks:
        raise ValueError("The UNet has no temporal_transformer_blocks.")
    return torch.nn.ModuleList(blocks)


def temporal_fp32_inputs(module, inputs, kwargs):
    return (inputs[0].float(), *inputs[1:]), {
        key: value.float() if isinstance(value, torch.Tensor) and value.is_floating_point() else value
        for key, value in kwargs.items()
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audit", type=Path, default=Path("downloads/web360-audit"))
    parser.add_argument("--model", type=Path, default=Path("downloads/svd-base"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--phase", choices=("start", "resume", "verify"), required=True)
    parser.add_argument("--preset", choices=PRESETS, default="smoke")
    parser.add_argument("--target", choices=("output", "temporal"), default="output")
    args = parser.parse_args()
    size, total_steps, checkpoint_step, validation_count = PRESETS[args.preset]
    if not torch.backends.mps.is_available():
        parser.error("PyTorch cannot access the Metal MPS device.")
    if args.phase == "start":
        args.output.mkdir(parents=True, exist_ok=False)
    state_path = args.output / f"checkpoint-{checkpoint_step}.pt"
    report_path = args.output / "results.json"
    weights_name = "unet_temporal.safetensors" if args.target == "temporal" else "unet_conv_out.safetensors"
    weights_path = args.output / weights_name
    clips = select_clips(args.audit, total_steps, validation_count)
    started = time.monotonic()
    print(f"Training clips {clips['train']}; validation clips {clips['validation']}", flush=True)
    torch.manual_seed(SEED)
    pipe = StableVideoDiffusionPipeline.from_pretrained(
        args.model, dtype=torch.float16, variant="fp16", local_files_only=True
    ).to("mps")
    pipe.unet.requires_grad_(False).eval()
    head = target_layers(pipe.unet, args.target)
    if args.phase == "verify":
        if args.preset == "pilot":
            compare_pilot(pipe, head, clips["validation"], size, args, report_path, weights_path)
        else:
            verify_generation(pipe, head, clips["validation"][0], size, args, report_path, weights_path)
        return

    pipe.vae.float().eval()
    head.float().requires_grad_(True)
    if args.target == "temporal":
        pipe.unet.enable_gradient_checkpointing()
        for block in head:
            block.register_forward_pre_hook(temporal_fp32_inputs, with_kwargs=True)
            block.register_forward_hook(lambda module, inputs, output: output.half())
    else:
        head.register_forward_pre_hook(lambda module, inputs: (inputs[0].float(),))
    print(f"Optimizing {sum(p.numel() for p in head.parameters()):,} {args.target} parameters", flush=True)
    optimizer = torch.optim.AdamW(head.parameters(), lr=1e-5, fused=False, foreach=False)
    validation_frames = {clip: load_clip(args.audit, clip, size) for clip in clips["validation"]}
    validation = {
        clip: prepare(pipe, frames, SEED + 100 + i)
        for i, (clip, frames) in enumerate(validation_frames.items())
    }

    @torch.no_grad()
    def assess():
        values = {clip: loss_for(pipe.unet, example).item() for clip, example in validation.items()}
        if not all(np.isfinite(value) for value in values.values()):
            raise FloatingPointError("Non-finite validation loss.")
        print(f"Validation loss: {values}", flush=True)
        return values

    if args.phase == "start":
        before = assess()
        original = {key: value.detach().cpu().clone() for key, value in head.state_dict().items()}
        steps = []
    else:
        checkpoint = torch.load(state_path, map_location="cpu", weights_only=True)
        if (checkpoint["clips"] != clips or checkpoint["step"] != checkpoint_step
                or checkpoint.get("preset", "smoke") != args.preset
                or checkpoint.get("target", "output") != args.target):
            raise ValueError("Checkpoint does not match the selected clips or expected resume step.")
        head.load_state_dict(checkpoint["head"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        torch.set_rng_state(checkpoint["cpu_rng"])
        torch.mps.set_rng_state(checkpoint["mps_rng"])
        before, original, steps = (checkpoint[key] for key in ("before", "original", "steps"))
        del checkpoint
        print(f"Resumed at step {checkpoint_step} with optimizer and RNG state restored (PID {os.getpid()})", flush=True)

    stop = checkpoint_step if args.phase == "start" else total_steps
    for i in range(len(steps), stop):
        clip = clips["train"][i]
        step_start = time.monotonic()
        example = prepare(pipe, load_clip(args.audit, clip, size), SEED + i)
        optimizer.zero_grad(set_to_none=True)
        loss = loss_for(pipe.unet, example)
        loss.backward()
        grad = torch.linalg.vector_norm(torch.stack([
            torch.linalg.vector_norm(parameter.grad) for parameter in head.parameters()
        ])).item()
        value = loss.item()
        if not np.isfinite(value) or not np.isfinite(grad):
            raise FloatingPointError(f"Non-finite update for {clip}: {value}, {grad}")
        optimizer.step()
        result = {"step": i + 1, "clip": clip, "loss": value, "gradient_norm": grad,
                  "seconds": time.monotonic() - step_start,
                  "mps_driver_bytes": torch.mps.driver_allocated_memory()}
        steps.append(result)
        print(result, flush=True)

    trained = {key: value.detach().cpu().contiguous() for key, value in head.state_dict().items()}
    if args.phase == "start":
        torch.save({
            "step": checkpoint_step, "preset": args.preset, "target": args.target, "clips": clips, "head": trained, "optimizer": optimizer.state_dict(),
            "cpu_rng": torch.get_rng_state(), "mps_rng": torch.mps.get_rng_state(),
            "before": before, "original": original, "steps": steps,
        }, state_path)
        print(f"Saved step {checkpoint_step} (PID {os.getpid()})", flush=True)
        return

    after = assess()
    delta = sum((trained[key] - original[key]).square().sum().item() for key in trained) ** 0.5
    if not delta or not np.isfinite(delta):
        raise FloatingPointError("The selected layers did not receive a usable update.")
    save_file(trained, weights_path)
    summary = {
        "clips": clips, "validation_before": before, "validation_after": after, "steps": steps,
        "trainable_parameters": sum(parameter.numel() for parameter in head.parameters()),
        "parameter_delta_l2": delta, "resume_from_step": checkpoint_step, "preset": args.preset,
        "target": args.target, "weights_file": weights_name,
        "width": size[0], "height": size[1], "frames": FRAMES, "fps": FPS, "seed": SEED,
        "recommended_mps_working_set_bytes": torch.mps.recommended_max_memory(),
        "resume_phase_seconds": time.monotonic() - started,
    }
    report_path.write_text(json.dumps(summary, indent=2) + "\n")


def diagnostic_scores(frames):
    frames = frames.astype(np.float32)
    border_delta = np.abs(frames[:, :, -1] - frames[:, :, 0]).mean()
    adjacent_delta = np.abs(np.diff(frames, axis=2)).mean()
    return {
        "excess_seam_l1": float(border_delta - adjacent_delta),
        "temporal_frame_l1": float(np.abs(np.diff(frames, axis=0)).mean()),
    }


def generate(pipe, image, size, steps, *, wrap_padding=False):
    width, height = size
    padding = circular_panorama_padding(pipe.unet, pipe.vae) if wrap_padding else nullcontext()
    with padding:
        output = pipe(
            image, width=width, height=height, num_frames=FRAMES, fps=FPS,
            num_inference_steps=steps, decode_chunk_size=2, generator=torch.Generator().manual_seed(SEED),
            max_guidance_scale=1.0, output_type="np",
        ).frames[0]
    if output.shape != (FRAMES, height, width, 3) or not np.isfinite(output).all():
        raise FloatingPointError("Invalid generated frames.")
    return (output.clip(0, 1) * 255).round().astype(np.uint8)


def save_gif(path, frames):
    images = [Image.fromarray(frame) for frame in frames]
    images[0].save(path, save_all=True, append_images=images[1:], duration=125, loop=0)


def compare_pilot(pipe, head, clips, size, args, report_path, weights_path):
    originals = {key: value.detach().cpu().clone() for key, value in head.state_dict().items()}
    tuned = load_file(weights_path)
    comparison = {}
    for clip in clips:
        reference = load_clip(args.audit, clip, size)
        image = Image.fromarray(reference[0])
        head.load_state_dict(originals)
        base = generate(pipe, image, size, 16)
        head.load_state_dict(tuned)
        adapted = generate(pipe, image, size, 16)
        variants = {"reference": reference, "static": np.repeat(reference[:1], FRAMES, axis=0),
                    "base": base, "tuned": adapted}
        comparison[clip] = {}
        for label, frames in variants.items():
            save_gif(args.output / f"{clip}-{label}.gif", frames)
            scores = diagnostic_scores(frames / 255)
            scores["paired_reference_l1"] = float(
                np.abs(frames.astype(np.float32) - reference).mean() / 255
            )
            comparison[clip][label] = scores
    report = json.loads(report_path.read_text())
    report.update({"comparison": comparison, "inference_steps": 16})
    report_path.write_text(json.dumps(report, indent=2) + "\n")


def verify_generation(pipe, head, clip, size, args, report_path, weights_path):
    head.load_state_dict(load_file(weights_path))
    reference = load_clip(args.audit, clip, size)
    image = Image.fromarray(reference[0])
    image.save(args.output / f"{clip}-conditioning.png")
    trials = []
    for label in ("tuned", "repeat"):
        frames = generate(pipe, image, size, 8)
        trials.append(frames)
        save_gif(args.output / f"{clip}-{label}.gif", frames)
    if not np.array_equal(*trials):
        raise RuntimeError("Fixed-seed generations differ at 8-bit RGB precision.")
    # Controlled perturbations isolate the seam and temporal diagnostics.
    control = np.repeat(reference[:1].astype(np.float32) / 255, FRAMES, axis=0)
    seam = control.copy()
    seam[:, :, -8:] = np.where(seam[:, :, :1] > 0.5, 0, 1)
    flicker = control.copy()
    flicker[1::2] = np.clip(flicker[1::2] * 0.6 + 0.2, 0, 1)
    clean_score, seam_score, flicker_score = map(diagnostic_scores, (control, seam, flicker))
    if not (seam_score["excess_seam_l1"] > clean_score["excess_seam_l1"]
            and flicker_score["temporal_frame_l1"] > clean_score["temporal_frame_l1"]):
        raise RuntimeError("Synthetic corruption did not worsen the corresponding diagnostic.")
    report = json.loads(report_path.read_text())
    report.update({
        "generation_clip": clip, "fixed_seed_identical_rgb8": True,
        "diagnostics": {"clean_control": clean_score, "seam_control": seam_score,
                        "flicker_control": flicker_score,
                        "reference": diagnostic_scores(reference / 255),
                        "generated": diagnostic_scores(trials[0] / 255)},
    })
    report_path.write_text(json.dumps(report, indent=2) + "\n")
    print(f"Resume, export reload, RGB8 repeatability and synthetic controls passed. {args.output}", flush=True)


if __name__ == "__main__":
    main()
