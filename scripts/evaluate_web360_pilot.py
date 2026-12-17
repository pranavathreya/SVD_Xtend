"""Compare a Delta pilot to pretrained SVD on fixed held-out WEB360 windows."""

import argparse
import html
import json
import statistics
import time
from pathlib import Path

import numpy as np
import torch
from diffusers import StableVideoDiffusionPipeline, UNetSpatioTemporalConditionModel
from PIL import Image


def prepare(pipe, frames, seed, fps):
    rng = torch.Generator().manual_seed(seed)
    pixels = torch.from_numpy(frames).permute(0, 3, 1, 2).float() / 127.5 - 1
    augmentation = torch.randn(pixels[:1].shape, generator=rng)
    target = pipe.vae.encode(pixels.cuda()).latent_dist.mode().unsqueeze(0)
    target *= pipe.vae.config.scaling_factor
    condition = pipe.vae.encode((pixels[:1] + 0.02 * augmentation).cuda()).latent_dist.mode()
    condition = condition.unsqueeze(0).expand(-1, len(frames), -1, -1, -1)
    embedding = pipe._encode_image(Image.fromarray(frames[0]), torch.device("cuda"), 1, False)
    sigma = torch.exp(0.7 + 1.6 * torch.randn((), generator=rng)).cuda()
    noise = torch.randn(target.shape, generator=rng).cuda()
    noisy = target + noise * sigma
    denom = (sigma.square() + 1).sqrt()
    model_input = torch.cat((noisy / denom, condition), dim=2).half()
    time_ids = torch.tensor([[fps - 1, 127, 0.02]], device="cuda", dtype=torch.float16)
    return model_input, (0.25 * sigma.log()).reshape(1), embedding, time_ids, noisy, target, sigma, denom


def denoising_loss(unet, example):
    model_input, timestep, embedding, time_ids, noisy, target, sigma, denom = example
    predicted = unet(model_input, timestep, encoder_hidden_states=embedding, added_time_ids=time_ids).sample.float()
    denoised = noisy / denom.square() - predicted * sigma / denom
    return ((denoised - target).square() * (1 + sigma.square()) / sigma.square()).mean()


def loss_for(unet, example):
    loss = denoising_loss(unet, example).item()
    if not np.isfinite(loss):
        raise FloatingPointError("Non-finite held-out denoising loss.")
    return loss


def generate(pipe, frames, settings):
    generated = pipe(
        Image.fromarray(frames[0]), width=settings["width"], height=settings["height"],
        num_frames=settings["frames"], fps=settings["fps"], num_inference_steps=16,
        decode_chunk_size=2, generator=torch.Generator().manual_seed(settings["seed"]),
        max_guidance_scale=1.0, output_type="np",
    ).frames[0]
    if generated.shape != frames.shape or not np.isfinite(generated).all():
        raise FloatingPointError("Generated frames have invalid shape or values.")
    return (generated.clip(0, 1) * 255).round().astype(np.uint8)


def save_variant(output, clip, label, frames, reference, fps):
    images = [Image.fromarray(frame) for frame in frames]
    name = f"{clip}-{label}.gif"
    images[0].save(output / name, save_all=True, append_images=images[1:], duration=1000 // fps, loop=0)
    pixels = frames.astype(np.float32) / 255
    border = abs(pixels[:, :, -1] - pixels[:, :, 0]).mean()
    adjacent = abs(np.diff(pixels, axis=2)).mean()
    return {
        "preview": name,
        "excess_seam_l1": float(border - adjacent),
        "temporal_frame_l1": float(abs(np.diff(pixels, axis=0)).mean()),
        "paired_reference_l1": float(abs(pixels - reference.astype(np.float32) / 255).mean()),
    }


def write_report(output, report):
    cards = []
    for clip, results in report["clips"].items():
        previews = []
        for label, variant in results["variants"].items():
            loss = results["denoising_loss"].get(label)
            loss_line = f"<br>Denoising loss {loss:.4g}" if loss is not None else ""
            previews.append(
                f'<figure><img loading="lazy" src="{html.escape(variant["preview"], quote=True)}" '
                f'alt="{html.escape(label)} preview"><figcaption>{html.escape(label)}{loss_line}'
                f'<br>Seam L1 {variant["excess_seam_l1"]:.4g}'
                f'<br>Frame L1 {variant["temporal_frame_l1"]:.4g}'
                f'<br>Reference L1 {variant["paired_reference_l1"]:.4g}</figcaption></figure>'
            )
        cards.append(f'<section><h2>Clip {html.escape(clip)}</h2><div class="previews">{"".join(previews)}</div></section>')
    steps = report["training"]["steps"]
    rows = "".join(
        f'<tr><td>{step["step"]}</td><td>{step["train_loss"]:.5g}</td>'
        f'<td>{step["update_seconds"]:.2f}</td></tr>' for step in steps
    )
    (output / "index.html").write_text(f"""<!doctype html>
<html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width">
<title>WEB360 Delta pilot</title>
<style>
body {{ font: 16px system-ui; max-width: 1200px; margin: 2rem auto; padding: 0 1rem; }}
.previews {{ display: grid; grid-template-columns: repeat(auto-fit,minmax(190px,1fr)); gap: 1rem; }}
canvas {{ max-width: 100%; height: auto; }}
figure {{ margin: 0; }} img {{ width: 100%; }} th, td {{ padding: .3rem 1rem; text-align: right; }}
</style>
<h1>WEB360 Delta pilot</h1>
<p><a href="results.json">Run metadata, timings and metrics</a></p>
<p>Seam, frame and reference L1 are diagnostics. For example, a static clip has zero frame L1.</p>
{"".join(cards)}
<h2>Training updates</h2>
<canvas id="loss" width="760" height="180" aria-label="Training loss by update"></canvas>
<table><thead><tr><th>Update</th><th>Loss</th><th>Seconds</th></tr></thead><tbody>{rows}</tbody></table>
<script>
const losses = {json.dumps([step["train_loss"] for step in steps], allow_nan=False)};
const plot = document.querySelector("#loss");
const ctx = plot.getContext("2d");
const max = Math.max(...losses) || 1;
ctx.strokeStyle = "#3166a8";
ctx.fillStyle = "#3166a8";
ctx.beginPath();
losses.forEach((loss, i) => {{
    const x = 8 + i * (plot.width - 16) / Math.max(1, losses.length - 1);
    const y = plot.height - 8 - loss * (plot.height - 16) / max;
    if (i === 0) ctx.moveTo(x, y);
    else ctx.lineTo(x, y);
    ctx.fillRect(x - 2, y - 2, 4, 4);
}});
ctx.stroke();
</script>
</html>
""", encoding="utf-8")


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--staged", type=Path, required=True)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--training-seconds", type=int, required=True)
    args = parser.parse_args()
    settings = json.loads((args.staged / "selection.json").read_text())
    output = args.run / "review"
    output.mkdir()
    steps = [json.loads(line) for line in (args.run / "model/pilot-steps.jsonl").read_text().splitlines()]
    measured = steps[5:]
    report = {
        "run": json.loads((args.run / "run.json").read_text()),
        "selection": settings,
        "evaluation": {"inference_steps": 16, "motion_bucket_id": 127, "noise_aug_strength": 0.02},
        "training": {
            "steps": steps, "total_seconds": args.training_seconds, "warmup_updates": min(5, len(steps)),
            "median_update_seconds": statistics.median(step["update_seconds"] for step in measured) if measured else None,
            "peak_reserved_bytes": max(step["peak_reserved_bytes"] for step in steps),
        },
        "clips": {},
    }
    frames_by_clip = {}
    for row in settings["clips"]["validation"]:
        clip = row["clip_id"]
        paths = sorted((args.staged / "validation" / clip).glob("*.png"))
        if len(paths) != settings["frames"]:
            raise ValueError(f"Unexpected frame count for {clip}.")
        frames = []
        for path in paths:
            with Image.open(path) as image:
                frames.append(np.array(image.convert("RGB")))
        frames = np.stack(frames)
        frames_by_clip[clip] = frames
        static = np.repeat(frames[:1], len(frames), axis=0)
        report["clips"][clip] = {"denoising_loss": {}, "variants": {
            label: save_variant(output, clip, label, pixels, frames, settings["fps"])
            for label, pixels in (("reference", frames), ("static", static))
        }}

    report["evaluation"]["seconds"] = {}
    started = time.monotonic()
    pipe = StableVideoDiffusionPipeline.from_pretrained(
        args.model, torch_dtype=torch.float16, variant="fp16", local_files_only=True,
    ).to("cuda")
    pipe.vae.float()
    pipe.set_progress_bar_config(disable=True)
    examples = {
        clip: prepare(pipe, frames, settings["seed"] + 100 + index, settings["fps"])
        for index, (clip, frames) in enumerate(frames_by_clip.items())
    }
    pipe.vae.half()
    for label in ("base", "tuned"):
        if label == "tuned":
            started = time.monotonic()
            pipe.unet.to("cpu")
            pipe.unet = UNetSpatioTemporalConditionModel.from_pretrained(
                args.run / "model", subfolder="unet", torch_dtype=torch.float16, local_files_only=True,
            ).to("cuda")
        for clip, frames in frames_by_clip.items():
            results = report["clips"][clip]
            results["denoising_loss"][label] = loss_for(pipe.unet, examples[clip])
            generated = generate(pipe, frames, settings)
            results["variants"][label] = save_variant(output, clip, label, generated, frames, settings["fps"])
        torch.cuda.synchronize()
        report["evaluation"]["seconds"][label] = time.monotonic() - started

    (output / "results.json").write_text(json.dumps(report, indent=2) + "\n")
    write_report(output, report)


if __name__ == "__main__":
    main()
