"""Regenerate lossless, fixed-seed WEB360 validation outputs on MPS."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

from PIL import Image
import numpy as np
from safetensors.torch import load_file
import torch

from finetune_svd_mac import generate, load_clip, target_layers
from panorama_padding import circular_panorama_padding
from probe_web360_temporal_mps import SIZE, load_pipeline
from split_web360 import split_dataset

VARIANTS = ("reference", "static", "pretrained", "pilot", "epoch-01", "epoch-02", "epoch-03")


def freeze(root, audit):
    manifest = split_dataset(audit)
    with (audit / "split_manifest.csv").open(newline="") as stream:
        if list(csv.DictReader(stream)) != [{k: str(v) for k, v in row.items()} for row in manifest]:
            raise ValueError("Frozen manifest differs from audited groups.")
    fixed = json.loads((root / "web360-mps-temporal-pilot/results.json").read_text())["clips"]["validation"]
    validation = [row for row in manifest if row["split"] == "validation"]
    group_of = {row["clip_id"]: row["group_id"] for row in validation}
    excluded = {group_of[clip] for clip in fixed}
    group_rows = {}
    for row in validation:
        if row["group_id"] not in excluded:
            group_rows.setdefault(row["group_id"], row)
    ranked = sorted(group_rows, key=lambda group: hashlib.sha256(f"web360-eval64-v1/{group}".encode()).digest())
    return {"fixed": fixed, "pilot64": [group_rows[group] for group in ranked[:64]],
            "resolution": list(SIZE), "seed": 123, "fps": 8, "frames": 8, "steps": 16}


def atomic_rgb(path, frames):
    with path.with_suffix(".partial").open("wb") as stream:
        np.save(stream, frames, allow_pickle=False)
    path.with_suffix(".partial").replace(path)


def verify_padding(pipe, reference_dir, baseline, rgb, clip, check_path):
    model = torch.nn.Conv2d(1, 1, 3, padding=1, bias=False, device=pipe.device)
    with torch.no_grad():
        model.weight.fill_(1)
    sample = torch.zeros((1, 1, 4, 5), device=pipe.device)
    sample[0, 0, 0, -1] = 1
    before = model(sample)
    try:
        with circular_panorama_padding(model, model):
            wrapped = model(sample)
            if wrapped[0, 0, 0, 0].item() != 1 or wrapped[0, 0, -1, 0].item() != 0:
                raise AssertionError("Expected horizontal wrap and zero vertical padding.")
            raise InterruptedError("Verify restoration on exception")
    except InterruptedError:
        pass
    if not torch.equal(before, model(sample)) or "_conv_forward" in vars(model):
        raise AssertionError("Conv2d was not restored.")

    image = Image.fromarray(np.load(reference_dir / f"{clip}.npy")[0])
    off = generate(pipe, image, SIZE, 16)
    on = generate(pipe, image, SIZE, 16, wrap_padding=True)
    again = generate(pipe, image, SIZE, 16)
    cached = np.load(baseline / "fixed/rgb/pretrained" / f"{clip}.npy")
    if not np.array_equal(off, again) or not np.array_equal(off, cached):
        raise AssertionError("Padding-off inference did not reproduce the baseline.")
    if np.array_equal(off, on):
        raise AssertionError("Padding did not change the generated RGB.")
    atomic_rgb(rgb / "pretrained" / f"{clip}.npy", on)
    check_path.write_text(json.dumps({
        "clip": clip, "device": str(pipe.device), "horizontal_wrap": True,
        "vertical_zero_padding": True, "restored_after_exception": True,
        "off_on_off_matches_cached_rgb8": True,
    }, indent=2) + "\n")
    print("Wrap-padding verification passed.", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cohort", choices=("fixed", "pilot64"))
    parser.add_argument("--root", type=Path, default=Path("downloads"))
    parser.add_argument("--wrap-padding", action="store_true", help="Generate pretrained and epoch 2 with horizontal wrap-padding.")
    args = parser.parse_args()
    root = args.root
    run = root / "web360-mps-temporal-3epochs"
    audit = root / "web360-audit"
    baseline = root / "web360-mps-extended-eval"
    out = baseline / "wrap-padding" if args.wrap_padding else baseline
    out.mkdir(parents=True, exist_ok=True)
    frozen = freeze(root, audit)
    if args.wrap_padding:
        if json.loads((baseline / "cohorts.json").read_text()) != frozen:
            raise ValueError("Wrap-padding evaluation requires the existing frozen cohorts.")
        frozen = {**frozen, "padding": "horizontal-circular", "variants": ["pretrained", "epoch-02"]}
    manifest_path = out / "cohorts.json"
    if manifest_path.exists() and json.loads(manifest_path.read_text()) != frozen:
        raise ValueError("Frozen cohort changed.")
    manifest_path.write_text(json.dumps(frozen, indent=2) + "\n")
    clips = frozen["fixed"] if args.cohort == "fixed" else [row["clip_id"] for row in frozen["pilot64"]]
    rgb = out / args.cohort / "rgb"
    variants = ("pretrained", "epoch-02") if args.wrap_padding else VARIANTS
    for variant in variants:
        (rgb / variant).mkdir(parents=True, exist_ok=True)
    for clip in ([] if args.wrap_padding else clips):
        reference = rgb / "reference" / f"{clip}.npy"
        if not reference.exists():
            atomic_rgb(reference, load_clip(audit, clip, SIZE))
        static = rgb / "static" / f"{clip}.npy"
        if not static.exists():
            atomic_rgb(static, np.repeat(np.load(reference)[:1], 8, axis=0))

    pipe = load_pipeline(root / "svd-base")
    pipe.set_progress_bar_config(disable=True)
    reference_dir = baseline / args.cohort / "rgb/reference"
    if args.wrap_padding and args.cohort == "fixed":
        check_path = out / "verification.json"
        if not check_path.exists():
            verify_padding(pipe, reference_dir, baseline, rgb, clips[0], check_path)
    for variant in (variants if args.wrap_padding else variants[2:]):
        remaining = [clip for clip in clips if not (rgb / variant / f"{clip}.npy").exists()]
        if not remaining:
            continue
        if variant == "pilot":
            target_layers(pipe.unet, "temporal").load_state_dict(
                load_file(root / "web360-mps-temporal-pilot/unet_temporal.safetensors")
            )
        elif variant.startswith("epoch-"):
            state = torch.load(run / "checkpoints" / f"{variant}.pt", mmap=True, weights_only=True, map_location="cpu")
            missing, unexpected = pipe.unet.load_state_dict(state["weights"], strict=False)
            if unexpected or any("temporal_transformer_block" in name for name in missing):
                raise ValueError(f"Incomplete temporal checkpoint: {variant}")
            del state
        for i, clip in enumerate(remaining, 1):
            frames = np.load((reference_dir if args.wrap_padding else rgb / "reference") / f"{clip}.npy")
            prediction = generate(pipe, Image.fromarray(frames[0]), SIZE, 16, wrap_padding=args.wrap_padding)
            atomic_rgb(rgb / variant / f"{clip}.npy", prediction)
            print(f"{args.cohort}/{variant} {i}/{len(remaining)} {clip}", flush=True)


if __name__ == "__main__":
    main()
