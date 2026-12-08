"""Run the three-epoch grouped WEB360 temporal-only training plan on Metal."""

import argparse
import csv
import json
import math
import os
from pathlib import Path
import random
import time

import torch

from finetune_svd_mac import SEED, loss_for, prepare, select_clips
from probe_web360_temporal_mps import (
    ACCUMULATION, configure_training, load_pipeline, training_window, validate,
)

EPOCHS = 3


def save_checkpoint(path, parameters, optimizer, epoch, updates):
    temporary = path.with_suffix(".partial")
    state = {
        "weights": {name: param.detach().cpu() for name, param in parameters.items()},
        "optimizer": optimizer.state_dict(), "cpu_rng": torch.get_rng_state(),
        "mps_rng": torch.mps.get_rng_state(),
        "position": {"epoch": epoch, "next_window": 0, "updates": updates},
    }
    with temporary.open("wb") as stream:
        torch.save(state, stream)
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audit", type=Path, default=Path("downloads/web360-audit"))
    parser.add_argument("--model", type=Path, default=Path("downloads/svd-base"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--resume", type=Path)
    args = parser.parse_args()
    if not torch.backends.mps.is_available():
        parser.error("This run requires the PyTorch MPS device.")
    checkpoints = args.output / "checkpoints"
    logs = args.output / "logs"
    validation_root = args.output / "validation"
    if args.resume:
        if args.resume.resolve().parent != checkpoints.resolve():
            parser.error("Resume requires a checkpoint in the output directory.")
    else:
        logs.mkdir(parents=True, exist_ok=True)
        checkpoints.mkdir()
        validation_root.mkdir()
        (args.output / "run.json").write_text(json.dumps({
            "model": str(args.model.resolve()), "audit": str(args.audit.resolve()),
            "epochs": EPOCHS, "windows_per_epoch": 1435, "frames": 8, "fps": 8,
            "width": 512, "height": 256, "gradient_accumulation": ACCUMULATION,
            "learning_rate": 1e-5, "seed": SEED,
        }, indent=2) + "\n")
    validation = select_clips(args.audit, 1, 4)["validation"]
    manifest = args.audit / "split_manifest.csv"
    with manifest.open(newline="") as stream:
        train = [row["clip_id"] for row in csv.DictReader(stream) if row["split"] == "train"]
    if len(train) != 1435:
        raise ValueError("Expected 1,435 audited training clips.")
    torch.manual_seed(SEED)
    pipe = load_pipeline(args.model)
    parameters, optimizer = configure_training(pipe)
    updates, completed = 0, 0
    if args.resume:
        state = torch.load(args.resume, map_location="cpu", weights_only=True)
        position = state["position"]
        completed, updates = position["epoch"], position["updates"]
        if completed not in (1, 2, 3) or updates != completed * 359 or position["next_window"] != 0:
            raise ValueError("Expected an epoch-boundary checkpoint from this run.")
        if set(state["weights"]) != set(parameters):
            raise ValueError("Checkpoint temporal parameter names differ.")
        pipe.unet.load_state_dict(state["weights"], strict=False)
        optimizer.load_state_dict(state["optimizer"])
        torch.set_rng_state(state["cpu_rng"])
        torch.mps.set_rng_state(state["mps_rng"])
        del state
    print(f"Run ready: {len(train)} windows per epoch, {len(validation)} validation clips, "
          f"{sum(p.numel() for p in parameters.values()):,} trainable parameters.", flush=True)

    def validate_epoch(epoch):
        torch.mps.empty_cache()
        folder = validation_root / f"epoch-{epoch:02d}"
        folder.mkdir(exist_ok=True)
        report = validate(pipe, args.audit, folder, validation, args.model)
        (folder / "metrics.json").write_text(json.dumps(report, indent=2) + "\n")
        print(f"Epoch {epoch} validation complete in {report['total_seconds']:.1f}s.", flush=True)

    if completed and not (validation_root / f"epoch-{completed:02d}" / "metrics.json").is_file():
        validate_epoch(completed)

    with (logs / "windows.jsonl").open("a", buffering=1) as metrics:
        for epoch in range(completed + 1, EPOCHS + 1):
            order = train.copy()
            random.Random(SEED + epoch - 1).shuffle(order)
            for first in range(0, len(order), ACCUMULATION):
                batch = order[first:first + ACCUMULATION]
                optimizer.zero_grad(set_to_none=True)
                started = time.perf_counter()
                losses = []
                for offset, clip in enumerate(batch):
                    index = first + offset
                    seed = SEED + (epoch - 1) * len(order) + index
                    frames, start_frame = training_window(args.audit, clip, seed)
                    example = prepare(pipe, frames, seed)
                    loss = loss_for(pipe.unet, example)
                    (loss / len(batch)).backward()
                    value = float(loss.detach())
                    if not math.isfinite(value):
                        raise FloatingPointError(f"Non-finite loss at epoch {epoch}, clip {clip}.")
                    losses.append({"clip": clip, "loss": value, "start_frame_at_8fps": start_frame})
                    del loss, example
                norm = float(torch.linalg.vector_norm(torch.stack([
                    torch.linalg.vector_norm(param.grad) for param in parameters.values()
                ])))
                if not math.isfinite(norm):
                    raise FloatingPointError(f"Non-finite gradient at epoch {epoch}, window {first + 1}.")
                optimizer.step()
                torch.mps.synchronize()
                updates += 1
                record = {
                    "epoch": epoch, "update": updates, "windows": losses, "gradient_norm": norm,
                    "seconds": time.perf_counter() - started,
                    "mps_driver_bytes": torch.mps.driver_allocated_memory(),
                }
                metrics.write(json.dumps(record) + "\n")
                print(f"Epoch {epoch}/3 · window {first + len(batch)}/{len(order)} · "
                      f"update {updates}/1077 · {record['seconds']:.1f}s", flush=True)

            optimizer.zero_grad(set_to_none=True)
            torch.mps.empty_cache()
            path = checkpoints / f"epoch-{epoch:02d}.pt"
            save_checkpoint(path, parameters, optimizer, epoch, updates)
            print(f"Saved {path}", flush=True)
            validate_epoch(epoch)
    print("Three-epoch run complete.", flush=True)


if __name__ == "__main__":
    main()
