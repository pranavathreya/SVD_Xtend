"""Stage reproducible, source-disjoint WEB360 frame windows for a Delta pilot."""

import argparse
import hashlib
import json
import shutil
import subprocess
import tempfile
from pathlib import Path

from split_web360 import read_rows, split_dataset

WIDTH, HEIGHT, FRAMES, FPS = 512, 256, 8, 8


def select_clips(manifest, split, count, seed):
    candidates = sorted(
        (row for row in manifest if row["split"] == split),
        key=lambda row: hashlib.sha256(f"{seed}/{row['clip_id']}".encode()).digest(),
    )
    selected = {}
    for row in candidates:
        selected.setdefault(row["group_id"], row)
        if len(selected) == count:
            return list(selected.values())
    raise ValueError(f"Need {count} independent groups in {split}, found {len(selected)}.")


def stage_clip(source, destination):
    destination.mkdir()
    subprocess.run([
        "ffmpeg", "-v", "error", "-nostdin", "-i", str(source), "-map", "0:v:0",
        "-vf", f"fps={FPS},scale={WIDTH}:{HEIGHT}:flags=lanczos",
        "-frames:v", str(FRAMES), "-pix_fmt", "rgb24", "-threads:v", "1",
        str(destination / "%03d.png"),
    ], check=True)
    if len(list(destination.glob("*.png"))) != FRAMES:
        raise ValueError(f"{source} did not produce {FRAMES} frames.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audit", type=Path, required=True)
    parser.add_argument("--videos", type=Path, required=True, help="Directory containing clip-ID.mp4 files")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--train-count", type=int, default=32)
    parser.add_argument("--validation-count", type=int, default=4)
    parser.add_argument("--seed", type=int, default=123)
    args = parser.parse_args()
    if min(args.train_count, args.validation_count) < 1:
        parser.error("Clip counts must be positive.")
    if args.output.exists():
        parser.error(f"Output already exists: {args.output}")

    manifest = read_rows(args.audit / "split_manifest.csv")
    expected = [{key: str(value) for key, value in row.items()} for row in split_dataset(args.audit)]
    if manifest != expected:
        raise ValueError("Manifest differs from the audited group split.")
    selection = {
        "train": select_clips(manifest, "train", args.train_count, args.seed),
        "validation": select_clips(manifest, "validation", args.validation_count, args.seed),
    }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.output.parent) as temporary:
        staged = Path(temporary) / "staged"
        for split, rows in selection.items():
            (staged / split).mkdir(parents=True)
            for row in rows:
                clip = row["clip_id"]
                stage_clip(args.videos / f"{clip}.mp4", staged / split / clip)
        references = staged / "references"
        references.mkdir()
        for row in selection["validation"]:
            clip = row["clip_id"]
            shutil.copyfile(staged / "validation" / clip / "001.png", references / f"{clip}.png")
        metadata = {
            "width": WIDTH, "height": HEIGHT, "frames": FRAMES, "fps": FPS, "seed": args.seed,
            "manifest_sha256": hashlib.sha256((args.audit / "split_manifest.csv").read_bytes()).hexdigest(),
            "clips": selection,
        }
        (staged / "selection.json").write_text(json.dumps(metadata, indent=2) + "\n")
        staged.rename(args.output)
    print(args.output)


if __name__ == "__main__":
    main()
