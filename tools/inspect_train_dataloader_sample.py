#!/usr/bin/env python3
"""Print one sample from the SVD training dataset with relative pose vectors."""

from pathlib import Path
import sys

import torch


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from dataset_split import get_split_folders
from train_svd import DummyDataset


BASE_FOLDER = "/work/hdd/bdxf/WEB360/svd_xtend_frames"
POSE_ROOT = "/work/hdd/bdxf/vipe/w360/pose"
WIDTH = 1024
HEIGHT = 576
NUM_FRAMES = 25
DATASET_INDEX = 0


def format_tensor_stats(name: str, value: torch.Tensor) -> None:
    print(f"{name}:")
    print(f"  shape={tuple(value.shape)} dtype={value.dtype}")
    if value.numel() > 0 and torch.is_floating_point(value):
        print(
            f"  min={value.min().item():.6f} max={value.max().item():.6f} "
            f"mean={value.mean().item():.6f}"
        )


def main() -> None:
    train_folders = get_split_folders(BASE_FOLDER, "train")
    dataset = DummyDataset(
        BASE_FOLDER,
        folders=train_folders,
        width=WIDTH,
        height=HEIGHT,
        sample_frames=NUM_FRAMES,
        train=True,
        pose_root=POSE_ROOT,
    )

    sample = dataset[DATASET_INDEX]

    print("Dataset sample")
    print(f"  dataset_index={DATASET_INDEX}")
    print(f"  num_train_folders={len(train_folders)}")
    print(f"  keys={sorted(sample.keys())}")
    print(f"  video_id={sample.get('video_id')}")

    pixel_values = sample["pixel_values"]
    format_tensor_stats("pixel_values", pixel_values)

    pose_frame_indices = sample["pose_frame_indices"]
    print("pose_frame_indices:")
    print(f"  shape={tuple(pose_frame_indices.shape)} dtype={pose_frame_indices.dtype}")
    print(f"  values={pose_frame_indices.tolist()}")

    relative_pose_values = sample["relative_pose_values"]
    format_tensor_stats("relative_pose_values", relative_pose_values)
    print("first_relative_pose:")
    print(f"  values={relative_pose_values[0].tolist()}")
    print("last_relative_pose:")
    print(f"  values={relative_pose_values[-1].tolist()}")


if __name__ == "__main__":
    main()
