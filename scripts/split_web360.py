"""Build a deterministic WEB360 split from the exact and visual audit links."""

import argparse
import csv
import hashlib
from collections import defaultdict
from pathlib import Path


def read_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def split_dataset(audit_dir):
    annotations = read_rows(audit_dir / "WEB360" / "WEB360_360TF_train.csv")
    clips = sorted(row["videoid"] for row in annotations)
    if not clips or len(set(clips)) != len(clips) or any(not clip.isascii() or not clip.isdigit() for clip in clips):
        raise ValueError("WEB360 annotation IDs must be nonempty, unique ASCII digits.")
    parents = dict(zip(clips, clips))

    def root(clip):
        while clip != parents[clip]:
            parents[clip] = parents[parents[clip]]
            clip = parents[clip]
        return clip

    def union(a, b):
        a, b = root(a), root(b)
        parents[max(a, b)] = min(a, b)

    for row in read_rows(audit_dir / "exact_duplicates.csv"):
        first, *others = row["clip_ids"].split()
        for clip in others:
            union(first, clip)
    for row in read_rows(audit_dir / "overlap_candidates.csv"):
        union(row["clip_a"], row["clip_b"])

    groups = defaultdict(list)
    for clip in clips:
        groups[root(clip)].append(clip)

    manifest = []
    for members in groups.values():
        group_key = "web360-split-v1/" + ",".join(members)
        digest = hashlib.sha256(group_key.encode("ascii")).hexdigest()
        bucket = int(digest, 16) * 100 // (1 << 256)
        split = "train" if bucket < 70 else "validation" if bucket < 85 else "test"
        for clip in members:
            manifest.append({
                "clip_id": clip, "group_id": members[0], "group_size": len(members),
                "split": split, "group_sha256": digest,
            })
    return sorted(manifest, key=lambda row: row["clip_id"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("audit_dir", type=Path)
    parser.add_argument("output_csv", type=Path)
    args = parser.parse_args()
    rows = split_dataset(args.audit_dir)
    with args.output_csv.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
