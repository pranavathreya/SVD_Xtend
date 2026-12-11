"""Score unshifted RGB and build paired WEB360 validation summaries."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import subprocess

import cv2
import numpy as np
from PIL import Image
import torch

from regenerate_web360_evaluation import VARIANTS

SPEED_BINS = [0, 1, 5, 15, 45, 90, 180, 360, np.inf]
cv2.setNumThreads(1)


def flow(a, b):
    pad = 48
    gray = [np.pad(cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY), ((0, 0), (pad, pad)), mode="wrap")
            for frame in (a, b)]
    return cv2.calcOpticalFlowFarneback(*gray, None, 0.5, 4, 21, 4, 7, 1.5, 0)[:, pad:-pad]


def bidirectional_pair(a, b, geometry):
    yy, xx, lat, row_weight = geometry
    height, width = yy.shape
    ab, ba = flow(a, b), flow(b, a)
    accepted, error = 0, 0.0
    speed_counts = np.zeros(len(SPEED_BINS) - 1)
    joint_counts = np.zeros((len(SPEED_BINS) - 1, 9))
    for i, (first, second, forward, backward) in enumerate(((a, b, ab, ba), (b, a, ba, ab))):
        tx = (xx + forward[..., 0]) % width
        ty = yy + forward[..., 1]

        def sample(value):
            return cv2.remap(value, tx, ty, cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP)

        valid = ((ty >= 0) & (ty <= height - 1)
                 & (np.linalg.norm(forward + sample(backward), axis=-1) <= 1.0))
        accepted += int(valid.sum())
        error += np.abs(first.astype(np.float32) - sample(second.astype(np.float32)))[valid].sum() / (3 * 255)
        if i == 0:
            lon_delta = forward[..., 0] * (2 * np.pi / width)
            lat_end = (0.5 - (ty + 0.5) / height) * np.pi
            east = np.sin(lon_delta) * np.cos(lat_end)
            north = np.cos(lat) * np.sin(lat_end) - np.sin(lat) * np.cos(lat_end) * np.cos(lon_delta)
            dot = np.sin(lat) * np.sin(lat_end) + np.cos(lat) * np.cos(lat_end) * np.cos(lon_delta)
            degrees_per_second = np.degrees(np.arctan2(np.hypot(east, north), dot)) * 8
            direction = np.floor((np.arctan2(north, east) + np.pi) * (4 / np.pi)).astype(int) % 8 + 1
            speed_index = np.searchsorted(SPEED_BINS, degrees_per_second, side="right") - 1
            direction[speed_index == 0] = 0
            weights = np.broadcast_to(row_weight, valid.shape)[valid]
            np.add.at(speed_counts, speed_index[valid], weights)
            np.add.at(joint_counts, (speed_index[valid], direction[valid]), weights)
    return accepted, error, speed_counts, joint_counts


def scores(frames):
    rgb = frames.astype(np.float32) / 255
    height, width = rgb.shape[1:3]
    y, x = np.indices((height, width), dtype=np.float32)
    lat = (0.5 - (y[:, :1] + 0.5) / height) * np.pi
    edge = np.abs(rgb[:, :, -1] - rgb[:, :, 0]).mean(axis=-1)
    interior = np.abs(np.diff(rgb, axis=2)).mean(axis=(1, 2, 3))
    excess = edge.mean(axis=1) - interior
    result = {
        "excess_seam_l1": float(excess.mean()),
        "seam_gradient_mean": float(edge.mean()),
        "seam_gradient_p95": float(np.quantile(edge, .95)),
        "seam_excess_temporal_std": float(excess.std()),
        "temporal_frame_l1": float(np.abs(np.diff(rgb, axis=0)).mean()),
    }
    pairs = [bidirectional_pair(a, b, (y, x, lat, np.cos(lat))) for a, b in zip(frames, frames[1:])]
    valid = sum(item[0] for item in pairs)
    result["warp_coverage"] = valid / (2 * len(pairs) * height * width)
    result["masked_warp_l1"] = float(sum(item[1] for item in pairs) / valid) if valid else None
    result["motion_speed"] = np.sum([item[2] for item in pairs], axis=0).tolist()
    result["motion_speed_direction"] = np.sum([item[3] for item in pairs], axis=0).ravel().tolist()
    return result


def js_distance(a, b):
    a, b = np.array(a), np.array(b)
    if not a.sum() or not b.sum():
        return None
    a, b = a / a.sum(), b / b.sum()
    middle = (a + b) / 2
    terms = [np.sum(values[values > 0] * np.log2(values[values > 0] / middle[values > 0]))
             for values in (a, b)]
    return float(np.sqrt(max(0, sum(terms) / 2)))


def controls():
    rng = np.random.default_rng(123)
    small = rng.integers(0, 256, (32, 64, 3), dtype=np.uint8)
    image = cv2.resize(small, (512, 256), interpolation=cv2.INTER_CUBIC)
    static = np.repeat(image[None], 8, axis=0)
    shift = np.stack([np.roll(image, 3 * i, axis=1) for i in range(8)])
    seam = static.copy()
    seam[:, :, -4:] = 255 - seam[:, :, :1]
    flicker = static.copy()
    flicker[1::2] = np.clip(flicker[1::2].astype(np.int16) + 35, 0, 255)
    result = {key: scores(value) for key, value in
              (("static", static), ("circular_shift", shift), ("seam", seam), ("flicker", flicker))}
    fixed, roll, edge, flash = (result[key] for key in ("static", "circular_shift", "seam", "flicker"))
    assert fixed["masked_warp_l1"] < 5e-5 and fixed["warp_coverage"] > .99
    assert roll["motion_speed"][0] < .1 * sum(roll["motion_speed"])
    assert roll["warp_coverage"] > .9 and roll["masked_warp_l1"] < roll["temporal_frame_l1"]
    assert edge["excess_seam_l1"] > fixed["excess_seam_l1"]
    assert flash["masked_warp_l1"] > fixed["masked_warp_l1"]
    return result


def load_horiz_swap():
    # Reuse the function from main without requiring that branch's unrelated imports.
    import ast
    source = subprocess.check_output(["git", "show", "main:horiz_swap.py"], text=True)
    function = next(node for node in ast.parse(source).body
                    if isinstance(node, ast.FunctionDef) and node.name == "horiz_swap")
    namespace = {"np": np}
    exec(compile(ast.Module(body=[function], type_ignores=[]), "main:horiz_swap.py", "exec"), namespace)
    return namespace["horiz_swap"]


def make_previews(out, fixed):
    horiz_swap = load_horiz_swap()
    folder = out / "fixed" / "previews"
    folder.mkdir(exist_ok=True)
    for clip in fixed:
        for variant in VARIANTS:
            path = out / "fixed" / "rgb" / variant / f"{clip}.npy"
            if not path.exists():
                continue
            frames = np.load(path)
            images = [Image.fromarray(np.vstack((frame, horiz_swap(frame)))) for frame in frames]
            images[0].save(folder / f"{clip}-{variant}.png", save_all=True, append_images=images[1:],
                           duration=125, loop=0, disposal=int(variant == "static"), blend=0)


def paired_summary(rows, clips):
    rng = np.random.default_rng(123)
    draws = rng.integers(0, len(clips), size=(3000, len(clips)))
    result = {}
    for variant in VARIANTS:
        if not all(variant in rows.get(clip, {}) and "pretrained" in rows.get(clip, {}) for clip in clips):
            continue
        result[variant] = {}
        for key, value in rows[clips[0]][variant].items():
            if not isinstance(value, (float, int)) or key not in rows[clips[0]]["pretrained"]:
                continue
            a = [rows[clip][variant].get(key) for clip in clips]
            b = [rows[clip]["pretrained"].get(key) for clip in clips]
            valid = np.array([x is not None and y is not None for x, y in zip(a, b)])
            if not valid.all():
                continue
            delta = np.asarray(a) - np.asarray(b)
            result[variant][key] = {"mean": float(np.mean(a)), "paired_delta_vs_pretrained": float(delta.mean()),
                                    "ci95": np.quantile(delta[draws].mean(axis=1), [.025, .975]).tolist()}
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cohort", choices=("fixed", "pilot64", "controls"))
    parser.add_argument("--root", type=Path, default=Path("downloads/web360-mps-extended-eval"))
    args = parser.parse_args()
    out = args.root
    if args.cohort == "controls":
        (out / "controls.json").write_text(json.dumps(controls(), indent=2) + "\n")
        print("All four metric controls passed.")
        return
    cohorts = json.loads((out / "cohorts.json").read_text())
    clips = cohorts["fixed"] if args.cohort == "fixed" else [row["clip_id"] for row in cohorts["pilot64"]]
    folder = out / args.cohort
    cache = folder / "paired-metrics.json"
    rows = json.loads(cache.read_text())["clips"] if cache.exists() else {}
    import lpips
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    model = lpips.LPIPS(net="alex").to(device).eval()

    @torch.inference_mode()
    def drift(frames, reference):
        arr = np.concatenate((reference[:1], frames))
        x = torch.from_numpy(arr).to(device=device, dtype=torch.float32).permute(0, 3, 1, 2) / 127.5 - 1
        values = model(x[:1].expand_as(x[1:]), x[1:]).flatten().cpu().numpy()
        return float(values.mean()), float(values[-1])

    with ThreadPoolExecutor(max_workers=4) as pool:
        for clip in clips:
            reference = np.load(folder / "rgb/reference" / f"{clip}.npy")
            variants = rows.setdefault(clip, {})
            missing = [variant for variant in VARIANTS if variant not in variants
                       and (folder / "rgb" / variant / f"{clip}.npy").exists()]
            arrays = [np.load(folder / "rgb" / variant / f"{clip}.npy") for variant in missing]
            for variant, frames, result in zip(missing, arrays, pool.map(scores, arrays)):
                result["conditioning_lpips_mean"], result["conditioning_lpips_last"] = drift(frames, reference)
                variants[variant] = result
            if "reference" in variants:
                for result in variants.values():
                    result["motion_js_to_reference"] = js_distance(
                        result["motion_speed_direction"], variants["reference"]["motion_speed_direction"]
                    )
            if missing:
                print(f"{args.cohort}: {clip}, {len(variants)} variants", flush=True)
                cache.write_text(json.dumps({"clips": rows}, indent=2) + "\n")
    output = {"clips": rows, "summary": paired_summary(rows, clips), "bootstrap_samples": 3000,
              "speed_bins_lower_edges_deg_per_second": SPEED_BINS[:-1],
              "motion_direction": "Index 0 is stationary (<1 deg/s). Indices 1–8 are 45-degree bearing bins starting at -180 degrees, with positive angles from east toward north."}
    cache.write_text(json.dumps(output, indent=2) + "\n")
    if args.cohort == "fixed":
        make_previews(out, clips)


if __name__ == "__main__":
    main()
