"""Pilot latitude-band FID on fixed perspective crops from the 64 validation groups."""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import torch
from torch_fidelity.feature_extractor_inceptionv3 import FeatureExtractorInceptionV3

from regenerate_web360_evaluation import VARIANTS

PITCHES = (-60, 0, 60)
YAWS = (0, 180)
SAMPLES = (2, 6)
CROP = 128


def crop_map(width, height, yaw, pitch):
    theta, phi = np.deg2rad([yaw, pitch])
    forward = np.array([np.cos(phi)*np.sin(theta), np.sin(phi), np.cos(phi)*np.cos(theta)])
    right = np.array([np.cos(theta), 0., -np.sin(theta)])
    up = np.cross(forward, right)
    coords = (2 * (np.arange(CROP) + .5) / CROP - 1) * np.tan(np.deg2rad(75 / 2))
    x, y = np.meshgrid(coords, -coords)
    rays = forward + x[..., None]*right + y[..., None]*up
    lon = np.arctan2(rays[..., 0], rays[..., 2])
    lat = np.arctan2(rays[..., 1], np.hypot(rays[..., 0], rays[..., 2]))
    u = ((lon / (2*np.pi) + .5)*width - .5) % width
    v = np.clip((.5 - lat / np.pi)*height - .5, 0, height-1)
    return u.astype(np.float32), v.astype(np.float32)


def low_rank_fid(a, b):
    a, b = a.astype(np.float64), b.astype(np.float64)
    mu, nu = a.mean(axis=0), b.mean(axis=0)
    a, b = (a-mu)/np.sqrt(len(a)-1), (b-nu)/np.sqrt(len(b)-1)
    # The covariance cross term is the nuclear norm of the sample-space cross product.
    return float(max(0, np.square(mu-nu).sum() + np.square(a).sum() + np.square(b).sum()
                     - 2*np.linalg.svd(a @ b.T, compute_uv=False).sum()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("downloads/web360-mps-extended-eval"))
    args = parser.parse_args()
    root = args.root
    config = json.loads((root/"cohorts.json").read_text())
    clips = [row["clip_id"] for row in config["pilot64"]]
    assert len(clips) == 64
    folder = root/"pilot64"
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    model = FeatureExtractorInceptionV3("inception-v3-compat", ["2048"]).to(device).eval()
    maps = {pitch: [crop_map(*config["resolution"], yaw, pitch) for yaw in YAWS] for pitch in PITCHES}
    features = {}
    with torch.inference_mode():
        for variant in VARIANTS:
            paths = [folder/"rgb"/variant/f"{clip}.npy" for clip in clips]
            if not all(path.exists() for path in paths):
                continue
            archive = folder/f"fid-features-{variant}.npz"
            if archive.exists():
                features[variant] = {int(k): v for k, v in np.load(archive).items()}
                continue
            clips_rgb = [np.load(path) for path in paths]
            bands = {}
            for pitch, mappings in maps.items():
                crops = [cv2.remap(frames[i], *mapping, cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP)
                         for frames in clips_rgb for i in SAMPLES for mapping in mappings]
                embeddings = []
                for i in range(0, len(crops), 16):
                    batch = torch.from_numpy(np.stack(crops[i:i+16])).permute(0, 3, 1, 2).to(device)
                    embeddings.append(model(batch)[0].cpu().numpy())
                bands[pitch] = np.concatenate(embeddings)
            features[variant] = bands
            np.savez_compressed(archive, **{str(k): v for k,v in bands.items()})
            print(f"FID features ready: {variant}", flush=True)
    reference = features["reference"]
    scores = {variant: {str(p): low_rank_fid(reference[p], bands[p]) for p in PITCHES}
              for variant, bands in features.items()}
    assert all(value < 1e-6 for value in scores["reference"].values())
    # Equal-size independent halves give a small-sample real-vs-real diagnostic.
    split = np.random.default_rng(123).permutation(len(clips))
    per_group = len(YAWS)*len(SAMPLES)
    def half(band, indices):
        return band.reshape(len(clips), per_group, -1)[indices].reshape(len(indices)*per_group, -1)
    real_control = {str(p): low_rank_fid(half(reference[p], split[:32]), half(reference[p], split[32:]))
                    for p in PITCHES}
    results = {"fid": scores, "real_vs_real_32_groups_each": real_control,
               "pitch_degrees": PITCHES, "yaw_degrees": YAWS, "frames_zero_based": SAMPLES,
               "groups": len(clips), "crops_per_band": len(clips)*per_group, "fov_degrees": 75}
    (folder/"latitude-fid.json").write_text(json.dumps(results, indent=2) + "\n")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
