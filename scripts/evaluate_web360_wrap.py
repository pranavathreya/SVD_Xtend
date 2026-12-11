"""Score horizontal wrap-padding against cached, matched unpadded inference."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path

import numpy as np
from PIL import Image

from score_web360_evaluation import js_distance, load_horiz_swap, scores

ROOT = Path("downloads/web360-mps-extended-eval")
REPORT = Path("downloads/web360-mps-temporal-report/extended")
VARIANTS = {"pretrained": "Pretrained SVD", "epoch-02": "Epoch 2"}
METRICS = {
    "excess_seam_l1": "Excess seam L1",
    "seam_gradient_p95": "Seam gradient p95",
    "seam_excess_temporal_std": "Seam variation",
    "masked_warp_l1": "Masked warp L1",
    "warp_coverage": "Valid flow coverage",
    "motion_js_to_reference": "Motion distance to reference",
}


def save_preview(path, off, on, swap):
    images = [Image.fromarray(np.vstack((np.hstack((a, b)), np.hstack((swap(a), swap(b))))))
              for a, b in zip(off, on)]
    images[0].save(path, save_all=True, append_images=images[1:], duration=125,
                   loop=0, disposal=1, blend=0)


def evaluate(cohort):
    config = json.loads((ROOT / "wrap-padding/cohorts.json").read_text())
    clips = config["fixed"] if cohort == "fixed" else [row["clip_id"] for row in config["pilot64"]]
    baseline = json.loads((ROOT / cohort / "paired-metrics.json").read_text())["clips"]
    folder = ROOT / "wrap-padding" / cohort
    path = folder / "paired-metrics.json"
    result = json.loads(path.read_text()) if path.exists() else {"cohort": cohort, "models": {}}
    swap = load_horiz_swap() if cohort == "fixed" else None
    report = REPORT / "wrap-padding"
    report.mkdir(parents=True, exist_ok=True)

    for variant in VARIANTS:
        if variant in result["models"]:
            continue
        files = [folder / "rgb" / variant / f"{clip}.npy" for clip in clips]
        if not all(file.exists() for file in files):
            continue
        rows = {}
        draws = np.random.default_rng(123).integers(0, len(clips), size=(3000, len(clips)))
        with ThreadPoolExecutor(max_workers=4) as pool:
            for clip, measured in zip(clips, pool.map(lambda file: scores(np.load(file)), files)):
                measured["motion_js_to_reference"] = js_distance(
                    measured["motion_speed_direction"], baseline[clip]["reference"]["motion_speed_direction"]
                )
                rows[clip] = {"off": {key: baseline[clip][variant][key] for key in METRICS}, "on": measured}
                if swap is not None:
                    off = np.load(ROOT / cohort / "rgb" / variant / f"{clip}.npy")
                    on = np.load(folder / "rgb" / variant / f"{clip}.npy")
                    save_preview(report / f"{clip}-{variant}.png", off, on, swap)
        summary = {}
        for key in METRICS:
            off = np.asarray([row["off"][key] for row in rows.values()], dtype=float)
            on = np.asarray([row["on"][key] for row in rows.values()], dtype=float)
            if not np.isfinite(off).all() or not np.isfinite(on).all():
                raise ValueError(f"Metric lacks valid values in {cohort}/{variant}: {key}")
            delta = on - off
            summary[key] = {
                "off": float(off.mean()), "on": float(on.mean()), "delta": float(delta.mean()),
                "ci95": np.quantile(delta[draws].mean(axis=1), [.025, .975]).tolist(),
            }
        result["models"][variant] = {"summary": summary, "clips": rows}
        path.write_text(json.dumps(result, indent=2) + "\n")
        print(f"Scored {len(clips)} matched {cohort}/{variant} pairs.", flush=True)
    (report / f"{cohort}.json").write_text(json.dumps(result, indent=2) + "\n")


def render():
    report = REPORT / "wrap-padding"
    sections = []
    for cohort, heading in (("fixed", "Four fixed clips"), ("pilot64", "64 grouped validation clips")):
        path = report / f"{cohort}.json"
        if not path.exists():
            continue
        metrics = json.loads(path.read_text())["models"]
        parts = []
        for variant, title in VARIANTS.items():
            if variant not in metrics:
                continue
            rows = []
            for key, label in METRICS.items():
                value = metrics[variant]["summary"][key]
                lo, hi = value["ci95"]
                interval = f' <small>[{lo:+.4f}, {hi:+.4f}]</small>' if cohort == "pilot64" else ""
                rows.append(f'<tr><th scope="row">{label}</th><td>{value["off"]:.4f}</td>'
                            f'<td>{value["on"]:.4f}</td><td>{value["delta"]:+.4f}{interval}</td></tr>')
            parts.append(f'<h3>{title}</h3><table><thead><tr><th>Metric</th><th>Off</th>'
                         f'<th>On</th><th>Change on − off</th></tr></thead><tbody>{"".join(rows)}</tbody></table>')
        if parts:
            sections.append(f'<section><h2>{heading}</h2>{"".join(parts)}'
                            f'<ul><li><a href="{cohort}.json">Per-clip metrics and paired summaries</a></li></ul></section>')
    previews = []
    for path in sorted(report.glob("*.png")):
        clip, variant = path.stem.split("-", 1)
        title = f"{VARIANTS[variant]} · clip {clip}"
        previews.append(f'<details><summary>{title}</summary><img loading="lazy" src="{path.name}" '
                        f'alt="{title}. Padding off on left, on on right, seam centered on bottom."></details>')
    (report / "index.html").write_text(f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>WEB360 · Inference wrap-padding</title><style>
body{{max-width:960px;margin:2rem auto;padding:0 1rem;background:#faf9f5;color:#222;font:17px/1.48 Georgia,serif}}
h1,h2,h3{{line-height:1.2}}section,header{{margin-bottom:1.5rem;padding-bottom:1rem;border-bottom:1px solid #aaa}}
a{{color:#00477c}}table{{border-collapse:collapse;width:100%;font-size:.93rem}}
td,th{{text-align:left;padding:.42rem;border-bottom:1px solid #ddd}}td{{font-variant-numeric:tabular-nums}}
small{{white-space:nowrap;color:#505048}}details{{padding:.35rem 0}}summary{{cursor:pointer}}
img{{display:block;width:100%;height:auto;margin:.45rem 0}}
</style></head><body>
<header><ul><li><a href="../">Additional Metrics</a></li></ul><h1>Inference wrap-padding</h1>
<ul><li>UNet and VAE · Horizontal wrap, vertical zero-padding</li><li>512 × 256 · Eight frames at 8 fps · Seed 123 · 16 steps</li></ul>
<ul><li>Metal checks passed · Wrap, vertical zeros, exception cleanup, bit-identical padding-off output</li><li><a href="verification.json">Verification record</a></li></ul></header>
<main><ul><li>Negative changes mean reduction.</li><li>64 groups · 95% paired intervals from 3,000 bootstrap resamples</li><li>Read warp error alongside valid coverage.</li></ul>
{"".join(sections)}
<section><h2>Paired seam previews</h2><ul><li>Left · Padding off · Right · Padding on</li><li>Top · Original · Bottom · Seam centered</li><li>125 ms per frame · Scores use original RGB</li></ul>
{"".join(previews)}</section></main></body></html>
""")
    (report / "verification.json").write_text((ROOT / "wrap-padding/verification.json").read_text())
    from render_web360_extended import main as render_extended

    render_extended()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cohort", choices=("fixed", "pilot64"))
    args = parser.parse_args()
    evaluate(args.cohort)
    render()


if __name__ == "__main__":
    main()
