"""Publish the extended WEB360 measurements into the existing localhost report."""
import html
import json
from pathlib import Path
import shutil

import numpy as np
from matplotlib.figure import Figure

from finetune_svd_mac import diagnostic_scores
from regenerate_web360_evaluation import VARIANTS

ROOT = Path("downloads")
EVAL = ROOT / "web360-mps-extended-eval"
REPORT = ROOT / "web360-mps-temporal-report"
NAMES = dict(zip(VARIANTS, ("Reference", "Static first frame", "Pretrained SVD",
                          "40-step temporal pilot", "Epoch 1", "Epoch 2", "Epoch 3")))
METRICS = {
    "excess_seam_l1": "Seam excess",
    "seam_gradient_mean": "Mean seam gradient",
    "seam_gradient_p95": "Seam p95",
    "seam_excess_temporal_std": "Seam variation",
    "masked_warp_l1": "Warp L1",
    "warp_coverage": "Warp coverage",
    "motion_js_to_reference": "Motion JS",
    "conditioning_lpips_mean": "Conditioning LPIPS",
}


def metric_table(summary, *, intervals=False):
    heading = "".join(f'<th scope="col">{title}</th>' for title in METRICS)
    rows = []
    for variant in VARIANTS:
        values = summary.get(variant, {})
        cells = []
        for key in METRICS:
            value = values.get(key)
            if value is None:
                cells.append("<td>—</td>")
                continue
            if intervals:
                low, high = value["ci95"]
                cells.append(f'<td>{value["mean"]:.4f}<small>{value["paired_delta_vs_pretrained"]:+.4f} '
                             f'[{low:+.4f}, {high:+.4f}]</small></td>')
            else:
                cells.append(f'<td>{value["mean"]:.4f}</td>')
        rows.append(f'<tr><th scope="row">{NAMES[variant]}</th>{"".join(cells)}</tr>')
    return f'<div class="scroll"><table><thead><tr><th scope="col">Variant</th>{heading}</tr></thead><tbody>{"".join(rows)}</tbody></table></div>'


def motion_plot(rows, output):
    figure = Figure(figsize=(9, 3.8), layout="constrained")
    axis = figure.subplots()
    bins = ["0–1", "1–5", "5–15", "15–45", "45–90", "90–180", "180–360", "360+"]
    for variant in ("reference", "pretrained", "pilot", "epoch-01", "epoch-02", "epoch-03"):
        histograms = [np.asarray(clip[variant]["motion_speed"]) for clip in rows.values() if variant in clip]
        if histograms and all(hist.sum() for hist in histograms):
            axis.plot(bins, np.mean([hist / hist.sum() for hist in histograms], axis=0),
                      marker="o", label=NAMES[variant])
    axis.set(xlabel="Angular speed (degrees/second)", ylabel="Area-weighted share")
    axis.grid(alpha=.22)
    axis.legend(fontsize=8)
    figure.savefig(output, dpi=145)


def main():
    dest = REPORT / "extended"
    dest.mkdir(exist_ok=True)
    manifest = json.loads((EVAL / "cohorts.json").read_text())
    fixed = json.loads((EVAL / "fixed/paired-metrics.json").read_text())
    motion_plot(fixed["clips"], dest / "fixed-motion.png")
    shutil.copyfile(EVAL / "cohorts.json", dest / "cohorts.json")
    shutil.copyfile(EVAL / "fixed/paired-metrics.json", dest / "fixed-metrics.json")
    pilot_dir = EVAL / "pilot64"
    paired = pilot_dir / "paired-metrics.json"
    fid_path = pilot_dir / "latitude-fid.json"
    controls_path = EVAL / "controls.json"
    if controls_path.exists():
        shutil.copyfile(controls_path, dest / "controls.json")

    old_pilot = json.loads((ROOT / "web360-mps-temporal-pilot/results.json").read_text())
    differences = []
    groups = []
    for clip in manifest["fixed"]:
        cards = []
        for variant in VARIANTS:
            src = EVAL / "fixed/previews" / f"{clip}-{variant}.png"
            shutil.copyfile(src, dest / src.name)
            frames = np.load(EVAL / "fixed/rgb" / variant / f"{clip}.npy")
            actual = diagnostic_scores(frames / 255)
            if variant.startswith("epoch-"):
                archive = ROOT / "web360-mps-temporal-3epochs/validation" / variant / "metrics.json"
                prior = json.loads(archive.read_text())["generation_scores"][clip]
            else:
                prior = old_pilot["comparison"][clip][{"pretrained": "base", "pilot": "tuned"}.get(variant, variant)]
            differences.extend(abs(value - prior[key]) for key, value in actual.items())
            cards.append(f'<figure><img src="{src.name}" width="512" height="512" loading="lazy" '
                         f'alt="{NAMES[variant]} for {clip}, original above and seam-centered below">'
                         f'<figcaption>{NAMES[variant]}</figcaption></figure>')
        groups.append(f'<details {"open" if not groups else ""}><summary>Clip {clip}</summary>'
                      f'<div class="grid">{"".join(cards)}</div></details>')
    max_diff = max(differences)
    if max_diff > 1e-6:
        raise ValueError(f"Regenerated RGB does not reproduce prior L1 scores: {max_diff:g}")

    pilot_text = '<ul><li>The 64-group cohort is frozen. Paired scoring is in progress.</li></ul>'
    if paired.exists():
        report = json.loads(paired.read_text())
        if report.get("summary"):
            shutil.copyfile(paired, dest / "pilot64-metrics.json")
            motion_plot(report["clips"], dest / "pilot64-motion.png")
            pilot_text = ('<ul><li>Top line · Group mean</li><li>Second line · Paired change vs. pretrained SVD and 95% interval</li><li>3,000 group-bootstrap resamples</li></ul>'
                          + metric_table(report["summary"], intervals=True)
                          + '<figure><img src="pilot64-motion.png" alt="Area-weighted angular speed distributions for the 64 groups"></figure>'
                          + '<ul><li><a href="pilot64-metrics.json">Per-group scores and intervals</a></li></ul>')
    fid_text = '<ul><li>Perspective-crop features and FID are in progress.</li></ul>'
    if fid_path.exists():
        fid = json.loads(fid_path.read_text())
        shutil.copyfile(fid_path, dest / "latitude-fid.json")
        fid_rows = [(NAMES[key], value) for key, value in fid["fid"].items()]
        fid_rows.append(("Real vs. real, 32 groups per half", fid["real_vs_real_32_groups_each"]))
        table = "".join(f'<tr><th scope="row">{html.escape(name)}</th>'
                        + "".join(f'<td>{row[str(pitch)]:.2f}</td>' for pitch in (-60,0,60))
                        + '</tr>' for name, row in fid_rows)
        fid_text = ('<ul><li>Inception FID · Matched 75° crops, two yaws and two time points</li><li>256 crops per latitude band</li><li>Real vs. real · 128 crops per band per side</li></ul>'
                    '<table><thead><tr><th>Variant</th><th>−60°</th><th>0°</th><th>+60°</th></tr></thead>'
                    f'<tbody>{table}</tbody></table><ul><li><a href="latitude-fid.json">FID data and crop settings</a></li></ul>')

    wrap_section = ""
    wrap_folder = dest / "wrap-padding"
    wrap_rows = []
    for filename, cohort_label in (("fixed.json", "Four fixed clips"), ("pilot64.json", "64 validation groups")):
        if not (wrap_folder / filename).exists():
            continue
        results = json.loads((wrap_folder / filename).read_text())["models"]
        for variant, model in results.items():
            values = model["summary"]
            cells = "".join(
                f'<td>{values[key]["off"]:.4f} → {values[key]["on"]:.4f}</td>'
                for key in ("excess_seam_l1", "seam_gradient_p95", "masked_warp_l1", "warp_coverage")
            )
            wrap_rows.append(f'<tr><th scope="row">{cohort_label} · {NAMES[variant]}</th>{cells}</tr>')
    if wrap_rows:
        examples = []
        for variant in ("pretrained", "epoch-02"):
            filename = f"101466-{variant}.png"
            if (wrap_folder / filename).is_file():
                model = NAMES[variant]
                examples.append(
                    f'<figure><figcaption><strong>{model}</strong></figcaption>'
                    '<div class="padding-labels"><span>Padding off</span><span>Padding on</span></div>'
                    f'<img src="wrap-padding/{filename}" width="1024" height="512" loading="lazy" '
                    f'alt="{model}, clip 101466. Padding off on the left and on on the right. '
                    'Original views above and seam-centered views below."></figure>'
                )
        gallery = (
            '<h3>Same clip, padding off and on</h3>'
            '<ul><li>Clip 101466 · Original views above · Seam centered below</li></ul>'
            f'<div class="padding-examples">{"".join(examples)}</div>'
            if examples else ""
        )
        wrap_section = f"""
<section><h2>Inference wrap-padding</h2>
<ul><li>Matched checkpoint, conditioning frame, and seed</li><li>Table values · Padding off → on</li></ul>
<div class="scroll"><table><thead><tr><th>Validation cohort and model</th><th>Excess seam L1</th>
<th>Seam gradient p95</th><th>Masked warp L1</th><th>Valid flow coverage</th></tr></thead>
<tbody>{"".join(wrap_rows)}</tbody></table></div>
{gallery}
<ul><li><a href="wrap-padding/">Paired intervals and seam-centered comparisons</a></li></ul></section>"""
    page = f"""<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>WEB360 · Additional Metrics</title><style>
body{{max-width:1170px;margin:2rem auto;padding:0 1rem;background:#faf9f5;color:#222;font:17px/1.5 Georgia,serif}}
h1,h2{{line-height:1.2}}header,section{{margin-bottom:1.5rem;border-bottom:1px solid #aaa;padding-bottom:1rem}}
a{{color:#00477c}}table{{width:100%;border-collapse:collapse;font-size:.88rem}}
td,th{{text-align:left;padding:.4rem;border-bottom:1px solid #ddd}}td{{font-variant-numeric:tabular-nums}}
small{{display:block;color:#4b4b46;white-space:nowrap}}.scroll{{overflow:auto}}
.grid{{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:.8rem;margin-top:.5rem}}
.padding-examples{{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,420px),1fr));gap:1rem}}
.padding-labels{{display:grid;grid-template-columns:1fr 1fr;text-align:center;font-size:.85rem;padding:.25rem 0}}
figure{{margin:0}}img{{display:block;width:100%;height:auto}}details{{padding:.5rem 0}}summary{{cursor:pointer}}
@media(max-width:660px){{.grid{{grid-template-columns:repeat(2,minmax(0,1fr))}}}}</style></head><body>
<header><ul><li><a href="../">Three-epoch training report</a></li></ul><h1>Additional Metrics</h1>
<ul><li>Lossless RGB · 512 × 256 · 8 frames at 8 fps · Seed 123 · 16 SVD denoising steps</li></ul></header>
<main><section><h2>Four fixed validation clips</h2>
<ul><li>Lossless L1 recheck · 28 variants · Max difference {max_diff:.2g}</li></ul>
{metric_table(fixed["summary"])}
<figure><img src="fixed-motion.png" alt="Area-weighted angular speed distributions for the four fixed clips"></figure>
<ul><li>Warp L1 · Bidirectional Farnebäck flow, ≤1 px round-trip error</li><li>Coverage · Retained pixel fraction</li><li>Motion JS · Area-weighted angular speed and direction vs. reference</li><li>Conditioning LPIPS · Drift from input, including motion</li></ul>
<ul><li><a href="fixed-metrics.json">Per-clip scores and motion histograms</a> · <a href="controls.json">Static, circular shift, seam and flicker controls</a></li></ul>
</section><section><h2>Synchronized panorama review</h2>
<ul><li>Top · Original panorama</li><li>Bottom · 180° roll, seam centered</li><li>125 ms per frame · Scores use original RGB</li></ul>
{"".join(groups)}</section><section><h2>64-group validation pilot</h2>
<ul><li>One clip per audited group · Four review groups excluded</li><li>Test split untouched</li></ul>
{pilot_text}<ul><li><a href="cohorts.json">Frozen clip list and generation settings</a></li></ul>
<h3>Latitude-band FID</h3>{fid_text}</section>{wrap_section}</main></body></html>"""
    (dest / "index.html").write_text(page)
    index = REPORT / "index.html"
    if not index.exists():
        template = Path(__file__).with_name("templates") / "web360_temporal_report.html"
        shutil.copyfile(template, index)
    text = index.read_text()
    if 'href="extended/"' not in text:
        index.write_text(text.replace("</header>", '<ul><li><a href="extended/">Additional Metrics</a></li></ul></header>', 1))
    print(f"Published {dest} · maximum prior L1 deviation {max_diff:.3g}")


if __name__ == "__main__":
    main()
