"""Render the local WEB360 MPS pilot report and its comparison GIFs."""

import argparse
import html
import json
from pathlib import Path
from statistics import mean, median

from matplotlib.figure import Figure


def plot_losses(path, reports):
    figure = Figure(figsize=(10, 3.6), layout="constrained")
    train, validation = figure.subplots(1, 2)
    for label, report in reports:
        values = [row["loss"] for row in report["steps"]]
        steps = [row["step"] for row in report["steps"]]
        smooth = [mean(values[max(0, index - 4):index + 1]) for index in range(len(values))]
        line, = train.plot(steps, smooth, label=label, linewidth=2)
        train.plot(steps, values, color=line.get_color(), linewidth=1, alpha=0.28)
        validation.plot(
            [0, steps[-1]],
            [mean(report[name].values()) for name in ("validation_before", "validation_after")],
            color=line.get_color(), marker="o", label=label,
        )
    for axis, title in ((train, "Training loss"), (validation, "Validation loss (two measurements)")):
        axis.set_title(title)
        axis.set_xlabel("Optimizer step")
        axis.set_ylabel("Denoising loss")
        axis.grid(alpha=0.22)
        axis.legend(fontsize=8)
    figure.savefig(path, dpi=160)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pilot", type=Path)
    parser.add_argument("probe", type=Path)
    parser.add_argument("--comparison", type=Path, help="Second completed pilot results JSON.")
    parser.add_argument("--other-page", help="Relative link to the other pilot page.")
    args = parser.parse_args()
    pilot = json.loads((args.pilot / "results.json").read_text())
    probe = json.loads((args.probe / "results.json").read_text())
    titles = {"output": "Output layer", "temporal": "Temporal transformers"}
    label = titles[pilot.get("target", "output")]
    reports = [(label, pilot)]
    if args.comparison:
        other = json.loads(args.comparison.read_text())
        if pilot["clips"] != other["clips"]:
            raise ValueError("Pilot loss overlays require identical training and validation clip order.")
        reports.append((titles[other.get("target", "output")], other))
    plot_losses(args.pilot / "loss-curves.png", reports)
    other_link = (
        f'<a href="{html.escape(args.other_page, quote=True)}">Other pilot</a> · '
        if args.other_page else ""
    )
    weights_file = html.escape(pilot.get("weights_file", "unet_conv_out.safetensors"), quote=True)
    precision = (
        "The temporal trainer computes its trainable blocks in FP32 and activates gradient checkpointing. "
        "Both generation baselines load weights in FP16."
        if pilot.get("target") == "temporal" else
        "The output layer is trained in FP32. Both generation baselines load weights in FP16."
    )
    comparison = pilot["comparison"]
    variants = {"reference": "WEB360 reference", "static": "Static first frame",
                "base": "Pretrained SVD", "tuned": "Fine-tuned SVD"}
    metrics = {"excess_seam_l1": "Excess seam L1", "temporal_frame_l1": "Adjacent-frame L1",
               "paired_reference_l1": "Reference RGB L1"}
    before = pilot["validation_before"]
    after = pilot["validation_after"]
    scale = max(*before.values(), *after.values())

    loss_rows = []
    for clip in before:
        cols = "".join(
            f'<td><meter min="0" max="{scale}" value="{value}"></meter> {value:.5f}</td>'
            for value in (before[clip], after[clip])
        )
        loss_rows.append(f'<tr><th scope="row">{html.escape(clip)}</th>{cols}</tr>')
    summary = []
    for name, title in variants.items():
        cols = "".join(
            f"<td>{mean(scores[name][field] for scores in comparison.values()):.4f}</td>"
            for field in metrics
        )
        summary.append(f'<tr><th scope="row">{title}</th>{cols}</tr>')
    galleries = []
    for clip, scores in comparison.items():
        cards = []
        for name, title in variants.items():
            filename = f"{clip}-{name}.gif"
            if not (args.pilot / filename).is_file():
                raise FileNotFoundError(filename)
            detail = " · ".join(f"{label} {scores[name][field]:.3f}" for field, label in metrics.items())
            cards.append(
                f'<figure><img src="{html.escape(filename)}" width="512" height="256" loading="lazy" '
                f'alt="{title} for WEB360 clip {html.escape(clip)}">'
                f'<figcaption><strong>{title}</strong><br><small>{detail}</small></figcaption></figure>'
            )
        galleries.append(f'<h3>Clip {html.escape(clip)}</h3><div class="gallery">{"".join(cards)}</div>')

    def performance_row(label, report):
        seconds = median(step["seconds"] for step in report["steps"])
        memory = max(step["mps_driver_bytes"] for step in report["steps"]) / 2**30
        return f'<tr><th scope="row">{label}</th><td>{len(report["steps"])}</td><td>{seconds:.2f} s</td><td>{memory:.2f} GiB</td></tr>'

    headers = "".join(f'<th scope="col">{name}</th>' for name in metrics.values())
    document = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>WEB360 · Mac fine-tuning pilot</title>
<style>
body {{ max-width: 1050px; margin: 2.4rem auto; padding: 0 1rem; color: #222; background: #faf9f5; font: 17px/1.48 Georgia, serif; }}
header, section {{ border-bottom: 1px solid #a7a6a0; padding-bottom: 1rem; margin-bottom: 1.4rem; }}
h1, h2, h3 {{ line-height: 1.18; }} h1 {{ margin: .3rem 0; }}
a {{ color: #00487e; }} table {{ width: 100%; border-collapse: collapse; font-size: .92rem; }}
th, td {{ border-bottom: 1px solid #dedbd3; text-align: left; padding: .4rem; }} td {{ font-variant-numeric: tabular-nums; }}
meter {{ width: min(10vw, 100px); accent-color: #45677d; }}
.gallery {{ display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: .9rem; }}
figure {{ margin: 0; }} img {{ display: block; width: 100%; height: auto; background: #222; }}
figcaption {{ padding: .25rem 0; }} small {{ color: #53534d; }}
@media (max-width: 600px) {{ .gallery {{ grid-template-columns: 1fr; }} th, td {{ padding: .3rem; }} }}
</style></head>
<body>
<header><h1>WEB360 on Apple Silicon</h1><p>512 × 256 · Eight frames · Batch size 1 · {label} fine-tuning</p></header>
<main>
<section><h2>Run and validation loss</h2>
<p>On the M5 Pro, the four-step probe preceded a {len(pilot["steps"])}-step pilot. The pilot updated {pilot["trainable_parameters"]:,} parameters and resumed from step {pilot["resume_from_step"]}. Each training clip and each of the four validation clips came from a different audited group. The test split was held out. {precision}</p>
<table><thead><tr><th scope="col">Run</th><th scope="col">Steps</th><th scope="col">Median step</th><th scope="col">Highest sampled MPS allocation</th></tr></thead>
<tbody>{performance_row("Probe", probe)}{performance_row("Pilot", pilot)}</tbody></table>
<figure><img src="loss-curves.png" alt="Training loss by optimizer step and fixed validation loss before and after training">
<figcaption>Faint lines show individual training steps. Solid lines show a trailing five-step mean. Validation loss was measured at steps 0 and 40.</figcaption></figure>
<p>On the same four validation inputs and noise draws, mean denoising loss moved from <strong>{mean(before.values()):.5f}</strong> to <strong>{mean(after.values()):.5f}</strong>.</p>
<table><thead><tr><th scope="col">Clip</th><th scope="col">Before</th><th scope="col">After</th></tr></thead><tbody>{"".join(loss_rows)}</tbody></table>
</section>
<section><h2>Validation comparison</h2>
<p>Both SVD variants use the same first frame, random seed, and 16 denoising steps. The static baseline repeats that first frame. The table averages the four clips and uses raw RGB values scaled to [0, 1].</p>
<table><thead><tr><th scope="col">Source</th>{headers}</tr></thead><tbody>{"".join(summary)}</tbody></table>
<p><small>Seam L1 measures the wrap-edge difference relative to interior columns. Adjacent-frame L1 counts motion and flicker together. Reference RGB L1 includes pixel misalignment. Use the clips to inspect scene preservation, motion, and the wrap boundary.</small></p>
{"".join(galleries)}
</section></main>
<footer>{other_link}<a href="results.json">Run data and per-clip scores</a> · <a href="{weights_file}">Trained weights</a></footer>
</body></html>
"""
    (args.pilot / "index.html").write_text(document, encoding="utf-8")


if __name__ == "__main__":
    main()
