"""Summarise the two predeclared acquisition recovery studies on the same 15 products."""

import argparse
from pathlib import Path

import pandas as pd

from visionguard.config import load_split
from visionguard.corruptions import LEVELS

ROOT = Path("results")
OUT = ROOT / "comparison"
NAMES = {
    "wrn50": "WideResNet-50",
    "dinov2": "DINOv2",
    "clip": "CLIP",
    "vit_sup": "Supervised ViT",
}


def summary(results):
    products = set(load_split().categories)
    base = results[results.experiment == "e3"]
    recovered = results[results.experiment == "e3b"]
    keys = ["backbone", "category", "corruption", "severity", "k", "seed"]
    if (
        len(base) != 1500
        or len(recovered) != 1800
        or len(results) != 3300
        or results.duplicated(keys).any()
        or set(results.backbone) != set(NAMES)
        or set(results.category) != products
    ):
        raise ValueError("Expected the complete four-model acquisition grid")
    rows = []
    for model in NAMES:
        for kind in LEVELS:
            for level in range(1, 6):
                selection = base[
                    (base.backbone == model) & (base.corruption == kind) & (base.severity == level)
                ]
                if set(selection.category) != products or len(selection) != len(products):
                    raise ValueError("Incomplete primary conditions")
                before = selection.set_index("category").image_auroc
                common = dict(backbone=model, corruption=kind, severity=level)
                rows.append(
                    dict(
                        **common,
                        k=0,
                        mean=before.mean(),
                        sd=None,
                        change=0,
                        recall=selection.recall.mean(),
                        fpr=selection.fpr.mean(),
                        improved=None,
                    )
                )
                if level != 3 or kind not in ("brightness", "blur"):
                    continue
                for k in (1, 4, 8):
                    selected = recovered[
                        (recovered.backbone == model)
                        & (recovered.corruption == kind)
                        & (recovered.severity == level)
                        & (recovered.k == k)
                    ]
                    scores = selected.pivot(index="category", columns="seed", values="image_auroc")
                    if (
                        set(scores.index) != products
                        or set(scores.columns) != set(range(5))
                        or scores.isna().any().any()
                    ):
                        raise ValueError("Missing product or draw")
                    by_seed = scores.mean(axis=0)
                    delta = scores.mean(axis=1) - before
                    rows.append(
                        dict(
                            **common,
                            k=k,
                            mean=by_seed.mean(),
                            sd=by_seed.std(),
                            change=delta.mean(),
                            recall=None,
                            fpr=None,
                            improved=int((delta > 1e-10).sum()),
                        )
                    )
    return pd.DataFrame(rows)


def table(frame):
    def line(*cells):
        return "| " + " | ".join(cells) + " |"

    lines = [
        "# Can shifted references recover detection?",
        "",
        "All four models use all 15 products. Each product counts equally. "
        "The main grid contains 1,500 conditions. The 1,800 recovery conditions add "
        "normal images with the same shift as the queries to each product’s clean patch bank.",
        "",
        "## Image AUROC by acquisition change",
        "",
        "Each cell averages five severities. The lines below separate them.",
        "",
        line("Model", *(("JPEG" if c == "jpeg" else c.title()) for c in LEVELS)),
        "|---|---:|---:|---:|---:|---:|",
    ]
    base = frame[frame.k == 0]
    for model, name in NAMES.items():
        auc = base[base.backbone == model].groupby("corruption")["mean"].mean()
        lines.append(line(name, *(f"{auc[c]:.4f}" for c in LEVELS)))
    lines.extend(
        [
            "",
            "![Mean image AUROC by severity and backbone](shift_matched.png)",
            "",
            "## Recovery at severity three",
            "",
            "For each draw, average image AUROC across products. Report the mean and sample SD "
            "across the five nested draws. The zero column uses the original clean bank. "
            "The last column counts products with higher five-draw mean AUROC at eight references.",
        ]
    )
    for kind in ("brightness", "blur"):
        lines.extend(
            [
                "",
                f"### {kind.title()}",
                "",
                line("Model", "Zero", "One", "Four", "Eight", "Change", "Improved"),
                "|---|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for model, name in NAMES.items():
            d = frame[
                (frame.backbone == model) & (frame.corruption == kind) & (frame.severity == 3)
            ].set_index("k")
            lines.append(
                line(
                    name,
                    f"{d.at[0, 'mean']:.4f}",
                    *(f"{d.at[k, 'mean']:.4f} ± {d.at[k, 'sd']:.4f}" for k in (1, 4, 8)),
                    f"{d.at[8, 'change']:+.4f}",
                    f"{d.at[8, 'improved']:.0f}/15",
                )
            )
    lines.extend(
        [
            "",
            "## Good parts flagged per 1,000 at severity three",
            "",
            "Each threshold uses the product’s clean calibration scores and remains fixed "
            "across all 25 shifts. These means apply only to the clean reference bank. "
            "Augmenting a bank changes the score distribution, so the recovery rows "
            "deliberately leave threshold metrics blank.",
            "",
            line("Model", *(("JPEG" if c == "jpeg" else c.title()) for c in LEVELS)),
            "|---|---:|---:|---:|---:|---:|",
        ]
    )
    for model, name in NAMES.items():
        rates = base[(base.backbone == model) & (base.severity == 3)].set_index("corruption")
        lines.append(line(name, *(f"{1000 * rates.at[c, 'fpr']:.1f}" for c in LEVELS)))
    lines.extend(
        [
            "",
            "## How to check these numbers",
            "",
            "Run `python scripts/audit_shift.py` to verify individual image rankings, "
            "test identities and frozen decisions. Run `python scripts/shift_report.py --check` "
            "to compare these tables and the [summary CSV](acquisition.csv) with the "
            "[experiment log](../e3/metrics.csv). Remove the flag to rebuild them.",
            "",
            "All shifts are synthetic. The same test images occur in multiple rows. "
            "Variability across draws measures reference selection only. This experiment "
            "cannot predict performance on a new camera. The study does not set a "
            "deployment threshold for the augmented bank.",
            "",
        ]
    )
    return "\n".join(lines)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    frame = summary(pd.read_csv(ROOT / "e3/metrics.csv"))
    outputs = {
        "acquisition.csv": frame.to_csv(index=False, float_format="%.8f"),
        "acquisition.md": table(frame),
    }
    for name, content in outputs.items():
        dest = OUT / name
        if args.check:
            if not dest.is_file() or dest.read_text() != content:
                raise SystemExit(f"Stale acquisition results in {dest}")
        else:
            dest.write_text(content)
