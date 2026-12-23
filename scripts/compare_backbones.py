"""Plot recovery and corruption curves only on matched, complete evaluation sets.

python scripts/compare_backbones.py
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from visionguard.config import load_split
from visionguard.corruptions import LEVELS


def recovery(root):
    frame = pd.read_csv(root / "e2/metrics.csv")
    frame = frame[frame.experiment.isin(["e2a", "e2b"]) & (frame.role == "held_out")]
    reference = pd.read_csv(root / "e1/metrics.csv")
    reference = reference[(reference.role == "held_out") & (reference.calibration_fraction == 0.1)]
    held = set(load_split().held_out)
    expected = {(k, s) for k in (1, 2, 4, 8) for s in range(5)}
    fig, ax = plt.subplots(figsize=(8, 5))
    data = []
    for name, runs in frame.groupby("backbone"):
        ref = reference[reference.backbone == name]
        few = runs[runs.experiment == "e2b"]
        zero = runs[runs.experiment == "e2a"]
        if set(ref.category) != held or set(few.category) != held:
            continue
        if any(
            set(zip(g.k, g.seed, strict=True)) != expected or len(g) != len(expected)
            for _, g in few.groupby("category")
        ):
            continue
        means = few.groupby(["k", "seed"]).image_auroc.mean().groupby("k").agg(["mean", "std"])
        if set(zero.category) == held:
            means.loc[0] = [zero.image_auroc.mean(), 0]
        means = means.sort_index()
        mean_full = ref.image_auroc.mean()
        line = ax.errorbar(
            means.index, means["mean"], yerr=means["std"], marker="o", capsize=4, label=name
        )
        ax.axhline(mean_full, color=line.lines[0].get_color(), ls="--", alpha=0.75)
        data.append(means.reset_index().assign(backbone=name, full=mean_full))
    if data:
        out = root / "comparison"
        out.mkdir(exist_ok=True)
        pd.concat(data).to_csv(out / "recovery.csv", index=False)
        ax.set(
            xticks=[0, 1, 2, 4, 8],
            xlabel="Number of target references",
            ylabel="Mean image AUROC",
            title="Five held-out products  /  Mean ± SD across five nested draws",
        )
        ax.text(
            0.02,
            0.04,
            "Dashed lines show clean full-reference E1",
            transform=ax.transAxes,
            fontsize=9,
        )
        ax.grid(alpha=0.18)
        ax.legend(loc="lower right")
        ax.margins(y=0.18)
        fig.tight_layout()
        fig.savefig(out / "recovery.png", dpi=160)
    plt.close(fig)


def robustness(root):
    if not (root / "e3/metrics.csv").is_file():
        return
    frame = pd.read_csv(root / "e3/metrics.csv")
    frame = frame[frame.experiment == "e3"]
    complete = frame.groupby(["backbone", "category"]).size()
    complete = complete[complete == len(LEVELS) * 5].reset_index()
    if complete.empty:
        return
    groups = {name: set(part.category) for name, part in complete.groupby("backbone")}
    common = set.intersection(*groups.values())
    panels = [(name, {name}, cats) for name, cats in groups.items()]
    if len(groups) > 1 and common:
        panels.append(("matched", set(groups), common))
    out = root / "comparison"
    out.mkdir(exist_ok=True)
    for label, names, categories in panels:
        d = frame[frame.backbone.isin(names) & frame.category.isin(categories)]
        agg = (
            d.groupby(["backbone", "corruption", "severity"])[
                ["image_auroc", "au_pro", "recall", "fpr"]
            ]
            .mean()
            .reset_index()
        )
        agg["categories"] = ";".join(sorted(categories))
        agg.to_csv(out / f"shift_{label}.csv", index=False)
        fig, axes = plt.subplots(2, 3, figsize=(11, 6), sharex=True, sharey=True)
        for ax, kind in zip(axes.flat, LEVELS, strict=False):
            for name, values in agg[agg.corruption == kind].groupby("backbone"):
                ax.plot(values.severity, values.image_auroc, marker="o", label=name)
            ax.set(title=kind.title(), xticks=range(1, 6), ylim=(0, 1.025))
            ax.grid(alpha=0.2)
        axes[1, 2].axis("off")
        axes[1, 2].legend(*axes[0, 0].get_legend_handles_labels(), loc="center")
        fig.supxlabel("Severity")
        fig.supylabel("Mean image AUROC")
        fig.suptitle(f"Acquisition shift  /  {len(categories)} products", fontsize=15)
        fig.tight_layout()
        fig.savefig(out / f"shift_{label}.png", dpi=160)
        plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("results"))
    args = p.parse_args()
    recovery(args.root)
    robustness(args.root)
