"""Inventory E1 errors at the frozen margin. Groups describe observations, not causes.

    python scripts/audit_failures.py

The CSV can be regenerated from the committed scores alone with --no-images.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from visionguard.data import category_type, index_category, load_image, load_mask_full


def group_error(row) -> str:
    if row.label == 0:
        return "False rejection"
    if row.crop_retention < 0.5:
        return "Majority outside crop"
    if row.defect_type in {"misplaced", "missing_wire", "cable_swap", "flip"}:
        return "Configuration error"
    if row.area_frac < 0.00128:
        return "Tiny defect"
    if category_type(row.category) == "texture":
        return "Texture defect"
    if row.defect_type in {"faulty_imprint", "color", "contamination"}:
        return "Marking or colour"
    if row.defect_type.startswith(("crack", "scratch", "poke", "cut")):
        return "Surface damage"
    if row.category == "screw":
        return "Thread or head"
    return "Other object defect"


def inventory(results: Path) -> pd.DataFrame:
    e1 = results / "e1"
    thresholds = pd.concat(
        [pd.read_csv(e1 / f"threshold_wrn50{suffix}.csv") for suffix in ("", "_held_out")]
    )
    defects = pd.read_csv(results / "data/defect_images.csv")
    errors = []
    for row in thresholds.itertuples():
        scores = pd.read_csv(e1 / f"scores/wrn50_{row.category}.csv")
        scores = scores[scores.split == "test"].copy()
        scores["threshold"] = row.threshold
        scores["category"] = row.category
        scores["role"] = row.role if pd.notna(row.role) else "dev"
        scores["relative_score"] = scores.score / row.threshold
        errors.append(scores[(scores.score >= row.threshold) != scores.label])
    table = pd.concat(errors).merge(
        defects[["id", "area_frac", "crop_retention"]], how="left", on="id", validate="1:1"
    )
    if table.loc[table.label == 1, "area_frac"].isna().any():
        raise ValueError("Missing mask statistics for one or more defective images")
    table["group"] = table.apply(group_error, axis=1)
    table["distance"] = (table.relative_score - 1).abs()
    return table.sort_values(["group", "distance", "id"], ascending=[True, False, True]).drop(
        columns=["distance", "split", "score_max"]
    )


def examples(table: pd.DataFrame, root: Path, path: Path) -> None:
    """Show the two errors farthest from the decision boundary per group."""
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle

    lookup = {
        sample.id: sample
        for category in table.category.unique()
        for sample in index_category(root, category)
        if sample.split == "test"
    }
    groups = list(table.groupby("group"))
    fig, axes = plt.subplots(len(groups), 2, figsize=(8, 3.55 * len(groups)), squeeze=False)
    for pair, (name, cases) in zip(axes, groups, strict=True):
        for ax in pair:
            ax.axis("off")
        for ax, row in zip(pair, cases.head(2).itertuples(), strict=False):
            sample = lookup[row.id]
            image = load_image(sample.path)
            w, h = image.size
            ax.imshow(image)
            if sample.label:
                ax.contour(load_mask_full(sample), levels=[0.5], colors="#ff4466", linewidths=1.1)
            ax.add_patch(
                Rectangle((w / 16, h / 16), 7 * w / 8, 7 * h / 8, fill=False, ec="#4ee2ef", lw=0.9)
            )
            ax.set_title(
                f"{row.id.replace('/test/', '/')}  ·  {row.relative_score:.2f}×", fontsize=9
            )
        pair[0].text(
            -0.09,
            0.5,
            f"{name} ({len(cases)})",
            transform=pair[0].transAxes,
            ha="center",
            va="center",
            rotation=90,
            fontsize=10,
            fontweight="bold",
        )
    fig.suptitle("E1  /  Errors at the frozen threshold", fontsize=16, y=0.99)
    fig.text(
        0.5,
        0.977,
        "Score as a multiple of threshold   •   Cyan crop   •   Red defect outline",
        ha="center",
    )
    fig.text(
        0.5,
        0.009,
        "MVTec AD © MVTec Software GmbH  ·  Annotated examples  ·  CC BY-NC-SA 4.0",
        ha="center",
        fontsize=9,
    )
    fig.subplots_adjust(top=0.95, bottom=0.03, wspace=0.05, hspace=0.22)
    fig.savefig(path, dpi=130)
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--results", type=Path, default=Path("results"))
    p.add_argument("--root", type=Path, default=Path("data/mvtec_anomaly_detection"))
    p.add_argument("--no-images", action="store_true")
    args = p.parse_args()
    table = inventory(args.results)
    out = args.results / "failures"
    out.mkdir(exist_ok=True)
    table.to_csv(out / "errors.csv", index=False)
    print(pd.crosstab(table.group, table.role, margins=True))
    if not args.no_images:
        examples(table, args.root, out / "examples.png")
