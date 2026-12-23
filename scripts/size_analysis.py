"""Regenerate image AUROC by defect area from committed E1 test scores.

Use --size-bins when running E1 to additionally compute per-region overlap.
"""

from pathlib import Path

import pandas as pd

from visionguard.size_bins import by_size


def main():
    results = Path("results")
    e1 = results / "e1"
    areas = pd.read_csv(results / "data/defect_images.csv").set_index("id").area_frac.to_dict()
    metrics = pd.read_csv(e1 / "metrics.csv")
    rows = []
    for row in metrics[metrics.calibration_fraction == 0.1].itertuples():
        scores = pd.read_csv(e1 / "scores" / f"{row.backbone}_{row.category}.csv")
        test = scores[scores.split == "test"]
        data = by_size(test.id, test.label, test.score, areas)
        if sum(r["n_defects"] for r in data) != test.label.sum():
            raise ValueError("Defect counts do not match")
        for item in data:
            rows.append(dict(backbone=row.backbone, category=row.category, role=row.role, **item))
    frame = pd.DataFrame(rows)
    out = results / "comparison"
    out.mkdir(exist_ok=True)
    frame.to_csv(out / "image_by_size.csv", index=False)
    print(
        frame.groupby(["backbone", "role", "size"]).agg(
            products=("category", "size"),
            defects=("n_defects", "sum"),
            image_auroc=("image_auroc", "mean"),
        )
    )


if __name__ == "__main__":
    main()
