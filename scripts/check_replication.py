"""Compare fresh inference measurements against the matching published rows."""

import argparse
import json
from pathlib import Path

import pandas as pd

KEYS = {
    "e1": ["backbone", "category", "calibration_fraction"],
    "e2": ["backbone", "category", "experiment", "k", "seed"],
    "e3": ["backbone", "category", "corruption", "severity", "k", "seed"],
}
METRICS = ["image_auroc", "image_auroc_max", "pixel_auroc", "au_pro", "fpr_at_95_recall"]


def compare(folder, published=Path("results"), jobs=tuple(KEYS)):
    rows = []
    for job in jobs:
        keys = KEYS[job]
        path = Path(job) / "metrics.csv"
        actual = pd.read_csv(folder / path).set_index(keys)
        original = pd.read_csv(published / path).set_index(keys)
        if not actual.index.is_unique or not original.index.is_unique:
            raise ValueError(f"{job} contains repeated conditions")
        expected = original.loc[actual.index]
        if actual.empty or not actual["n_test"].equals(expected["n_test"]):
            raise ValueError(f"{job} has a different test population")
        values = actual[METRICS]
        if not (values.ge(0) & values.le(1)).all().all():
            raise ValueError(f"{job} has invalid metrics")
        pd.testing.assert_frame_equal(values, expected[METRICS], check_exact=True)
        rows.append((job, len(values), int(actual.n_test.sum())))
    return rows


def compare_text(folder, published=Path("results/clip_text")):
    """Compare actual inference, including both cosines, not only the AUROCs."""
    current = json.loads((folder / "run.json").read_text())
    original = json.loads((published / "run.json").read_text())
    if (current["model"], current["revision"]) != (original["model"], original["revision"]):
        raise ValueError("CLIP checkpoint differs from the published model")
    cols = ["normal_cos", "anomalous_cos", "text"]
    scores = []
    for location in (folder, published):
        frame = pd.read_csv(location / "scores.csv").sort_values("id").reset_index(drop=True)
        if frame.empty or not frame.id.is_unique or frame[cols].isna().any().any():
            raise ValueError("Missing or repeated image scores")
        scores.append(frame)
    actual, expected = scores
    pd.testing.assert_frame_equal(
        actual.drop(columns=cols), expected.drop(columns=cols), check_exact=True
    )
    errors = (actual[cols] - expected[cols]).abs().max()
    print(f"E2d · {len(actual)} images · max absolute errors", errors.to_dict())
    if errors.max() > 1e-5:
        raise ValueError("CLIP score changed by more than 1e-5")
    pd.testing.assert_frame_equal(
        pd.read_csv(folder / "metrics.csv"),
        pd.read_csv(published / "metrics.csv"),
        check_exact=True,
    )
    return errors


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, help="Parent of fresh experiment folders")
    parser.add_argument("--jobs", nargs="+", choices=[*KEYS, "clip_text"], default=list(KEYS))
    args = parser.parse_args()
    if "clip_text" in args.jobs:
        compare_text(args.folder / "clip_text")
    for job, conditions, images in compare(args.folder, jobs=[j for j in args.jobs if j in KEYS]):
        print(f"{job} · {conditions} conditions · {images} scored queries · all five metrics match")
