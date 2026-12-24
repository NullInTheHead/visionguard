"""Compare fresh E1, E2 and E3 measurements to the published rows, at CSV precision."""

import argparse
from pathlib import Path

import pandas as pd

KEYS = {
    "e1": ["backbone", "category", "calibration_fraction"],
    "e2": ["backbone", "category", "experiment", "k", "seed"],
    "e3": ["backbone", "category", "corruption", "severity", "k", "seed"],
}
METRICS = ["image_auroc", "image_auroc_max", "pixel_auroc", "au_pro", "fpr_at_95_recall"]


def compare(folder, published=Path("results")):
    rows = []
    for job, keys in KEYS.items():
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


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, help="Parent of the fresh e1, e2 and e3 folders")
    for job, conditions, images in compare(parser.parse_args().folder):
        print(f"{job} · {conditions} conditions · {images} scored queries · all five metrics match")
