"""Reconstruct both field-note tables from the committed per-image scores."""

from pathlib import Path

import pandas as pd
import pytest

from visionguard.config import load_split
from visionguard.metrics import fpr_at_recall, image_auroc, operating_point_at

RESULTS = Path("results")
STUDY = Path("docs/field-notes.md").read_text(encoding="utf-8")


def check_row(product, *values):
    row = "| " + " | ".join((product.title(), *values)) + " |"
    assert row in STUDY.replace("²", "").splitlines(), f"Missing or stale study row: {row}"


@pytest.mark.parametrize("product", load_split().held_out)
def test_reported_operating_points(product):
    thresholds = pd.read_csv(RESULTS / "e1/threshold_wrn50_held_out.csv")
    threshold = thresholds.set_index("category").loc[product, "threshold"]
    samples = pd.read_csv(RESULTS / f"e1/scores/wrn50_{product}.csv")
    test = samples[samples.split == "test"]
    frozen = operating_point_at(test.label, test.score, threshold)
    oracle = fpr_at_recall(test.label, test.score)
    check_row(
        product,
        f"{image_auroc(test.label, test.score):.3f}",
        f"{frozen.recall:.1%}",
        f"{frozen.false_rejects_per_1000:.0f}",
        f"{oracle.false_rejects_per_1000:.0f}",
    )


def decimal(value):
    return f"{value:.3f}".removeprefix("0")


@pytest.mark.parametrize("product", load_split().held_out)
def test_reported_recovery(product):
    scores = RESULTS / "e2/scores"
    plain = pd.read_csv(scores / f"wrn50_{product}.csv")
    rotated = pd.read_csv(scores / f"wrn50_{product}_rot45.csv")
    zero = plain[plain.experiment == "e2a"]
    labels = zero.set_index("id").label.sort_index()
    assert labels.index.is_unique

    def draws(frame, k):
        runs = frame[frame.k == k].groupby("seed")
        assert set(runs.groups) == set(range(5))
        values = []
        for _, run in runs:
            samples = run.set_index("id").sort_index()
            pd.testing.assert_series_equal(samples.label, labels)
            values.append(image_auroc(labels, samples.score))
        return pd.Series(values)

    eight = draws(plain, 8)
    check_row(
        product,
        decimal(image_auroc(zero.label, zero.score)),
        *(decimal(draws(plain, k).mean()) for k in (1, 2, 4)),
        f"{decimal(eight.mean())} ± {decimal(eight.std())}",
        decimal(draws(rotated, 8).mean()),
    )
