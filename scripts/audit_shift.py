"""Recompute image rankings and frozen decisions for the released E2 and E3 grids.

This uses the committed score files. Verification of pixel metrics requires the
original masks and fresh score maps. Run from the repository root.
"""

import csv
import math
from collections import defaultdict
from itertools import product
from pathlib import Path

import numpy as np

from visionguard.config import load_split
from visionguard.corruptions import LEVELS

ROOT = Path("results")
MODELS = ("wrn50", "dinov2", "clip", "vit_sup")


def read(path):
    with path.open(encoding="utf-8", newline="") as f:
        yield from csv.DictReader(f)


def unique(rows, keys):
    indexed = {}
    for row in rows:
        key = tuple(row[k] for k in keys)
        if key in indexed:
            raise ValueError(f"Duplicate key {key}")
        indexed[key] = row
    return indexed


def check_grid(found, expected):
    if found != expected:
        missing = sorted(expected - found)[:2]
        extra = sorted(found - expected)[:2]
        raise ValueError(f"Incomplete grid, missing {missing}, unexpected {extra}")


def ranking(labels, scores):
    """Independent AUROC implementation using paired comparisons with half credit for ties."""
    if not np.isfinite(scores).all() or not labels.any() or labels.all():
        raise ValueError("Invalid score or single class")
    negatives = np.sort(scores[~labels])
    positives = scores[labels]
    below = np.searchsorted(negatives, positives)
    through = np.searchsorted(negatives, positives, side="right")
    return float((below + through).mean() / (2 * len(negatives)))


def verify_scores(key, row, records, truth, digits):
    if len(records) != int(row["n_test"]) or len(records) != len(truth):
        raise ValueError(f"{key} has the wrong test count")
    observed = {r["id"]: r["label"] for r in records if r["split"] == "test"}
    if observed != truth:
        raise ValueError(f"Changed image identities or labels in {key}")
    labels = np.array([r["label"] == "1" for r in records])

    def compare(field, value):
        if not math.isclose(float(row[field]), value, rel_tol=0, abs_tol=0.501 * 10**-digits):
            raise ValueError(f"{key} {field} is {row[field]}, recomputed {value}")

    scores = np.array([r["score"] for r in records], dtype=np.float32)
    maxima = np.array([r["score_max"] for r in records], dtype=np.float32)
    compare("image_auroc", ranking(labels, scores))
    compare("image_auroc_max", ranking(labels, maxima))
    if row["experiment"] == "e3":
        flags = scores >= float(row["threshold"])
        compare("recall", flags[labels].mean())
        compare("fpr", flags[~labels].mean())
    return len(records)


def inventory():
    truth, calibration = {}, {}
    for category in load_split().categories:
        rows = list(read(ROOT / f"e1/scores/wrn50_{category}.csv"))
        unique(rows, ["id"])
        truth[category] = {r["id"]: r["label"] for r in rows if r["split"] == "test"}
        calibration[category] = {r["id"] for r in rows if r["split"] == "calibration"}
    return truth, calibration


def verify_e2(truth):
    keys = ["backbone", "category", "experiment", "k", "seed"]
    rows = unique(read(ROOT / "e2/metrics.csv"), keys)
    expected = set()
    count = 0
    for model, category in product(MODELS, load_split().held_out):
        for suffix in ("", "_rot45", "_rot90") if model == "wrn50" else ("",):
            path = ROOT / f"e2/scores/{model}_{category}{suffix}.csv"
            groups = defaultdict(list)
            for r in read(path):
                groups[(model, category, *(r[k] for k in keys[2:]))].append(r)
            study = "e2c-" + suffix[1:] if suffix else "e2b"
            grid = {
                (model, category, study, str(k), str(seed))
                for k, seed in product((1, 2, 4, 8), range(5))
            }
            if not suffix:
                grid.add((model, category, "e2a", "0", "-1"))
            check_grid(set(groups), grid)
            expected.update(grid)
            for key, records in groups.items():
                count += verify_scores(key, rows[key], records, truth[category], 5)
    check_grid(set(rows), expected)
    return len(rows), count


def verify_e3(truth, calibration):
    keys = ["backbone", "category", "corruption", "severity", "k", "seed"]
    rows = unique(read(ROOT / "e3/metrics.csv"), keys)
    conditions = [(c, str(v), "0", "-1") for c, v in product(LEVELS, range(1, 6))]
    conditions.extend(
        (c, "3", str(k), str(s)) for c, k, s in product(("brightness", "blur"), (1, 4, 8), range(5))
    )
    check_grid(set(rows), {(m, p, *cond) for m, p, cond in product(MODELS, truth, conditions)})
    draws, thresholds = {}, {}
    count = 0
    for key, row in rows.items():
        model, category, _, _, k, seed = key
        if k == "0":
            if row["experiment"] != "e3" or row["reference_ids"]:
                raise ValueError(f"Expected clean coreset for {key}")
            if thresholds.setdefault((model, category), row["threshold"]) != row["threshold"]:
                raise ValueError(f"Threshold drift for {key}")
        else:
            refs = tuple(row["reference_ids"].split(";"))
            if (
                row["experiment"] != "e3b"
                or row["threshold"]
                or len(refs) != int(k)
                or len(set(refs)) != len(refs)
                or any(not r.startswith(f"{category}/train/good/") for r in refs)
                or calibration[category].intersection(refs)
            ):
                raise ValueError(f"Invalid augmented references in {key}")
            if draws.setdefault((category, k, seed), refs) != refs:
                raise ValueError(f"Unpaired draw for {key}")
        path = ROOT / "e3/scores" / ("_".join(key) + ".csv")
        count += verify_scores(key, row, list(read(path)), truth[category], 6)
    for (category, k, seed), refs in draws.items():
        if refs != draws[category, "8", seed][: int(k)]:
            raise ValueError(f"References are not nested for {category}, seed {seed}")
    return len(rows), count


if __name__ == "__main__":
    test, excluded = inventory()
    print("E2 conditions and predictions", *verify_e2(test))
    print("E3 conditions and predictions", *verify_e3(test, excluded))
