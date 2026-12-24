"""Compare fresh inference measurements against the matching published rows."""

import argparse
import json
from pathlib import Path

import numpy as np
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


def score_differences(fresh, baseline, n_test):
    """Reject mismatched IDs and labels before comparing test scores."""
    keys = ["id", "label", "defect_type"]
    values = ["score", "score_max"]
    frames = []
    for source in (fresh, baseline):
        raw = pd.read_csv(source)
        test = raw[raw.split == "test"].sort_values("id").reset_index(drop=True)
        if (
            len(test) != n_test
            or not test.id.is_unique
            or not np.isfinite(test[values]).all().all()
        ):
            raise ValueError(f"Invalid test scores in {source}")
        frames.append(test)
    current, reference = frames
    pd.testing.assert_frame_equal(current[keys], reference[keys], check_exact=True)
    delta = (current[values] - reference[values]).abs()
    return {
        "changed_test_rows": int((delta > 0).any(axis=1).sum()),
        "max_score_error": delta.score.max(),
        "max_unweighted_error": delta.score_max.max(),
    }


def score_report(folder, jobs, published=Path("results")):
    """Per-condition E1/E3 differences, including small drifts hidden by rounded metrics."""
    rows = []
    for job in jobs:
        keys = KEYS[job]
        original = pd.read_csv(published / job / "metrics.csv").set_index(keys)
        measured = pd.read_csv(folder / job / "metrics.csv")
        if measured.empty or measured.duplicated(keys).any() or not original.index.is_unique:
            raise ValueError("Missing or duplicate conditions")
        for row in measured.to_dict("records"):
            key = tuple(row[k] for k in keys)
            ref = original.loc[key]
            if job == "e1":
                suffix = "_fullref" if not row["calibration_fraction"] else ""
                stem = f"{row['backbone']}_{row['category']}{suffix}"
            elif job == "e3":
                stem = "_".join(map(str, key))
            else:
                raise ValueError("Detailed score comparison supports E1 and E3")
            path = Path(job) / "scores" / (stem + ".csv")
            scores = score_differences(folder / path, published / path, row["n_test"])
            drift = abs(np.array([row[k] - ref[k] for k in METRICS]))
            if not np.isfinite(drift).all():
                raise ValueError("Invalid metrics")
            rows.append(
                {
                    "commit": row["git_commit"],
                    "experiment": job,
                    "condition": stem,
                    "device": row["device"],
                    "test_queries": row["n_test"],
                    **scores,
                    "changed_metrics": int((drift > 0).sum()),
                    "max_metric_error": drift.max(),
                }
            )
    return pd.DataFrame(rows)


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
    parser.add_argument(
        "--score-report",
        type=Path,
        help="Write E1/E3 test score differences before checking metric equality",
    )
    args = parser.parse_args()
    if args.score_report:
        if not set(args.jobs) <= {"e1", "e3"}:
            parser.error("--score-report requires --jobs e1 and/or e3")
        summary = score_report(args.folder, args.jobs)
        args.score_report.parent.mkdir(parents=True, exist_ok=True)
        summary.to_csv(args.score_report, index=False)
    if "clip_text" in args.jobs:
        compare_text(args.folder / "clip_text")
    for job, conditions, images in compare(args.folder, jobs=[j for j in args.jobs if j in KEYS]):
        print(f"{job} · {conditions} conditions · {images} scored queries · all five metrics match")
