import importlib.util
import json
from pathlib import Path

import pandas as pd
import pytest


@pytest.fixture
def check():
    path = Path(__file__).resolve().parents[1] / "scripts" / "check_replication.py"
    spec = importlib.util.spec_from_file_location("check_replication", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_reproduction_includes_cosines(check, tmp_path):
    published = tmp_path / "published"
    fresh = tmp_path / "fresh"
    scores = pd.DataFrame(
        {"id": ["abc"], "label": [1], "normal_cos": [0.1], "anomalous_cos": [0.2], "text": [0.1]}
    )
    for folder in (published, fresh):
        folder.mkdir()
        (folder / "run.json").write_text(json.dumps({"model": "toy", "revision": "123"}))
        (folder / "metrics.csv").write_text("text\n0.1\n")
        scores.to_csv(folder / "scores.csv", index=False)
    assert check.compare_text(fresh, published).max() == 0
    scores.assign(normal_cos=0.2, anomalous_cos=0.3).to_csv(fresh / "scores.csv", index=False)
    with pytest.raises(ValueError, match="CLIP score"):
        check.compare_text(fresh, published)


def test_test_score_drift_and_label_validation(check, tmp_path):
    base = tmp_path / "expected.csv"
    new = tmp_path / "new.csv"
    scores = pd.DataFrame(
        {
            "id": ["t/a", "t/b", "cal"],
            "split": ["test", "test", "calibration"],
            "label": [0, 1, 0],
            "defect_type": ["good", "scratch", "good"],
            "score": [0.1, 0.8, 0.2],
            "score_max": [0.2, 0.9, 0.3],
        }
    )
    scores.to_csv(base, index=False)
    scores.assign(score=[0.101, 0.8, 0.25]).iloc[::-1].to_csv(new, index=False)
    diff = check.score_differences(new, base, 2)
    assert diff["changed_test_rows"] == 1
    assert diff["max_score_error"] == pytest.approx(0.001)
    scores.assign(label=0).to_csv(new, index=False)
    with pytest.raises(AssertionError):
        check.score_differences(new, base, 2)
