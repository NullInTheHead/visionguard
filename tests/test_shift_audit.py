"""Exercise score verification with ties and corrupted records."""

import importlib.util

import numpy as np
import pytest

spec = importlib.util.spec_from_file_location("audit_shift", "scripts/audit_shift.py")
audit = importlib.util.module_from_spec(spec)
spec.loader.exec_module(audit)


def test_ties_count_half_and_upper_scores_win():
    labels = np.array([False, False, True, True])
    assert audit.ranking(labels, np.array([0, 1, 1, 2])) == pytest.approx(0.875)
    assert audit.ranking(labels, np.ones(4)) == 0.5
    with pytest.raises(ValueError, match="Invalid score"):
        audit.ranking(labels, np.array([1, 1, np.nan, 3]))


def test_duplicate_and_missing_conditions():
    with pytest.raises(ValueError, match="Duplicate"):
        audit.unique([{"k": 1}, {"k": 1}], ["k"])
    with pytest.raises(ValueError, match="grid"):
        audit.check_grid({"a", "b"}, {"a", "c"})


def test_score_audit_uses_fixed_threshold_and_identity():
    truth = {"a": "1", "b": "0"}
    rows = [dict(id=k, score=v, score_max=v, split="test", label=v) for k, v in truth.items()]
    metrics = dict(
        n_test=2, image_auroc=1, image_auroc_max=1, experiment="e3", threshold=1, recall=1, fpr=0
    )
    assert audit.verify_scores("run", metrics, rows, truth, 6) == 2
    with pytest.raises(ValueError, match="recall"):
        audit.verify_scores("run", metrics | {"threshold": 2}, rows, truth, 6)
    with pytest.raises(ValueError, match="identities"):
        audit.verify_scores("run", metrics, [rows[0]] * 2, truth, 6)
