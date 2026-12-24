"""Validate reporting gates independently of heavyweight export dependencies."""

import importlib.util
from pathlib import Path

import pandas as pd
import pytest


@pytest.fixture
def audit():
    path = Path(__file__).resolve().parents[1] / "scripts" / "export_onnx.py"
    spec = importlib.util.spec_from_file_location("export_onnx", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.summarize


@pytest.fixture
def inputs():
    parity = pd.DataFrame(
        [("good", 0, 0.0999, 0.0999, 0.0001), ("defect", 1, 0.4, 0.4, 0.0001)],
        columns=["id", "label", "native_score", "onnx_score", "max_map_error"],
    )
    timings = pd.DataFrame(
        [(id_, i, 10, 20) for id_ in parity.id for i in range(3)],
        columns=["id", "repeat", "native_ms", "onnx_ms"],
    )
    return parity, timings


def test_require_complete_timing_passes(audit, inputs):
    p, t = inputs
    values = audit(p, t, 0.1)
    assert values["native"]["median_ms"] == 10
    assert values["onnx"]["image_auroc"] == 1
    with pytest.raises(ValueError, match="three full"):
        audit(p, t[:-1], 0.1)


@pytest.mark.parametrize("key,bad", [("onnx_score", 0.1001), ("max_map_error", 0.002)])
def test_reject_changed_decisions_and_map_drift(audit, inputs, key, bad):
    p, t = inputs
    p.loc[0, key] = bad
    with pytest.raises(ValueError, match="Parity failed"):
        audit(p, t, 0.1)
