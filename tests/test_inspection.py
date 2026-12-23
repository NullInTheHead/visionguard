"""Contract checks for local uploads and the demo's test set."""

import runpy
from pathlib import Path

import pytest

demo = runpy.run_path(str(Path("app/serve.py")))


def test_catalog_only_has_test_samples():
    catalog = demo["CATALOG"]
    assert len(catalog) == 15
    assert sum(record["held"] for record in catalog.values()) == 5
    for product, record in catalog.items():
        assert record["threshold"] > 0
        assert record["cases"]
        assert all(case.startswith(f"{product}/test/") for case, _, _ in record["cases"])


def test_four_reference_frames():
    query, references = demo["unpack"](b"aabbccddquery", "2,2,2,2")
    assert references == [b"aa", b"bb", b"cc", b"dd"]
    assert query == b"query"


@pytest.mark.parametrize("sizes", ["-1,2,2,2", "1,1,1", "1,2,3,4", "0,0,0,0"])
def test_reject_inconsistent_lengths(sizes):
    with pytest.raises(ValueError):
        demo["unpack"](b"abcd", sizes)


def test_reject_file_paths_outside_catalog():
    with pytest.raises(ValueError, match="Unknown sample"):
        demo["inspect"]("bottle", "../../README", b"")
