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


def test_four_shot_rejects_repeated_crops(tmp_path):
    from PIL import Image

    from visionguard.data import Preprocess, Sample

    query = Preprocess().image(Image.new("RGB", (256, 256), "black")).transpose(1, 2, 0)
    references = []
    for index in range(1, 5):
        path = tmp_path / f"{index}.png"
        Image.new("RGB", (256, 256), (index * 25, 0, 0)).save(path)
        references.append(Sample("bottle", "train", "good", path))

    demo["check_references"](query, references)
    with pytest.raises(demo["ReferenceOverlap"]):
        demo["check_references"](query, [*references[:3], references[0]])

    # A changed border disappears in the centre crop. The model still sees the query.
    copy = Image.new("RGB", (256, 256), "black")
    copy.putpixel((0, 0), (255, 255, 255))
    copy.save(references[-1].path)
    with pytest.raises(demo["ReferenceOverlap"]):
        demo["check_references"](query, references)
