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


def test_preview_contains_extremes_and_both_error_examples():
    catalog = demo["CATALOG"]
    assert sum(len(group["cases"]) for group in catalog.values()) == 1725
    for record in catalog.values():
        selected = list(demo["examples"](record))
        assert len({case for case, _, _ in selected}) == 4
        for label in (0, 1):
            scores = [s for _, s, y in record["cases"] if y == label]
            assert {s for _, s, y in selected if y == label} == {min(scores), max(scores)}
    for case, expected_label in (("pill/test/crack/001", 1), ("carpet/test/good/006", 0)):
        group = catalog[case.split("/")[0]]
        _, score, label = next(row for row in demo["examples"](group) if row[0] == case)
        assert label == expected_label
        assert (score >= group["threshold"]) != bool(label)


def test_benchmark_controls_cover_complete_reference_runs():
    rows = demo["benchmarks"]()
    expected = {
        (model, k) for model in ("clip", "dinov2", "vit_sup", "wrn50") for k in (0, 1, 2, 4, 8)
    }
    assert {(row["backbone"], int(row["k"])) for row in rows} == expected
    assert len(rows) == len(expected)
    assert all(0 <= float(row[key]) <= 1 for row in rows for key in ("mean", "std", "full"))


def test_preview_and_offline_bundle_share_assets(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path("app").resolve()))
    export = runpy.run_path("app/export_preview.py")["export"]
    export(tmp_path, {"products": {}, "benchmarks": demo["benchmarks"]()})
    static = (tmp_path / "index.html").read_text()
    script = (tmp_path / "cases.js").read_text()
    offline = (tmp_path / "VisionGuard.html").read_text()
    assert script.startswith("window.preview = ")
    assert script in offline
    assert (
        static.replace('<script src="cases.js"></script>', f"<script>{script}</script>") == offline
    )
    for asset in ("inspection.css", "inspection.js"):
        assert (Path("app") / asset).read_text() in static


def test_static_host_fetches_other_pairs_on_demand(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path("app").resolve()))
    monkeypatch.setattr("serve.thumbnail", lambda name: "thumb")
    build = runpy.run_path("app/export_preview.py")["static_data"]
    sample = {"original": "data:image/png;base64,YWJj", "overlay": "data:image/png;base64,ZGVm"}
    source = {
        "products": {key: {"examples": {"sample": sample.copy()}} for key in ("cable", "pill")}
    }
    static = build(tmp_path, source)["products"]
    assert static["cable"]["examples"]["sample"] == sample
    assert static["pill"]["thumbnail"] == "thumb"
    pair = static["pill"]["examples"]["sample"]
    assert (tmp_path / pair["original"]).read_bytes() == b"abc"
    assert (tmp_path / pair["overlay"]).read_bytes() == b"def"
    assert source["products"]["pill"]["examples"]["sample"] == sample


def test_acquisition_benchmarks_keep_thresholds_separate():
    rows = demo["acquisition"]()
    base = [r for r in rows if r["k"] == "0"]
    adapted = [r for r in rows if r["k"] != "0"]
    assert len(base) == 4 * 5 * 5
    assert len(adapted) == 4 * 2 * 3
    assert all(0 <= float(r["fpr"]) <= 1 for r in base)
    for row in adapted:
        assert row["corruption"] in {"blur", "brightness"}
        assert row["severity"] == "3" and row["k"] in {"1", "4", "8"}
        assert row["recall"] == row["fpr"] == ""


def test_zero_shot_panel_matches_held_out_products():
    rows = demo["zero_shot"]()
    (summary,) = (row for row in rows if row["category"] == "mean")
    products = [r for r in rows if r["category"] != "mean"]
    assert {r["category"] for r in products} == {
        name for name, record in demo["CATALOG"].items() if record["held"]
    }
    assert len(products) == 5
    for row in products:
        cases = demo["CATALOG"][row["category"]]["cases"]
        assert int(row["n_test"]) == len(cases)
        assert int(row["n_defects"]) == sum(label for _, _, label in cases)
    assert sum(int(r["n_test"]) for r in products) == int(summary["n_test"]) == 565
    for method in ("text", "clip_bank", "wrn50_bank"):
        average = sum(float(r[method]) for r in products) / len(products)
        assert average == pytest.approx(float(summary[method]))
    for row in rows:
        assert float(row["delta"]) == pytest.approx(float(row["text"]) - float(row["clip_bank"]))
        assert float(row["low"]) < float(row["high"])
