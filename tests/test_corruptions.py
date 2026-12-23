import numpy as np
import pytest

from visionguard.corruptions import LEVELS, Corruption


@pytest.mark.parametrize("kind", LEVELS)
@pytest.mark.parametrize("severity", range(1, 6))
def test_shift_range_and_determinism(kind, severity):
    x = np.random.default_rng(0).random((3, 64, 64), dtype=np.float32)
    before = x.copy()
    shift = Corruption(kind, severity)
    y = shift(x, "test/001")
    assert y.shape == x.shape and y.dtype == x.dtype
    assert 0 <= y.min() < y.max() <= 1
    assert not np.array_equal(x, y)
    np.testing.assert_array_equal(x, before)
    np.testing.assert_array_equal(y, shift(x, "test/001"))
    if kind == "noise":
        assert not np.array_equal(y, shift(x, "test/002"))


def test_brightness_and_contrast():
    x = np.array([[[0, 0.2]], [[0, 0.1]], [[0, 0]]], np.float32)
    y = Corruption("brightness", 2)(x, "id")
    np.testing.assert_allclose(y[:, 0, 0], [0.2, 0.2, 0.2])
    np.testing.assert_allclose(y[:, 0, 1], [0.4, 0.2, 0])
    y = Corruption("contrast", 1)(x, "id")
    np.testing.assert_allclose(y.mean(-1), x.mean(-1))
    np.testing.assert_allclose(y.std(-1), 0.4 * x.std(-1), atol=1e-7)
    with pytest.raises(ValueError):
        Corruption("noise", 0)


def test_shift_run_can_resume(fake_mvtec, tmp_path):
    import importlib.util

    import pandas as pd
    import yaml

    from visionguard.config import load_config

    pytest.importorskip("torch")
    spec = importlib.util.spec_from_file_location("run_e3", "scripts/run_e3.py")
    runner = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(runner)
    cfg = load_config("configs/e3.yaml")
    cfg["recovery"]["ks"] = [1, 2]
    cfg["few_shot"]["seeds"] = [0, 1]
    config = tmp_path / "e3.yaml"
    config.write_text(yaml.safe_dump(cfg))
    cmd = [
        "--config",
        str(config),
        "--root",
        str(fake_mvtec),
        "--out",
        str(tmp_path),
        "--categories",
        "screw",
        "--allow-held-out",
        "--backbone",
        "toy",
        "--device",
        "cpu",
        "--corruptions",
        "brightness",
        "--severities",
        "3",
        "--recovery",
    ]
    runner.main(cmd)
    metrics = tmp_path / "metrics.csv"
    first = metrics.read_bytes()
    runner.main(cmd)
    assert first == metrics.read_bytes()
    frame = pd.read_csv(metrics)
    assert frame.shape[0] == 5
    assert frame.iloc[0].k == 0
    assert (frame.n_test == 4).all()
    assert frame.iloc[1:].reference_ids.str.startswith("screw/train/good/").all()
    assert frame.iloc[1:].threshold.isna().all()
    for path in (tmp_path / "scores").glob("*.csv"):
        assert pd.read_csv(path).id.str.startswith("screw/test/").all()


def test_cached_crops_preserve_each_shift(fake_mvtec, monkeypatch):
    import runpy

    from visionguard.data import MVTecDataset, Preprocess, by_split, index_category

    pytest.importorskip("torch")
    dataset = runpy.run_path("scripts/run_e3.py")["ShiftedDataset"]
    samples = by_split(index_category(fake_mvtec, "screw"), "test")
    prep = Preprocess(64, 56)
    cache = {}
    for kind in LEVELS:
        for severity in range(1, 6):
            shift = Corruption(kind, severity)
            cached = dataset(samples, prep, shift, cache)
            original = dataset(samples, prep, shift)
            for idx in range(len(samples)):
                actual, expected = cached[idx], original[idx]
                for key in ("image", "mask", "id"):
                    np.testing.assert_array_equal(actual[key], expected[key])

    def unexpected_load(*args):
        pytest.fail("Repeated shifts should reuse the clean crop")

    monkeypatch.setattr(MVTecDataset, "__getitem__", unexpected_load)
    assert len(cache) == len(samples)
    assert cached[0]["id"] == samples[0].id
