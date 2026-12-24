import numpy as np
import pandas as pd
import pytest

from visionguard.clip_text import bootstrap_delta, compare, match_bank, prompts, prototype
from visionguard.config import load_config


def test_frozen_prompt_sets():
    cfg = load_config("configs/clip_text.yaml")
    for category, noun in cfg["products"].items():
        phrases = [p for state in ("normal", "anomalous") for p in prompts(cfg, category, state)]
        assert len(set(phrases)) == 32
        assert all(noun in p for p in phrases)


def test_equal_prompt_weight():
    np.testing.assert_allclose(prototype(np.array([[0, 10], [1, 0]])), np.sqrt([0.5, 0.5]))
    with pytest.raises(ValueError):
        prototype(np.zeros((1, 3)))


def test_bootstrap_pairing_ties_and_sign():
    labels = [0, 0, 1, 1]
    same = [1, 2, 3, 1]
    rng = np.random.default_rng(2)
    np.testing.assert_array_equal(bootstrap_delta(labels, same, same, 50, rng), np.zeros(50))
    np.testing.assert_allclose(bootstrap_delta(labels, [1, 1, 1, 1], labels, 50, rng), -0.5)


def test_equal_product_weight_and_no_sign_flip():
    d = pd.DataFrame(
        {
            "id": list("abcdef"),
            "category": ["a"] * 2 + ["b"] * 4,
            "label": [0, 1, 0, 0, 1, 1],
            "text": [0, 1, 1, 1, 0, 0],
            "clip_bank": [1] * 6,
            "wrn50_bank": [1] * 6,
        }
    )
    r = compare(d, ["a", "b"], seed=0, draws=50)
    np.testing.assert_allclose(r.text, [1, 0, 0.5])
    np.testing.assert_allclose(r.delta, [0.5, -0.5, 0])


def test_match_bank_requires_same_ids_and_labels(tmp_path):
    text = pd.DataFrame({"id": ["a", "b"], "label": [0, 1]})
    path = tmp_path / "bank.csv"
    bank = text.assign(experiment="e2a", k=0, seed=-1, split="test", score=[0.3, 0.4])
    bank.iloc[::-1].to_csv(path, index=False)
    assert match_bank(text, path, "clip_bank").clip_bank.tolist() == [0.3, 0.4]
    bank.assign(label=0).to_csv(path, index=False)
    with pytest.raises(ValueError, match="differ"):
        match_bank(text, path, "clip_bank")
