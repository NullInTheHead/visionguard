"""E2d prompt ensemble and paired, product-stratified image AUROC estimates."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .metrics import image_auroc


def prompts(config, category: str, state: str) -> list[str]:
    noun = config["products"][category]
    return [
        template.format(state=phrase.format(product=noun))
        for template in config["templates"]
        for phrase in config[state]
    ]


def normalize(vectors: np.ndarray) -> np.ndarray:
    lengths = np.linalg.norm(vectors, axis=-1, keepdims=True)
    if not np.isfinite(lengths).all() or (lengths == 0).any():
        raise ValueError("Expected finite, nonzero projected CLIP embeddings")
    return vectors / lengths


def prototype(features: np.ndarray) -> np.ndarray:
    return normalize(normalize(features).mean(axis=0))


def match_bank(text: pd.DataFrame, path: Path, column: str) -> pd.DataFrame:
    """Keep only E2a scores, requiring identical test IDs and labels in both runs."""
    bank = pd.read_csv(path)
    zero = bank[(bank.experiment == "e2a") & (bank.k == 0) & (bank.seed == -1)]
    if not (zero.split == "test").all():
        raise ValueError(f"Unexpected split in {path}")
    right = zero[["id", "label", "score"]].rename(columns={"score": column})
    joined = text.merge(right, on=["id", "label"], how="outer", validate="1:1", indicator=True)
    if joined.id.duplicated().any() or not (joined._merge == "both").all():
        raise ValueError(f"Image IDs or labels differ in {path}")
    return joined.drop(columns="_merge").sort_values("id").reset_index(drop=True)


def bootstrap_delta(labels, text, bank, draws, rng):
    """Resample positive and negative IDs in pairs across systems.

    AUROC equals the mean pairwise win rate, with half credit for ties.
    Subtract the two win matrices before resampling to preserve pairing.
    """
    labels = np.asarray(labels)
    if set(labels) != {0, 1}:
        raise ValueError("Each product needs positive and negative test images")

    def wins(x):
        x = np.asarray(x)
        delta = x[labels == 1, None] - x[None, labels == 0]
        return (delta > 0).astype(float) + 0.5 * (delta == 0)

    diff = wins(text) - wins(bank)
    n_pos, n_neg = diff.shape
    positive = rng.multinomial(n_pos, np.full(n_pos, 1 / n_pos), size=draws)
    negative = rng.multinomial(n_neg, np.full(n_neg, 1 / n_neg), size=draws)
    return ((positive @ diff) * negative).sum(axis=1) / (n_pos * n_neg)


def compare(scores, categories, *, seed, draws):
    """One row per product plus the equal-product mean and percentile interval."""
    if set(scores.category) != set(categories) or scores.id.duplicated().any():
        raise ValueError("Expected the frozen product set with unique image IDs")
    rng = np.random.default_rng(seed)
    rows = []
    samples = []
    systems = ["text", "clip_bank", "wrn50_bank"]
    for category in categories:
        d = scores[scores.category == category].sort_values("id")
        values = {key: image_auroc(d.label, d[key]) for key in systems}
        samples.append(bootstrap_delta(d.label, d.text, d.clip_bank, draws, rng))
        rows.append(dict(category=category, n_test=len(d), n_defects=int(d.label.sum()), **values))
    samples.append(np.mean(samples, axis=0))
    rows.append(
        dict(
            category="mean",
            n_test=len(scores),
            n_defects=int(scores.label.sum()),
            **{key: np.mean([r[key] for r in rows]) for key in systems},
        )
    )
    frame = pd.DataFrame(rows)
    frame["delta"] = frame.text - frame.clip_bank
    frame["low"], frame["high"] = np.quantile(samples, [0.025, 0.975], axis=1)
    return frame
