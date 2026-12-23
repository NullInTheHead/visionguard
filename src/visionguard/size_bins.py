"""Stratified E1 metrics using original mask areas, before resizing or cropping."""

from __future__ import annotations

import numpy as np

from .metrics import image_auroc, pixel_metrics


def by_size(ids, labels, scores, areas, masks=None, maps=None):
    """Compare each nonempty size bin with all normal test images of that category.

    A bin may have no remaining positive pixels after centre cropping. Image AUROC
    is still defined in that case. Leave AU-PRO missing and report the mask count.
    """
    if (masks is None) != (maps is None):
        raise ValueError("Provide masks and maps together")
    positive = np.asarray(labels, dtype=bool)
    scores = np.asarray(scores)
    fractions = np.array([areas[i] if y else 0.0 for i, y in zip(ids, positive, strict=True)])
    assignment = np.searchsorted([0.00128, 0.01, 0.05], fractions, side="right")
    rows = []
    for idx, name in enumerate(("tiny", "small", "medium", "large")):
        hit = positive & (assignment == idx)
        if not hit.any():
            continue
        keep = ~positive | hit
        row = {
            "size": name,
            "n_defects": int(hit.sum()),
            "n_normal": int((~positive).sum()),
            "image_auroc": image_auroc(positive[keep], scores[keep]),
        }
        if masks is not None:
            m = masks[keep]
            row["visible_masks"] = int(m.any(axis=(1, 2)).sum())
            row["au_pro"] = pixel_metrics(m, maps[keep])[1] if m.any() else None
        rows.append(row)
    return rows
