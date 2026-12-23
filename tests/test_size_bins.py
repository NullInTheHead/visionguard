import numpy as np

from visionguard.size_bins import by_size


def test_boundaries_and_cropped_out_defect():
    ids = ["good1", "good2", "a", "b", "c", "d"]
    labels = [0, 0, 1, 1, 1, 1]
    scores = [0.2, 0.4, 0.1, 0.3, 0.45, 0.7]
    areas = {"a": 0.0002, "b": 0.00128, "c": 0.01, "d": 0.05}
    masks = np.zeros((6, 3, 3), dtype=bool)
    masks[3:, 1, 1] = True
    rows = by_size(ids, labels, scores, areas, masks, masks.astype(float))
    assert [r["size"] for r in rows] == ["tiny", "small", "medium", "large"]
    assert [r["image_auroc"] for r in rows] == [0, 0.5, 1, 1]
    assert [r["au_pro"] for r in rows] == [None, 1, 1, 1]
    assert all(r["n_normal"] == 2 and r["n_defects"] == 1 for r in rows)
