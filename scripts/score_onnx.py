"""Score one toothbrush image using the exported graph. No PyTorch required."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from visionguard.data import Preprocess, load_image


def score(graph: Path, image: Path):
    import onnxruntime as ort

    meta = json.loads(graph.with_suffix(".json").read_text())
    if meta["product"] != "toothbrush" or meta["graph_bytes"] != graph.stat().st_size:
        raise ValueError("Use the graph and metadata from the same toothbrush export")
    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    options.inter_op_num_threads = 1
    session = ort.InferenceSession(
        str(graph), sess_options=options, providers=["CPUExecutionProvider"]
    )
    crop = Preprocess(resize=256, crop=224).image(load_image(image))
    value, amap = session.run(["score", "anomaly_map"], {"image": np.ascontiguousarray(crop[None])})
    threshold = meta["threshold"]
    return {
        "product": meta["product"],
        "score": float(value[0]),
        "threshold": threshold,
        "flagged": bool(value[0] >= threshold),
    }, amap[0]


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("image", type=Path)
    p.add_argument("--graph", type=Path, default=Path("outputs/onnx/toothbrush.onnx"))
    p.add_argument("--map", type=Path, help="Save the 224 × 224 anomaly map as a NumPy array")
    args = p.parse_args()
    result, heatmap = score(args.graph, args.image)
    if args.map:
        args.map.parent.mkdir(parents=True, exist_ok=True)
        np.save(args.map, heatmap)
    print(json.dumps(result, indent=2))
