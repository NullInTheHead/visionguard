"""Attribute CPU operator cost using only the six toothbrush calibration images.

This is an instrumented diagnostic. Do not compare trace time to unprofiled
latency. Run after scripts/export_onnx.py using the original E1 graph.
"""

from __future__ import annotations

import argparse
import csv
import json
import tempfile
from collections import Counter
from pathlib import Path

import numpy as np

from visionguard.data import Preprocess, load_image


def summarize_trace(events, bank_size):
    totals = Counter()
    for event in events:
        if event.get("cat") != "Node" or not event["name"].endswith("_kernel_time"):
            continue
        info = event["args"]
        op = info["op_name"]
        group = "other"
        if op in {"FusedConv", "Conv"}:
            group = "convolution"
        elif op in {"MatMul", "FusedMatMul", "Gemm"}:
            output = next(iter(info["output_type_shape"][0].values()))
            if output == [784, 1024]:
                group = "channel_pooling"
            elif output in ([784, bank_size], [1, bank_size]):
                group = "bank_products"
        totals[group] += event["dur"]
    if not totals or not totals["convolution"]:
        raise ValueError("Cannot identify convolution costs in this ONNX Runtime trace")
    return {key: round(value / sum(totals.values()), 6) for key, value in sorted(totals.items())}


def profile(graph, root):
    import onnxruntime as ort

    with open("results/e1/scores/wrn50_toothbrush.csv") as f:
        ids = [r["id"] for r in csv.DictReader(f) if r["split"] == "calibration"]
    if len(ids) != 6 or not all(i.startswith("toothbrush/train/good/") for i in ids):
        raise ValueError("Expected the six normal calibration images only")
    crops = [
        np.ascontiguousarray(Preprocess().image(load_image(root / (i + ".png")))[None]) for i in ids
    ]
    meta = json.loads(graph.with_suffix(".json").read_text())
    with tempfile.TemporaryDirectory() as tmp:
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 1
        opts.inter_op_num_threads = 1
        opts.enable_profiling = True
        opts.profile_file_prefix = str(Path(tmp) / "operator_trace")
        opts.add_session_config_entry("session.intra_op.allow_spinning", "0")
        session = ort.InferenceSession(
            str(graph), sess_options=opts, providers=["CPUExecutionProvider"]
        )
        for crop in crops:
            session.run(None, {"image": crop})
        events = json.loads(Path(session.end_profiling()).read_text())
    return {
        "calibration_ids": ids,
        "graph_bytes": graph.stat().st_size,
        "threads": 1,
        "onnxruntime": ort.__version__,
        "kernel_time_share": summarize_trace(events, meta["bank_patches"]),
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--graph", type=Path, default=Path("outputs/onnx/toothbrush.onnx"))
    p.add_argument("--root", type=Path, default=Path("data/mvtec_anomaly_detection"))
    args = p.parse_args()
    print(json.dumps(profile(args.graph, args.root), indent=2))
