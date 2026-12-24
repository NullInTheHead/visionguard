"""Fit the toothbrush E1 bank, export its image scorer and compare both CPU paths.

    python scripts/export_onnx.py
    python scripts/export_onnx.py --check   # audit the recorded measurements offline

The model under outputs/ is local. Each report contains per-image scores,
maximum map error, raw timing samples and the fitted threshold.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import time
from pathlib import Path

import numpy as np
import pandas as pd

from visionguard.config import load_config
from visionguard.data import load_image
from visionguard.experiment import git_commit
from visionguard.metrics import image_auroc

CATEGORY = "toothbrush"
TOLERANCE = 0.001
PASSES = 3
THREADS = 2


def summarize(parity, timings, threshold):
    if not np.isfinite(threshold) or len(parity) == 0 or not parity.id.is_unique:
        raise ValueError("Invalid threshold or duplicate or missing test images")
    a, b = parity.native_score, parity.onnx_score
    score_error = float((a - b).abs().max())
    map_error = float(parity.max_map_error.max())
    changed = int(((a >= threshold) != (b >= threshold)).sum())
    if not np.isfinite(parity[["native_score", "onnx_score", "max_map_error"]]).all().all():
        raise ValueError("Nonfinite parity measurement")
    if changed or (parity.max_map_error < 0).any() or max(score_error, map_error) > TOLERANCE:
        raise ValueError(f"Parity failed: {changed} changed, errors {score_error}, {map_error}")
    expected = {(i, s) for i in range(PASSES) for s in parity.id}
    if set(zip(timings.repeat, timings.id, strict=True)) != expected or len(timings) != len(
        expected
    ):
        raise ValueError("Expected three full timing passes")
    stats = {
        "test_images": len(parity),
        "passes": PASSES,
        "max_score_error": score_error,
        "max_map_error": map_error,
        "changed_decisions": changed,
    }
    for name, scores in [("native", a), ("onnx", b)]:
        ms = timings[name + "_ms"]
        if not np.isfinite(ms).all() or (ms <= 0).any():
            raise ValueError("Timings must be positive and finite")
        stats[name] = {
            "image_auroc": float(image_auroc(parity.label, scores)),
            "median_ms": float(np.median(ms)),
            "p95_ms": float(np.percentile(ms, 95)),
        }
    return stats


def summarize_all(parity, timings, threshold):
    stats = summarize(parity, timings, threshold)
    if "compact_score" in parity:
        extra = summarize(
            parity.assign(onnx_score=parity.compact_score, max_map_error=parity.compact_map_error),
            timings.assign(onnx_ms=timings.compact_ms),
            threshold,
        )
        stats["compact"] = {
            **extra["onnx"],
            **{
                key: extra[key] for key in ("max_score_error", "max_map_error", "changed_decisions")
            },
        }
    return stats


def benchmark(model, session, tests, compact=None):
    import torch

    from visionguard.onnx_scorer import native

    arrays = [
        np.ascontiguousarray(model.extractor.preprocess.image(load_image(s.path))[None])
        for s in tests
    ]
    tensors = [torch.from_numpy(a) for a in arrays]
    backends = {
        "native": lambda i: native(model, tensors[i]),
        "onnx": lambda i: session.run(None, {"image": arrays[i]}),
    }
    if compact is not None:
        backends["compact"] = lambda i: compact.run(None, {"image": arrays[i]})
    for call in backends.values():
        for i in range(3):
            call(i)
    parity = []
    timings = []
    for repeat in range(PASSES):
        for i, s in enumerate(tests):
            values = {}
            timing = {"id": s.id, "repeat": repeat}
            order = list(backends)
            if compact is not None:
                # Rotate positions so each backend runs first once per image.
                shift = (repeat + i) % len(order)
                order = order[shift:] + order[:shift]
            elif (repeat + i) % 2:
                order.reverse()
            for name in order:
                start = time.perf_counter_ns()
                values[name] = backends[name](i)
                timing[name + "_ms"] = (time.perf_counter_ns() - start) / 1e6
            timings.append(timing)
            a, m = values.pop("native")
            if repeat == 0:
                parity.append({"id": s.id, "label": s.label, "native_score": float(a[0])})
            row = parity[i]
            if float(a[0]) != row["native_score"]:
                raise ValueError("Native scores changed across identical CPU passes")
            for name, (b, n) in values.items():
                if a.shape != b.shape or m.shape != n.shape:
                    raise ValueError("ONNX output shape mismatch")
                err = float(np.max(np.abs(m - n)))
                if not np.isfinite(err):
                    raise ValueError("Nonfinite map error")
                field = name + "_score"
                if repeat and row[field] != float(b[0]):
                    raise ValueError("ONNX scores changed across identical CPU passes")
                row[field] = float(b[0])
                key = "max_map_error" if name == "onnx" else "compact_map_error"
                row[key] = max(row.get(key, 0.0), err)
        print("Completed timing pass", repeat + 1, flush=True)
    return pd.DataFrame(parity), pd.DataFrame(timings)


def run(root, graph, out, *, compare_pooling=False):
    import onnx
    import onnxruntime
    import timm
    import torch

    from visionguard.banks import reference_pool
    from visionguard.features import FeatureExtractor
    from visionguard.onnx_scorer import cpu_session, export
    from visionguard.patchcore import PatchCore

    torch.set_num_threads(THREADS)
    torch.set_num_interop_threads(1)
    torch.manual_seed(0)
    cfg = load_config("configs/e1.yaml")
    config = cfg["calibration"]
    reference, calibration, tests = reference_pool(
        root, CATEGORY, config["fraction"], config["seed"]
    )
    detector = PatchCore(
        FeatureExtractor("wrn50"), device="cpu", **{**cfg["patchcore"], "batch_size": 1}
    )
    detector.fit(reference)
    threshold = float(detector.predict(calibration).scores.max()) * (1 + config["margin"])
    crop = detector.extractor.preprocess.image(load_image(calibration[0].path))
    print("Fitted bank", tuple(detector.memory_bank.shape), "threshold", threshold, flush=True)
    export(detector, torch.from_numpy(np.ascontiguousarray(crop[None])), graph)
    compact = None
    if compare_pooling:
        second = graph.with_name(graph.stem + "_compact.onnx")
        export(detector, torch.from_numpy(np.ascontiguousarray(crop[None])), second, compact=True)
        compact = cpu_session(second, THREADS)
    session = cpu_session(graph, THREADS)
    parity, timings = benchmark(detector, session, tests, compact)
    stats = summarize_all(parity, timings, threshold)
    run_info = {
        "git_commit": git_commit(),
        "product": CATEGORY,
        "backbone": "wrn50",
        "references": len(reference),
        "calibration_images": len(calibration),
        "threshold": threshold,
        "bank_patches": len(detector.memory_bank),
        "bank_mib": detector.memory_bank_mb,
        "graph_bytes": graph.stat().st_size,
        "opset": 18,
        "platform": platform.system() + " " + platform.machine(),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "timm": timm.__version__,
        "onnx": onnx.__version__,
        "onnxruntime": onnxruntime.__version__,
        "threads": THREADS,
        "warmups": 3,
        "max_abs_tolerance": TOLERANCE,
        "metrics": stats,
    }
    if compare_pooling:
        run_info["compact_graph_bytes"] = second.stat().st_size
        info = {**run_info, "graph_bytes": run_info["compact_graph_bytes"], "pooling": "compact"}
        second.with_suffix(".json").write_text(json.dumps(info, indent=2) + "\n")
    out.mkdir(exist_ok=True, parents=True)
    parity.to_csv(out / "parity.csv", index=False)
    timings.to_csv(out / "latency.csv", index=False)
    (out / "run.json").write_text(json.dumps(run_info, indent=2) + "\n")
    graph.with_suffix(".json").write_text(json.dumps(run_info, indent=2) + "\n")
    print(json.dumps(run_info, indent=2))


def check(out):
    info = json.loads((out / "run.json").read_text())
    parity = pd.read_csv(out / "parity.csv")
    reference = pd.read_csv("results/e1/scores/wrn50_toothbrush.csv")
    ids = reference[reference.split == "test"][["id", "label"]]
    pd.testing.assert_frame_equal(parity[["id", "label"]], ids.reset_index(drop=True))
    stats = summarize_all(parity, pd.read_csv(out / "latency.csv"), info["threshold"])
    if set(stats) != set(info["metrics"]):
        raise ValueError("Incomplete backend measurements")
    for key, value in stats.items():
        if isinstance(value, dict):
            for metric, num in value.items():
                np.testing.assert_allclose(num, info["metrics"][key][metric], rtol=0, atol=1e-12)
        else:
            np.testing.assert_allclose(value, info["metrics"][key], rtol=0, atol=1e-12)
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", default="data/mvtec_anomaly_detection")
    parser.add_argument("--out", type=Path, default=Path("results/onnx"))
    parser.add_argument("--graph", type=Path, default=Path("outputs/onnx/toothbrush.onnx"))
    parser.add_argument(
        "--compare-pooling",
        action="store_true",
        help="Also benchmark WRN channel pooling without dense projections",
    )
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    if args.check:
        check(args.out)
    else:
        os.environ.setdefault("OMP_NUM_THREADS", str(THREADS))
        if args.compare_pooling and args.out.resolve() == Path("results/onnx").resolve():
            parser.error("Select a separate --out directory for the three-way benchmark")
        run(args.root, args.graph, args.out, compare_pooling=args.compare_pooling)
