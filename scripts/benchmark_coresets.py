"""Measure batch-one scoring costs in a fresh process per device and bank size.

    python scripts/benchmark_coresets.py --categories toothbrush bottle --devices cpu mps

One greedy traversal per development category. Each CPU/GPU pair uses exactly
the same vectors. The process RSS peak includes model loading and inference,
excluding reference fitting. On MPS, device memory is an instantaneous reading.
Timing includes image and mask loading and synchronized map postprocessing.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import tempfile
from pathlib import Path

import pandas as pd

from visionguard.config import load_config, load_split

RATIOS = (0.01, 0.10, 0.25)


def measure(args, cfg):
    import torch

    from visionguard.banks import reference_pool
    from visionguard.experiment import (
        efficiency_columns,
        evaluate,
        reset_device_peak,
        run_metadata,
        scores_frame,
        upsert_rows,
    )
    from visionguard.features import FeatureExtractor
    from visionguard.patchcore import PatchCore

    torch.manual_seed(0)
    device = args.devices[0]
    category = args.categories[0]
    cal = cfg["calibration"]
    root = args.root or cfg["data"]["root"]
    reference, _, test = reference_pool(root, category, cal["fraction"], cal["seed"])
    model = PatchCore(FeatureExtractor(args.backbone), device=device, **cfg["patchcore"])
    if args.prepare:
        patches = model.embed_samples(reference)
        largest = model.subsample(patches, max(RATIOS))
        for ratio in RATIOS:
            n = max(1, round(ratio * len(patches)))
            torch.save(largest[:n].clone(), args.prepare / f"{ratio}.pt")
        return
    model.batch_size = 1
    model.set_memory_bank(torch.load(args.bank, map_location="cpu", weights_only=True))
    model.predict(test[:3])
    reset_device_peak(model.device)
    pred = model.predict(test)
    costs = efficiency_columns(model, pred)
    metrics = evaluate(pred.labels, pred.scores, pred.scores_max, pred.masks, pred.maps)
    row = {
        "backbone": args.backbone,
        "category": category,
        "backend": device,
        "ratio": float(args.bank.stem),
        "bank_patches": len(model.memory_bank),
        "bank_mb": round(model.memory_bank_mb, 2),
        "n_test": len(test),
        "latency_ms": round(pred.seconds_per_image * 1000, 3),
        "threads": torch.get_num_threads(),
        **costs,
        **metrics,
        **run_metadata(device),
    }
    stem = f"{args.backbone}_{category}_{device}_{args.bank.stem}"
    scores_frame(pred, "test").to_csv(args.out / f"{stem}.csv", index=False)
    upsert_rows(args.out / "metrics.csv", [row], ["backbone", "category", "backend", "ratio"])
    print(stem, row["latency_ms"], "ms", round(row["image_auroc"], 4), flush=True)


def plot(out):
    import matplotlib.pyplot as plt

    frame = pd.read_csv(out / "metrics.csv")
    for backbone, group in frame.groupby("backbone"):
        fig, ax = plt.subplots(figsize=(8, 5))
        for (cat, backend), measurements in group.groupby(["category", "backend"]):
            d = measurements.sort_values("ratio")
            ax.plot(d.latency_ms, d.image_auroc, "o-", label=f"{cat} · {backend}")
            for row in d.itertuples():
                ax.annotate(
                    f"{row.ratio:.0%}",
                    (row.latency_ms, row.image_auroc),
                    xytext=(3, 6),
                    textcoords="offset points",
                    fontsize=8,
                )
        ax.set(
            xlabel="Time per image (ms), batch size 1",
            ylabel="Image AUROC",
            title=f"Coreset size and scoring cost  /  {backbone}",
        )
        ax.grid(alpha=0.2)
        ax.margins(0.12, 0.2)
        ax.legend()
        fig.tight_layout()
        fig.savefig(out / f"{backbone}.png", dpi=150)
        plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=Path("results/efficiency"))
    p.add_argument("--categories", nargs="+", default=["toothbrush"])
    p.add_argument("--devices", nargs="+", default=["cpu", "auto"])
    p.add_argument("--backbone", choices=["wrn50", "toy"], default="wrn50")
    p.add_argument("--root")
    p.add_argument("--bank", type=Path, help=argparse.SUPPRESS)
    p.add_argument("--prepare", type=Path, help=argparse.SUPPRESS)
    args = p.parse_args()
    cfg = load_config("configs/e1.yaml")
    if not set(args.categories) <= set(load_split(cfg["data"]["split"]).dev):
        p.error("Use development categories only")
    if args.prepare or args.bank:
        measure(args, cfg)
        return
    args.out.mkdir(exist_ok=True, parents=True)
    devices = args.devices
    if "auto" in devices:
        from visionguard.features import pick_device

        devices = list(dict.fromkeys(str(pick_device(d)) for d in devices))
    for category in args.categories:
        cmd = [
            sys.executable,
            __file__,
            "--categories",
            category,
            "--out",
            str(args.out),
            "--backbone",
            args.backbone,
        ]
        if args.root:
            cmd.extend(["--root", args.root])
        with tempfile.TemporaryDirectory() as tmp:
            subprocess.run([*cmd, "--devices", devices[-1], "--prepare", tmp], check=True)
            for ratio in RATIOS:
                for device in devices:
                    subprocess.run(
                        [*cmd, "--devices", device, "--bank", f"{tmp}/{ratio}.pt"], check=True
                    )
        plot(args.out)


if __name__ == "__main__":
    main()
