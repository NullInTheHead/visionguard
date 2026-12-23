"""Run acquisition shift on a fixed bank, with optional few-shot recovery.

    python scripts/run_e3.py --categories bottle --corruptions brightness blur
    python scripts/run_e3.py --allow-held-out --recovery

Each completed cell writes per-image scores before its metrics row. Rerun the
same command to resume. Use a new output directory if changing the config or dataset.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from visionguard.banks import category_coreset, embed_references, few_shot_draws, reference_pool
from visionguard.config import load_config, load_split, resolve_categories
from visionguard.corruptions import LEVELS, Corruption
from visionguard.data import MVTecDataset
from visionguard.experiment import (
    efficiency_columns,
    evaluate,
    reset_device_peak,
    run_metadata,
    scores_frame,
    upsert_rows,
)
from visionguard.features import BACKBONES, FeatureExtractor, pick_device, selected_spec
from visionguard.patchcore import PatchCore

KEY = ["backbone", "category", "corruption", "severity", "k", "seed"]


class ShiftedDataset(MVTecDataset):
    def __init__(self, samples, preprocess, shift, crops=None):
        super().__init__(samples, preprocess)
        self.shift = shift
        self.crops = crops

    def __getitem__(self, idx):
        sample = self.samples[idx]
        if self.crops is None or sample not in self.crops:
            item = super().__getitem__(idx)
            if self.crops is not None:
                # Preprocess starts with 8-bit RGB. Keep one compact clean copy
                # per sample, never the output of a particular corruption.
                rgb = np.rint(item["image"] * 255).astype(np.uint8)
                self.crops[sample] = {**item, "image": rgb}
        else:
            item = self.crops[sample].copy()
            item["image"] = item["image"].astype(np.float32) / 255.0
        item["image"] = self.shift(item["image"], item["id"])
        return item


class ShiftedScorer(PatchCore):
    shift = None
    crops = None

    def _loader(self, samples):
        if self.shift is None:
            return super()._loader(samples)
        return DataLoader(
            ShiftedDataset(samples, self.extractor.preprocess, self.shift, self.crops),
            batch_size=self.batch_size,
            num_workers=self.num_workers,
        )


def score_path(out, key):
    return out / "scores" / ("_".join(map(str, key)) + ".csv")


def record(out, key, model, pred, meta, threshold=None, references=()):
    metrics = evaluate(pred.labels, pred.scores, pred.scores_max, pred.masks, pred.maps)
    if threshold is not None:
        flag = pred.scores >= threshold
        metrics.update(
            threshold=threshold,
            recall=flag[pred.labels == 1].mean(),
            fpr=flag[pred.labels == 0].mean(),
        )
    row = {
        **dict(zip(KEY, key, strict=True)),
        "experiment": "e3b" if references else "e3",
        "n_test": len(pred.ids),
        "reference_ids": ";".join(s.id for s in references),
        "bank_patches": len(model.memory_bank),
        "bank_mb": round(model.memory_bank_mb, 2),
        **{k: round(v, 6) for k, v in metrics.items()},
        **efficiency_columns(model, pred),
        **meta,
    }
    scores_frame(pred, "test").to_csv(score_path(out, key), index=False)
    upsert_rows(out / "metrics.csv", [row], KEY)
    print(*key, f"AUROC {metrics['image_auroc']:.4f}", flush=True)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", default="configs/e3.yaml")
    p.add_argument("--root")
    p.add_argument("--out", type=Path)
    p.add_argument("--selection", help="Frozen layer sweep CSV for ViT evaluation")
    p.add_argument("--backbone", choices=BACKBONES)
    p.add_argument("--device")
    p.add_argument("--categories", nargs="+")
    p.add_argument("--allow-held-out", action="store_true")
    p.add_argument("--corruptions", choices=LEVELS, nargs="+")
    p.add_argument("--severities", type=int, nargs="+", choices=range(1, 6))
    p.add_argument("--recovery", action="store_true")
    p.add_argument("--batch-size", type=int)
    args = p.parse_args(argv)
    cfg = load_config(args.config)
    split = load_split(cfg["data"]["split"])
    categories = resolve_categories(args.categories or cfg["categories"], split)
    if set(categories).intersection(split.held_out) and not args.allow_held_out:
        p.error("Use --allow-held-out only with frozen settings.")
    root = args.root or cfg["data"]["root"]
    out = args.out or Path(cfg["output"])
    name = args.backbone or cfg["backbone"]
    opts = cfg["patchcore"]
    if args.batch_size:
        opts["batch_size"] = args.batch_size
    cal = cfg["calibration"]
    rec = cfg["recovery"]
    (out / "scores").mkdir(parents=True, exist_ok=True)
    device = pick_device(args.device or cfg["device"])
    model = ShiftedScorer(
        FeatureExtractor(selected_spec(name, args.selection)), device=device, **opts
    )
    done = set()
    if (out / "metrics.csv").exists():
        rows = pd.read_csv(out / "metrics.csv")
        done = {
            key
            for key in rows[KEY].itertuples(index=False, name=None)
            if score_path(out, key).exists()
        }
    meta = {
        **run_metadata(str(device)),
        "config": args.config,
        "batch_size": model.batch_size,
        "layers": "/".join(map(str, model.extractor.spec.layers)),
    }

    for category in categories:
        tasks = []
        for kind in args.corruptions or cfg["corruptions"]:
            for level in args.severities or cfg["severities"]:
                key = (name, category, kind, level)
                runs = [(0, -1)]
                if args.recovery and kind in rec["corruptions"] and level == rec["severity"]:
                    runs.extend((k, s) for k in rec["ks"] for s in cfg["few_shot"]["seeds"])
                pending = [pair for pair in runs if (*key, *pair) not in done]
                if pending:
                    tasks.append((key, pending))
        if not tasks:
            continue
        torch.manual_seed(0)
        meta["role"] = "held_out" if category in split.held_out else "dev"
        reference, calibration, test = reference_pool(root, category, cal["fraction"], cal["seed"])
        model.shift = None
        # E2 and E3 share the clean split, embeddings and coreset settings.
        # Keep the selected ViT block pair in the key, exactly as in run_e2.
        cache = None
        if not args.root and args.config == "configs/e3.yaml":
            if name == "wrn50":
                cache = Path("cache/banks")
            elif args.selection:
                layers = "_".join(map(str, model.extractor.spec.layers))
                cache = Path("cache/banks") / f"layers_{layers}"
        model.crops = {} if model.num_workers == 0 else None
        meta["crop_cache"] = model.crops is not None
        bank = category_coreset(
            model, name, root, category, opts["coreset_ratio"], cal["fraction"], cal["seed"], cache
        )
        model.set_memory_bank(bank)
        clean_bank = model.memory_bank
        threshold = (1 + cal["margin"]) * float(model.predict(calibration).scores.max())
        for key, pending in tasks:
            model.shift = Corruption(key[2], key[3])
            reset_device_peak(device)
            # Plain shifts share one bank. Restore it after an augmented draw.
            if model.memory_bank is not clean_bank:
                model.memory_bank = clean_bank
            if pending == [(0, -1)]:
                record(out, (*key, 0, -1), model, model.predict(test), meta, threshold)
                continue
            # E3b draws come exclusively from the normal reference pool.
            draws = few_shot_draws(reference, rec["ks"], cfg["few_shot"]["seeds"])
            shifted = embed_references(
                model, [s for pair in pending if pair in draws for s in draws[pair]]
            )
            data = model.embed_for_scoring(test)
            for pair in pending:
                samples = draws.get(pair, [])
                if samples:
                    model.set_memory_bank(torch.cat([bank, *(shifted[s.id] for s in samples)]))
                record(
                    out,
                    (*key, *pair),
                    model,
                    model.score_embedded(data),
                    meta,
                    None if samples else threshold,
                    samples,
                )
            del shifted, data
        model.memory_bank = None
        model.crops = None
        del bank, clean_bank


if __name__ == "__main__":
    main()
