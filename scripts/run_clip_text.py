"""E2d. Run the frozen zero-shot CLIP baseline or audit committed scores with --check."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

from visionguard.clip_text import compare, match_bank, normalize, prompts, prototype
from visionguard.config import load_config, load_split
from visionguard.data import by_split, index_category, load_image
from visionguard.experiment import git_commit


def infer(config, categories, root, batch_size, threads):
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    import torch
    import transformers
    from transformers import CLIPImageProcessor, CLIPModel, CLIPTokenizerFast

    torch.set_num_threads(threads)
    torch.set_num_interop_threads(1)
    source = config["model"]
    revision = config["revision"]
    tokenizer = CLIPTokenizerFast.from_pretrained(source, revision=revision)
    processor = CLIPImageProcessor.from_pretrained(source, revision=revision)
    model = CLIPModel.from_pretrained(source, revision=revision).eval()
    frames = []
    with torch.inference_mode():
        for category in categories:
            vectors = {}
            for state in ("normal", "anomalous"):
                phrases = prompts(config, category, state)
                tokens = tokenizer(phrases, padding=True, return_tensors="pt")
                features = model.get_text_features(**tokens)
                vectors[state] = prototype(features.numpy())
            samples = by_split(index_category(root, category), "test")
            rows = []
            for start in range(0, len(samples), batch_size):
                batch = samples[start : start + batch_size]
                inputs = processor(images=[load_image(s.path) for s in batch], return_tensors="pt")
                features = normalize(model.get_image_features(**inputs).numpy())
                normal = features @ vectors["normal"]
                anomalous = features @ vectors["anomalous"]
                for s, n, a in zip(batch, normal, anomalous, strict=True):
                    rows.append(
                        {
                            "category": category,
                            "id": s.id,
                            "label": s.label,
                            "normal_cos": float(n),
                            "anomalous_cos": float(a),
                            "text": float(a) - float(n),
                        }
                    )
            frames.append(pd.DataFrame(rows))
            print(category, len(rows), "images", flush=True)
    return pd.concat(frames, ignore_index=True), {
        "model": source,
        "revision": revision,
        "git_commit": git_commit(),
        "device": "cpu",
        "batch_size": batch_size,
        "threads": torch.get_num_threads(),
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "numpy": np.__version__,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", default="data/mvtec_anomaly_detection")
    parser.add_argument("--threads", type=int, default=2, help="CPU inference threads")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--out", type=Path, default=Path("results/clip_text"))
    parser.add_argument("--check", action="store_true", help="No model weights or images required")
    args = parser.parse_args(argv)
    if args.threads < 1 or args.batch_size < 1:
        parser.error("Thread count and batch size must both be positive")
    config = load_config("configs/clip_text.yaml")
    categories = load_split(config["split"]).held_out
    if set(categories) != set(config["products"]):
        raise ValueError("Prompt nouns must match the five held-out products")
    path = args.out / "scores.csv"
    if args.check:
        saved = pd.read_csv(path)
        scores = saved.drop(columns=["clip_bank", "wrn50_bank"])
        np.testing.assert_allclose(
            scores.text, scores.anomalous_cos - scores.normal_cos, atol=1e-12
        )
    else:
        scores, meta = infer(config, categories, args.root, args.batch_size, args.threads)
    joined = []
    for category in categories:
        d = scores[scores.category == category]
        for key in ("clip", "wrn50"):
            d = match_bank(d, Path(f"results/e2/scores/{key}_{category}.csv"), f"{key}_bank")
        joined.append(d)
    table = pd.concat(joined, ignore_index=True)
    summary = compare(table, categories, **config["bootstrap"])
    print(summary.round(5).to_string(index=False))
    if args.check:
        pd.testing.assert_frame_equal(saved, table, atol=1e-12, rtol=0)
        pd.testing.assert_frame_equal(
            pd.read_csv(args.out / "metrics.csv"), summary, atol=1e-12, rtol=0
        )
    else:
        args.out.mkdir(exist_ok=True, parents=True)
        table.to_csv(path, index=False)
        summary.to_csv(args.out / "metrics.csv", index=False)
        (args.out / "run.json").write_text(json.dumps(meta, indent=2) + "\n")


if __name__ == "__main__":
    main()
