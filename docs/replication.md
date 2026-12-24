# Checking the acquisition study

A clean GitHub checkout of [340ac97](https://github.com/NullInTheHead/visionguard/commit/340ac97) was tested on 24 December 2026 with the original MVTec AD files, existing model weights and the local Python environment. The experiment output folders were empty. These commands bypassed the saved feature banks. On this Apple M3 the automatic device choice was MPS.

| Fresh inference | Conditions | Scored test queries | Disagreements at saved precision |
|---|---:|---:|---:|
| E1 · WideResNet-50 on toothbrush | 1 | 42 | 0 |
| E2b · WideResNet-50 on carpet, four bank sizes and five draws | 20 | 2,340 | 0 |
| E3 and E3b · all four models on toothbrush, brightness and blur at severity three | 128 | 5,376 | 0 |

The five measures were image AUROC, maximum-score image AUROC, pixel AUROC, AU-PRO and FPR at 95% recall. Comparisons use the recorded decimal precision. Each query appears repeatedly across conditions. This is a 149-condition replication sample. Repeating every feature extraction, timing run and diagnostic would require a longer experiment.

## Repeat the image runs

From a fresh checkout, install the model dependencies from the README. Set ROOT to the extracted MVTec AD directory. Use a new directory for the rerun to avoid the resume logic in E3. The comparison script was added after the experiment.

```bash
out=$(mktemp -d)
python scripts/run_e1.py --root "$ROOT" --categories toothbrush --batch-size 4 \
    --no-heatmaps --out "$out/e1"
python scripts/run_e2.py --root "$ROOT" --categories carpet --batch-size 4 \
    --skip-zero-shot --no-cache --out "$out/e2"
for model in wrn50 dinov2 clip vit_sup; do
    opts=(--batch-size 4)
    if [ "$model" != wrn50 ]; then
        opts=(--batch-size 2 --selection results/vit_sweep/selection.csv)
    fi
    python scripts/run_e3.py --backbone "$model" "${opts[@]}" --root "$ROOT" \
        --categories toothbrush --corruptions brightness blur --severities 3 \
        --recovery --out "$out/e3"
done
python scripts/check_replication.py "$out"
```

## Verify all stored image scores

The offline checks below use 70,060 E2 and 379,500 E3 per-image rows across 620 and 3,300 conditions respectively. They require no GPU or dataset. The audit independently recomputes image AUROC from positive-negative score orderings, checks both score variants and verifies the frozen E3 decisions. It also checks that E3b uses nested draws, excludes calibration images and uses the same references across models. Pixel-level verification requires the original masks and new anomaly maps.

```bash
python scripts/audit_shift.py
python scripts/shift_report.py --check
python scripts/make_tables.py --check
```

## Independent CLIP rerun

A fresh checkout of [a0e125e](https://github.com/NullInTheHead/visionguard/commit/a0e125e)
on 24 December 2026 used a new Python 3.13 environment, the original images
and the cached, revision-pinned CLIP weights. The run used **one CPU thread**
instead of two, still in batches of four. It recomputed all image and prompt
embeddings. We reused the E2a scores for the comparison.

All 565 image rows matched exactly. The maximum absolute difference was zero
for both cosine similarities and their difference. The scores CSV was byte
identical. The AUROC and paired-interval tables also matched. This establishes
repeatability on the same Apple M3. Other runtimes may change low-order bits.
The checker allows 0.00001 absolute error in the cosines and text scores and
requires exact agreement in the summary table.

From a fresh checkout, activate a new virtual environment and point ROOT at
the MVTec AD directory. The macOS constraints capture the tested package
versions. The comparison command was added after the rerun.

```bash
pip install -c constraints-macos.txt -e ".[models,clip-text,export]"
python -m pip check
out=$(mktemp -d)
python scripts/run_clip_text.py --threads 1 --root "$ROOT" --out "$out/clip_text"
python scripts/run_clip_text.py --check --out "$out/clip_text"
python scripts/check_replication.py "$out" --jobs clip_text
```
