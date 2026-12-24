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

## Fresh inference on held-out products

We used [aca9adc](https://github.com/NullInTheHead/visionguard/commit/aca9adc)
in an independent GitHub checkout and the new Python environment above.
These runs read the original MVTec AD files and cached pretrained weights.
The memory banks were rebuilt from the normal training images. E3 used a
separate fit with an explicit dataset root to bypass saved E2 banks. All
runs used Apple M3 MPS. The DINOv2 process restarted after carpet,
keeping that completed row and running only the four missing products.
In E1 each product has its own references, as in
the published study. These checks do not test zero-shot transfer.

| Fresh run | Conditions | Test queries | Changed score rows | Changed metric values |
|---|---:|---:|---:|---:|
| E1 · WRN-50 · all five held-out products | 5 | 565 | 0 | 0 |
| E1 · DINOv2 · all five held-out products | 5 | 565 | 0 | 0 |
| E1 · CLIP · all five held-out products | 5 | 565 | 0 | 0 |
| E1 · Supervised ViT · all five held-out products | 5 | 565 | 0 | 0 |
| E3 · WRN-50 · grid, all five shifts at severity 3 | 5 | 390 | 0 | 0 |

All 25 conditions reproduced exactly at saved precision, across 2,650 test
queries, 5,300 score values and 125 aggregate metric values. Together with
the initial 149 conditions, this brings the E1–E3 replication sample to
**174 conditions and 10,408 test queries**. The separate CLIP text rerun
above is outside those counts.

The [condition-level differences](../results/replication/held_out.csv)
compare IDs, labels and defect types before checking each image score and
the unweighted maximum patch score. The five aggregate metrics are checked
at published CSV precision. Differences in raw pixel maps and timings are
outside this check. A product shown under multiple shifts contributes
repeated queries on the same test images.

Run in a fresh directory with the environment from the CLIP rerun. The
detailed score comparison option was added after the inference checkout.
The grid condition always uses clean references with no recovery images.

```bash
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 VECLIB_MAXIMUM_THREADS=2
out=$(mktemp -d)
python scripts/run_e1.py --root "$ROOT" --device mps --backbone wrn50 \
    --categories held_out --allow-held-out --batch-size 4 --no-heatmaps --out "$out/e1"
for model in dinov2 clip vit_sup; do
    python scripts/run_e1.py --root "$ROOT" --device mps --backbone "$model" \
        --selection results/vit_sweep/selection.csv --categories held_out \
        --allow-held-out --batch-size 2 --no-heatmaps --out "$out/e1"
done
python scripts/run_e3.py --root "$ROOT" --device mps --categories grid \
    --allow-held-out --severities 3 --batch-size 4 --out "$out/e3"
python scripts/check_replication.py "$out" --jobs e1 e3 --score-report "$out/held_out.csv"
```
