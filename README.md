# VisionGuard

Why does a detector with **0.975 image AUROC** catch only **54.6% of defective screws**? VisionGuard uses PatchCore to study the gap between ranking an anomaly and rejecting a part at a fixed threshold.

[**Try the inspector**](https://huggingface.co/spaces/NullInTheHead/visionguard) · [Two-page study](docs/technical-report.pdf) · [Portfolio case study](https://nullinthehead.github.io/DA-Portfolio/projects/visionguard/) · [Run locally](#local-inspection-bench)

[![ci](https://github.com/NullInTheHead/visionguard/actions/workflows/ci.yml/badge.svg)](https://github.com/NullInTheHead/visionguard/actions/workflows/ci.yml)

## Start with a missed defect

Choose **Show a miss** and move the threshold. Watch the missed defects and false alarms change across that product’s test set. The public inspector has 60 precomputed examples across 15 MVTec AD products. The local bench accepts new images.

| Question | Finding | Evidence |
|---|---|---|
| Will the threshold transfer? | On five held-out products, WideResNet-50 averaged **0.986 image AUROC** and **80% defect recall**. | [Protocol](docs/protocol.md) · [Failure examples](results/failures/examples.png) |
| What if the camera loses focus? | With strong blur, DINOv2 flagged every normal part at the clean threshold. Adding eight blurred normal references raised mean AUROC from **0.767 to 0.917** across 15 products. A new threshold needs separate calibration. | [Camera experiments](results/comparison/acquisition.md) |
| Can text stand in for a reference bank? | On 565 images, frozen CLIP text prompts averaged **0.795 AUROC**. A shared CLIP patch bank reached **0.633**. | [Prompt study](#zero-shot-inspection-with-product-names) |
| Can the scorer run outside PyTorch? | Both ONNX graphs preserved all 42 toothbrush decisions. The compact graph took 237 ms per image at the median, versus 81 ms for native PyTorch in the same trial. | [CPU comparison](#removing-redundant-channel-pooling) |

## How much was reproduced?

A clean-checkout sample covered **174 conditions and 10,408 test queries**, including all four backbones on every held-out product. Different conditions reuse images. A separate offline audit checked 449,560 saved predictions. Recovery research continues, particularly how to recalibrate decisions after adding normal examples.

[Replication commands](docs/replication.md) · [Per-condition differences](results/replication/held_out.csv) · [Research notes](docs/field-notes.md) · [Setup](#setup)

Under **Benchmarks**, use **New products** to vary the reference count. **Camera changes** compares brightness, contrast, blur, compression and noise. Try the severity-three blur setting with and without additional references.

![Image AUROC versus number of reference images for four feature extractors](results/comparison/recovery.png)

[Reproduction checks](docs/replication.md) cover 449,560 saved E2/E3 scores and
174 fresh E1–E3 conditions, including [all four backbones on all five held-out products](docs/replication.md#fresh-inference-on-held-out-products).

## Zero-shot inspection with product names

Can a product name help when no normal photos of that product are available?
On the same **565 test images**, native CLIP prompts achieved **0.795** mean
image AUROC. The shared bank of CLIP patches from ten other products reached
**0.633**, and the WideResNet-50 bank reached **0.716**.

| Held-out product | Images | Text CLIP | CLIP bank | WRN-50 bank | Text − CLIP bank, 95% interval |
|---|---:|---:|---:|---:|---:|
| Carpet | 117 | 0.984 | 0.890 | 0.915 | +0.094 [0.038, 0.159] |
| Grid | 78 | 0.917 | 0.829 | 0.783 | +0.089 [−0.027, 0.211] |
| Hazelnut | 110 | 0.726 | 0.531 | 0.790 | +0.195 [0.046, 0.343] |
| Screw | 160 | 0.574 | 0.266 | 0.432 | +0.308 [0.176, 0.446] |
| Transistor | 100 | 0.775 | 0.650 | 0.658 | +0.126 [−0.009, 0.259] |
| **Product mean** | **565** | **0.795** | **0.633** | **0.716** | **+0.162 [0.108, 0.217]** |

Screws improved the most, yet **0.574 AUROC is still near chance**. The
intervals for grid and transistor include zero. The 5,000 paired bootstrap
draws quantify uncertainty from test images within these products. They do
not measure variation across unseen products.

We [fixed the prompts](configs/clip_text.yaml) after seeing E2a and before
running the text baseline. The score is the difference in cosine similarity
to anomalous and normal phrases. This comparison changes several factors:
the text model uses product names and a 224 px global embedding, while the
bank uses 448 px intermediate patches. We cannot attribute the difference
to prompts alone. This is image ranking only, with no pixel map or calibrated
decision. See the [protocol](docs/protocol.md#17-e2d--a-text-only-reference-for-zero-shot-inspection),
[per-image scores](results/clip_text/scores.csv) and [full precision results](results/clip_text/metrics.csv).
A [fresh single-thread rerun](docs/replication.md#independent-clip-rerun)
reproduced all 565 rows exactly.

```bash
python scripts/run_clip_text.py --check  # audit committed results with base dependencies
pip install -e ".[models,clip-text]"
python scripts/run_clip_text.py          # MVTec AD and pinned CLIP weights required
```

## Local inspection bench

![Inspecting a damaged cable and lowering the threshold to catch a missed defect](docs/inspection.gif)

After [setup](#setup) and installing MVTec AD, run `python app/serve.py` from the
repository root and open <http://127.0.0.1:8765>. Requires the models extra. The first
run downloads WideResNet-50 weights if needed. Each new product can take several
minutes to build its CPU reference bank, cached under `cache/banks/`.

Choose a test image or upload a PNG or JPEG (up to 8 MB and 16 MP) of the same product.
Uploads stay local. The server discards temporary files after scoring. The browser
keeps the selected query until you switch images or leave the page, so you can
rescore it with different references. The threshold slider updates the decision
and the historical test counts. Restore the calibrated threshold before comparing
with the table. Scores use live CPU inference and may differ slightly from the saved MPS run.
The overlay is scaled per image, so compare anomaly scores across samples within a product,
not the intensity of orange. Demo imagery adapted from MVTec AD © MVTec Software GmbH,
[CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/). The GIF shares that licence.

**Four-shot mode.** Choose **Use four references** and select four distinct
normal examples, then select a test image or upload a query. This uses all four
images' patches without subsampling. The calibrated decision and historical counts
are hidden because they belong to a different bank. Choose “Use standard bank” to
restore them. Never include the query in its own reference set.

**Offline preview.** With the same setup, run `python app/export_preview.py` to
generate `outputs/preview/VisionGuard.html`. The export uses the highest and
lowest scores in each class for each product. Counts include all 1,725 test images
across the 15 products. For static hosting, publish `index.html`, `cases.js` and
the `images/` directory together. This version loads additional image pairs on demand.
Only the local Python app accepts uploads.

## Results for E1 (WideResNet-50, in-category detection)

Our PatchCore, 10% coreset. Each category's memory bank comes from 90% of its own
defect-free training images; the other 10% are held back to set a threshold. This is E1:
the bank always comes from the same product, so these numbers test the detector and the
frozen settings, not transfer to unseen products (see E2 below).

<!-- results:start (generated by scripts/make_tables.py; do not edit by hand) -->
### Development categories (used to choose settings)

| Category | Image AUROC | Pixel AUROC | AU-PRO | FPR @ 95% recall (oracle) | Recall at m | False rejects at m | Recall at m, leave-one-out |
|---|---|---|---|---|---|---|---|
| leather | 1.000 | 0.993 | 0.970 | 0.000 | 1.000 | 0.000 | 1.000 |
| tile | 0.995 | 0.959 | 0.809 | 0.000 | 0.667 | 0.000 | 0.667 |
| wood | 0.989 | 0.950 | 0.876 | 0.053 | 0.833 | 0.000 | 0.833 |
| bottle | 1.000 | 0.986 | 0.947 | 0.000 | 1.000 | 0.000 | 1.000 |
| cable | 0.993 | 0.985 | 0.934 | 0.034 | 0.761 | 0.000 | 0.761 |
| capsule | 0.980 | 0.988 | 0.928 | 0.087 | 0.651 | 0.000 | 0.651 |
| metal_nut | 0.999 | 0.985 | 0.937 | 0.000 | 0.914 | 0.000 | 0.914 |
| pill | 0.958 | 0.975 | 0.944 | 0.269 | 0.518 | 0.000 | 0.518 |
| toothbrush | 0.997 | 0.987 | 0.884 | 0.000 | 0.967 | 0.000 | 0.967 |
| zipper | 0.996 | 0.988 | 0.952 | 0.031 | 0.958 | 0.031 | 0.958 |
| **Mean** | **0.991** | **0.980** | **0.918** | **0.047** | **0.827** | **0.003** | **0.827** |

### Held-out categories (independent test, every setting frozen)

| Category | Image AUROC | Pixel AUROC | AU-PRO | FPR @ 95% recall (oracle) | Recall at m | False rejects at m |
|---|---|---|---|---|---|---|
| carpet | 0.985 | 0.990 | 0.946 | 0.036 | 0.955 | 0.143 |
| grid | 0.971 | 0.986 | 0.934 | 0.190 | 0.772 | 0.000 |
| hazelnut | 1.000 | 0.986 | 0.941 | 0.000 | 0.900 | 0.000 |
| screw | 0.975 | 0.993 | 0.961 | 0.122 | 0.546 | 0.000 |
| transistor | 1.000 | 0.962 | 0.928 | 0.000 | 0.825 | 0.000 |
| **Mean** | **0.986** | **0.983** | **0.942** | **0.070** | **0.800** | **0.029** |

m = 0.13: threshold = (1 + m) × the highest score among each category's held-back defect-free calibration images, so no defect is seen. m was tuned on the development categories, so their columns at m are tuning diagnostics; the leave-one-out column chooses m on the other nine development categories. On the held-out categories m is frozen, so those columns are an independent test.

### Check against anomalib 2.7 (same settings, every training image as reference)

| Category | Image AUROC (ours / anomalib) | Pixel AUROC (ours / anomalib) | AU-PRO (ours / anomalib) |
|---|---|---|---|
| bottle | 1.000 / 1.000 | 0.986 / 0.981 | 0.947 / 0.929 |
| capsule | 0.981 / 0.977 | 0.988 / 0.988 | 0.930 / 0.920 |
<!-- results:end -->

**What E1 shows**

* **The frozen settings hold up on new categories.** Held-out mean image AUROC is 0.986
  (development 0.991) and AU-PRO 0.942 (development 0.918). Grid and screw are the
  weakest held-out categories: catching 95% of their defects would also reject 19% and
  12% of good parts.
* **Benchmark scores are near-perfect, deployable performance is not.** With a threshold
  set without seeing any defect, the detector catches 83% of defects on development
  categories and 80% on held-out ones, even though image AUROC is about 0.99. Screw (55%)
  and pill (52%) are the worst. FPR @ 95% recall looks better only because it picks its
  threshold with the test labels.
* **The threshold rule does not transfer reliably.** The margin m keeps false rejects at
  0.3% on the development categories it was tuned on (1.25% leave-one-out), but on the
  held-out categories carpet rejects 14% of good parts, so the held-out average is 2.9%.
  With only 20-40 calibration images per product, their maximum score can underestimate
  how high a normal part can score.
* **Some misses are explainable.** Missed pill defects are mostly cracks on the rim, and
  on tile two of the four lowest-scoring defects lie almost entirely outside the
  224-pixel centre crop (see `results/data/defect_images.csv`).
* **Our PatchCore matches anomalib.** Image and pixel AUROC agree within 0.5 points; our
  AU-PRO is 1-2 points higher. The two implementations differ slightly in how they
  combine the two layers' features (see `embed_patches` in
  `src/visionguard/patchcore.py`). The comparison runs predate the current coreset code;
  rerunning E1 with it changed no metric by more than 0.0001.

Heatmaps for every category are in [`results/e1/heatmaps/`](results/e1/heatmaps) (top
row highest-scoring defects, middle row highest-scoring good parts, bottom row misses), and
image / ground truth / heatmap panels in [`results/e1/examples/`](results/e1/examples).

![Pill heatmaps](results/e1/heatmaps/wrn50_pill.png)

## How it works

```mermaid
flowchart LR
    subgraph fit["Fit (defect-free images only)"]
        R[Reference images] --> B1[Frozen backbone<br/>WRN-50 or ViT-B]
        B1 --> E1[Patch features<br/>28×28 × 1,024]
        E1 --> C[Greedy coreset<br/>keep 10%]
        C --> M[(Memory bank)]
        K[Calibration images] --> T[Threshold<br/>1.13 × max score]
    end
    subgraph score["Score a new image"]
        X[Test image] --> B2[Same backbone]
        B2 --> E2[Patch features]
        E2 --> NN[Nearest neighbour<br/>in memory bank]
        M --> NN
        NN --> H[Anomaly map<br/>upsample + blur]
        NN --> S[Image score<br/>max patch, reweighted]
        S --> D{score ≥ threshold?}
        T --> D
    end
```

No training: the detector only stores what normal looks like, and flags patches that are
far from everything it has stored.

## Research question

Visual inspection systems are usually fitted to one product under one camera setup. In a
factory, products change, lighting drifts and new lines are added. VisionGuard measures a
PatchCore-style detector under three separate kinds of shift:

| Experiment | Shift | Headline output |
|---|---|---|
| E1 | New defects on a familiar product | Per-category image AUROC, pixel AUROC, AU-PRO |
| E2 | Entirely new product (zero-shot and k-shot) | AUROC vs number of reference images |
| E3 | Image acquisition (blur, noise, lighting, JPEG) | AUROC vs corruption severity |

The full evaluation protocol, including the category split and leakage rules, is in
[`docs/protocol.md`](docs/protocol.md).

## Setup

The [tested macOS versions](constraints-macos.txt) pin the main libraries used
for the release checks. On Python 3.13 for Apple Silicon, add
`-c constraints-macos.txt` to the installation with model dependencies.
Other platforms can use the package ranges below.

Needs Python 3.10+. Use a virtual environment. On macOS, Homebrew and python.org Python
install the commands as `python3` and `pip3`, and Homebrew's Python refuses system-wide
`pip` installs (PEP 668); inside an activated environment, `python` and `pip` just work:

```bash
git clone https://github.com/NullInTheHead/visionguard.git
cd visionguard
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"            # data, metrics, tests (no torch needed)
pip install -e ".[models,dev]"     # + torch and timm for the experiments
pytest                             # runs on a synthetic dataset, no download needed
```

### Get MVTec AD (about 4.9 GB)

MVTec only serves the dataset through its website, so download it in a browser from the
[MVTec AD downloads page](https://www.mvtec.com/company/research/datasets/mvtec-ad/downloads)
(`mvtec_anomaly_detection.tar.xz`), then extract it:

```bash
bash scripts/setup_mvtec.sh ~/Downloads/mvtec_anomaly_detection.tar.xz data
# -> data/mvtec_anomaly_detection/<category>/{train,test,ground_truth}
```

**Kaggle (recommended GPU).** Upload the extracted `mvtec_anomaly_detection` folder once as
a private Kaggle dataset, attach it to a GPU notebook, then:

```python
!git clone https://github.com/NullInTheHead/visionguard.git
%cd visionguard
!pip install -q -e ".[models,dev]"
# pass --root /kaggle/input/<your-dataset>/mvtec_anomaly_detection to the scripts
```

**Colab.** Keep the `.tar.xz` in Google Drive and extract it to local disk at the start of
each session with `scripts/setup_mvtec.sh` (reading thousands of small files straight from
Drive is slow).

## Phase 1: inspect the data

```bash
python scripts/inspect_data.py --root data/mvtec_anomaly_detection --out results/data
```

Writes per-category and per-defect-type tables (counts, defect sizes, tiny defects, defects
lost to the centre crop, a check against the published counts) and sample grids with masks
overlaid to `results/data/`.

## Phase 2: PatchCore baseline (E1)

Our own PatchCore (`src/visionguard/patchcore.py`) on WideResNet-50, run on the 10
development categories:

```bash
pip install -e ".[models,dev]"
python scripts/run_e1.py                              # a few minutes per category on a GPU or Apple M-series
```

Results land in `results/e1/`: `metrics.csv` (one row per category, with the git commit
and package versions), per-image scores in `scores/`, and heatmap grids in `heatmaps/`
(highest-scoring defects, highest-scoring good parts, lowest-scoring defects).

**Check against anomalib.** Run anomalib's PatchCore with the same settings on two
categories, in its own environment (anomalib pins its own torch and lightning versions):

```bash
python -m venv .venv-anomalib && source .venv-anomalib/bin/activate
pip install "anomalib>=2.0,<3" pandas
python scripts/run_anomalib_reference.py --categories bottle capsule
deactivate && source .venv/bin/activate
python scripts/run_e1.py --categories bottle capsule --calibration-fraction 0
```

`--calibration-fraction 0` puts every training image in the memory bank, as anomalib
does. Image AUROC should agree within about 1-2 points. Held-out categories are refused
unless `--allow-held-out` is passed, which is only for runs with frozen settings.

**Deployable threshold.** `python scripts/choose_margin.py` picks the margin m from the
development categories' E1 scores (smallest m with at most 1% false rejects on average;
now frozen at 0.13 in `configs/base.yaml`) and reports a leave-one-category-out estimate.
`python scripts/apply_threshold.py` applies the frozen m to the held-out categories.
`python scripts/make_tables.py` regenerates the README results tables from the CSVs.

## Phase 3: new products (E2)

With eight references, hazelnut reaches 0.985 mean image AUROC across five seeds.
Screw reaches only 0.553. Rotating those same screw references in 45° increments
raises the mean to 0.733 at over six times the bank size. See the
[per-product results and timing trade-off](docs/field-notes.md#what-changes-with-eight-examples).

![Effect of rotating reference images](results/e2/rotation_wrn50_image_auroc.png)

Zero-shot and few-shot detection on the five held-out products, with every setting frozen:

```bash
python scripts/run_e2.py
```

* **E2a, zero-shot (k = 0):** one memory bank made of the 10 development products'
  coresets, nothing from the target. The coresets are cached in `cache/banks/`, so the
  first run builds them and later runs reuse them.
* **E2b, few-shot (k = 1, 2, 4, 8):** every patch of k defect-free images of the target,
  5 seeds each, nested draws.

Each test set is embedded once and scored against all 21 banks. Results land in
`results/e2/`: `metrics.csv` (one row per bank, with timings and memory), per-image scores
in `scores/`, and recovery curves `recovery_wrn50_image_auroc.png` and
`recovery_wrn50_au_pro.png`, with the E1 result as the k = all reference line.

**E2c, rotation diagnostic (post-hoc, protocol section 16.1).** Few-shot screw stays near
chance and few-shot grid drops below zero-shot. E2c tests whether pose variation is the
cause, by adding rotated copies of the k reference images to the bank:

```bash
python scripts/run_e2.py --rotations rot90
python scripts/run_e2.py --rotations rot45
```

The design and per-product predictions were committed before any run. Results go to the
same `metrics.csv` (experiments `e2c-rot90`, `e2c-rot45`), scores to
`scores/<backbone>_<category>_<rotations>.csv`, and the comparison to
`rotation_wrn50_image_auroc.png`.

Every run also logs the efficiency measurements of protocol section 13: feature-extraction,
nearest-neighbour and post-processing time per image, memory-bank size and peak memory.

## Phase 3: deployable thresholds (RQ2)

Every calibration rule assumes that held-back defect-free *training* images behave like
defect-free *test* images. The first check of that assumption, from the E1 scores:

```bash
python scripts/threshold_analysis.py
```

**Result: they often do not.** On the development categories, 13.0% of defect-free test
images score above the calibration maximum, against 4.6% expected if the two were
interchangeable, and test goods score significantly higher in 4 of 10 products (leather:
47% above the maximum). See `results/thresholds/exchangeability_wrn50.png`.

Next, a diagnostic that separates the two possible causes, near-twin training images or
a change in capture conditions between training and test (protocol section 11.1):

```bash
python scripts/calibration_diagnostic.py
```

**Result: drift, not twins.** Holding back a contiguous block of training images instead
of a random 10% does not close the gap, and test goods sit 3-4x farther from their
nearest training image than calibration images do in leather and wood
(`results/thresholds/calibration_diagnostic_wrn50.csv`).

So the fix has to come from the deployment side: *calibrate where you deploy*. Half of
each product's defect-free test images serve as a deployment calibration set, the other
half are scored, over 1,000 random splits, and four rules are compared (protocol section
11.2, predictions registered before the run):

```bash
python scripts/deployment_calibration.py
```

| at alpha = 10% | exceeds alpha (dev / held-out) |
|---|---|
| training conformal, mean over splits | 6 of 9 / 3 of 5 |
| training conformal, beyond chance (exact beta-binomial test, p < 0.05) | 2 of 9 (leather, wood) / 2 of 5 (carpet, screw) |
| deployment conformal | **0 of 9 / 0 of 5** |

* Deployment conformal lands on its exact expected rate in every product, including the
  held-out ones, so the false-reject rate is predictable without seeing the product's
  test distribution in advance, only a small sample of its good parts.
* The guarantee is an average over calibration sets: in about a quarter of single draws
  the realised rate is above 10%, so a single deployment should report it with its
  spread, not as a bound.
* The price is recall where drift was large: pill 0.93 to 0.84, screw 0.99 to 0.87,
  carpet 1.00 to 0.93.
* The max + margin rules almost never reject a good part, and pay for it in recall.

See `results/thresholds/deployment_calibration_wrn50.png`.

Could more *training* calibration images fix it instead? Holding back 10%, 25% or 50% of
the training images (3 random draws each, development categories):

```bash
python scripts/calibration_size.py
```

| held back for calibration | 10% | 25% | 50% |
|---|---|---|---|
| image AUROC (mean) | 0.990 | 0.989 | 0.988 |
| leather / wood beyond chance at alpha = 10% (seeds) | 3/3, 3/3 | 3/3, 3/3 | 3/3, 3/3 |
| products without drift beyond chance (cells) | 0 of 15 | 0 of 18 | 0 of 18 |
| max + margin recall | 0.79 | 0.73 | 0.66 |

Halving the memory bank costs almost no ranking and makes a 1% target possible, but
drifted products stay drifted: calibration has to come from the deployment session.
See `results/thresholds/calibration_size_wrn50.png`.

Last, can a fitted tail (extreme-value theory) reach small targets that conformal cannot?

```bash
python scripts/evt_analysis.py           # tail fit on training calibration images
```

No. With about 113 training calibration images on products without drift, it gives 2.4%
false rejects at a 1% target, where split conformal gives 0.7%; on deployment images it
lands at 3-4x a 1% target. Small targets need more calibration images, not
extrapolation (protocol section 11.4).

## Clean test on VisA

Every RQ2 conclusion above was reached on MVTec AD. VisA (12 products, never looked at
before) is the clean test: the same frozen settings, the same scripts, and predictions
recorded in `docs/protocol.md` (section 11.5) before any VisA image was loaded. In VisA's
official split, training and test goods come from one pool, so it tests the rules on new
products without session drift; it cannot test drift itself.

| | MVTec AD dev | VisA (clean) |
|---|---|---|
| image AUROC, mean | 0.991 | 0.922 (predicted 0.93-0.97: missed) |
| deployment conformal over target, alpha = 10% / 5% | 0 of 9 / n.a. | **0 of 12 / 0 of 12** |
| training conformal beyond chance, alpha = 10% | 2 of 9 (drift) | 1 of 12 (no drift, as predicted) |
| recall, deployment conformal at 10% | | 0.79 |
| recall, max + margin | 0.83 | 0.44 |

Deployment split conformal hits its false-reject target on all 12 unseen products. Where
it catches few defects (macaroni2 0.20, capsules 0.42), the ranking is the limit: both
products localise well (pixel AUROC 0.97-0.98) but score poorly at image level.

```bash
bash scripts/setup_visa.sh                       # download (1.8 GB), MVTec layout in data/visa
python scripts/run_e1.py --config configs/e1_visa.yaml --allow-held-out
python scripts/threshold_analysis.py --split configs/split_visa.yaml \
    --scores results/visa/e1/scores --out results/visa/thresholds
python scripts/deployment_calibration.py --config configs/e1_visa.yaml \
    --scores results/visa/e1/scores --out results/visa/thresholds
```

## Comparing backbones and acquisition shifts

Use the [development sweep](results/vit_sweep/metrics.csv) to select feature layers
before opening held-out results. Each candidate needs all ten development products.
The selection criterion averages image AUROC and AU-PRO and prefers the shallower
pair within 0.002 of the best score. The sweep resumes completed pairs.

```bash
python scripts/vit_layer_sweep.py
selection=results/vit_sweep/selection.csv
for model in dinov2 clip vit_sup; do
  python scripts/run_e1.py --backbone "$model" --selection "$selection" --allow-held-out \
    --categories carpet grid hazelnut screw transistor --no-heatmaps --batch-size 2
  python scripts/run_e2.py --backbone "$model" --selection "$selection" --batch-size 2
done
python scripts/compare_backbones.py
```

The [recovery comparison](results/comparison/recovery.csv) covers the same five
held-out products for all four models. WideResNet-50 led without target references
(0.716). DINOv2 reached 0.862 with eight, versus 0.857 for WideResNet-50. That
difference is smaller than the standard deviation across the five draws for
either model.

E3 keeps clean references and calibration while changing the test image. Start with
one development product. The full run includes held-out categories. Repeat with
`--backbone dinov2 --selection results/vit_sweep/selection.csv` for a selected ViT.
See [the experiment settings](configs/e3.yaml) for the five shifts and recovery subset.

```bash
python scripts/run_e3.py --categories toothbrush --batch-size 4
python scripts/run_e3.py --allow-held-out --recovery --batch-size 4
for model in dinov2 clip vit_sup; do
  python scripts/run_e3.py --allow-held-out --recovery --batch-size 2 \
    --backbone "$model" --selection results/vit_sweep/selection.csv
done
python scripts/compare_backbones.py
python scripts/shift_report.py
```

The [shift study](results/comparison/acquisition.md) covers all 1,500 primary
conditions and 1,800 recovery conditions. The [summary CSV](results/comparison/acquisition.csv)
lists both bank settings on the same products. From a fresh checkout, run
`python scripts/audit_shift.py` for the independent score audit and
`python scripts/shift_report.py --check` for the published tables. To rerun inference,
pass a fresh `--out` directory. E3 resumes previously saved conditions by default.

![Image AUROC versus severity on all 15 products](results/comparison/shift_matched.png)

With the default single-process loader, E3 decodes each test image once per product
and keeps a clean RGB crop and mask in memory. Each shift starts from that crop.
Rows with `crop_cache=True` include this optimization. Loading times for subsequent
shifts exclude the initial decode, so use the separate benchmark below for latency
comparisons. For the default dataset E3 reuses E2's clean reference banks when the
backbone, selected layers and bank settings match. Use a separate cache when changing
the dataset in place.

### Scoring cost and error analysis

```bash
python scripts/benchmark_coresets.py --categories toothbrush bottle --devices cpu mps
python scripts/audit_failures.py
```

![Latency and accuracy for six bank and device settings per product](results/efficiency/wrn50.png)

On a CPU-only machine use `--devices cpu`. The benchmark compares 1%, 10% and
25% banks in separate processes at batch size one. Peak process memory includes
loading the model. On Apple Silicon the reported MPS allocation is a snapshot.
The [failure inventory](results/failures/errors.csv) uses the frozen threshold
and rule-based groups. See [paired examples](results/failures/examples.png) to
inspect the crop and defect mask for each group.

## Fixed-bank ONNX export

**All 42 toothbrush decisions matched.** The CPU export and PyTorch each
detected 29 of 30 defective brushes and accepted all 12 normal ones. Both
achieved 0.99722 image AUROC. The largest absolute differences were
0.00000882 in the score and 0.00002992 at any map pixel, both below the
[0.001 limit](docs/protocol.md#18-fixed-bank-cpu-export).

Toothbrush has the smallest reference set among the development products.
Its 54 reference images yield a 4,234-patch bank (16.54 MiB) at the standard
10% coreset ratio. We fitted it from scratch on CPU and kept six normal
images separate for calibration. The threshold, 1.345414, belongs to this
bank. The 125.62 MiB graph embeds both the WideResNet features and the bank.
Changing products requires a new bank, calibration and export.

| Apple M3 CPU, two threads | Median per image | 95th percentile |
|---|---:|---:|
| PyTorch | 106.31 ms | 437.19 ms |
| ONNX Runtime | 427.05 ms | 1,069.86 ms |

**ONNX Runtime was slower in this run.** These are 126 timed calls per
backend at batch one after three warm-ups. Backend order alternated across
images and passes. Both ran on a shared laptop while other work was active.
Timings varied considerably across passes. They exclude startup, fitting,
decoding and crop preparation, so they cannot be compared directly with
the loading-inclusive coreset benchmark above.

[Raw latency samples](results/onnx/latency.csv) · [Per-image parity](results/onnx/parity.csv)
· [Runtime versions and threshold](results/onnx/run.json)

```bash
# Audit the committed measurements without a graph or MVTec AD.
python scripts/export_onnx.py --check

# Rebuild with MVTec AD and the pretrained model. Outputs remain local.
pip install -e ".[export]"
python scripts/export_onnx.py --out outputs/onnx/measurements
python scripts/score_onnx.py data/mvtec_anomaly_detection/toothbrush/test/defective/000.png \
  --map outputs/onnx/map.npy
```

Keep `outputs/onnx/toothbrush.onnx` and `toothbrush.json` together. The
scoring command needs only the base package and ONNX Runtime. It converts
the image to RGB, resizes to 256 × 256 and center-crops to 224 × 224.
The graph accepts `image`, a float32 tensor of shape `[1, 3, 224, 224]`
in [0, 1]. It performs normalization, feature extraction, patch aggregation,
exact bank search, nine-neighbour reweighting and smoothing. It returns
`score` of shape `[1]` and `anomaly_map` of shape `[1, 224, 224]` in crop
coordinates. The CLI applies the threshold from the JSON file.

### Removing redundant channel pooling

A [one-thread CPU trace](results/onnx/profile.json) on the six calibration
crops attributed 60.1% of operator time to convolutions, 21.8% to bank
matrix products and 16.0% to three dense pooling projections. In this WRN
configuration the fine branch duplicates each channel and immediately
averages each duplicate pair. We can keep it unchanged. The coarse branch
only needs to average adjacent channels. The [compact graph](src/visionguard/onnx_scorer.py)
implements those operations directly without changing the reference bank.

In a separate [clean-checkout comparison](results/onnx_followup/run.json)
we rotated the order of all three backends over the same 42 images and
three passes. The compact graph cut median ONNX latency by **17.2%**.
It was faster on 109 of 126 paired calls. Native PyTorch remained fastest.

| Same-run comparison | Graph size | Median per image | 95th percentile |
|---|---:|---:|---:|
| PyTorch | — | 81.14 ms | 486.07 ms |
| Original ONNX | 125.65 MiB | 286.34 ms | 953.39 ms |
| Compact ONNX | 111.64 MiB | 237.02 ms | 754.57 ms |

The ONNX variants produced identical scalar scores on all 42 images and
both passed the original map and decision checks. Timing varied across
passes even with fewer competing jobs. Compare rows within this table
to isolate the change in pooling. [Paired calls](results/onnx_followup/latency.csv)
· [Per-image errors](results/onnx_followup/parity.csv).

```bash
# Inspect stored results without inference.
python scripts/export_onnx.py --check --out results/onnx_followup

# From the original graph above, attribute kernel time on calibration crops.
python scripts/profile_onnx.py

# Fit one fresh bank and compare native, dense and compact exports side by side.
python scripts/export_onnx.py --compare-pooling --out outputs/onnx/followup/measurements \
  --graph outputs/onnx/followup/toothbrush.onnx
python scripts/score_onnx.py data/mvtec_anomaly_detection/toothbrush/test/good/000.png \
  --graph outputs/onnx/followup/toothbrush_compact.onnx
```

## Repository layout

```
configs/            base.yaml, split.yaml (dev / held-out categories), one YAML per experiment
docs/protocol.md    evaluation protocol, written before any experiment
src/visionguard/
  data.py           MVTec index, preprocessing, calibration split, nested k-shot sampler
  data_report.py    dataset inventory and sample figures
  metrics.py        image/pixel AUROC, AU-PRO, FPR at 95% recall, fixed-threshold metrics
  features.py       frozen backbones (WRN-50, supervised / DINOv2 / CLIP ViT-B) behind one interface
  patchcore.py      patch embedding, greedy coreset, NN scoring, reweighting, smoothed maps
  experiment.py     metrics rows, CSV logging with run metadata, heatmap grids, E2 curves
  banks.py          cached coresets, the shared zero-shot bank, few-shot draws
  corruptions.py    acquisition-shift transforms (Phase 3)
  clip_text.py      text prompts and paired bootstrap for E2d
  onnx_scorer.py    fixed-bank image scoring graph and CPU parity helpers
scripts/            setup_mvtec.sh, inspect_data.py, run_e1.py, run_anomalib_reference.py,
                    choose_margin.py, apply_threshold.py, make_tables.py, run_e2.py,
                    threshold_analysis.py, calibration_diagnostic.py,
                    deployment_calibration.py, calibration_size.py, evt_analysis.py,
                    setup_visa.sh, prepare_visa.py, run_e3.py, audit_shift.py, shift_report.py,
                    run_clip_text.py, export_onnx.py, score_onnx.py
results/            CSVs and figures (committed)
tests/              unit tests on a synthetic MVTec tree
app/                local image scorer and threshold explorer
```

## Data licence and attribution

MVTec AD is © MVTec Software GmbH, licensed under
[CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/) (non-commercial use).
The dataset is not included in this repository. If you use it, cite:

* P. Bergmann, M. Fauser, D. Sattlegger, C. Steger. *MVTec AD — A Comprehensive Real-World
  Dataset for Unsupervised Anomaly Detection.* CVPR 2019.
* P. Bergmann, K. Batzner, M. Fauser, D. Sattlegger, C. Steger. *The MVTec Anomaly
  Detection Dataset: A Comprehensive Real-World Dataset for Unsupervised Anomaly
  Detection.* IJCV 2021.

VisA is © Amazon.com, Inc., licensed under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/); not included here either.
`configs/visa_split_1cls.csv` is the authors' official split, copied unchanged from
[amazon-science/spot-diff](https://github.com/amazon-science/spot-diff). Cite:

* Y. Zou, J. Jeong, L. Pemula, D. Zhang, O. Dabeer. *SPot-the-Difference Self-Supervised
  Pre-training for Anomaly Detection and Segmentation.* ECCV 2022.

The code in this repository is MIT-licensed (see `LICENSE`).
