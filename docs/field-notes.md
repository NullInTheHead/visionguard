# When does a good anomaly ranking make a useful inspection rule?

**A study of WideResNet-50 and PatchCore on MVTec AD and VisA**

On the held-out screw images, the detector ranks defective parts above normal parts
in about 97.5% of defective–normal pairs. At the threshold chosen before this test,
it flags only 54.6% of the defective screws. Both numbers come from the same scores.
They answer different questions. A ranking can be useful for prioritising a review
queue even when the decision rule would let too many defects through.

## How the evaluation works

PatchCore stores features from normal images. At inspection time it measures how
far each patch lies from its nearest stored patch. WideResNet-50 provides the frozen
features. To check the implementation, the full-reference bottle and capsule runs
were compared with anomalib. Image AUROC agreed within 0.005 on those two products.

The main experiment reserves 10% of normal training images per product for calibration.
The detector builds a 10% coreset of patches from the remaining images. The decision
threshold is 1.13 times the largest normal calibration score. Development labels from
ten products informed the multiplier. The five held-out products had no role in
selecting it. They still supply their own normal images for the bank and calibration.
This experiment tests transfer of a **rule**. Removing target references altogether
is a separate experiment below.

| Held-out product | Image AUROC | Recall at frozen rule | Good parts flagged per 1,000 at frozen rule | Per 1,000 at 95% recall¹ |
|---|---:|---:|---:|---:|
| Carpet | 0.985 | 95.5% | 143 | 36 |
| Grid | 0.971 | 77.2% | 0 | 190 |
| Hazelnut | 1.000 | 90.0% | 0 | 0 |
| Screw | 0.975 | 54.6% | 0 | 122 |
| Transistor | 1.000 | 82.5% | 0 | 0 |

¹ The last column uses test labels to locate a point on the ROC curve. It estimates
a trade-off and cannot supply a deployment threshold. Rates scale observed proportions
to 1,000 parts. For example, the carpet estimate comes from just 4 of 28 normal images.
Zero observed errors on a small sample still leaves uncertainty about future batches.

A factory that can review only 50 good parts per 1,000 would struggle to reach 95%
recall on grid or screw with this ranking. Even choosing a threshold with hindsight
would send roughly 190 or 122 good parts to review. Improving the ranking on those
products matters as much as setting a threshold.

## What changes with eight examples?

The zero-shot bank pools ten other products. At one to eight shots the bank instead
contains every patch from the sampled normal images of the new product. Each of
five seeds gives a nested sequence of samples. The test images stay fixed.

| Image AUROC | Zero | One | Two | Four | Eight (mean ± sample SD) | Eight with rotations |
|---|---:|---:|---:|---:|---:|---:|
| Carpet | .915 | .978 | .980 | .983 | .982 ± .001 | .993 |
| Grid | .783 | .469 | .576 | .619 | .778 ± .020 | .893 |
| Hazelnut | .790 | .897 | .939 | .958 | .985 ± .014 | 1.000² |
| Screw | .432 | .473 | .480 | .518 | .553 ± .046 | .733 |
| Transistor | .658 | .898 | .922 | .971 | .986 ± .010 | .983 |

² Rounded from .9996. The deviations describe reference selection on one test set.
They do not estimate variability across factories.

![Five products follow different recovery curves](../results/e2/recovery_wrn50_image_auroc.png)

On grid, one target image performs worse than the shared bank. The comparison changes
the size and diversity of the bank as well as the product, so attributing the drop to
a single factor would be premature. The post-hoc rotation experiment keeps the same
eight source images and inserts orientations in 45° increments. Screw improves by
0.180 AUROC, while transistor changes by −0.003. For screw this grows the bank from
24.5 to 153.5 MiB and raises the recorded mean nearest-neighbour search time from
38.6 to 175.4 ms per image. Those timings exclude feature extraction. A useful control
would hold the number of stored patches fixed and compare rotated and unrotated banks.

## Which failures deserve another experiment?

The [error inventory](../results/failures/errors.csv) contains 265 misses and five
false rejects across all 15 products. Four missed defects lose most of their area in
the centre crop. The [example sheet](../results/failures/examples.png) shows the
crop boundary and defect mask. A full-frame evaluation could test whether recovering
edge pixels helps more than the associated reduction in effective resolution hurts.
The groups are rule-based descriptions. They cannot establish the cause of a miss.

On the separate VisA dataset, image AUROC averaged 0.922, below the predicted
0.93–0.97 range. At a 10% false-reject target, split conformal calibration with
deployment-like normal images averaged 0.79 recall compared with 0.44 for the
training maximum plus margin. The methods use different calibration sources and
allow different false-reject rates. A comparison at matched operating points would
better isolate the effect of the rule. VisA draws normal images from one pool,
so these results do not establish robustness to a new camera or lighting change.

## What happens when the camera loses focus?

At blur severity three the clean threshold rejects all good parts on DINOv2,
CLIP and the supervised ViT. WideResNet-50 rejects an average of 998 per 1,000
good parts. A model can still rank most anomalies above normal images while
effectively shutting down inspection. The clean threshold no longer separates
the two score distributions.

A second experiment adds normal images with the same synthetic shift to each
clean bank. With eight blurred references, DINOv2’s mean image AUROC increases
from 0.767 to 0.917. Every product improves on average over the five draws.
CLIP makes the largest absolute gain, from 0.592 to 0.825, but finishes lower.
For brightness, DINOv2 improves by only 0.009 and only eight products improve.
Reference images help unevenly, even under controlled changes.

These comparisons keep the clean bank and add patches. They do not separate
the effect of a larger bank from the effect of matching the new acquisition
conditions. No calibrated operating point was measured for an augmented bank.
Before deploying one, reserve separate normal images from the changed camera
for calibration and verify false rejects at the required recall.

[Complete acquisition tables](../results/comparison/acquisition.md) ·
[Score audit](../scripts/audit_shift.py)

## Evidence and reproduction

Start with the [setup and experiment commands](../README.md#setup). The [protocol](protocol.md)
records the development split, choice of layers and post-hoc analyses. The tables use
[baseline scores](../results/e1/metrics.csv), [frozen decisions](../results/e1/threshold_wrn50_held_out.csv),
[few-shot runs](../results/e2/metrics.csv) and [VisA calibration](../results/visa/thresholds/deployment_calibration_wrn50.csv).
Run `python scripts/audit_failures.py` with MVTec AD installed to regenerate the error inventory.
