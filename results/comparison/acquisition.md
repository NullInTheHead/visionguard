# Can shifted references recover detection?

All four models use all 15 products. Each product counts equally. The main grid contains 1,500 conditions. The 1,800 recovery conditions add normal images with the same shift as the queries to each product’s clean patch bank.

## Image AUROC by acquisition change

Each cell averages five severities. The lines below separate them.

| Model | Brightness | Contrast | Blur | Noise | JPEG |
|---|---:|---:|---:|---:|---:|
| WideResNet-50 | 0.9333 | 0.8196 | 0.7832 | 0.6445 | 0.7121 |
| DINOv2 | 0.9208 | 0.8313 | 0.7867 | 0.6601 | 0.7175 |
| CLIP | 0.8378 | 0.6001 | 0.6314 | 0.5428 | 0.7402 |
| Supervised ViT | 0.8604 | 0.6013 | 0.7206 | 0.6959 | 0.8053 |

![Mean image AUROC by severity and backbone](shift_matched.png)

## Recovery at severity three

For each draw, average image AUROC across products. Report the mean and sample SD across the five nested draws. The zero column uses the original clean bank. The last column counts products with higher five-draw mean AUROC at eight references.

### Brightness

| Model | Zero | One | Four | Eight | Change | Improved |
|---|---:|---:|---:|---:|---:|---:|
| WideResNet-50 | 0.9234 | 0.9520 ± 0.0051 | 0.9572 ± 0.0030 | 0.9576 ± 0.0048 | +0.0342 | 8/15 |
| DINOv2 | 0.9301 | 0.9271 ± 0.0077 | 0.9376 ± 0.0136 | 0.9391 ± 0.0109 | +0.0089 | 8/15 |
| CLIP | 0.8182 | 0.8664 ± 0.0076 | 0.8910 ± 0.0041 | 0.8976 ± 0.0042 | +0.0794 | 10/15 |
| Supervised ViT | 0.8607 | 0.8699 ± 0.0096 | 0.8875 ± 0.0102 | 0.8953 ± 0.0064 | +0.0346 | 11/15 |

### Blur

| Model | Zero | One | Four | Eight | Change | Improved |
|---|---:|---:|---:|---:|---:|---:|
| WideResNet-50 | 0.7709 | 0.8094 ± 0.0157 | 0.8614 ± 0.0049 | 0.8860 ± 0.0088 | +0.1152 | 12/15 |
| DINOv2 | 0.7667 | 0.8538 ± 0.0117 | 0.8995 ± 0.0019 | 0.9172 ± 0.0039 | +0.1505 | 15/15 |
| CLIP | 0.5921 | 0.6850 ± 0.0117 | 0.7859 ± 0.0084 | 0.8249 ± 0.0147 | +0.2327 | 14/15 |
| Supervised ViT | 0.7023 | 0.7330 ± 0.0128 | 0.8094 ± 0.0077 | 0.8419 ± 0.0107 | +0.1396 | 13/15 |

## Good parts flagged per 1,000 at severity three

Each threshold uses the product’s clean calibration scores and remains fixed across all 25 shifts. These means apply only to the clean reference bank. Augmenting a bank changes the score distribution, so the recovery rows deliberately leave threshold metrics blank.

| Model | Brightness | Contrast | Blur | Noise | JPEG |
|---|---:|---:|---:|---:|---:|
| WideResNet-50 | 458.8 | 743.0 | 998.0 | 1000.0 | 932.6 |
| DINOv2 | 366.7 | 625.7 | 1000.0 | 1000.0 | 758.8 |
| CLIP | 574.1 | 998.9 | 1000.0 | 1000.0 | 907.9 |
| Supervised ViT | 515.8 | 1000.0 | 1000.0 | 1000.0 | 868.6 |

## How to check these numbers

Run `python scripts/audit_shift.py` to verify individual image rankings, test identities and frozen decisions. Run `python scripts/shift_report.py --check` to compare these tables and the [summary CSV](acquisition.csv) with the [experiment log](../e3/metrics.csv). Remove the flag to rebuild them.

All shifts are synthetic. The same test images occur in multiple rows. Variability across draws measures reference selection only. This experiment cannot predict performance on a new camera. The study does not set a deployment threshold for the augmented bank.
