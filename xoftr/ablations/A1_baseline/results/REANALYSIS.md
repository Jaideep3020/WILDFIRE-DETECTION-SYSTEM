# A1 baseline: re-analysis under the new scoring rules

Made from the exported A1 values only; nothing was retrained. Held out: Graminoid (train and validation on Canopy). One seed (42).

## 1. Pixel recall and frame recall

Pixel recall = share of Active-fire pixels found (how well the fire is outlined). Frame recall = share of images with Active fire in which an Active region was raised (was the fire noticed).

| Run | Val pixel recall | Val frame recall | Val fire images missed | Test pixel recall | Test frame recall | Test fire images missed | Test frame false alarms |
|---|---|---|---|---|---|---|---|
| RGB only | 0.7835 | 0.8209 | 12 of 67 | 0.3840 | 0.9498 | 22 of 438 | 7 |
| RGB + thermal | 0.7439 | 0.9254 | 5 of 67 | 0.4020 | 0.9338 | 29 of 438 | 12 |

## 2. Which epoch the recall rule would keep

Rule: the best validation Active recall with Active precision at least 0.3. Validation here is on the working grid (history.csv), so values differ slightly from section 1.

| Run | Kept (best mIoU): epoch | recall | precision | mIoU | Recall rule: epoch | recall | precision | mIoU | Recall gained |
|---|---|---|---|---|---|---|---|---|---|
| RGB only | 15 | 0.7836 | 0.5941 | 0.3872 | 13 | 0.7995 | 0.5709 | 0.3853 | +0.0159 |
| RGB + thermal | 11 | 0.7441 | 0.5841 | 0.3864 | 13 | 0.7643 | 0.5432 | 0.3788 | +0.0202 |

The recall-rule epoch was not saved as a checkpoint, so its test score is unknown without retraining.

## 3. How noisy is validation? (last 5 epochs)

Mean ± spread of the validation scores over the last epochs, when the learning rate is already small. It stands in for seed-to-seed spread, which needs extra runs to measure.

| Run | Val Active recall | Val Active precision | Val mIoU | Val Smoldering recall |
|---|---|---|---|---|
| RGB only | 0.7846 ± 0.0167 | 0.5916 ± 0.0219 | 0.3829 ± 0.0062 | 0.6402 ± 0.0383 |
| RGB + thermal | 0.7499 ± 0.0122 | 0.5602 ± 0.0169 | 0.3820 ± 0.0031 | 0.6511 ± 0.0448 |

RGB + thermal minus RGB only, and whether the gap is larger than the two spreads added together:

| Score | Difference | Beyond the spread? |
|---|---|---|
| Val Active recall | -0.0347 | yes |
| Val Active precision | -0.0314 | no |
| Val mIoU | -0.0009 | no |
| Val Smoldering recall | +0.0109 | no |

## 4. Test confidence intervals (resampling whole test clips)

Mean per-image score with a 95% interval from 2,000 resamples of the test clips. Per-image means weight every image equally, so they differ from the pixel-pooled scores above. Per-image recall is not stored, so Active IoU is used.

| Run | Clips / images | Mean Active IoU [95% interval] | Mean mIoU [95% interval] |
|---|---|---|---|
| RGB only | 17 / 451 | 0.3013 [0.2085, 0.3994] | 0.2203 [0.1758, 0.2635] |
| RGB + thermal | 17 / 453 | 0.2911 [0.1967, 0.3853] | 0.2628 [0.2253, 0.3052] |

The two Active IoU intervals overlap: the test difference between the models is within clip-to-clip variation.

## 5. Recall available from the alarm threshold alone (no retraining)

From the Active precision-recall curves: pixel recall at the default threshold 0.5, and the highest recall whose precision stays at least 0.3.

| Run | Set | AP | Recall at 0.5 | Precision at 0.5 | Best recall (precision ≥ floor) | Its precision | Its threshold |
|---|---|---|---|---|---|---|---|
| RGB only | val | 0.7584 | 0.7504 | 0.6418 | 0.9199 | 0.3011 | 0.0771 |
| RGB only | test | 0.4982 | 0.3510 | 0.7215 | 0.6209 | 0.3002 | 0.0210 |
| RGB + thermal | val | 0.7216 | 0.7003 | 0.6241 | 0.9357 | 0.3008 | 0.0501 |
| RGB + thermal | test | 0.5041 | 0.3660 | 0.6869 | 0.6499 | 0.3038 | 0.0170 |

Only the validation rows may be used to choose a threshold; the test rows show what that choice would cost or gain on the held-out site.

## What still needs training

- The test score of the epoch the recall rule picks (only the best-mIoU checkpoint was saved).
- Real seed-to-seed spread (section 3 is an estimate from one run).
- The other direction: Canopy held out, trained on Graminoid.
