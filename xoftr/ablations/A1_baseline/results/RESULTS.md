# A1 baseline: results

Values only. Single runs, one seed. Choices use validation scores; test scores are reported only (test is the held-out site).

## Headline numbers

| Run | Val Active recall | Val Active precision | Val Active F1/Dice | Val Active IoU | Val Smoldering recall | Val mIoU | Val macro Dice | Val missed fire frames | Test Active recall | Test Active precision | Test mIoU | Test missed fire frames |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Baseline: RGB only (vanilla) | 0.7835 | 0.5940 | 0.6757 | 0.5102 | 0.6376 | 0.3872 | 0.4729 | 0.1791 | 0.3840 | 0.6541 | 0.2508 | 0.0502 |
| Vanilla multimodal: RGB + thermal stacked | 0.7439 | 0.5840 | 0.6543 | 0.4862 | 0.7304 | 0.3864 | 0.4651 | 0.0746 | 0.4020 | 0.6295 | 0.2804 | 0.0662 |

Δ validation Active recall of 'Vanilla multimodal: RGB + thermal stacked' vs the RGB baseline: -0.0397.

## Per-class scores: validation

**Baseline: RGB only (vanilla)** (69 images; mIoU 0.3872, macro Dice 0.4729, pixel accuracy 0.9450, 0.283 s per image)

| Class | Recall | Precision | F1 / Dice | IoU | Pixels |
|---|---|---|---|---|---|
| active | 0.7835 | 0.5940 | 0.6757 | 0.5102 | 3,230,500 |
| smoldering | 0.6376 | 0.4942 | 0.5568 | 0.3858 | 9,077,781 |
| warm | 0.1068 | 0.2793 | 0.1545 | 0.0837 | 3,864,019 |
| background | 0.9759 | 0.9794 | 0.9776 | 0.9562 | 262,610,100 |
| unknown | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 1,651,264 |

| Frame-level detection | Images with the class | Found | Missed | False alarms | Recall | Precision |
|---|---|---|---|---|---|---|
| active | 67 | 55 | 12 | 0 | 0.8209 | 1.0000 |
| smoldering | 67 | 29 | 38 | 0 | 0.4328 | 1.0000 |

**Vanilla multimodal: RGB + thermal stacked** (69 images; mIoU 0.3864, macro Dice 0.4651, pixel accuracy 0.9512, 0.230 s per image)

| Class | Recall | Precision | F1 / Dice | IoU | Pixels |
|---|---|---|---|---|---|
| active | 0.7439 | 0.5840 | 0.6543 | 0.4862 | 3,230,500 |
| smoldering | 0.7304 | 0.5292 | 0.6137 | 0.4427 | 9,077,781 |
| warm | 0.0504 | 0.1550 | 0.0760 | 0.0395 | 3,864,019 |
| background | 0.9806 | 0.9824 | 0.9815 | 0.9637 | 262,610,100 |
| unknown | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 1,651,264 |

| Frame-level detection | Images with the class | Found | Missed | False alarms | Recall | Precision |
|---|---|---|---|---|---|---|
| active | 67 | 62 | 5 | 0 | 0.9254 | 1.0000 |
| smoldering | 67 | 40 | 27 | 0 | 0.5970 | 1.0000 |


## Per-class scores: test

**Baseline: RGB only (vanilla)** (455 images; mIoU 0.2508, macro Dice 0.3857, pixel accuracy 0.4752, 0.265 s per image)

| Class | Recall | Precision | F1 / Dice | IoU | Pixels |
|---|---|---|---|---|---|
| active | 0.3840 | 0.6541 | 0.4839 | 0.3192 | 69,099,956 |
| smoldering | 0.1711 | 0.4654 | 0.2502 | 0.1430 | 298,976,510 |
| warm | 0.1832 | 0.3627 | 0.2434 | 0.1386 | 627,572,618 |
| background | 0.8744 | 0.4995 | 0.6358 | 0.4661 | 756,976,379 |
| unknown | 0.2499 | 0.4261 | 0.3151 | 0.1870 | 96,611,017 |

| Frame-level detection | Images with the class | Found | Missed | False alarms | Recall | Precision |
|---|---|---|---|---|---|---|
| active | 438 | 416 | 22 | 7 | 0.9498 | 0.9835 |
| smoldering | 445 | 360 | 85 | 1 | 0.8090 | 0.9972 |

**Vanilla multimodal: RGB + thermal stacked** (455 images; mIoU 0.2804, macro Dice 0.4171, pixel accuracy 0.5321, 0.234 s per image)

| Class | Recall | Precision | F1 / Dice | IoU | Pixels |
|---|---|---|---|---|---|
| active | 0.4020 | 0.6295 | 0.4906 | 0.3251 | 69,099,956 |
| smoldering | 0.3088 | 0.4703 | 0.3728 | 0.2291 | 298,976,510 |
| warm | 0.4023 | 0.4572 | 0.4280 | 0.2723 | 627,572,618 |
| background | 0.7977 | 0.5931 | 0.6803 | 0.5155 | 756,976,379 |
| unknown | 0.0794 | 0.1995 | 0.1136 | 0.0602 | 96,611,017 |

| Frame-level detection | Images with the class | Found | Missed | False alarms | Recall | Precision |
|---|---|---|---|---|---|---|
| active | 438 | 409 | 29 | 12 | 0.9338 | 0.9715 |
| smoldering | 445 | 413 | 32 | 2 | 0.9281 | 0.9952 |

## Training curve: Baseline: RGB only (vanilla)

Checkpoint kept: epoch 15 (best validation mIoU). Validation in this table is on the working grid; the tables above score the original label grid.

| Epoch | Train loss | Val mIoU | Val Active recall | Val Active precision | Val Active IoU | Val Smoldering recall | LR |
|---|---|---|---|---|---|---|---|
| 1 | 0.7880 | 0.3371 | 0.5890 | 0.6590 | 0.4514 | 0.4023 | 6.00e-05 |
| 2 | 0.4903 | 0.3489 | 0.6626 | 0.6591 | 0.4935 | 0.2838 | 5.93e-05 |
| 3 | 0.4226 | 0.3564 | 0.7640 | 0.5539 | 0.4729 | 0.5615 | 5.74e-05 |
| 4 | 0.3852 | 0.3583 | 0.7425 | 0.6019 | 0.4980 | 0.4690 | 5.43e-05 |
| 5 | 0.3680 | 0.3807 | 0.7638 | 0.6004 | 0.5064 | 0.6181 | 5.01e-05 |
| 6 | 0.3493 | 0.3715 | 0.7894 | 0.5492 | 0.4791 | 0.6016 | 4.50e-05 |
| 7 | 0.3347 | 0.3794 | 0.7698 | 0.5919 | 0.5029 | 0.6561 | 3.93e-05 |
| 8 | 0.3152 | 0.3823 | 0.7560 | 0.6121 | 0.5112 | 0.5499 | 3.31e-05 |
| 9 | 0.3178 | 0.3863 | 0.7313 | 0.6421 | 0.5195 | 0.6078 | 2.69e-05 |
| 10 | 0.2998 | 0.3833 | 0.7784 | 0.5935 | 0.5077 | 0.6398 | 2.07e-05 |
| 11 | 0.2907 | 0.3719 | 0.7959 | 0.5803 | 0.5051 | 0.6994 | 1.50e-05 |
| 12 | 0.2865 | 0.3852 | 0.7570 | 0.6278 | 0.5225 | 0.6453 | 9.93e-06 |
| 13 | 0.2837 | 0.3853 | 0.7995 | 0.5709 | 0.4994 | 0.5947 | 5.73e-06 |
| 14 | 0.2631 | 0.3850 | 0.7871 | 0.5848 | 0.5049 | 0.6237 | 2.59e-06 |
| 15 | 0.2782 | 0.3872 | 0.7836 | 0.5941 | 0.5103 | 0.6377 | 6.56e-07 |

## Training curve: Vanilla multimodal: RGB + thermal stacked

Checkpoint kept: epoch 11 (best validation mIoU). Validation in this table is on the working grid; the tables above score the original label grid.

| Epoch | Train loss | Val mIoU | Val Active recall | Val Active precision | Val Active IoU | Val Smoldering recall | LR |
|---|---|---|---|---|---|---|---|
| 1 | 0.7114 | 0.3388 | 0.5495 | 0.6681 | 0.4317 | 0.3432 | 6.00e-05 |
| 2 | 0.4387 | 0.3546 | 0.6159 | 0.6836 | 0.4793 | 0.2997 | 5.93e-05 |
| 3 | 0.3892 | 0.3497 | 0.7211 | 0.5426 | 0.4485 | 0.3819 | 5.74e-05 |
| 4 | 0.3397 | 0.3639 | 0.6982 | 0.5633 | 0.4530 | 0.6169 | 5.43e-05 |
| 5 | 0.3338 | 0.3499 | 0.6992 | 0.5647 | 0.4543 | 0.5987 | 5.01e-05 |
| 6 | 0.3169 | 0.3569 | 0.7568 | 0.4700 | 0.4083 | 0.5417 | 4.50e-05 |
| 7 | 0.3084 | 0.3633 | 0.6960 | 0.5553 | 0.4469 | 0.5299 | 3.93e-05 |
| 8 | 0.2849 | 0.3788 | 0.7554 | 0.5376 | 0.4579 | 0.6322 | 3.31e-05 |
| 9 | 0.2822 | 0.3717 | 0.7203 | 0.5688 | 0.4659 | 0.5714 | 2.69e-05 |
| 10 | 0.2693 | 0.3715 | 0.7628 | 0.5287 | 0.4540 | 0.6650 | 2.07e-05 |
| 11 | 0.2618 | 0.3864 | 0.7441 | 0.5841 | 0.4864 | 0.7304 | 1.50e-05 |
| 12 | 0.2506 | 0.3841 | 0.7325 | 0.5710 | 0.4725 | 0.6231 | 9.93e-06 |
| 13 | 0.2545 | 0.3788 | 0.7643 | 0.5432 | 0.4652 | 0.6391 | 5.73e-06 |
| 14 | 0.2408 | 0.3807 | 0.7518 | 0.5532 | 0.4678 | 0.6264 | 2.59e-06 |
| 15 | 0.2462 | 0.3803 | 0.7570 | 0.5496 | 0.4672 | 0.6363 | 6.56e-07 |

## XoFTR matching pairs (pretrained weights)

| Measure | Value |
|---|---|
| frames | 951 |
| accepted | 51 |
| accepted without fallback | 51 |
| fallback to supplied | 0 |
| rejected sync gap | 13 |
| median inliers | 454.0 |
| median disagreement with supplied px | 913.07 |
| p90 disagreement with supplied px | 1657.83 |

## Data

| Split | Images | Clips | Site | Active % | Smoldering % | Warm % | Background % | Unknown % |
|---|---|---|---|---|---|---|---|---|
| train | 427 | 17 | Canopy | 1.80 | 11.26 | 12.38 | 72.59 | 1.97 |
| val | 69 | 4 | Canopy | 1.15 | 3.24 | 1.38 | 93.64 | 0.59 |
| test | 455 | 17 | Graminoid | 3.74 | 16.17 | 33.94 | 40.94 | 5.22 |

RGB images 2688x1512 px; thermal images 640x360 px.

## Settings used (from the runs' config.json)

| Setting | Value |
|---|---|
| Encoder / decoder | mit_b0 / SegFormer MLP decoder (256 channels) |
| ImageNet-pretrained encoder | True |
| Working grid (long side) | 1344 px |
| Training crop | 512 px |
| Crops per training image per epoch | 4 |
| Inference tile / stride | 512 / 384 px |
| Fire-centred crop probability | 0.0 |
| Random flips | True |
| Thermal representation | color |
| Alignment | provided |
| Epochs (max) / early-stopping patience | 15 / 8 |
| Batch size | 4 |
| Optimiser | AdamW, learning rate 6e-05, weight decay 0.01 |
| Schedule | cosine annealing over the epochs |
| Gradient clip | 1.0 |
| Mixed precision | True |
| Loss | cross-entropy (unweighted) |
| Thermal dropout / RGB corruption | 0.0 / 0.0 |
| Seed | 42 |
| Site used for choices | graminoid |
