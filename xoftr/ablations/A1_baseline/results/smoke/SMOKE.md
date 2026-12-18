# A1 models under synthetic smoke (test site: Graminoid)

No training: the A1 checkpoints scored on the test images with smoke added to the RGB image only (thermal stays clean). Smoke levels: 0.6, 0.8 (opacity = level x 1.6 x patch density, capped at 0.97). Alarm thresholds calibrated on clean validation. One seed.

## Active pixel recall

| Run | clean | smoke 0.6 | smoke 0.8 | Change clean → heaviest |
|---|---|---|---|---|
| RGB only | 0.3840 | 0.3407 | 0.2705 | -0.1135 |
| RGB + thermal | 0.4020 | 0.3156 | 0.2280 | -0.1740 |
| Thermal minus RGB | +0.0180 | -0.0251 | -0.0425 | |

## Active frame recall

| Run | clean | smoke 0.6 | smoke 0.8 | Change clean → heaviest |
|---|---|---|---|---|
| RGB only | 0.9498 | 0.8995 | 0.8699 | -0.0799 |
| RGB + thermal | 0.9338 | 0.8356 | 0.7922 | -0.1416 |
| Thermal minus RGB | -0.0160 | -0.0639 | -0.0776 | |

## Active precision

| Run | clean | smoke 0.6 | smoke 0.8 | Change clean → heaviest |
|---|---|---|---|---|
| RGB only | 0.6541 | 0.6861 | 0.7049 | +0.0507 |
| RGB + thermal | 0.6295 | 0.7341 | 0.7682 | +0.1388 |
| Thermal minus RGB | -0.0246 | +0.0481 | +0.0634 | |

## Smoldering recall

| Run | clean | smoke 0.6 | smoke 0.8 | Change clean → heaviest |
|---|---|---|---|---|
| RGB only | 0.1711 | 0.2133 | 0.1841 | +0.0130 |
| RGB + thermal | 0.3088 | 0.2175 | 0.1785 | -0.1303 |
| Thermal minus RGB | +0.1377 | +0.0042 | -0.0056 | |

## mIoU

| Run | clean | smoke 0.6 | smoke 0.8 | Change clean → heaviest |
|---|---|---|---|---|
| RGB only | 0.2508 | 0.2455 | 0.1988 | -0.0520 |
| RGB + thermal | 0.2804 | 0.2652 | 0.2436 | -0.0369 |
| Thermal minus RGB | +0.0297 | +0.0197 | +0.0448 | |

Synthetic smoke shows relative robustness (does fusion degrade less than RGB?), not performance in real smoke.
