| Run | Split | Role | Model | Encoder | Alignment | Val mIoU | Test mIoU | Test macro-F1 | Active IoU | Smoldering IoU | Δ test mIoU vs baseline |
|---|---|---|---|---|---|---|---|---|---|---|---|
| `graminoid_rgb_provided_b0_color` | graminoid | baseline | rgb | MiT-B0 | none (RGB-only) | 0.2984 | 0.2704 | 0.4145 | 0.3115 | 0.1080 | +0.0000 |
| `graminoid_cmx_gated_provided_b0_gray_clahe` | graminoid | final | cmx_gated | MiT-B0 | provided | 0.3496 | 0.2930 | 0.4434 | 0.3137 | 0.2530 | +0.0226 |
