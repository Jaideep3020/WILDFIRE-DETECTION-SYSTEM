# HotSight ablation results

Selection uses validation mIoU only. Test scores are reported, never used for choices.

## Step baseline

| run | val mIoU | chosen |
|---|---|---|
| graminoid_rgb_provided_b0_color | 0.2984 | yes |

## Step fusion

| run | val mIoU | chosen |
|---|---|---|
| graminoid_rgb_provided_b0_color | 0.2984 |  |
| graminoid_rgb_provided_b0_color | 0.2984 |  |
| graminoid_cmx_gated_provided_b0_color | 0.3484 | yes |

## Step registration

| run | val mIoU | chosen |
|---|---|---|
| graminoid_cmx_gated_provided_b0_color | 0.3484 | yes |
| graminoid_cmx_gated_xoftr_fallback_b0_color_weightsfinetuned | 0.3400 |  |

## Step preprocessing

| run | val mIoU | chosen |
|---|---|---|
| graminoid_cmx_gated_provided_b0_color | 0.3484 |  |
| graminoid_cmx_gated_provided_b0_gray_clahe | 0.3496 | yes |

## Step regularization

| run | val mIoU | chosen |
|---|---|---|
| graminoid_cmx_gated_provided_b0_gray_clahe | 0.3496 | yes |
| graminoid_cmx_gated_provided_b0_gray_clahe_thermal_dropout0p0 | 0.3448 |  |
| graminoid_cmx_gated_provided_b0_gray_clahe_rgb_corruption_probability0p0 | 0.3266 |  |

## Final configuration

`{'model.name': 'cmx_gated', 'model.backbone': 'mit_b0', 'data.thermal_repr': 'gray_clahe'}`

| run | val mIoU | test mIoU | test macro-F1 | Active IoU | Smoldering IoU | test mIoU vs baseline |
|---|---|---|---|---|---|---|
| graminoid_rgb_provided_b0_color | 0.2984 | 0.2704 | 0.4145 | 0.3115 | 0.1080 | 0.0000 |
| graminoid_cmx_gated_provided_b0_gray_clahe | 0.3496 | 0.2930 | 0.4434 | 0.3137 | 0.2530 | 0.0226 |

Full tables: `registration_summary.csv`, `ablation_summary.csv`, `robustness_summary.csv`. Segmentation masks and overlays: `<run>/evaluation/test/predictions/`.
