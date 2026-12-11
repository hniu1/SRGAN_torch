# Precipitation improvement results and recommended models (TVA)

Domain and split: `tva_train1982_2016_val2017_2018_test2019_2019`.
Checkpoints: `artifacts/runs/tva_train1982_2016_val2017_2018_test2019_2019/`.

## Recommended models for future downscaling

| Stage | Variables | Checkpoint | Notes |
|---|---|---|---|
| 1 (25 → 5 km) | tmin, tmax, **prcp** | `stage1_lux_391896/best.pt` | Combined model. None of the rainfall retraining variants beat it on rainfall detail. |
| 2 (5 → 1 km) | tmin, tmax | `stage2_lux_395028/best.pt` | Temperature only; its rainfall output is replaced (next row). |
| 2 (5 → 1 km) | **prcp** | `stage2_prcp_fresh_20261130/best.pt` | New rainfall-only model (epoch 58 of 60), trained from scratch. Replaces the old adapter. |

`stage2_precip_full_406381` (the old Stage-2 rainfall source) is
`stage2_lux_395028` plus a 12k-parameter rainfall adapter. Its temperature
weights are byte-identical to `stage2_lux_395028`, so temperature output is
the same whichever of the two is used.

### How to run the cascade

1. **Stage 1:** run the normal pipeline with `stage1_lux_391896`, which writes
   `predicted_005deg.nc`.
2. **Stage-2 temperature:** run the normal Stage-2 pipeline with
   `stage2_precip_full_406381` (or `stage2_lux_395028`). This writes
   `predicted_001deg.nc`.
3. **Stage-2 rainfall:** replace the rainfall in that output with the new
   model:

```bash
source scripts/lux_env.sh
PYTHONPATH=$PWD python scripts/infer_stage2_precipitation.py \
  --checkpoint artifacts/runs/tva_train1982_2016_val2017_2018_test2019_2019/stage2_prcp_fresh_20261130/best.pt \
  --data-dir daymet/prepared/tva_train1982_2016_val2017_2018_test2019_2019/stage2 \
  --stage1-predictions <cascade>/predicted_005deg.nc \
  --template <cascade>/predicted_001deg.nc \
  --output <new_dir>/predicted_001deg.nc
```

The script overwrites only `prcp` and checks that tmin and tmax are unchanged.
`pipeline_03_evaluate.py` and `pipeline_04_infer*.py` reject rainfall-only
checkpoints, so step 3 must use this script.

Example output for 2019:
`artifacts/inference/tva_train1982_2016_val2017_2018_test2019_2019/cascade_2019_prcp_stage2_fresh/`.

## How much rainfall improved

**Detail** is log1p(rain) minus the bilinear upsampling of log1p of its own
5×5 block mean, on wet blocks. Two numbers describe it:

- **Detail std ratio:** how much fine-scale texture there is compared with
  Daymet (1.0 means the same amount).
- **Detail correlation:** whether the texture is in the right place.

### Stage 2 alone, with true Daymet 5 km input

This measures the model itself. Data: 49 validation days (2017–2018, every
15th day), full domain.

| Model | MAE (mm/d) | RMSE | Bias | Wet MAE | Heavy MAE | Detail std ratio | Detail corr |
|---|---:|---:|---:|---:|---:|---:|---:|
| Old adapter (`stage2_precip_full_406381`) | 0.0804 | 0.3130 | −0.002 | 0.2092 | 0.2452 | 0.70 | 0.73 |
| **New (`stage2_prcp_fresh_20261130`)** | **0.0663** | **0.2876** | 0.003 | **0.1757** | **0.2197** | 1.10 | **0.89** |
| Bilinear | 0.1150 | 0.4402 | −0.021 | 0.2815 | 0.3442 | 0.24 | 0.43 |

Compared with the old adapter:

- MAE is 18% lower, RMSE 8% lower, and heavy-rain MAE 10% lower.
- Detail correlation rises from 0.73 to 0.89.
- Texture amount rises from 70% to 110% of Daymet's.

### Full cascade, 2019 test year

Daymet 25 km goes through Stage 1 and then Stage 2, so this is the realistic
use case. Data: 365 days, full domain.

| Model | MAE (mm/d) | RMSE | Bias | Detail std ratio | Detail corr | Edge sharpness |
|---|---:|---:|---:|---:|---:|---:|
| Old (adapter) | 0.3541 | 1.0932 | 0.010 | 0.50 | 0.21 | 0.69 |
| **New** | 0.3584 | 1.1201 | 0.006 | 0.58 | 0.25 | 0.73 |

Selected weeks (16–22 of each month; daily scores, then the weekly-mean
pattern correlation):

| Week | Detail std ratio, old → new | Detail corr, old → new | Weekly-mean pattern corr, old → new |
|---|---|---|---|
| Jan | 0.44 → 0.54 | 0.18 → 0.23 | 0.985 → 0.984 |
| Apr | 0.49 → 0.59 | 0.17 → 0.22 | 0.991 → 0.990 |
| Jul | 0.50 → 0.56 | 0.23 → 0.26 | 0.979 → 0.978 |
| Nov | 0.46 → 0.58 | 0.20 → 0.24 | 0.993 → 0.993 |

In the cascade:

- Texture amount rose 16% (0.50 → 0.58) and detail correlation rose from 0.21
  to 0.25.
- MAE is 1% higher and RMSE 2.5% higher.
- Weekly-mean patterns are unchanged.
- Maps are somewhat sharper, but still clearly smoother than Daymet.

Figures:
`artifacts/inference/tva_train1982_2016_val2017_2018_test2019_2019/cascade_2019_prcp_stage2_fresh/comparison/`
and `.../weekly_statistics/`.

### Stage 1, with true Daymet 25 km input

Data: 49 validation days.

| Model | MAE | RMSE | Detail std ratio | Detail corr |
|---|---:|---:|---:|---:|
| **`stage1_lux_391896` (kept)** | 0.3532 | 1.0022 | 0.776 | 0.686 |
| `stage1_prcp_large_bbwarm_20261130` | 0.3499 | 0.9947 | 0.754 | 0.682 |
| `stage1_prcp_large_fresh_20261130` | 0.3854 | 1.0808 | 0.764 | 0.660 |
| Bilinear | 0.5644 | 1.4839 | 0.244 | 0.416 |

No rainfall-only Stage-1 variant improved detail. `large_bbwarm` is about 1%
better in MAE and RMSE, but adding a second Stage-1 model isn't worth it, so
the combined model stays.

## Why the cascade gain is small

Given true 5 km input, the new Stage 2 places fine detail well (correlation
0.89). Given Stage-1 output, it can't, because the fine-scale rainfall
information isn't in the 25 km input. A deterministic model then predicts the
average of the possible fields, which is smooth.

Possible next steps:

- Fine-tune Stage 2 on Stage-1 predictions (a small, likely gain; untested).
- Add a generative (diffusion) residual stage (Daymet-like texture; on hold).

## Temperature (unchanged, for reference)

2019 cascade, `cascade_2019_428352`:

| Stage | tmin MAE / RMSE (°C) | tmax MAE / RMSE (°C) |
|---|---|---|
| 1 | 0.044 / 0.074 | 0.043 / 0.074 |
| 2 | 0.048 / 0.083 | 0.048 / 0.084 |
