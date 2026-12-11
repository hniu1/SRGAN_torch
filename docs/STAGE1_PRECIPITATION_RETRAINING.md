# Stage 1 rainfall-only retraining

## Motivation

In the 2019 cascade (`cascade_2019_428352`), Tmax and Tmin reproduce Daymet's
fine-scale structure almost exactly, while rainfall is visibly smoother than
the reference. "Detail" below is log1p(field) minus the bilinear upsampling of
log1p of its own 5×5 block mean, measured on wet pixels:

| Stage | Detail std ratio (model/Daymet) | Detail correlation |
|---|---:|---:|
| Stage 1 rainfall (25 → 5 km) | 0.82 | 0.78 |
| Stage 2 rainfall (5 → 1 km) | 0.55 | 0.27 |
| Tmax, both stages | ≈1.00 | 0.98–0.99 |

Stage 2 rainfall currently comes from the 12,449-parameter direct adapter.
Some smoothing is already inherited from Stage 1. These experiments start with
Stage 1.

## Changes (backward compatible)

- `REFINEConfig.output_variables` (default `None` = predict every input). A
  rainfall-only model reads tmin/tmax/prcp but predicts prcp only, so it uses the full
  5.8M-parameter backbone without sharing it with temperature. Old checkpoints
  and configs are unchanged; `to_dict()` omits the field when unset.
- `Stage2NetCDFPatchDataset(target_variables=...)` reads HR targets only for
  the predicted variables.
- `MultivariableLoss(input_variable_names=..., precipitation_huber_beta=...)`:
  conservation reads the correct LR rainfall channel; the rainfall Huber transition
  is configurable (default 1.0 = original objective).
- `predict_full_field` handles models whose output and input channels differ.
- `pipeline_02_train.py`: `--output-variables`, `--precipitation-huber-beta`.
- `pipeline_03_evaluate.py` / `pipeline_04_infer*.py` explicitly reject
  `output_variables` checkpoints until the combined temperature + rainfall
  cascade is implemented.
- Tests: `tests/test_output_variables.py` (29-test suite passes).

Measured on 400 training patches, the normalized Stage 1 rainfall residual has a
wet-pixel median |r| of 0.055 and 90th percentile 0.29. Under the original
Huber beta of 1.0, nearly every residual therefore sits in the quadratic regime.

## Experiments

### First attempt: stalled (array `447742`, cancelled)

The first attempt used two runs, `stage1_prcp_decoupled_20261130` (original loss) and
`stage1_prcp_l1detail_20261130` (Huber beta 0.1, gradient weight 0.3). After
three epochs, both runs' rainfall validation loss was exactly the bilinear value
(0.04342). The original `stage1_lux_391896` run stalled at that value for
25 epochs before suddenly learning (0.0434 → 0.0263 at epoch 25). The stall
predates this work.

Cause: the decoder output layer is zero-initialized, so the backbone and
decoder body receive no rainfall gradient until the output weights grow.
They grow only if the untrained features already correlate with the target
residual. Temperature residuals correlate strongly with terrain, which is fed
directly into the upsampling fusion. Rainfall residuals do not, and at batch 4
the output-weight gradient is mostly zero-mean noise. Adam turns those tiny,
noisy gradients into lr-sized steps. With noisy predictions, the consistent
descent direction shrinks the residual, so the decoder's GELU inputs move into
the near-zero region. Measured decoder-body standard deviation fell from 0.26
at initialization to 0.007 after three epochs. This self-reinforcing collapse
makes "no rainfall detail" a stable trap. The fp32 and bf16 runs behaved the same.

CPU tests from fresh initialization (2,000 steps, batch 4) showed:

| Decoder | Body std | Validation rainfall loss |
|---|---:|---:|
| Original (zero output init) | 0.012 (collapsed) | stuck at 0.0457 |
| + GroupNorm | 0.37 | stuck |
| + output init std 0.01 | collapsed | stuck |
| + both | 0.60 | 0.0437 at step 2000 |
| GroupNorm, batch 32 | 0.38 | stuck |

The new options are `--decoder-norm` (`REFINEConfig.decoder_norm`) and
`--decoder-output-init-std`. `--init-from-model` warm-starts every layer and maps decoder
heads by variable name. It reproduces the original model's rainfall output exactly
(maximum difference 0.0). Legacy configs and checkpoints are unchanged.

### Second attempt (array `448137`, resumes `448138`, `448139`)

Both runs read tmin/tmax/prcp, predict prcp only, and use Huber beta 0.1 with
gradient weight 0.3. They keep core 8, halo 2, batch 4 and bf16 AMP. Variable
dropout is disabled.

| Run | Initialization | LR / schedule |
|---|---|---|
| `stage1_prcp_fresh_norm_20261130b` | from scratch, decoder GroupNorm, output init std 0.01 | 2e-4, 5 warmup epochs, ≤100 epochs, patience 20 |
| `stage1_prcp_warm_20261130b` | all layers from `stage1_lux_391896`; prcp head mapped | 5e-5, 1 warmup epoch, ≤40 epochs, patience 10 |

The warm run records `initial_validation.json` and saves its starting point
as the epoch −1 incumbent `best.pt`.

### Validation coverage

`_validation_origins` places four fixed validation patches in one row when
the grid is wide. With core 8, Stage 1 validation covers only the first 8 of
24 LR rows, and Stage 2 covers only an 8-row band of 120. Checkpoint
selection in all earlier runs, including the runs above, therefore used one edge
band of the domain. Full-field evaluation is unaffected.

## Stage 2 rainfall-only model (`slurm/train_stage2_precip_lux.slurm`)

Stage 2 is the main rainfall bottleneck (detail std ratio 0.55, correlation
0.27). Array `448382` (resume `448383`) trains a full rainfall-only model in place of the
12,449-parameter adapter. It reads tmin/tmax/prcp on the true 5 km grid,
predicts prcp only, and uses:

- core 32 and halo 4, giving 200 km of context (previously 60 km), two
  patches per day, batch 8;
- decoder GroupNorm with output init std 0.004 (Stage 1's 0.01 scaled to
  the smaller Stage 2 residual);
- rainfall Huber beta 0.02 and gradient weight 0.3. The normalized Stage 2
  wet-pixel |residual| has median 0.007 and 90th percentile 0.067
  (120 training patches);
- 12 fixed validation patches per day in a 3×4 grid covering about 47% of the
  domain, including the central band;
- LR 2e-4, three warmup epochs, at most 60 epochs, patience 12, bf16 AMP.

| Run | Initialization |
|---|---|
| `stage2_prcp_fresh_20261130` | from scratch |
| `stage2_prcp_bbwarm_20261130` | encoder from `stage2_lux_395028`; upsampling and decoder fresh |

Patch reads take about 0.36 s per sample per worker. The first test uses true
5 km inputs, so detail correlation directly measures how much 1 km rainfall
detail is predictable. Fine-tuning on Stage 1 predictions follows.

### Stage 2 early results (epoch 6, full validation fields)

Results cover 49 validation days (every 15th day of 2017–2018) with true 5 km
inputs, scored by `scripts/evaluate_stage1_precipitation.py`:

| Model | MAE | RMSE | Bias | Wet MAE | Heavy MAE | Detail std | Detail corr | Edge |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Current adapter (`stage2_precip_full_406381`) | 0.0804 | 0.3130 | −0.0018 | 0.2092 | 0.2452 | 0.70 | 0.73 | 0.87 |
| `stage2_prcp_fresh_20261130` | 0.0770 | 0.3371 | 0.0103 | 0.2039 | 0.2383 | 1.14 | 0.87 | 1.09 |
| `stage2_prcp_bbwarm_20261130` | 0.0779 | 0.3434 | 0.0031 | 0.2086 | 0.2381 | 1.18 | 0.88 | 1.12 |
| Bilinear | 0.1150 | 0.4402 | −0.0210 | 0.2815 | 0.3442 | 0.24 | 0.43 | 0.75 |

The new models place fine detail much better (correlation 0.73 → 0.87). They
slightly overshoot its amplitude (about 1.15× Daymet), which costs 8–10% RMSE.
These Stage 2 scores use true 5 km inputs; cascade performance with Stage 1
predictions as inputs is not yet measured.

## Stage 1 early results and cancellation

At epoch 4, the same full-field evaluation for Stage 1 showed:

- `stage1_prcp_warm_20261130b` (best at epoch 1) was within 1% of the original
  model: detail std 0.790 vs 0.776, correlation 0.678 vs 0.686.
- `stage1_prcp_fresh_norm_20261130b` (best at epoch 2) remained behind: MAE 0.3778
  vs 0.3532, detail std 0.703.

Both runs were cancelled (array `448137`) in favor of larger patches.

## Large-patch runs (`slurm/train_precip_large_lux.slurm`, array `448460`)

Both 12×12 training contexts (core 8, halo 2) are padded to 16×16 by the
8-cell attention windows, so 44% of window tokens were zeros during training
but not during full-field inference. The large-patch contexts are multiples of
8, about 600 km (the full domain height):

| Run | Stage | Core + halo | LR / HR context | Initialization |
|---|---|---|---|---|
| `stage1_prcp_large_fresh_20261130` | 1 | 16 + 4 | 24×24 / 120×120 | from scratch |
| `stage1_prcp_large_bbwarm_20261130` | 1 | 16 + 4 | 24×24 / 120×120 | encoder from `stage1_lux_391896` |
| `stage2_prcp_large_bbwarm_20261130` | 2 | 96 + 12 | 120×120 / 600×600 | encoder from `stage2_lux_395028` |

Stage 1 runs use four patches per day, batch 8, Huber beta 0.1 and output
init std 0.01. The Stage 2 run uses one patch per day, batch 4, Huber beta
0.02 and output init std 0.004. All runs use decoder GroupNorm, gradient
weight 0.3, LR 2e-4 with three warmup epochs, and six validation patches
per day that cover the whole domain. Patch reads are dominated by file
access rather than area, at about 0.03 s once cached for every size tested.

## Evaluation

`scripts/evaluate_stage1_precipitation.py` scores checkpoints on full
validation fields (2017–2018) with true coarse inputs. It reports MAE, RMSE,
bias, wet/heavy MAE, detail std ratio and correlation, and edge sharpness.
The 2019 test split stays reserved for the selected model.

The original Stage 1 checkpoint on every 15th validation day (49 days) scores:

| Model | MAE | RMSE | Wet MAE | Heavy MAE | Detail std | Detail corr | Edge |
|---|---:|---:|---:|---:|---:|---:|---:|
| `stage1_lux_391896` | 0.3532 | 1.0022 | 0.9088 | 1.1727 | 0.776 | 0.686 | 0.815 |
| Bilinear | 0.5644 | 1.4839 | 1.3787 | 1.9830 | 0.244 | 0.416 | 0.582 |
