# Brief: retrain REFINE precipitation for the North America domain

## Goal

Improve fine-scale rainfall detail in both cascade stages (Stage 1: 25 → 5 km,
Stage 2: 5 → 1 km) on the North America (NA) domain. Keep temperature
(tmin and tmax) unchanged; it is already good.

The target metric is **detail correlation**, together with the **detail std
ratio** (model / Daymet, ideally about 1.0). MAE, RMSE and bias must not get
worse by more than a few percent.

The method below was developed and validated on the TVA domain
(`artifacts/runs/tva_train1982_2016_val2017_2018_test2019_2019/`). The full
record is `docs/STAGE1_PRECIPITATION_RETRAINING.md`; you don't need to read it
to do this task.

## What works (apply all of these)

### 1. A dedicated rainfall-only model in each stage

Train a separate model that reads all inputs but predicts only rainfall:

```
--variables tmin tmax prcp --output-variables prcp --variable-dropout 0 --temperature-order-weight 0
```

The rainfall model then gets the full 5.8M-parameter backbone and its own
decoder, instead of sharing the backbone with temperature (Stage 1) or using
the 12k-parameter `DirectPrecipitationAdapter` (Stage 2). Temperature
continues to come from the existing combined model.

TVA Stage 2 result, with true 5 km inputs and 49 full validation days:

| Model | MAE | RMSE | Detail std ratio | Detail corr |
|---|---:|---:|---:|---:|
| Adapter (old) | 0.0804 | 0.3130 | 0.70 | 0.73 |
| Rainfall-only, fresh, 200 km patches | **0.0663** | **0.2876** | 1.10 | **0.89** |
| Bilinear | 0.1150 | 0.4402 | 0.24 | 0.43 |

### 2. Fix the training stall: decoder GroupNorm plus a small random output-layer start

With the default zero-initialized decoder output layer, rainfall training gets
stuck at the bilinear loss for many epochs, sometimes for good. Always use:

```
--decoder-norm --decoder-output-init-std 0.01    # Stage 1
--decoder-norm --decoder-output-init-std 0.004   # Stage 2
```

**Check:** within the first 2–3 epochs, the rainfall validation loss must fall
clearly below its epoch-0 (bilinear) value. If it sits at exactly that value,
the run has stalled: stop it and investigate rather than waiting.

### 3. Match the loss scale to the rainfall residual

Use `--gradient-weight 0.3` (encourages sharp spatial gradients) and set the
rainfall Huber transition `--precipitation-huber-beta` near the typical size
of the normalized residual (target minus bilinear, in log1p-standard units).
With the default beta of 1.0, the loss is effectively plain MSE, which favours
smooth output.

On TVA:

| Stage | Wet-pixel median abs. residual | 90th percentile | Beta used |
|---|---:|---:|---:|
| 1 | 0.055 | 0.29 | 0.1 |
| 2 | 0.007 | 0.067 | 0.02 |

**Measure these percentiles on NA training patches first.** If they differ
noticeably from TVA, rescale beta and the init std proportionally.

### 4. Patch size: about 200 km of context, a multiple of the attention window

- Stage 2: `--core-size 32 --halo 4`. The 40×40 LR context is a multiple of
  `--window-size 8`, so attention windows contain no zero padding.
- The old 12×12 contexts were 44% padding inside the attention windows.
- Do **not** go to about 600 km patches. They gave no detail gain, and Stage 2
  developed edge artifacts about 60 px deep at inference.
- For Stage 1, pick core + 2·halo as a multiple of 8, for example core 16 and
  halo 4.

### 5. Train Stage 2 from scratch, not from the combined model's encoder

On TVA, warm-starting Stage 2 from the combined model's encoder
(`--init-backbone`) gave a −0.041 bias and 35% worse MAE than training from
scratch.

For Stage 1, initializing the encoder from the existing combined Stage-1
checkpoint (`--init-backbone`) was best. Training from scratch was 9% worse in
MAE.

### 6. Validate over the whole domain

`_validation_origins` (`refine_downscaling/data.py`) spreads
`--validation-patches-per-day` across a grid. With few patches on a wide
domain, validation covers one edge band only, and checkpoint selection becomes
biased. On NA, set the count so patches span all rows and columns; compute the
layout before launching.

### Settings that worked on TVA (Stage 2)

```
--core-size 32 --halo 4 --patches-per-day 2 --validation-patches-per-day 12
--batch-size 8 --learning-rate 2e-4 --warmup-epochs 3 --epochs 60 --early-stop-patience 12
--gradient-clip 1.0 --amp
--embed-dim 96 --num-groups 6 --blocks-per-group 6 --num-heads 6 --window-size 8
```

Template script: `slurm/train_stage2_precip_lux.slurm`, task `fresh`. It
resumes from `last.pt` automatically and writes a `COMPLETE` marker.

## Realistic expectations (read before promising results)

- **Stage 1 barely improved on TVA.** Detail correlation stayed at about 0.68
  for every variant, so the existing combined Stage-1 model was already near
  what 25 km input supports. On NA, train one rainfall-only Stage-1 run with
  the settings above and keep it only if the full-field evaluation beats the
  existing model.
- **The Stage-2 gain mostly disappears in the cascade.** With true 5 km input,
  Stage 2 reaches detail correlation 0.89. Fed with Stage-1 predictions in the
  2019 TVA cascade, the improvement was only 0.21 → 0.25 (detail std ratio
  0.50 → 0.58), and RMSE was 2.5% worse.
- **The next lever (untested): fine-tune Stage 2 on Stage-1 predictions.**
  Train Stage 2 with Stage-1 model output, generated for the training years,
  as its input, so it learns from the inputs it actually receives in the
  cascade. If time allows, do this after the true-input model is trained.
- Matching Daymet sharpness fully probably needs a generative (diffusion)
  stage. That is on hold and out of scope here.

## Steps

1. **Locate the NA data and checkpoints.** Find the NA prepared data
   (`manifest.json`: shapes, `scale_factor`, splits, transforms) and the
   existing NA combined Stage-1 and Stage-2 checkpoints.
   - `daymet/prepared/manifest.json` (0.25° → 1/24°, factor 6, 228×516 LR)
     may be NA or legacy; confirm before using it.
   - The TVA cascade is 25 → 5 → 1 km with ×5 per stage. NA may differ;
     adapt core and halo so contexts stay multiples of 8.
2. **Measure the rainfall residual percentiles on NA** (step 3 above) and set
   beta and the init std.
3. **Train the Stage-2 rainfall-only model from scratch.** Copy
   `slurm/train_stage2_precip_lux.slurm` to an NA version.
   - NA is much larger than TVA. Raise `--patches-per-day` or keep it as is
     and accept more steps per epoch. Check the time per epoch in the first
     hour.
   - Watch for the stall (step 2 above).
4. **Train the Stage-1 rainfall-only model**, encoder from the NA combined
   Stage-1 checkpoint.
5. **Evaluate on full validation fields** with
   `scripts/evaluate_stage1_precipitation.py` (`--checkpoint` is repeatable;
   use `--day-stride 15`).
   - Include the existing NA models and bilinear as baselines.
   - It reports MAE, RMSE, bias, wet and heavy MAE, detail std ratio, detail
     correlation and edge sharpness.
   - Check that it handles the NA grid and memory size. If full fields don't
     fit on the GPU, use tiling.
6. **Run the cascade on the test year.**
   - Run the existing pipeline to get Stage-1 output.
   - Replace rainfall with `scripts/infer_stage2_precipitation.py`. It copies
     the 1 km output, overwrites only prcp, and verifies that tmin and tmax
     are unchanged.
   - Compare with Daymet using `scripts/compare_cascade_precipitation.py`.
     Update its zoom region for NA.
   - `pipeline_03_evaluate.py` and `pipeline_04_infer*.py` deliberately
     reject `output_variables` checkpoints, so use these scripts instead.
   - If the new Stage-1 rainfall model is kept, write an equivalent
     prcp-replacement step for Stage 1.
7. **Optional:** fine-tune Stage 2 on Stage-1 predictions (see expectations
   above) and repeat step 6.
8. **Record the results** in a new `docs/` file, with a table like the ones
   above for each stage and the cascade.

## Rules

- Use `source scripts/lux_env.sh` and `PYTHONPATH=$PWD`.
- Run tests with `python -m unittest discover -s tests`; pytest isn't
  installed. All tests must pass after any code change.
- Keep 2019 (or the NA test split) out of model selection. Select on
  validation only.
- Don't overwrite existing run directories or checkpoints; use new tagged run
  names.
- Report numbers as measured, including results that got worse.
