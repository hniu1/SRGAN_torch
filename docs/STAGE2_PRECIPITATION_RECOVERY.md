# Stage 2 precipitation recovery

## Spatial-detail diagnosis (November 30, 2026)

The four weekly figures in `cascade_2019_428352/weekly_statistics` show
rainfall smoothing that is measurable in the saved daily fields as well as
the weekly means. Read-only diagnostic job `447682` compared the current
cascade, log-space bilinear enlargement of its Stage 1 outputs, and the same
deployed rainfall adapter supplied with reference 5 km inputs. No weights,
normalization specifications, or inference products were changed.

Results use the TVA polygon within the original domain, excluding the outer
55 1 km pixels / 10 5 km pixels so boundary effects do not drive the diagnosis.
Ratios below pool squared adjacent-pixel increments across the four weekly
means; 1 is the reference gradient amplitude, not a claim of perfect accuracy.

| Case | Weekly gradient amplitude / reference |
| --- | ---: |
| Stage 1 rainfall against 5 km reference | 0.781 |
| Bilinear enlargement of predicted 5 km rainfall against 1 km reference | 0.452 |
| Current 1 km cascade rainfall | 0.606 |
| Stage 2 rainfall with reference 5 km inputs | 0.812 |
| Current cascade Tmax | 1.005 |
| Current cascade Tmin | 0.988 |

Within aligned 5x5 1 km blocks, rainfall anomaly RMS is 0.633 of reference
for the cascade and 0.798 with reference 5 km inputs. Daily rainfall gradient
ratios are 0.665 and 0.860, respectively, so weekly aggregation alone does
not explain the missing structure. Mean weekly rainfall MAE falls from
0.3519 to 0.0822 mm/day when reference 5 km inputs replace Stage 1 predictions;
this demonstrates substantial upstream sensitivity, not that retraining can
recover every detail lost at 25 km. In the July weekly maps, the spatial P99
is already close to reference (19.32 vs 19.49 mm/day), despite muted gradients.

The active Stage 2 rainfall path bypasses the Swin decoder: it predicts a
residual from bilinearly interpolated climate variables, HR terrain and season
through three 3x3 convolutions (32 hidden channels, 12,449 parameters, a 7x7
HR-feature receptive field). Temperature uses the transformer representation
and learned upsampling. Increasing transformer depth alone will not enlarge
the active rainfall branch. The original rainfall decoder is retained for
checkpoint compatibility but was previously diagnosed as nearly collapsed;
simply turning off the adapter is not a trained replacement.

Checkpoint/manifest compatibility passed. The Stage 2 log1p-standard
normalization (mean 0.6831451, std 1.1318479) round-trips 0–200 mm/day to within
4.58e-5 mm/day. Normalization is spatially pointwise and does not itself blur
neighbors. However, applying Huber, MAE and gradient objectives entirely in
log space compresses high-intensity differences. Its contribution relative
to architecture and input error still requires controlled training ablations.
Conservation constrains block means rather than requiring a spatially uniform
field; the earlier conservation-removal diagnostic did not solve recovery.

Recommended experiments use 1982–2016 training and 2017–2018 validation:
rainfall-only structural/intensity loss ablations at both stages; Stage 2
training with Stage 1 predictions (preferably out-of-fold) mixed with reference
inputs; and a dedicated multiscale rainfall encoder/decoder with HR terrain
fusion in place of the small correction branch. Keep temperature paths frozen
and check temperature validation after upstream changes. Initially retain the
existing log normalization, add scaled physical-unit and multiscale gradient
terms, balance wet/heavy-rain examples, and retain a water-conservation check.
Select on spatial-detail and distributional scores alongside MAE/RMSE, rather
than increasing sharpness alone. A stochastic residual branch is a later option
if realistic unresolved variability is required.

Diagnostic artifacts: `artifacts/diagnostics/precipitation_smoothing_447682/`
contains `report.json`, daily/weekly `detail_metrics.csv`, cached weekly fields,
and `spatial_detail_comparison.png`. Reproduce with
`slurm/diagnose_precipitation_smoothing_lux.slurm`.

The low-learning-rate run (`stage2_lux_395028`, base LR `5e-5`) improved
temperature training but left the precipitation residual essentially zero.
The original checkpoints are preserved.

## Diagnosis

Job `406308` compared four FP32 experiments on 16 fixed training patches and
32 fixed validation patches. Updating the full model could reduce training
precipitation loss by roughly 9–10%, so the precipitation objective was
differentiable. Removing conservation did not fix validation performance.
Resetting the precipitation decoder, with or without input normalization,
also failed to improve validation. Updating the shared representation for
precipitation alone degraded temperature losses.

Job `406316` compared a fresh original decoder against a small direct-input
precipitation adapter while freezing the existing model. It used 256 training
patches across the training years and domain. Checkpoint selection used 256
validation patches; a disjoint 256-patch validation subset was evaluated after
selection. These results are consistent with the shared representation having
lost useful precipitation information; they do not establish a unique cause.

The direct adapter receives bilinear climate inputs, high-resolution terrain,
elevation anomaly and season. Two 32-channel convolution layers and a
zero-initialized output predict a precipitation residual. Temperature decoders
and the shared representation remain frozen. Conservation stays enabled at
its original weight, `0.05`.

At the selected step (1900 of 2000, AdamW LR `5e-4`), improvements over the
low-LR source checkpoint were:

| Metric | Selection subset | Separate validation subset |
|---|---:|---:|
| Precipitation data loss | 18.85% | 18.61% |
| Rainfall MAE | 9.39% | 7.76% |
| Rainfall RMSE | 12.71% | 10.37% |
| Wet-pixel MAE (target ≥1 mm/day) | 6.00% | 4.56% |
| Heavy-rain pixel MAE (target ≥10 mm/day) | 4.47% | 1.71% |

The fresh original decoder stayed near bilinear performance. The adapter
experiment's `total` is the precipitation objective including conservation;
it is not the full three-variable validation total.

Detailed reports:

- `artifacts/diagnostics/stage2_precip_406308/report.json`
- `artifacts/diagnostics/stage2_precip_adapter_406316/report.json`

## Full standard validation

Job `406370` completed successfully, comparing the source and adapted models in FP32 over all 730
validation days (2017–2018), with four standard patches per day (2920 patches).
It checks transformed loss, rainfall MAE/RMSE/bias, wet/heavy rainfall errors,
and exact temperature-output preservation. Results and a passing packaged
checkpoint go to:

`artifacts/runs/tva_train1982_2016_val2017_2018_test2019_2019/stage2_precip_adapter_406370/`

`validation.json` records the passing result, and `best.pt` contains the
packaged model. All temperature outputs were exactly unchanged. Across
4,326,710 valid pixel-time samples:

| Metric | Low-LR source | Recovered model | Improvement |
|---|---:|---:|---:|
| Precipitation data loss | 0.00908304 | 0.00722695 | 20.43% |
| Full three-variable total loss | 0.01012976 | 0.00798650 | 21.16% |
| Rainfall MAE (mm/day) | 0.141543 | 0.123887 | 12.47% |
| Rainfall RMSE (mm/day) | 0.676578 | 0.590805 | 12.68% |
| Rainfall bias (mm/day) | -0.033609 | -0.007840 | — |
| Wet-pixel MAE (mm/day) | 0.393676 | 0.357893 | 9.09% |
| Heavy-rain pixel MAE (mm/day) | 0.491850 | 0.438979 | 10.75% |
| Precipitation conservation penalty | 0.01334990 | 0.00760630 | 43.02% |

Both models used identical batches, masks, precision, transforms and objective
weights. Temperature ordering was not enforced in this comparison; the order
penalty was identical (`6.94e-6`). Precipitation MAE/RMSE use nonnegative physical
rainfall. Wet/heavy counts were 1,324,851 and 674,229, respectively.

These are validation patch results, not full-field or
held-out test-year results. The 2019 test split remains untouched.

## Training and checkpoint compatibility

The adapter is optional (`REFINEConfig.precipitation_adapter`, default false).
Existing checkpoints retain their original architecture and behavior.
The packaged adapter checkpoint uses the ordinary `REFINE` loader and existing
inference/evaluation pipelines. It contains no optimizer state; use
`--init-model`, not `--resume`, for further training.

To train only the adapter from an existing compatible model in a new run:

```bash
python pipeline_02_train.py \
  --data-dir daymet/prepared/tva_train1982_2016_val2017_2018_test2019_2019/stage2 \
  --run-dir artifacts/runs/stage2_precip_adapter_finetune \
  --init-model SOURCE_CHECKPOINT.pt \
  --precipitation-adapter --adapter-only \
  --num-groups 6 --blocks-per-group 6 \
  --learning-rate 5e-4
```

The adapter learning rate applies only to the new rainfall branch; the
temperature model's parameters are frozen. The quick experiment used FP32.
The normal trainer still supports `--amp`, but the recovered candidate is
validated in FP32.

Verification: the repository test suite passed, including synthetic precipitation
learning, exact preservation of trained temperature outputs, legacy config
loading and adapter checkpoint round trips. All three focused adapter checks
also passed after the final freezing adjustment, including precipitation-only
models having no unused trainable backbone parameters. A separate one-epoch CLI smoke
check verified `--init-model --precipitation-adapter --adapter-only`, an
optimizer update, unchanged source weights, and checkpoint reload.

## Full-data adapter training

On November 9, 2026, job `406381` was submitted using
`slurm/train_stage2_precipitation_adapter.slurm` to fine-tune the recovered
adapter over all 1982–2016 training years. The shared model and temperature
heads remain frozen; only the adapter's 12,449 parameters are trainable.
Frozen layers also retain evaluation behavior during training.

- Initialization: recovered `stage2_precip_adapter_406370/best.pt`, using
  `--init-model` with a fresh optimizer and scheduler.
- AdamW peak LR `5e-4`, two warmup epochs, cosine decay, FP32, batch size 16.
- Eight random patches per training day; four fixed patches per validation
  day over 2017–2018. Conservation weight remains `0.05`.
- Up to 30 epochs, early stopping after five epochs without improvement.
- One Lux GPU, allocation `geo172`, partition `batch`, 12-hour limit.
- New output directory:
  `artifacts/runs/tva_train1982_2016_val2017_2018_test2019_2019/stage2_precip_full_406381/`.
- Logs: `logs/stage2_precip_train-406381.out` and `.err`; submission details:
  `logs/stage2_precip_train-406381.submission.json`.

Before optimization, the trainer measures the initialization on its validation
loader, records `initial_validation.json`, and saves a resumable incumbent
`best.pt` at epoch `-1`. Only a validation improvement replaces this checkpoint.
Completed epochs save `last.pt`, including optimizer/scheduler state, and
`history.jsonl`. Reaching the time limit may require a later continuation from
`last.pt`; reaching early stopping is a completed training run.

The next quality check is whether full-data training improves on the recovered
model while keeping temperature weights and validation outputs unchanged.
The test split remains reserved for the final selected model.

## Full-field boundary correction (November 21, 2026)

The first full-year 2019 cascade (`cascade_2019_428282`) revealed very large
rainfall predictions along the outer domain boundary. Its peak was
408,749 mm/day and its full-field rainfall RMSE was 36.9743 mm/day. The adapter
had only been supervised inside patch cores surrounded by reflected context;
ordinary full-field evaluation instead exposed its convolutions to zero
padding at the edge. The log-space rainfall correction amplified this mismatch
when transformed back to physical units.

For adapter-equipped models, `refine_downscaling.inference.predict_full_field` supplies reflected native
LR and HR context to the precipitation adapter before interpolation and
convolution, then crops to the original grid. At 5x scaling, only the outer
five HR pixels are replaced. All temperatures and interior rainfall predictions
retain their original values exactly. This changes inference boundary handling;
model weights, checkpoint format and the patch-training forward pass are
unchanged. Both `pipeline_03_evaluate.py` and `pipeline_04_infer.py` use the helper.
The first correction left models without an adapter on their original path;
the upstream correction below extends context handling to their rainfall heads.

GPU diagnostic job `428318` compared three 2017 validation days and four
previously identified 2019 outlier days. On the worst 2019 day, the maximum
fell from 408,749 to 169.525 mm/day and RMSE fell from 504.792 to 2.536 mm/day.
All seven checks verified identical temperature and interior rainfall outputs.
The diagnostic is reproducible with `scripts/check_precipitation_boundary.py`;
its report is `artifacts/diagnostics/precipitation_boundary_reflection/report.json`.
Two focused tests cover constant-field edge artifacts and agreement with
reflected training-patch context at a domain corner. The 21-test repository
suite passed.

Job `428320` reran all 365 days with the existing Stage 1 and Stage 2 best
checkpoints and saved a separate `cascade_2019_428320` directory. Its first
comparison stopped on bitwise temperature differences from GPU roundoff;
completion job `428344` scored those finished predictions with an explicit
roundoff tolerance and generated the annual figures. The comparison rejects temperature differences
larger than 1e-5 °C (to allow FP32 roundoff across GPU nodes),
changed rainfall outside the boundary strip, or changed finite-value coverage.
The original inference files remain available for comparison.

Across all 365 days, corrected rainfall MAE is 0.383254 mm/day (previously
0.483848), RMSE is 1.164709 mm/day (previously 36.974295), and bias is
0.060356 mm/day. The maximum is 195.916 mm/day, compared with a reference
maximum of 174.240 mm/day. There are zero changed interior rainfall pixels.
Independent-run temperature differences never exceed 3.815e-6 °C, and all
240,616,030 valid pixel-days per variable retain their coverage.

The annual figures now use explicit common REFINE/reference color ranges:

| Variable | Mean field | Percentile field | Mean difference | Percentile difference |
| --- | --- | --- | --- | --- |
| Precipitation (mm/day) | 2–8 | P95: 10–45 | ±2 | ±5 |
| Tmax (°C) | 12–28 | P95: 20–40 | ±0.5 | ±1 |
| Tmin (°C) | 0–18 | P05: −16–6 | ±0.5 | ±1 |

Colorbar extensions indicate saturated values; every panel prints its full
data range. All daily values, including dry days, enter the temporal rainfall
percentile. The saved statistics are not clipped to the displayed color ranges.

### Upstream Stage 1 context

The first corrected annual map exposed a milder edge band already present in
Stage 1 predictions: mean rainfall bias at distance one 5 km pixel from the
edge was 0.666 mm/day, declining to 0.008 mm/day at distance seven. Correcting
only the Stage 2 adapter therefore removed the extreme spikes but could not
remove this inherited bias.

For models without a rainfall adapter, the full-field helper now evaluates a
second pass with reflected native LR/HR context. Padding by one whole attention
window preserves the window alignment on the original grid. Only the rainfall
residual in the outer two coarse cells is replaced (ten 5 km pixels in Stage 1);
the original bilinear baseline, temperatures and interior rainfall are retained.
The zero-residual baseline property and checkpoint compatibility are preserved.
The patch-training forward pass and all trained weights are unchanged.

GPU jobs `428347` and `428350` checked nine fixed validation days across both
2017 and 2018. The residual correction reduced edge MAE on eight of nine days
and substantially reduced wet-day bias. For example, on 2017 day 92, edge MAE
fell from 1.813 to 0.733 mm/day and bias from 1.552 to 0.147 mm/day. These are
validation diagnostics, not retraining or adjustment of the learned weights.
The report is `artifacts/diagnostics/precipitation_boundary_reflection/stage1_report.json`.
All 22 repository tests passed, including an additional legacy-model context
test.

Job `428352` applies both corrections over 2019 and produces the final
`cascade_2019_428352` outputs and figures. Each inference call preserves its
temperature heads for identical inputs. In the cascade, corrected Stage 1
rainfall is also an input to Stage 2's joint temperature backbone, so small
downstream temperature changes are expected and measured. The final comparison
checks unchanged coverage, unchanged Stage 1 temperatures to FP32 tolerance,
and rainfall differences inside/outside the affected strips (ten pixels in
Stage 1; 55 pixels in Stage 2 including propagated input/interpolation/adapter
context). Repeated FP32 backbone passes can perturb independent-run values
slightly, and the cascade can amplify tiny upstream rainfall differences.
Same-input preservation is verified directly in the model tests and validation
diagnostics; the downstream comparison reports all independent-run differences
instead of requiring identity after upstream inputs have changed.

Final scoring completed in job `428360`, following the initial strict-comparison
stops in jobs `428352` and `428358`. The final 1 km rainfall MAE is
0.354058 mm/day, RMSE is 1.093181 mm/day, and bias is 0.009931 mm/day; maximum
rainfall is 173.769 mm/day. Temperature MAEs remain 0.048437 °C (Tmin) and
0.048204 °C (Tmax). Maximum downstream temperature changes are 0.002003 °C
and 0.001270 °C, respectively. All days and valid-pixel coverage are unchanged.
The full metric reports and annual figures are under `cascade_2019_428352`.
