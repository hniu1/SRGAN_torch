# REFINE: How the Model Works and How It Is Validated

## Introduction

> REFINE is a terrain-informed machine-learning downscaling model. It combines daily minimum temperature, maximum temperature and precipitation with elevation, location and season to estimate finer-resolution weather fields. Our TVA implementation uses two stages, from approximately 25 km to 5 km and then to 1 km. We train on historical Daymet pairs and evaluate against Daymet from years excluded from weight training. The results demonstrate reconstruction skill, while independent observational validation and assessment of rainfall extremes remain important next steps.


## How the model works

### Two-stage downscaling

The sequence used for the current TVA plots is:

**0.25° Daymet → Stage 1 → 0.05° fields → Stage 2 → 0.01° fields**

These are nominally called **25 → 5 → 1 km**. The output is a latitude–longitude grid rather than an exact 1 km square grid.

Each stage receives:

- That day's **tmin, tmax and precipitation**.
- Elevation on the coarse and fine grids, including the difference between fine elevation and interpolated coarse elevation.
- Normalized position coordinates and a valid-data mask.
- Day-of-year information representing season.

The model learns relationships among the three weather variables. A **SwinV2-style transformer** exchanges information among neighboring locations, with shifted attention windows allowing communication across window boundaries. Learned upsampling and reconstruction layers produce the finer fields.

The architecture draws on the published [Swin Transformer V2 approach](https://openaccess.thecvf.com/content/CVPR2022/html/Liu_Swin_Transformer_V2_Scaling_Up_Capacity_and_Resolution_CVPR_2022_paper.html). That architecture paper does **not** validate our weather-downscaling implementation.

The prediction starts from an interpolated coarse field and adds a learned correction. For precipitation, this happens in **log-transformed space**, helping accommodate its strongly skewed distribution.


### What terrain and seasonal information contribute

Elevation helps identify geographically repeatable patterns, such as differences between mountains and valleys. It cannot uniquely identify a particular day's fine-scale storm pattern.

The current model uses **one day at a time**. Seasonal information is included, but preceding and following days are not. It does not currently receive wind, humidity or pressure fields.

## How the model learns

Training pairs come from fine-resolution Daymet and its spatially coarsened versions. The model learns to reconstruct detail removed by coarsening.

For these TVA checkpoints, the split is:

| Purpose | Years |
| --- | --- |
| Weight training | **1982–2016** |
| Validation and checkpoint selection | **2017–2018** |
| Test-year evaluation | **2019** |

Normalization statistics are fitted using the training years. The training domain is a rectangle surrounding TVA, rather than only grid cells inside the service-area polygon.

Training penalizes errors in individual values and spatial gradients. Additional penalties encourage:

- **tmin ≤ tmax**.
- Consistency between coarse precipitation and aggregated fine precipitation.

The precipitation consistency term is a **soft penalty**, not an exact conservation guarantee. Exported rainfall is nonnegative, and temperature ordering is explicitly enforced in the inference runs. These output checks should not be presented as proof that the unconstrained model always learns those properties.

## Quantitative evidence available now

### Full-year 2019 evaluation on the original domain

The existing full-year 2019 cascade evaluation on the **original rectangular domain** reports:

| Variable | Daily MAE | Daily RMSE | Mean bias |
| --- | ---: | ---: | ---: |
| Tmin | 0.0484 °C | 0.0826 °C | −0.0022 °C |
| Tmax | 0.0482 °C | 0.0838 °C | +0.0008 °C |
| Precipitation | 0.3541 mm/day | 1.0932 mm/day | +0.0099 mm/day |

- **MAE:** average absolute error.
- **RMSE:** error measure that gives greater weight to large errors.
- **Bias:** average prediction minus reference; positive means overprediction.

These compare daily predictions with Daymet over **365 days**, using approximately **240.6 million valid grid-cell–day pairs per variable**. Those pairs are spatially and temporally correlated; they are not 240.6 million independent observations.

**These numbers are not TVA-polygon-only scores, and they are not scores for the new expanded-domain, 28-day run.** They also do not establish performance outside this dataset, domain and period.

**Key full-year evaluation results:** Across all 365 days of 2019 and 240,616,030 valid grid-cell–day pairs per variable, precipitation MAE was **0.3541 mm/day**, RMSE was **1.0932 mm/day**, and mean bias was **+0.0099 mm/day**. Predicted maximum daily precipitation was **173.77 mm/day**, compared with **174.24 mm/day** in Daymet. Tmin and Tmax MAEs were **0.0484 °C** and **0.0482 °C**, respectively. These results measure Daymet reconstruction on the original rectangular domain; they are not independent-station accuracy estimates or scores for the new 28-day TVA-only products.


### 0.25° → 0.01° comparison with bilinear interpolation

REFINE and the baseline both start from the **same 0.25° Daymet inputs** and are evaluated against **0.01° Daymet**. The baseline is direct bilinear interpolation in physical units. The results below describe the complete downscaling process, without separate stage scores.

The evaluation covers **January, April, July and November 16–22, 2019: 28 days**, using daily values rather than weekly averages. Both methods use identical valid grid-cell centers inside the **TVA service-area polygon**: **197,542 cells × 28 days = 5,531,176 grid-cell–day pairs per variable**. Errors are pooled without area weighting. These samples are spatially and temporally correlated.

#### MAE and improvement

| Variable | Bilinear MAE | REFINE MAE | MAE reduction |
| --- | ---: | ---: | ---: |
| Tmin (°C) | 0.174940 | 0.045973 | **73.72%** |
| Tmax (°C) | 0.198774 | 0.046812 | **76.45%** |
| Precipitation (mm/day) | 0.886099 | 0.351338 | **60.35%** |

Error reduction = **100 × (baseline error − REFINE error) / baseline error**. Positive percentages mean lower REFINE error. Bias is prediction minus Daymet; smaller absolute bias is better.

**Main result:** For 0.25° → 0.01° downscaling on these 28 TVA days, REFINE reduces precipitation MAE by **60.35%**. Tmin and Tmax MAEs decrease by **73.72%** and **76.45%**, respectively.


Temperature ordering is enforced in REFINE outputs, and all scored exported rainfall is nonnegative. This is a selected-date, retrospective Daymet reconstruction benchmark; it does not establish full-year improvement, independent-station accuracy, reliable storm extremes or ERA5 transfer skill.

### Recent expanded-domain weekly results

The recent run contains **28 daily predictions**: January, April, July and November 16–22, 2019. Seven daily fields are averaged at each grid cell to produce each weekly mean.

The products passed checks for:

- Correct dates and seven-day averaging.
- Complete prediction coverage within the TVA service boundary, including its previously missing southern portion.
- Nonnegative rainfall and enforced temperature ordering.
- Correct plot exports and preservation of source data.


## Questions to be prepared for

### Is temperature really accurate to 0.05 °C?

That is the reconstruction error against Daymet in this experiment. It is not error against real-world temperature observations. Daymet itself is a modeled, station-based gridded product with its own uncertainty.

The [official Daymet documentation](https://daymet.ornl.gov/overview) describes the product. Daymet also provides [station-level cross-validation results](https://daacweb-prod.ornl.gov/DAYMET/guides/Daymet_V4_Stn_Level_CrossVal.html). Daymet's own validation does not substitute for independent validation of REFINE.

### Is 2019 completely independent?

It was excluded from weight training. However, we subsequently inspected 2019 results while diagnosing boundary artifacts and correcting inference handling. It is therefore a retrospective evaluation, rather than a completely untouched final blind test.

An additional untouched period would provide a stronger final test.

### Does REFINE outperform ordinary interpolation?

Yes, on the 28 selected 2019 days within TVA: the full cascade reduces daily MAE by **40.35% for precipitation, 73.72% for Tmin and 76.45% for Tmax** versus ordinary bilinear interpolation. The matched benchmark above reports the complete 0.25° → 0.01° comparison with direct bilinear interpolation. These results do not establish full-year or independent-observation improvement, and mean precipitation bias is slightly worse than the ordinary baseline.

### Does finer resolution mean all the small-scale detail is correct?

No. REFINE estimates detail supported by learned relationships. It is deterministic and does not currently provide alternative storm realizations or calibrated uncertainty.

Smooth rainfall outputs remain a limitation worth measuring explicitly. A fine grid alone does not demonstrate that storm locations, spatial variability or extremes are correct.

### Does elevation solve the ambiguity of fine-scale rainfall?

Elevation supplies useful geographic context, but the same coarse daily rainfall can accompany several different fine-scale storm patterns over the same terrain. Terrain narrows the possibilities without uniquely determining the event.

Neighboring-day inputs or additional atmospheric predictors could supply more information, but their benefit would need to be demonstrated through controlled comparisons.

### Are the outputs physically constrained?

They include physical-consistency penalties and output handling. Rainfall is nonnegative in the exported results, and temperature ordering is enforced. Coarse-to-fine rainfall consistency is encouraged during training rather than guaranteed exactly.

This is not a numerical atmospheric model solving the governing physical equations.

### Can we claim the same performance for ERA5 or future climate projections?

Not yet. Coarsened Daymet is closely related to the target Daymet. Other input products can have different biases and spatial characteristics and require their own evaluation.

### Has this implementation been independently or peer-review validated?

The evidence described here consists of repository experiments, validation diagnostics and retrospective Daymet evaluation. The records reviewed for this description do not establish independent or peer-reviewed validation of this particular implementation.

## Priorities for a stronger scientific validation

1. **Matched interpolation baseline:** completed for the full 0.25° → 0.01° downscaling on the 28 selected 2019 days. Extend this comparison to complete years and additional untouched evaluation periods.
2. **Additional untouched years:** test performance without using those results for model selection or inference adjustments.
3. **TVA-specific daily and extreme-rainfall assessment:** evaluate wet-day frequency, heavy-rain errors, upper percentiles, storm placement, spatial structure and coarse-to-fine consistency. Assess the newly added southern area separately.
4. **Independent observations:** compare with observations not used to construct the reference product, with attention to differences between point measurements and grid-cell estimates.
5. **Comparison with traditional downscaling methods:** comparing the bias with statistical downscaling and dynamic downscaling.
