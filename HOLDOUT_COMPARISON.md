# Holdout Comparison: 32×16 vs 64×32

**Question.** Would the wider 64×32 network have forecast the holdout year better than the selected 32×16 model?

**Short answer.** No. The wider model is slightly better on a *typical* hour, but worse on the overall error distribution and clearly worse on uncertainty. The 32×16 model remains the better choice for the risk-aware contract ranking.

**Important context.** The holdout year had already been read once for the frozen 32×16 model. This comparison reuses that same year, so it is a **post-hoc benchmark**, not a second clean model-selection run. The numbers are descriptive, not a new unbiased test.

**Superseded by Iteration 2.** This document compares network widths within the `domain` feature tier. A later comparison changed the feature tier instead, adding past-only spot-price features; the `price_history` 128×64 model is now the production model and is substantially better calibrated (95% coverage 93.4% vs 74.0%). See `REPORT.md` §12. The width conclusions below still hold for the domain tier, but this is a historical benchmark rather than the current model comparison.

## What was run

- Same 24 domain features, same development window (2023-12 → 2025-12), same holdout year (2025-12 → 2026-12), same 8,604 holdout hours.
- Same target standardisation, seed policy, optimiser, and regularisation.
- **32×16:** the selected model, trained for its 56-epoch final budget.
- **64×32, 56 epochs:** the same budget as 32×16. This is the fair “width only” comparison.
- **64×32, 190 epochs:** the budget the existing final-training rule would choose for this width (the last development fold’s best epoch on the final 17,399-row table). This is not a tuned 190-epoch model; it is what the current pipeline would have run.

NLL is a likelihood score: lower is better, and it rewards both an accurate mean and honest uncertainty. RMSE and MAE are in cents per kWh (c/kWh): lower is better. “Bias” below is actual minus predicted, so a positive value means the model underpredicted the year.

## Headline table

Native model units (VAT-exclusive target):

| Model | Epochs | Validation NLL | Validation RMSE | Holdout NLL | Holdout RMSE | Holdout MAE | Bias | 95% coverage |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **32×16 (selected)** | 56 | **1.079** | 2.962 | **4.93** | **3.95** | 2.51 | **+1.00** | **74.0%** |
| 64×32 (matched budget) | 56 | 1.099 | **2.869** | 7.97 | 4.09 | **2.46** | +1.41 | 67.4% |
| 64×32 (pipeline budget) | 190 | 1.099 | **2.869** | 13.63 | 4.23 | 2.47 | +1.66 | 60.2% |

VAT-inclusive prices (the table the contract simulator consumes):

| Model | Holdout NLL | Holdout RMSE | Holdout MAE | Median absolute error | 95th-percentile absolute error | R² | Mean predicted std | 90% coverage | 95% coverage |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **32×16 (selected)** | **5.16** | **4.96** | 3.15 | 1.95 | **9.51** | **0.621** | 2.53 | **68.1%** | **74.0%** |
| 64×32 (matched budget) | 8.20 | 5.14 | **3.09** | 1.75 | 10.13 | 0.594 | 2.05 | 61.8% | 67.4% |
| 64×32 (pipeline budget) | 13.85 | 5.30 | 3.10 | **1.63** | 10.53 | 0.567 | 1.52 | 54.3% | 60.2% |

## Reading the result in plain words

**The wider model is better at the “normal” hour.** Its average miss is slightly smaller (MAE 3.09 vs 3.15 VAT-inclusive) and its median miss is noticeably smaller (1.75 vs 1.95 c/kWh). On a typical low or medium price hour, 64×32 is a little sharper.

**The wider model is worse when it matters.** Its RMSE is higher (5.14 vs 4.96), its 95th-percentile absolute error is higher (10.13 vs 9.51), and it underpredicts the year’s price level more (+1.78 vs +1.26 c/kWh VAT-inclusive). RMSE and the tail error are dominated by the high-price hours, and those are exactly the hours a household cares about for risk.

**The error is mostly in the uncertainty, not just the mean.** The 64×32 model predicts a much smaller standard deviation (mean 2.05 vs 2.53 c/kWh VAT-inclusive) even though its errors are not smaller in the tail. As a result:

- Its NLL is 8.20 instead of 5.16.
- Its nominal 90% interval covers only 61.8% of hours instead of 68.1%.
- Its nominal 95% interval covers only 67.4% instead of 74.0%.

Neither model is well calibrated, but 32×16 is less overconfident.

**The pipeline-budget result is worse still.** At 190 epochs, the 64×32 variance head collapses further: mean predicted variance falls to 2.28, NLL rises to 13.63, and 95% coverage falls to 60.2%. This does not mean 190 epochs is inherently bad; it means the current final-training rule, which runs the last fold’s best epoch on a larger final table with no independent validation, is unstable for the wider network.

## What about the “43% average miss”?

You may have seen the earlier summary say the selected model’s average miss is about 43% of the average price. The arithmetic is right:

- VAT-exclusive: 2.51 / 5.77 = **43.4%**
- VAT-inclusive: 3.15 / 7.24 = **43.4%**

But that is **not** “43% of forecasts are wrong.” It is mean absolute error divided by mean price, and Finnish spot prices are highly skewed:

| Holdout fact | Value |
| --- | ---: |
| Mean actual price | 7.24 c/kWh |
| Median actual price | 4.21 c/kWh |
| Median absolute error | 1.95 c/kWh |
| Hours with actual price at or below 1 c/kWh | 18.2% |
| Hours with negative price | 0.9% |
| Hours missed by more than 5 c/kWh | 20.9% |
| Hours missed by more than 10 c/kWh | 4.3% |

So the model typically misses by about **2 c/kWh**, but a minority of extreme hours pulls the average up. It explains about **62% of holdout price variance**, and it clearly beats a constant forecast (development-mean constant: MAE 5.52, RMSE 8.52). That makes it a useful but imprecise model: fine for ranking contracts, not fine for precise budgeting or trading.

## What this means for the contract recommendation

**At the time of this comparison**, the contract result in `REPORT.md` was unchanged: the frozen 32×16 model still drove the forecast-vs-actual contract backtest, and spot was still the recommendation at every risk weight for both household profiles. Iteration 2 later replaced that model with `price_history` 128×64; the recommendation is the same, with the house regret moving from €46 to €51/yr.

The 64×32 comparison was not fed through the contract simulator. Because 64×32 predicts a narrower standard deviation while its actual tail errors are larger, using it would make the 95% worst-case cost look smaller than the evidence supports. That is a reason not to replace the frozen model without recalibrating its variance head first — and it is consistent with the later decision to fix the feature set rather than widen the network.

## Caveats

1. **Post-hoc holdout use.** The holdout has now been used for a second model comparison. Treat the result as descriptive evidence, not as a fresh out-of-sample selection.
2. **One year only.** The holdout is 12 months. Differences of a few hundredths of a c/kWh in MAE are not statistically meaningful on their own; the NLL and coverage gaps are larger, but still one year.
3. **Width is entangled with training budget.** The matched 56-epoch row isolates width. The 190-epoch row is the pipeline’s actual rule, not a tuned choice.
4. **No seed averaging.** A different seed could move the small differences. Ensembling or seed averaging remains the obvious stability improvement.
5. **The offer catalog is a snapshot.** The contract results inherit the catalog, weather-replay, and synthetic-load limitations described in `REPORT.md` §10.

## Reproduce

```bash
uv run python scripts/compare_holdout_widths.py
```

Outputs:

- `reports/holdout_width_comparison.json` — all metrics, calibration points, and artifact paths.
- `data/3y/models/width_comparison/32x16_selection_policy/`
- `data/3y/models/width_comparison/64x32_selection_policy/`
- `data/3y/models/width_comparison/64x32_matched/`

Each variant directory contains its checkpoint, holdout prediction table, realised price table, and metadata.
