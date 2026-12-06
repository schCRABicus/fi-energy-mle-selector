# Offers, contract costs, backtest, and diagnostics

Phase 4 turns forecast price distributions into annual contract costs and ranks
offers under risk aversion. Phase 5 adds calibration, uncertainty, and cost
diagnostics. The empirical results are written up in [`REPORT.md`](../REPORT.md).
Since Iteration 2 the production model is `price_history` 128×64. The contract-cost
sections below are model-agnostic; the forecast-vs-actual backtest and the Phase 5
diagnostics report the promoted model, and the earlier `domain` 32×16 results are
retained where they explain the promotion. The validation comparisons, the
promotion, and its holdout confirmation are in
[Iteration 2](#iteration-2-validation-comparisons-and-promotion).

In train/validation/test terms, each fold's training prefix is the training set,
its validation month is the validation set, and the 12-month holdout is the
out-of-time test set. The development window as a whole is not a training set:
it contains both training and validation months and is used for the final refit.

## Retail offer catalog

[`configs/offers.json`](../configs/offers.json) holds eight household offers digitized from the sahkonhinta.fi consumer API (operated by Energiavirasto): two fixed, two 100% wind fixed, one spot, one 100% wind spot, and two hybrid *kulutusvaikutus* products. Each offer records its provider, contract term, energy source, prices, and provenance (product id, product URL, raw API pricing model); the top level records the postal code and retrieval timestamp.

```bash
uv run python scripts/digitize_offers.py                       # live API, postal code 00100
uv run python scripts/digitize_offers.py --input /tmp/products.json \
    --retrieved-at 2026-11-28T12:48:50Z
```

The script fetches `/api/productlist/{postal_code}` (or reads a saved payload) and keeps the curated product ids in `SELECTION`, paired with the comparison category each one represents. [`src/fi_energy/contracts/offers.py`](../src/fi_energy/contracts/offers.py) defines the strict schema: top-level `schema_version`, `source`, and `offers`. Prices are VAT-inclusive — monthly fee in EUR/month, fixed and hybrid energy prices in c/kWh, and spot retailer margin in c/kWh. Hybrid offers carry a `consumption_impact` block defining `spot_timing_deviation` (consumption-weighted spot price minus the monthly average spot price) with a factor, optional estimate and typical range, and an optional cap. `load_offer_catalog` validates the file and returns typed domain objects for the Phase 4 cost calculators; the adapter rejects discounted listings, company-only products, and any price component other than exactly one `Monthly` plus one `General`.

## Contract cost calculators

[`src/fi_energy/contracts/costs/`](../src/fi_energy/contracts/costs/) turns an offer plus a household load profile into an expected annual cost and its standard deviation. The package separates validated inputs (`CostInputs`), output models (`ContractCost`, `MonthlyContractCost`), and billing helpers. The [`costs/calculator/`](../src/fi_energy/contracts/costs/calculator/) subpackage holds the `ContractCostCalculator` interface and one implementation per pricing model — `FixedAnnualCostCalculator`, `SpotAnnualCostCalculator`, and `HybridAnnualCostCalculator` — plus `AnnualContractCostCalculator`, which dispatches on `offer.pricing_model`.

The load table carries `timestamp_utc` and `hourly_kwh`; spot and hybrid calculations also take a `spot_prices` table with `spot_price_c_kwh` and an optional `spot_price_std_c_kwh`, aligned one-to-one with the load rows. The model and dataset prices are VAT-exclusive, while the shipped catalog is VAT-inclusive, so pass model prices through `add_fi_vat(spot_table)` first. It applies the Finnish electricity VAT for each hour's local Helsinki date (24%; 10% from 2022-12-01 to 2023-04-30; 25.5% from 2024-09-01) to both `spot_price_c_kwh` and `spot_price_std_c_kwh`. The calculators reject offers with `vat_included = false`.

| Calculator | Pricing model | Annual cost | Standard deviation |
| --- | --- | --- | --- |
| `FixedAnnualCostCalculator` | `fixed` / `wind_fixed` | `Σ_m fee + rate × kWh / 100` | `0` |
| `SpotAnnualCostCalculator` | `spot` / `wind_spot` | `Σ_m fee + Σ q_t(μ_t + margin) / 100` | `sqrt(Σ_{s,t} w_s ρ^{\|s−t\|} w_t)` with `w_t = q_t σ_t / 100` |
| `HybridAnnualCostCalculator` | `hybrid` | `Σ_m [fee + (base + adjustment_m) × Q_m / 100]` | Propagates hourly `σ_t`; the monthly adjustment is clipped exactly when a cap is present |

The hybrid adjustment is

```text
adjustment_m = clip(
    factor × (Σ_{t in m} q_t p_t / Q_m − Σ_{t in m} p_t / H_m),
    cap
)
```

Calendar months are UTC months, matching the dataset and chronological split, and the monthly fee is charged once per distinct month in the load table, so a full UTC year carries 12 fees. `ContractCost` keeps the annual aggregates (`monthly_fees_eur`, `expected_energy_eur`, `std_energy_eur`) alongside the monthly rows; `expected_eur` adds the two expected components and `std_eur` is the annual uncertainty. Each `MonthlyContractCost` keeps that month's fee (`monthly_fee_eur`) and energy charge separate, with `expected_bill_eur` combining them.

Hourly forecast errors are not independent: a model that misses one hour tends to miss the next ones too. The calculators model the standardised errors as AR(1) with lag-one autocorrelation `ρ` (`error_autocorrelation`, default `0`, which recovers the independent-hours formula). Estimate `ρ` from validation residuals `(y − μ) / σ` with `estimate_error_autocorrelation(residuals, timestamps)`. The spot standard deviation applies `ρ` across the whole year. The hybrid adjustment weights sum to zero within each month, so `ρ` is applied inside each month and months are combined as independent.

```python
from fi_energy.contracts import add_fi_vat, annual_contract_cost, load_offer_catalog

catalog = load_offer_catalog("configs/offers.json")
spot_table = add_fi_vat(model_price_table)
cost = annual_contract_cost(offer, load_table, spot_table, error_autocorrelation=rho)
print(cost.expected_eur, cost.std_eur, cost.monthly)
```

`annual_contract_cost` builds `CostInputs` and dispatches on `offer.pricing_model` through `AnnualContractCostCalculator`; the per-model calculator classes can also be used directly.

The calculators are pure: they do not fit a model or choose a contract. `spot_table` is the caller's forecast or realized price path. A fair backtest uses only inputs known at contract start (see the next section), and the offer catalog is a single snapshot from its retrieval date, not the offers available when the holdout year began.

## Forecast vs. actual contract backtest

[`src/fi_energy/evaluation/scenarios.py`](../src/fi_energy/evaluation/scenarios.py) replays each development year onto the holdout calendar. A holdout hour is matched to a development row by local `Europe/Helsinki` `(month, day, hour, UTC offset)`, never by realised holdout weather, wind, or load; calendar features are then recomputed from the holdout timestamp. [`src/fi_energy/evaluation/backtest.py`](../src/fi_energy/evaluation/backtest.py) drives the frozen model once per scenario, rebuilds each household load profile from that scenario's replayed weather, prices every offer under every scenario, and combines the scenario costs with the law of total variance: `E = mean(E_s)`, `Var = mean(Var_s) + mean((E_s − E)²)`.

```bash
uv run python scripts/backtest_contracts.py
```

The run uses two 12-month scenarios (`development_year_1`: 2023-12 → 2024-12, `development_year_2`: 2024-12 → 2025-12). Source gaps and the delivery-hour boundary trim the comparison to 8,304 of the 8,604 holdout hours for the promoted price-history model. Offers are ranked by `E[cost] + λ · SD[cost]` and then scored against the bill each offer really produced on the holdout:

| Profile | λ | Recommended | Expected[€/yr] | SD[€/yr] | Realized[€/yr] | Best realized | Regret[€/yr] | Spearman |
| --- | ---: | :--- | ---: | ---: | ---: | :--- | ---: | ---: |
| apartment 2,500 kWh | 0 | `helen-oy-porssisahko` | 221 | 11 | 267 | `helen-oy-porssisahko` | 0 | 1.000 |
| apartment 2,500 kWh | 0.5 | `helen-oy-porssisahko` | 221 | 11 | 267 | `helen-oy-porssisahko` | 0 | 1.000 |
| apartment 2,500 kWh | 1.0 | `helen-oy-porssisahko` | 221 | 11 | 267 | `helen-oy-porssisahko` | 0 | 1.000 |
| apartment 2,500 kWh | 1.645 | `helen-oy-porssisahko` | 221 | 11 | 267 | `helen-oy-porssisahko` | 0 | 1.000 |
| detached house 18,000 kWh | 0 | `helen-oy-porssisahko` | 1,353 | 163 | 1,833 | `korpelan-energia-oy-korpela-kesto-kiintea-24-kk` | 51 | 0.881 |
| detached house 18,000 kWh | 0.5 | `helen-oy-porssisahko` | 1,353 | 163 | 1,833 | `korpelan-energia-oy-korpela-kesto-kiintea-24-kk` | 51 | 0.881 |
| detached house 18,000 kWh | 1.0 | `helen-oy-porssisahko` | 1,353 | 163 | 1,833 | `korpelan-energia-oy-korpela-kesto-kiintea-24-kk` | 51 | 0.881 |
| detached house 18,000 kWh | 1.645 | `helen-oy-porssisahko` | 1,353 | 163 | 1,833 | `korpelan-energia-oy-korpela-kesto-kiintea-24-kk` | 51 | 0.952 |

*Expected* is the forecast bill `E[cost]` from the scenario replays; *realized* is the actual bill the same offer produces on the holdout price path. *Regret* is the recommendation's realized bill minus the cheapest realized bill, so zero regret means the recommended offer was also the cheapest after the fact. *Spearman* is the rank correlation between the forecast and realized orderings of the eight offers, with tied realized bills assigned averaged ranks; 1.0 means the orders are identical, and 0 means no monotone relationship. It measures whether the ranking got the ordering right, not whether the euro forecasts were accurate.

Spot is recommended at every risk aversion for both profiles. For the apartment the recommendation is exactly right: it realizes €267/yr, the lowest bill, with zero regret and perfect rank correlation. For the house the recommendation is still the best forecast-based choice, but it realizes €1,833/yr against €1,782/yr for the 24-month fixed Korpela offer — a €51/yr (2.9%) regret. The realised spot bill is about 35% above the €1,353 forecast because the holdout price level was higher than the replayed development years; fixed offers nonetheless had even higher forecast bills (the cheapest fixed expectation was €1,737), and at λ = 1.645 spot's 95% worst case of €1,621 remained below that. The house ranking's Spearman rises from 0.881 to 0.952 at λ = 1.645 because the risk penalty pushes the wind-spot offer below the fixed Korpela offer, matching the realized order more closely.

The earlier Phase 4 `domain` 32×16 run used 8,357 common hours and produced €217/€268 for the apartment and €1,326/€1,840 for the house, with a €46 house regret; it is archived as `data/3y/evaluation/domain_32x16_contract_backtest.json` and `domain_32x16_contract_rankings.csv`.

The JSON and CSV records are `data/3y/evaluation/contract_backtest.json` and `contract_rankings.csv`; the CSV carries every offer's forecast rank, realized rank, expected, standard deviation, risk score, realized cost, and regret for each profile and λ. `fi_energy.evaluation.backtest.LIMITATIONS` records the caveats below, and the JSON embeds them alongside the protocol and checks.

Key limitations, in addition to the stage-specific notes above:

- The offer catalog is a single snapshot from its scrape date, not the set of offers actually available when the holdout year began; prices, margins, and campaign terms may differ from what a household could have signed.
- Two replayed years cannot represent the full distribution of weather, wind, and load. The between-scenario spread is coarse, and the paths are historical analogues rather than a probabilistic weather forecast.
- The price network forecasts the next hour only. A full-year path inherits its one-hour error process and the validation-estimated ρ, not a long-horizon price model.
- Load profiles are synthetic shapes calibrated to annual kWh; a real household's hourly consumption, and therefore its spot or hybrid bill, will differ.
- The first and last holdout hours cannot be priced from both a scenario load and a delivery-hour price, so the backtest trims to the hours every scenario and profile covers; source gaps reduce the common set further to 8,304 hours for the promoted price-history model (8,357 for the earlier domain model, which needed fewer price-history-complete rows).

## Phase 5 diagnostics

[`REPORT.md`](../REPORT.md) is the final write-up: the Gaussian MLE derivation, the 24-feature Finnish-grid rationale, validation selection and ablation benchmarks, holdout calibration, contract cost formulas, and the forecast-vs-actual contract backtest with its limitations. The Phase 5 figures are produced by three scripts that share [`scripts/_plotting.py`](../scripts/_plotting.py) for the validated palette and chart styling:

- [`scripts/plot_forecast_uncertainty.py`](../scripts/plot_forecast_uncertainty.py) draws `mean ± 1.96σ` for the coldest low-wind winter week and the windiest warm summer week. The weeks are selected reproducibly by `select_contrast_weeks` in [`src/fi_energy/evaluation/diagnostics.py`](../src/fi_energy/evaluation/diagnostics.py), which requires complete local-calendar weeks.
- [`scripts/plot_calibration.py`](../scripts/plot_calibration.py) plots nominal Gaussian confidence against empirical holdout coverage using `calibration_curve`.
- [`scripts/plot_contract_costs.py`](../scripts/plot_contract_costs.py) plots expected annual cost, the 95% worst case (`expected + 1.645σ`), and the realized bill for every offer and both household profiles.
- [`scripts/compare_holdout_widths.py`](../scripts/compare_holdout_widths.py) reruns the 64×32 domain candidate on the holdout, at both a matched 56-epoch budget and the pipeline's 190-epoch budget, and writes `reports/holdout_width_comparison.json`. [`HOLDOUT_COMPARISON.md`](../HOLDOUT_COMPARISON.md) is the plain-language write-up.

```bash
uv run python scripts/plot_forecast_uncertainty.py
uv run python scripts/plot_calibration.py
uv run python scripts/plot_contract_costs.py
uv run python scripts/compare_holdout_widths.py
```

Each run writes a PNG and SVG under `reports/figures/` and a JSON record under `reports/`. For the promoted `price_history` 128×64 model the holdout forecast is close to nominal: nominal 90% intervals cover 89.5% of hours and nominal 95% intervals cover 93.4% (53.0%, 81.4%, 89.5%, and 93.4% at 50/80/90/95%). The winter week (30 Jan – 5 Feb 2026, −14.2 °C, 1,768 MW mean wind) covers 87.5% with MAE 3.86 c/kWh; the summer week (6–12 Aug 2026, +17.2 °C, 3,286 MW) covers 100% with MAE 0.33. The contract envelope places spot's expected bill (€221 apartment, €1,353 house) below every fixed alternative, but the realized bills (€267 and €1,833) sit above the 95% worst case (€239 and €1,621) because the holdout price level exceeded both replayed development years. The uncertainty plot is an oracle diagnostic — it consumes realized holdout fundamentals — and is not the path used to rank offers.

The earlier `domain` model was materially overconfident on the same holdout: 90% intervals covered 68.1% and 95% covered 74.0%, with the winter week at 40.5% coverage and MAE 12.68 c/kWh and the summer week at 100% and MAE 1.65. Those figures are archived as `reports/domain_32x16_calibration_holdout.json`, `reports/domain_32x16_forecast_uncertainty_weeks.json`, and `reports/domain_32x16_contract_cost_envelope.json`. The gap between the two models is the clearest evidence that the `domain` failure was a missing current-price signal rather than an unavoidable property of the holdout year.

The earlier post-hoc width check compared a 64×32 domain candidate against the frozen 32×16 domain model and left that selection unchanged: at a matched 56-epoch budget, 64×32 had a slightly lower MAE (2.46 vs 2.51 c/kWh native) but worse NLL (7.97 vs 4.93), RMSE (4.09 vs 3.95), level bias, and 95% coverage (67.4% vs 74.0%), and at the pipeline's 190-epoch budget it degraded further (NLL 13.63, coverage 60.2%). The later price-history comparison superseded it. The holdout has now been read several times, so [`HOLDOUT_COMPARISON.md`](../HOLDOUT_COMPARISON.md) labels the width result descriptive rather than a new unbiased selection.

## Iteration 2: validation comparisons and promotion

The holdout has already been read post-hoc for the frozen `domain` model, so the Iteration 2 experiments select on the twelve development folds only. The comparison tables in this section are validation-only; the promotion decision and its single post-hoc holdout confirmation are documented in [Promotion and holdout confirmation](#promotion-and-holdout-confirmation) below.

### Price-history features

`scripts/evaluate_price_history.py` adds past-only spot prices to the 24 domain features: the current hour, 1h/2h/24h/168h lags, the 1h change, and 24h/168h trailing means and population standard deviations. Every lag is an exact timestamp lookup, so a missing intermediate hour stays null and no future row can enter an input. It scores both tiers on the same 17,105 common complete-case development rows across all twelve folds. A previous-hour persistence baseline uses the current hour's price to predict the next hour, with a constant Gaussian variance fitted on each fold's training residuals.

| Tier | Features | Validation NLL | Validation RMSE (c/kWh) | Validation MAE (c/kWh) |
| --- | ---: | ---: | ---: | ---: |
| `domain` | 24 | 1.0794 ± 0.3696 | 2.9618 | 1.8412 |
| `price_history` | 34 | 0.2955 ± 0.2510 | 1.6013 | 0.8787 |
| persistence | 1 | 1.2042 | 1.8534 | 0.9476 |

The ± is the across-fold sample standard deviation. The price-history tier beats the domain model and persistence on all three metrics. The domain model beats persistence on NLL but not on point error, so its variance head is doing real work even where its mean is worse. Outputs are `data/3y/models/price_history_evaluation.json`; tests cover exact-hour lookups, missing-hour nulls, future-row immunity, rolling statistics, and target exclusion.

### Uncertainty recalibration

`scripts/evaluate_uncertainty.py` compares four ways of turning the model's mean and standard deviation into intervals, again on the twelve development folds and without reading the holdout:

- **Raw Gaussian:** the model's own `(μ, σ)`.
- **Variance scaled:** `σ²` multiplied by `mean(z²)` from earlier out-of-sample folds.
- **Constant variance:** the same mean with one variance equal to earlier out-of-sample mean squared error.
- **Conformal:** `μ ± q · σ`, with `q` the split-conformal quantile of earlier absolute standardised residuals.

Fold 1 calibrates on its own training residuals. Fold `k > 1` uses validation folds `1..k-1` only, so the calibration is online and causally ordered. Coverage is pooled across folds; interval width is the mean 95% width.

| Tier | Method | NLL | 50% | 80% | 90% | 95% | Mean 95% width (c/kWh) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `domain` | raw Gaussian | 1.0794 | 56.8% | 84.2% | 91.2% | 94.3% | 9.120 |
| `domain` | variance scaled | 1.0923 | 58.7% | 84.9% | 91.5% | 94.5% | 9.509 |
| `domain` | constant variance | 3.6761 | 99.8% | 100.0% | 100.0% | 100.0% | 253.448 |
| `domain` | conformal | — | 54.2% | 81.3% | 89.9% | 94.5% | 9.551 |
| `price_history` | raw Gaussian | 0.2955 | 61.9% | 89.7% | 95.1% | 97.0% | 5.633 |
| `price_history` | variance scaled | 0.2945 | 57.8% | 86.7% | 93.2% | 95.8% | 5.154 |
| `price_history` | constant variance | 2.7656 | 99.5% | 100.0% | 100.0% | 100.0% | 85.855 |
| `price_history` | conformal | — | 55.1% | 81.8% | 90.4% | 95.2% | 4.871 |

The development folds do **not** reproduce the holdout's overconfidence: raw 95% coverage is 94.3% for `domain` and 97.0% for `price_history`. The online variance multiplier is close to 1 (mean 1.081, range 0.670–1.199 for `domain`; mean 0.836, range 0.617–1.018 for `price_history`), so scaling changes NLL little. A constant variance covers almost everything only by becoming uselessly wide. Conformal is closest to nominal and is narrower than raw for the price-history tier, but it is a small correction, not a fix for a shifted year.

The holdout's 74% coverage at the 95% level was therefore a regime-shift symptom, not a global variance-scale error visible on development. The final `domain` model's holdout NLL is 4.93 and RMSE 3.95 c/kWh, against validation 1.08 and 2.96; holdout realised prices reach 77 c/kWh. A scale fitted on the development distribution cannot anticipate that. That result motivated promoting the price-history tier, whose mean and variance both improve and whose current-price input lets `σ` respond to the price level. The promoted model's holdout confirmation (below) shows the expected recovery: 95% coverage rose from 74.0% to 93.4%. For coverage under a future regime shift, maintain an online conformal calibration on recent residuals, or add heavy-tail/scenario uncertainty; a development-fitted global scale is not enough.

The production model is now `price_history` 128×64, trained on the 17,346 price-history-complete development rows with ρ = 0.2627. The archived `domain` 32×16 artifacts remain under `data/3y/models/domain_32x16/` and the domain backtest under `data/3y/evaluation/domain_32x16_contract_backtest.json`. The recalibration report is `data/3y/models/uncertainty_recalibration.json`; the helper arithmetic lives in [`src/fi_energy/evaluation/recalibration.py`](../src/fi_energy/evaluation/recalibration.py).

### Promotion and holdout confirmation

`scripts/select_model.py --tiers price_history --widths "32,16;64,32;128,64"` scores three widths on the same 17,346 complete-case development rows across the twelve folds:

| Width | Validation NLL | Validation RMSE (c/kWh) | Validation MAE (c/kWh) |
| --- | ---: | ---: | ---: |
| 32×16 | 0.3157 | 1.6234 | 0.9034 |
| 64×32 | 0.2453 | 1.5699 | 0.8568 |
| **128×64** | **0.2064** | **1.5395** | **0.8410** |

128×64 wins on all three metrics and is promoted. `scripts/train_final_model.py` then refits it on the whole development window (21 epochs, the last fold's best) and reads the holdout once as a post-hoc confirmation, since the holdout had already been consumed by the earlier domain diagnostics:

| Metric | `domain` 32×16 | `price_history` 128×64 |
| --- | ---: | ---: |
| Holdout rows | 8,604 | 8,604 |
| NLL (VAT-exclusive native) | 4.9293 | **0.3926** |
| RMSE (c/kWh) | 3.9532 | **1.4254** |
| MAE (c/kWh) | 2.5079 | **0.8276** |
| 50% coverage | 33.3% | **53.0%** |
| 80% coverage | 57.8% | **81.4%** |
| 90% coverage | 68.1% | **89.5%** |
| 95% coverage | 74.0% | **93.4%** |

The VAT-exclusive native metrics are not directly comparable to the VAT-inclusive price-table NLL, which shifts by `log(1.255) ≈ 0.227`. The contract backtest reruns on 8,304 common hours and keeps the same recommendation — spot at every λ for both profiles — with the numbers in the [contract backtest](#forecast-vs-actual-contract-backtest) table. Artifacts: `data/3y/models/heteroscedastic_final.pt`, `final_model.json`, `holdout_spot_prices.parquet`, `holdout_realized_prices.parquet`, and `model_selection_price_history.json` (the promoted copy is `model_selection.json`).

The holdout was already read post-hoc for the domain model, so this confirmation is descriptive rather than a fresh unbiased estimate. It does, however, test the prediction made during recalibration — that the current-price input would let the variance adapt to the shifted year — and the prediction held on every metric.

```bash
uv run python scripts/evaluate_price_history.py
uv run python scripts/evaluate_uncertainty.py
uv run python scripts/select_model.py --tiers price_history \
  --widths "32,16;64,32;128,64" \
  --output data/3y/models/model_selection_price_history.json
uv run python scripts/train_final_model.py
uv run python scripts/backtest_contracts.py
uv run python scripts/plot_calibration.py
uv run python scripts/plot_forecast_uncertainty.py
uv run python scripts/plot_contract_costs.py
```

The diagnostic logic is unit-tested in [`tests/test_evaluation_diagnostics.py`](../tests/test_evaluation_diagnostics.py), and the price-history and recalibration helpers in [`tests/test_price_history.py`](../tests/test_price_history.py) and [`tests/test_recalibration.py`](../tests/test_recalibration.py); `uv run pytest -q` covers the full suite.
