# Project Action Plan & Checklist

## Phase 1: Data Acquisition & Merging
- [x] Register a free API key on Fingrid Open Data (`data.fingrid.fi`).
- [x] Fetch 3 years of wind power generation (Dataset `75` for 15-min/hourly historical series, or Dataset `181` for real-time measurements) and wind production capacity (Dataset `268`) via the Fingrid API.
- [x] Fetch 3 years of national electricity consumption (Dataset `124` for historical 15-min/hourly series, or Dataset `193`), nuclear power (Dataset `188`), and hydro power (Dataset `191`) from Fingrid.
- [x] Fetch 3 years of cross-border transmission flows between Finland and `SE1`, `SE3`, and `EE` from Fingrid.
- [x] Download 3 years of hourly temperature, wind speed, and radiation data from FMI Open Data (`en.ilmatieteenlaitos.fi/open-data`) for Helsinki (Kaisaniemi), Vaasa, and Oulu.
- [x] Download 3 years of hourly Nord Pool FI spot prices (`c/kWh`) via the Energy-Charts API (ENTSO-E / Nord Pool data); `sahkonhintatanaan.fi` is offline and ENTSO-E's own API needs a token.
- [x] Align and merge all Fingrid (15-minute series post-June 2023 resampled to hourly means), FMI, and spot price time series onto a single UTC hourly index and save the full pull via `scripts/fetch_all.py` (gaps preserved as nulls).
- [x] Interpolate short gaps (< 3 hours) by linear interpolation and drop incomplete boundary rows; save `combined/hourly_clean.parquet`. Longer interior gaps remain null and are recorded in the manifest.

## Phase 2: Feature Engineering (24-Feature Pipeline)
- [x] Compute grid ratio features: `wind_penetration_ratio` (`wind_mw / consumption_mw`) and `wind_capacity_factor` (`wind_mw / wind_capacity_mw`).
- [x] Compute thermal demand features: `heating_degree_hours` ($\max(0, 17^\circ\text{C} - T_{\text{helsinki}})$), `temp_rolling_24h`, and `temp_rolling_72h`.
- [x] Compute interaction feature `wind_temp_interaction` (`wind_penetration_ratio * heating_degree_hours`) to isolate cold, windless scarcity hours.
- [x] Compute cyclical time encodings (`sin_hour`, `cos_hour`, `sin_month`, `cos_month`), `is_weekend`, and `is_fi_public_holiday` using the Python `holidays` package (`country='FI'`).
- [x] Save the complete 24-feature + target dataset to a clean Parquet/CSV file and verify zero NaNs and zero future-target leakage.
- [x] Digitize 6–8 real retail offers from `sahkonhinta.fi` (Fixed, 100% Wind Fixed, Spot, 100% Wind Spot, and Hybrid/*kulutusvaikutus*) into a structured JSON config.
- [x] Create two standard Finnish hourly load profiles (`hourly_kwh`): a 2,500 kWh/yr apartment and an 18,000 kWh/yr electrically heated detached house.

## Phase 3: Model Training & Feature Ablation Study
- [x] Implement a season-balanced chronological split: a 24-month development window (2023-12 → 2025-11) with 12 expanding-window monthly walk-forward folds for model selection, and the most recent 12 months (2025-12 → 2026-11) held out; fit `FeatureScaler` per fold on training rows only.
- [x] Implement the baseline deterministic MLP (`nn.MSELoss()`) in PyTorch.
- [x] Implement `HeteroscedasticPriceNet` in PyTorch with dual outputs ($\mu_\theta(x)$ and $\sigma_\theta^2(x) = \text{Softplus}(\cdot) + 10^{-4}$) and the custom `gaussian_nll_loss` function.
- [x] Add weight decay (`1e-4`) and dropout (`0.1`) to prevent variance head ($\sigma_\theta^2$) overfitting across the 24 features.
- [x] Run a 3-tier feature ablation experiment comparing test Gaussian NLL and RMSE across: (1) 6 basic features, (2) the 24 domain-engineered features, and (3) an expanded noisy feature set (adding raw lags/polynomials) to prove why domain-curated features generalize best.
  - Result: the 24 domain features give the best holdout RMSE (4.28 c/kWh vs 4.51 basic and 4.43 expanded), and the expanded set is worst on holdout NLL (5.92 vs 5.21 domain and 2.11 basic). The 6-feature model wins holdout NLL because the larger models' variance heads become overconfident on a few hours; the domain advantage is therefore clearest on point accuracy, not calibration. See `data/3y/models/feature_ablation.json`.

## Phase 4: Contract Simulator & Evaluation
- [x] Implement the analytical annual cost calculator for Fixed-price offers (`12 * base_fee + sum(fixed_rate * kwh)`).
- [x] Implement the analytical expected cost and standard deviation calculator for Spot offers. Hourly price errors are modelled as AR(1), so $\Sigma_{\text{spot}}^2 = \sum_{s,t} c_s \sigma_s \, \rho^{|s-t|} \, c_t \sigma_t$; $\rho = 0$ recovers $\sqrt{\sum (c_t \sigma_t)^2}$.
- [x] Add Finnish VAT (`add_fi_vat`: 24%, 10% from 2022-12-01 to 2023-04-30, 25.5% from 2024-09-01) to the VAT-exclusive model prices before costing VAT-inclusive offers; calculators reject VAT-exclusive offers.
- [x] Implement the monthly consumption-impact (*kulutusvaikutus*) cost calculator for Hybrid offers.
- [x] Freeze the feature tier, network width, and training config using the validation folds only. Read the holdout only in this phase, once.
  - Result: `scripts/select_model.py` scores 9 candidates (3 tiers × 3 widths) on the same 17,105 development complete-case rows across 12 monthly folds. It selects `domain` with 32×16 hidden units: mean validation NLL 1.0794 ± 0.3696, RMSE 2.9618, MAE 1.8412. The holdout is not read (`holdout_read: false`). See `data/3y/models/model_selection.json`.
- [x] Train the final `HeteroscedasticModel` on the full development window, estimate the error autocorrelation $\rho$ from its validation residuals (`estimate_error_autocorrelation`), and write the holdout table with `timestamp_utc`, `spot_price_c_kwh`, and `spot_price_std_c_kwh` (VAT added).
  - Result: `scripts/train_final_model.py` refits on all 17,399 development rows with a 56-epoch budget and estimates $\rho = 0.8442$ from 8,565 out-of-fold validation residuals. The one-time holdout read gives 8,604 rows with NLL 4.9293, RMSE 3.9532, and MAE 2.5079. See `heteroscedastic_final.pt`, `holdout_spot_prices.parquet`, `holdout_realized_prices.parquet`, and `final_model.json`.
- [x] No look-ahead: an ex-ante cost forecast may use only inputs known at contract start. Realized holdout weather, wind, and load are not known then, so build the forecast from scenario runs (each development year's inputs replayed on the holdout calendar) and score it against realized costs. The model is a next-hour price model, so a one-hour-ahead path over realized inputs is an oracle, not a forecast.
  - Result: `scripts/backtest_contracts.py` replays the two development years onto the holdout calendar by local month/day/hour/UTC offset, recomputes calendar features, drives the frozen model per scenario, and rebuilds each profile's load from that scenario's weather. The scenario and realized paths share 8,357 delivery hours after source gaps and boundary trimming. The one-hour-ahead realized-input table is labelled an oracle and is not used for ranking.
- [x] Note the limitation that the offer catalog is a single snapshot from the scrape date, not the offers that were available at the start of the holdout year.
  - Result: documented in `README.md` and in `fi_energy.evaluation.backtest.LIMITATIONS`, and surfaced as a `catalog.note` in `contract_backtest.json`.
- [x] Evaluate contract rankings across risk-aversion weights ($\lambda \in \{0, 0.5, 1.0, 1.645\}$) on the held-out test year and compare recommended offers against true realized annual costs.
  - Result: spot (`helen-oy-porssisahko`) is recommended at every $\lambda$ for both profiles. The apartment realizes €268/yr with zero regret (Spearman 1.000). The house realizes €1,840/yr against the best realized fixed offer at €1,794/yr (`korpelan-energia-oy-korpela-kesto-kiintea-24-kk`), a €46/yr regret, with Spearman 0.881 at $\lambda \le 1$ and 0.952 at $\lambda = 1.645$. Realized spot cost exceeds the ex-ante expectation by about 39% for the house, but fixed offers were priced even higher ex ante. See `data/3y/evaluation/contract_backtest.json` and `contract_rankings.csv`.

## Phase 5: Diagnostics & Final Write-Up
- [ ] Plot predicted spot price $\mu_\theta(x)$ with $\pm 1.96\sigma_\theta(x)$ uncertainty bands during a freezing, low-wind winter week versus a windy summer week.
- [ ] Plot the empirical calibration curve (predicted confidence level vs. actual fraction of realized spot prices falling inside the interval) and feature ablation table.
- [ ] Plot expected annual cost vs. 95% worst-case cost across all contracts for both household profiles.
- [ ] Write the final report covering the Gaussian MLE derivation, Finnish grid feature engineering rationale, ablation benchmarks, and contract backtest results.