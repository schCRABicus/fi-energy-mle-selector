# Finnish Electricity Contract Selection — Final Report

**Project:** probabilistic spot-price forecasting and risk-aware retail-offer selection for Finnish households.

**Data window:** 2023-11-29 → 2026-11-28. **Development:** 2023-12-01 → 2025-12-01. **Holdout:** 2025-12-01 → 2026-12-01.

**Phase 4 frozen model:** heteroscedastic MLP, 24 domain features, 32×16 hidden units, target standardised, Gaussian NLL, 56-epoch final budget. **Holdout:** 8,604 hours, NLL 4.93, RMSE 3.95 c/kWh, MAE 2.51 c/kWh. **Backtest:** spot (`helen-oy-porssisahko`) is the recommendation made before the year starts at every risk-aversion weight for both household profiles.

**Iteration 2 production model:** heteroscedastic MLP, 34 features (24 domain + 10 past-only spot-price features), 128×64 hidden units, ρ = 0.2627. **Holdout:** 8,604 hours, NLL 0.393, RMSE 1.425 c/kWh, MAE 0.828 c/kWh, 95% coverage 93.4%. **Backtest:** spot still recommended at every λ for both profiles; 8,304 common hours. Sections 1–10 below report the Phase 4 `domain` baseline; the promotion and its holdout confirmation are in §12.

---

## 1. Executive summary

The project asks a practical household question: given a year of uncertain spot prices, which retail electricity contract should a Finnish household sign? The answer combines three pieces:

1. **A probabilistic price model.** A PyTorch MLP predicts the mean and variance of the next-hour Nord Pool FI spot price from grid fundamentals, weather, and calendar features. It is trained by Gaussian maximum likelihood, so the variance is learned jointly with the mean rather than fixed or calibrated after the fact.
2. **A chronological validation protocol.** Twelve expanding-window monthly folds choose the feature tier, network width, and epoch budget on development data only. The 12-month holdout is read once, after the configuration is frozen.
3. **A contract simulator driven by forecasts, not hindsight.** Each development year is replayed onto the holdout calendar; the production model, frozen at training time, prices every scenario; every offer is costed under every scenario; scenario costs are combined by the law of total variance; and offers are ranked by `E[cost] + λ·SD[cost]` for λ ∈ {0, 0.5, 1.0, 1.645}.

The result is a defensible ranking, not a guarantee. The selected model underpredicted the holdout year's price level, and its holdout intervals are too narrow: nominal 95% intervals covered 74% of hours. The recommendation made before the year started was nevertheless correct for the apartment (zero regret, Spearman 1.000) and nearly correct for the detached house (€46/yr regret against a fixed 24-month offer, Spearman 0.881–0.952). The main reason is that every fixed alternative had a higher forecast bill, not that the spot forecast was accurate.

A post-hoc holdout rerun of the wider 64×32 candidate did not improve the probabilistic result. At a matched 56-epoch budget it lowered MAE slightly (2.46 vs 2.51 c/kWh) but raised NLL from 4.93 to 7.97 and reduced 95% interval coverage from 74.0% to 67.4%. At the 190-epoch budget the existing final-training rule would have chosen for it, NLL rose to 13.63 and coverage fell to 60.2%. The 32×16 configuration therefore stands within the `domain` tier. See §7.1 and [`HOLDOUT_COMPARISON.md`](HOLDOUT_COMPARISON.md).

**Iteration 2 then changed the answer.** The overconfidence traced back to the feature set, not the network width: the model had no current-price input, so it could not widen its variance when the holdout price level moved. Adding ten past-only spot-price features and reselecting on validation folds chose a 34-feature, 128×64 model (validation NLL 0.206 vs 1.079). On the same holdout it cuts NLL from 4.93 to 0.39, RMSE from 3.95 to 1.43 c/kWh, and MAE from 2.51 to 0.83, and lifts 95% coverage from 74.0% to 93.4%. The contract recommendation is unchanged — spot at every risk weight for both profiles — and the house regret is €51/yr. These are post-hoc confirmations, not a fresh unbiased exam; §12 documents them.

---

## 2. Data and problem setup

### 2.1 Sources

| Source | Series | Use |
| --- | --- | --- |
| Fingrid Open Data | Wind production (`75`/`181`), wind capacity (`268`), consumption (`124`/`193`), nuclear (`188`), hydro (`191`) | Supply and demand fundamentals |
| Fingrid Open Data | Cross-border flows to/from SE1, SE3, and EE | Import/export coupling |
| FMI Open Data | Hourly temperature, wind speed, and radiation for Helsinki, Vaasa, and Oulu | Weather and heating demand |
| Energy-Charts (ENTSO-E / Nord Pool) | Hourly FI spot price, c/kWh | Target |

All series are aligned to a single UTC hourly index. Fingrid's 15-minute series after June 2023 are averaged to hourly means. Gaps shorter than three hours are linearly interpolated; longer interior gaps stay null and are excluded by complete-case filtering. The assembled table has 26,047 rows; the development and holdout windows contain 17,399 and 8,604 complete rows respectively, with the remaining 44 rows falling outside both windows.

### 2.2 Target alignment

Row `t` contains the fundamentals known at hour `t` and the target price for hour `t + 1`. Every lag and rolling feature is computed from timestamps at or before `t`; there is no target leakage. For costing, the predicted price is shifted one hour to its delivery hour before VAT is applied.

### 2.3 Split

The split is month-aligned and chronological:

| Window | Start (UTC) | End (UTC) | Months |
| --- | --- | --- | ---: |
| Development | 2023-12-01 | 2025-12-01 | 24 |
| Holdout | 2025-12-01 | 2026-12-01 | 12 |

The development window is tiled by 12 expanding-window monthly folds. Fold 1 trains on 2023-12 → 2024-11 and validates on 2024-12; each later fold adds one month to training and validates on the next month; fold 12 validates on 2025-11. The holdout begins exactly where the last validation month ends. A `FeatureScaler` is fitted on each fold's training rows only and reused for that fold's validation rows.

---

## 3. Gaussian maximum-likelihood model

### 3.1 Likelihood

For each hour `t`, the network sees a feature vector `x_t` and outputs two numbers:

$$
\mu_\theta(x_t) \in \mathbb{R}, \qquad
\sigma^2_\theta(x_t) > 0.
$$

The model assumes

$$
y_t \mid x_t \sim \mathcal{N}\!\left(\mu_\theta(x_t),\, \sigma^2_\theta(x_t)\right),
$$

with hours treated as independent for training. The likelihood over `N` rows is

$$
L(\theta) = \prod_{t=1}^{N}
(2\pi\sigma_t^2)^{-1/2}
\exp\!\left(-\frac{(y_t-\mu_t)^2}{2\sigma_t^2}\right),
$$

where `μ_t = μ_θ(x_t)` and `σ_t² = σ²_θ(x_t)`. Maximising the likelihood is equivalent to minimising the negative log-likelihood

$$
\mathcal{L}(\theta)
= \frac{1}{N}\sum_{t=1}^{N}
\left[
\frac{1}{2}\left(\frac{(y_t-\mu_t)^2}{\sigma_t^2}
+ \ln \sigma_t^2\right)
\right]
+ \frac{1}{2}\ln(2\pi).
$$

The final constant is omitted in training; `gaussian_nll_loss` implements this expression without it.

### 3.2 Why MLE rather than mean squared error

MSE trains only the mean and treats every hour's error as equally important. Gaussian NLL trains both heads and lets the model say *where* it is uncertain. The two terms have opposite pressures:

- the squared standardised error $(y-\mu)^2/\sigma^2$ rewards a small variance when the mean is accurate;
- the log-variance term $\ln\sigma^2$ punishes a variance that is too small.

A model that predicts near-zero variance for a hard hour buys a large squared-error penalty; a model that predicts a huge variance everywhere pays the log penalty. The optimum is an input-dependent variance that reflects the actual error scale. This is also why NLL can be dominated by a few overconfident hours: a single $(y-\mu)^2/\sigma^2$ blow-up can outweigh many well-calibrated rows.

### 3.3 Architecture and variance floor

`HeteroscedasticPriceNet` is a shared ReLU trunk with two linear heads. The variance head is passed through

$$
\sigma^2 = \operatorname{Softplus}(h_{\text{var}}) + 10^{-4},
$$

so the variance is strictly positive and never collapses to zero. Dropout `0.1` after each hidden ReLU and Adam weight decay `1e-4` reduce variance-head memorisation across the 24 features.

### 3.4 Target standardisation

The network is trained on a standardised target

$$
z_t = \frac{y_t - \bar y}{s_y},
$$

where $\bar y$ and $s_y$ are the training-row mean and standard deviation. Predictions are mapped back with

$$
\mu_t = \bar y + s_y\hat\mu_t, \qquad
\sigma_t^2 = s_y^2\hat\sigma_t^2.
$$

Standardising the target changes the NLL only by an additive constant, so the optimisation is unchanged, but it makes the `1e-4` floor scale-appropriate and stabilises the variance head. Checkpoints store the target statistics; version-1 checkpoints trained on the raw target are rejected.

### 3.5 Correlated hourly errors

The training likelihood treats hours as independent, but forecast errors are not. The calculators model the standardised error as AR(1):

$$
e_t = \frac{y_t-\mu_t}{\sigma_t}, \qquad
e_t = \rho e_{t-1} + \eta_t, \qquad |\rho| < 1.
$$

`estimate_error_autocorrelation` estimates `ρ` as the lag-one autocorrelation of out-of-fold residuals. The final model uses `ρ = 0.8442`, estimated from 8,565 validation residuals. For an annual spot bill with hourly weights $w_t = q_t\sigma_t/100$,

$$
\operatorname{Var}(C) = \sum_{s,t} w_s\,\rho^{|s-t|}\,w_t,
$$

which recovers the independent-hours formula when `ρ = 0`. Ignoring `ρ` would understate the uncertainty of a spot contract substantially.

---

## 4. Feature engineering for the Finnish grid

The 24 domain features fall into four groups.

| Group | Features | Rationale |
| --- | --- | --- |
| Supply and demand (8) | `wind_mw`, `wind_capacity_mw`, `consumption_mw`, `nuclear_mw`, `hydro_mw`, `se1_flow_mw`, `se3_flow_mw`, `ee_flow_mw` | The Nordic price is set by the balance of domestic supply, demand, and cross-border trade. Wind and hydro are the marginal price drivers; flows capture the coupling to Sweden and Estonia. |
| Weather (4) | `helsinki_temperature_c`, `vaasa_temperature_c`, `oulu_temperature_c`, `helsinki_radiation_wm2` | Temperature drives electric heating and therefore winter demand; radiation is a proxy for solar supply and daylight. Three cities span south, west, and north Finland. |
| Derived domain signals (6) | `wind_penetration_ratio`, `wind_capacity_factor`, `heating_degree_hours`, `temp_rolling_24h`, `temp_rolling_72h`, `wind_temp_interaction` | Raw megawatts are not comparable across seasons. Penetration (`wind / consumption`) measures how much of demand wind covers; capacity factor normalises by installed capacity; heating-degree hours (`max(0, 17 °C − T)`) convert temperature into thermal demand; rolling temperatures capture persistence; the interaction is the product of wind penetration and heating-degree hours, so it separates cold windy hours from cold calm ones. |
| Calendar (6) | `sin_hour`, `cos_hour`, `sin_month`, `cos_month`, `is_weekend`, `is_fi_public_holiday` | Demand and prices have strong daily and seasonal cycles. Cyclical encodings avoid the discontinuity at midnight and New Year; holiday flags capture Finnish consumption patterns. |

All lags and rolling means are computed from past timestamps only. The detailed `expanded` tier adds 1h/24h/168h lags of the 12 raw fundamentals and squared terms for every domain feature (84 features total); it is the ablation's stress test for uncurated feature expansion.

One naming caveat: the module docstring for `wind_temp_interaction` describes it as flagging cold, *low-wind* scarcity hours, but the implemented feature is `wind_penetration_ratio * heating_degree_hours`, which is high when cold hours also have a large wind share. The description above follows the formula. If the intent was a scarcity signal, the multiplier should likely be `(1 - wind_penetration_ratio) * heating_degree_hours`; that is a possible future correction, not something this report changes.

---

## 5. Validation protocol and model selection

### 5.1 Protocol

- **Twelve monthly expanding-window folds** on the development window.
- **Nine Phase 4 candidates:** three feature tiers (`basic` 6, `domain` 24, `expanded` 84) × three widths (32×16, 64×32, 128×64). Iteration 2 adds one tier (`price_history`, 34) × the same three widths.
- **Same rows within each sweep:** the Phase 4 candidates share 17,105 common complete-case development rows, and the three `price_history` widths share 17,346 complete-case rows, so neither comparison is confounded by different missingness. The two sweeps use slightly different row sets and are therefore reported separately.
- **Selection metric:** lowest mean Gaussian validation NLL across the 12 folds; ties break on mean validation RMSE.
- **Holdout:** never opened during selection; `model_selection.json` records `holdout_read: false`.

```bash
uv run python scripts/select_model.py
```

### 5.2 Candidate results

| Tier | Width | Mean validation NLL | NLL std | Mean validation RMSE | Mean validation MAE |
| --- | :---: | ---: | ---: | ---: | ---: |
| basic | 32×16 | 1.331 | 0.274 | 3.485 | 2.280 |
| basic | 64×32 | 1.310 | 0.288 | 3.481 | 2.240 |
| basic | 128×64 | 1.309 | 0.269 | 3.419 | 2.222 |
| **domain** | **32×16** | **1.079** | 0.370 | 2.962 | 1.841 |
| domain | 64×32 | 1.099 | 0.450 | **2.869** | **1.808** |
| domain | 128×64 | 1.199 | 0.564 | 2.897 | 1.802 |
| expanded | 32×16 | 1.084 | 0.370 | 2.889 | 1.819 |
| expanded | 64×32 | 1.171 | 0.523 | 2.878 | 1.841 |
| expanded | 128×64 | 1.198 | 0.470 | 2.845 | 1.837 |

The frozen Phase 4 configuration is **`domain`, 32×16**. The NLL margin over `expanded` 32×16 is only 0.005, well inside the 0.37 fold-to-fold standard deviation; `domain` 64×32 has a slightly lower RMSE (2.869) but a worse NLL (1.099). This is a decision made under uncertainty, not a decisive separation.

The Iteration 2 sweep is separate. On the 17,346 complete-case rows available to the `price_history` tier, every width improves over the `domain` result and the widest network wins on all three metrics:

| Tier | Width | Mean validation NLL | NLL std | Mean validation RMSE | Mean validation MAE |
| --- | :---: | ---: | ---: | ---: | ---: |
| price_history | 32×16 | 0.3157 | 0.2209 | 1.6234 | 0.9034 |
| price_history | 64×32 | 0.2453 | 0.2414 | 1.5699 | 0.8568 |
| **price_history** | **128×64** | **0.2064** | 0.2721 | **1.5395** | **0.8410** |

The promoted configuration is **`price_history`, 128×64**. For reference, the `domain` tier's mean validation NLL on the shared 17,105 rows is 1.079, so the gain is far larger than the fold-to-fold spread; the price-history NLL standard deviation is 0.272. The final fit, holdout confirmation, and backtest are in §12.

The Phase 4 selected candidate is also unstable across folds: its best epoch ranges from 2 to 138. Folds 8 and 9 stop at epoch 2, and fold 9 contributes the worst NLL (2.124) and RMSE (5.688). The current work does not average seeds or ensembles across folds; that is the most obvious route to a more stable selection. The Phase 4 selection remains the baseline; the Iteration 2 winner is the production model (§12).

### 5.3 Error autocorrelation

The same run concatenates the 12 folds' validation residuals (8,565 rows) and estimates `ρ = 0.8442`. This value is used by every spot and hybrid cost calculation.

---

## 6. Feature ablation benchmarks

The ablation study compares the same three tiers under a fixed 64×32 network. It was run before the target-standardisation change, so treat it as a historical benchmark rather than a like-for-like comparison with the current selection table. The holdout metrics use 8,485 common complete-case rows.

| Tier | Features | Validation NLL | Validation RMSE | Test NLL | Test RMSE |
| --- | ---: | ---: | ---: | ---: | ---: |
| basic | 6 | 1.330 | 3.530 | **2.107** | 4.511 |
| domain | 24 | 1.245 | 3.252 | 5.211 | **4.281** |
| expanded | 84 | **1.209** | **3.078** | 5.923 | 4.435 |

Three conclusions:

1. **The domain features win on point accuracy.** The 24-feature set gives the lowest holdout RMSE (4.28 c/kWh), about 5% better than the basic set and 3.5% better than the expanded set.
2. **Validation NLL and holdout NLL disagree.** Validation ranks `expanded` first, but the holdout read reverses the ranking because the larger models' variance heads become overconfident on a handful of holdout hours. This is a calibration failure, not a mean-forecast failure.
3. **The basic set is the best-calibrated model in this experiment** (holdout NLL 2.11) despite having the worst point error. A small model with a conservative variance head can score well on NLL while being less useful for the mean. The project therefore selects on NLL during validation but reports RMSE and calibration alongside it.

The validation NLLs are also within one fold-to-fold standard deviation of each other (0.34 for basic, 0.85 for domain, 0.92 for expanded), so the validation ranking is not decisive on its own; the holdout RMSE separation is the more stable result. For reference, the deterministic baseline reaches 2.968 ± 0.904 c/kWh validation RMSE and 1.962 MAE. The selected heteroscedastic model's validation RMSE is 2.962, essentially tied on point error while adding an uncertainty estimate.

---

## 7. Final model and holdout diagnostics

**This section reports the Phase 4 `domain` 32×16 baseline.** The promoted `price_history` 128×64 model's final fit, calibration, and week diagnostics are in §12; its Phase 5 figures overwrite the current files under `reports/figures/`, while the baseline versions are archived as `reports/domain_32x16_*.json` and `reports/figures/domain_32x16_*.png`.

### 7.1 Final fit

`scripts/train_final_model.py` refits the frozen configuration on the full 24-month development window and reads the holdout once.

| Quantity | Value |
| --- | ---: |
| Development rows | 17,399 |
| Features | 24 (`domain`) |
| Hidden widths | 32 × 16 |
| Epoch budget | 56 (last walk-forward fold's best epoch on the final 17,399-row table; the selection run used the 17,105 common rows and stopped at a different epoch) |
| Error autocorrelation ρ | 0.8442 |
| Holdout rows | 8,604 |
| Holdout NLL | 4.929 |
| Holdout RMSE | 3.953 c/kWh |
| Holdout MAE | 2.508 c/kWh |
| Mean target | 5.773 c/kWh |
| Mean prediction | 4.771 c/kWh |
| Mean predicted variance | 7.134 (c/kWh)² |

The holdout is materially harder than validation. NLL rises from 1.08 to 4.93, and the model underpredicts the year's mean price by about 1.0 c/kWh (1.26 c/kWh in the VAT-inclusive price table). That is an out-of-sample distribution shift, not a selection leak. The predicted holdout table is useful for diagnostics, but it is an **oracle** path: the next-hour model consumes realised holdout fundamentals one hour ahead, which a household does not know at contract start. Offer rankings use the scenario replays in Section 9 instead.

**Post-hoc width comparison (64×32).** Once the holdout had been read for the frozen model, the same protocol was rerun for the 64×32 domain candidate. This is a descriptive benchmark, not a second unbiased selection: the holdout is no longer untouched for this comparison. The 64×32 model is trained both at the selected model's 56-epoch budget (a matched width comparison) and at the 190-epoch budget the existing final-training rule would choose for it on the final 17,399-row development table.

| Model | Epochs | Val NLL | Val RMSE | Holdout NLL | Holdout RMSE | Holdout MAE | 95% coverage |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **32×16 (selected)** | 56 | **1.079** | 2.962 | **4.93** | **3.95** | 2.51 | **74.0%** |
| 64×32 (matched budget) | 56 | 1.099 | **2.869** | 7.97 | 4.09 | **2.46** | 67.4% |
| 64×32 (pipeline budget) | 190 | 1.099 | **2.869** | 13.63 | 4.23 | 2.47 | 60.2% |

Holdout RMSE and MAE are in the model's native c/kWh units (VAT-exclusive); NLL is the per-hour Gaussian negative log-likelihood on the same native target, so its absolute value depends on the c/kWh scale and is comparable only across rows of this table. Coverage uses the VAT-inclusive price table. Positive bias means underpricing: +1.00 c/kWh for 32×16, +1.41 for matched 64×32, and +1.66 for pipeline-budget 64×32.

The wider network improves the typical hour — MAE 2.46 vs 2.51 c/kWh, and VAT-inclusive median absolute error 1.75 vs 1.95 c/kWh — but it is worse on the distribution: RMSE rises, NLL increases by 62% (4.93 to 7.97), the level bias grows, and 95% coverage falls. Its variance head is too narrow: mean predicted standard deviation is 2.05 c/kWh versus 2.53 for 32×16, while the VAT-inclusive 95th-percentile absolute error is 10.13 vs 9.51 c/kWh. At the pipeline's 190 epochs the variance collapse is worse (mean predicted variance 2.28 vs 7.13), NLL rises to 13.63, and coverage falls to 60.2%. The 64×32 result therefore does not overturn the selection; it reinforces that extra mean capacity did not buy better uncertainty. Full records are in `reports/holdout_width_comparison.json`; the plain-language write-up is [`HOLDOUT_COMPARISON.md`](HOLDOUT_COMPARISON.md).

### 7.2 Calibration

![Holdout calibration, Phase 4 domain model](reports/figures/domain_32x16_calibration_holdout.png)

The calibration curve plots nominal Gaussian confidence against empirical coverage on the 8,604 holdout hours. A calibrated forecast lies on the diagonal; this model lies below it at every level.

| Nominal confidence | Empirical coverage | Covered hours |
| ---: | ---: | ---: |
| 50% | 33.3% | 2,861 / 8,604 |
| 80% | 57.8% | 4,975 / 8,604 |
| 90% | 68.1% | 5,859 / 8,604 |
| 95% | 74.0% | 6,367 / 8,604 |

The nominal 95% interval misses 26% of hours, not 5%. The mean absolute standardised error is 1.82, and 53% of hours fall outside a one-sigma interval. The failure is concentrated in the holdout's high-price months: the variance head was trained on a development window with a different price level and does not widen enough when the holdout price level rises. This is the same overconfidence seen in the ablation's domain and expanded models.

Coverage is invariant to the VAT factor, so the curve is identical whether prices are VAT-inclusive or VAT-exclusive. The figure uses the VAT-inclusive price tables because those are the tables the contract simulator consumes.

### 7.3 Uncertainty in two contrasting weeks

![Forecast uncertainty in winter and summer weeks, Phase 4 domain model](reports/figures/domain_32x16_forecast_uncertainty_weeks.png)

The two panels use the coldest low-wind winter week and the windiest warm summer week in the holdout, selected from complete local-calendar weeks:

| Week | Dates | Mean temperature | Mean wind | MAE | 95% band coverage |
| --- | --- | ---: | ---: | ---: | ---: |
| Freezing, low-wind winter | 30 Jan – 5 Feb 2026 | −14.2 °C | 1,768 MW | 12.68 c/kWh | 40.5% |
| Windy summer | 6–12 Aug 2026 | +17.2 °C | 3,286 MW | 1.65 c/kWh | 100.0% |

The winter week is the failure mode in miniature: realised prices spike to 77 c/kWh while the predicted mean stays in a 5–28 c/kWh range and the 95% band is far too narrow. The summer week is the opposite: prices are low and stable, the band covers every hour, and the model looks well calibrated. A single aggregate calibration number hides this seasonal asymmetry; the winter/summer contrast is why the report shows both.

---

## 8. Contract cost model

### 8.1 Offers

The catalog contains eight household offers digitized from the sahkonhinta.fi consumer API: two fixed, two 100% wind fixed, one spot, one 100% wind spot, and two hybrid *kulutusvaikutus* products. Prices are VAT-inclusive: monthly fee in EUR/month and energy prices in c/kWh. The catalog is a single snapshot from its retrieval date, not the set of offers that was available when the holdout year began.

### 8.2 Cost formulas

| Pricing model | Expected annual cost | Standard deviation |
| --- | --- | --- |
| Fixed / wind fixed | $12f + rQ/100$ | 0 |
| Spot / wind spot | $12f + \sum_t q_t(\mu_t+m)/100$ | $\sqrt{\sum_{s,t} w_s\rho^{\lvert s-t\rvert}w_t}$, $w_t=q_t\sigma_t/100$ |
| Hybrid | $12f + \sum_m (\text{base} + \text{adjustment}_m)Q_m/100$ | Propagates hourly $\sigma_t$; the monthly adjustment is clipped exactly when a cap is present |

Here `f` is the monthly fee, `r` the fixed c/kWh rate, `Q` annual kWh, `q_t` hourly kWh, `μ_t` the predicted spot price, `m` the retailer margin, and `σ_t` the predicted standard deviation. The hybrid adjustment compares consumption-weighted spot price with the monthly average spot price and applies the offer's factor and cap.

Finnish VAT is applied to the model's VAT-exclusive prices before costing the VAT-inclusive offers: 24% normally, 10% from 2022-12-01 to 2023-04-30, and 25.5% from 2024-09-01. The entire holdout uses 25.5%.

### 8.3 Ranking rule

For risk aversion `λ`, offers are ordered by

$$
S_\lambda = E[C] + \lambda\,\operatorname{SD}(C).
$$

`λ = 0` is risk-neutral; `λ = 1.645` adds a one-sided 95% worst-case penalty under a Gaussian approximation. The realized cost is computed separately from the holdout price path and the published load profiles, and is used only for scoring.

---

## 9. Forecast vs. actual contract backtest

**This section reports the Phase 4 `domain` 32×16 baseline** (8,357 common hours). The promoted model's matching backtest, on 8,304 hours, is in §12.2. The recommendation is the same either way — spot at every λ for both profiles.

### 9.1 No-look-ahead protocol

At contract start the household does not know the coming year's weather, wind, load, or prices. The backtest therefore never feeds realised holdout fundamentals to the price model. Instead:

1. Each development year is replayed onto the holdout calendar by matching local `(month, day, hour, UTC offset)`.
2. Calendar features are recomputed from the holdout timestamp; weather, wind, load, and price columns come from the development year.
3. The frozen next-hour model predicts each scenario's delivery-hour price path.
4. Each household load profile is rebuilt from that scenario's replayed weather.
5. Every offer is costed under every scenario; scenario costs are combined with the law of total variance:

$$
E[C] = \frac{1}{S}\sum_s E[C_s], \qquad
\operatorname{Var}(C) = \frac{1}{S}\sum_s \operatorname{Var}(C_s)
+ \frac{1}{S}\sum_s \left(E[C_s]-E[C]\right)^2.
$$

6. The ranking is scored against the realised holdout bill on the hours covered by every scenario and profile.

```bash
uv run python scripts/backtest_contracts.py
```

Two 12-month scenarios are used: `development_year_1` (2023-12 → 2024-12) and `development_year_2` (2024-12 → 2025-12). Source gaps and the delivery-hour boundary trim the comparison to 8,357 of the 8,604 holdout hours.

### 9.2 Results

![Expected and 95% worst-case annual cost, Phase 4 domain model](reports/figures/domain_32x16_contract_cost_envelope.png)

| Profile | λ | Recommended | E[€/yr] | SD[€/yr] | 95% worst[€/yr] | Realized[€/yr] | Best realized | Regret[€/yr] | Spearman |
| --- | ---: | :--- | ---: | ---: | ---: | ---: | :--- | ---: | ---: |
| Apartment 2,500 kWh | 0 | `helen-oy-porssisahko` | 217 | 15 | 242 | 268 | `helen-oy-porssisahko` | 0 | 1.000 |
| Apartment 2,500 kWh | 0.5 | `helen-oy-porssisahko` | 217 | 15 | 242 | 268 | `helen-oy-porssisahko` | 0 | 1.000 |
| Apartment 2,500 kWh | 1.0 | `helen-oy-porssisahko` | 217 | 15 | 242 | 268 | `helen-oy-porssisahko` | 0 | 1.000 |
| Apartment 2,500 kWh | 1.645 | `helen-oy-porssisahko` | 217 | 15 | 242 | 268 | `helen-oy-porssisahko` | 0 | 1.000 |
| Detached house 18,000 kWh | 0 | `helen-oy-porssisahko` | 1,326 | 189 | 1,638 | 1,840 | `korpelan-energia-oy-korpela-kesto-kiintea-24-kk` | 46 | 0.881 |
| Detached house 18,000 kWh | 0.5 | `helen-oy-porssisahko` | 1,326 | 189 | 1,638 | 1,840 | `korpelan-energia-oy-korpela-kesto-kiintea-24-kk` | 46 | 0.881 |
| Detached house 18,000 kWh | 1.0 | `helen-oy-porssisahko` | 1,326 | 189 | 1,638 | 1,840 | `korpelan-energia-oy-korpela-kesto-kiintea-24-kk` | 46 | 0.881 |
| Detached house 18,000 kWh | 1.645 | `helen-oy-porssisahko` | 1,326 | 189 | 1,638 | 1,840 | `korpelan-energia-oy-korpela-kesto-kiintea-24-kk` | 46 | 0.952 |

**Apartment.** Spot is the cheapest expected bill (€217), the cheapest 95% worst case (€242), and the cheapest realized bill (€268). The recommendation is exactly right: zero regret and perfect rank correlation. The small annual consumption means the fixed offers' monthly fees dominate, and spot's margin is low enough that even a poor price forecast does not overturn the ranking.

**Detached house.** Spot is still recommended at every λ, but the realized bill is €1,840 against €1,794 for the 24-month fixed Korpela offer — a €46/yr (2.5%) regret. The realised spot bill is about 39% above the €1,326 forecast because the holdout price level was higher than the replayed development years. Fixed offers nonetheless had even higher forecast bills: the cheapest fixed expectation was €1,747, and at λ = 1.645 spot's 95% worst case of €1,638 remained below that. The ranking therefore made the right decision given its inputs, even though the point forecast was biased low.

The Spearman correlation for the house rises from 0.881 to 0.952 at λ = 1.645 because the risk penalty pushes the wind-spot offer below the fixed Korpela offer, which matches the realized order more closely. For the apartment the ranking is already perfect, so λ does not change it.

### 9.3 What the backtest does and does not show

It shows that the cost model, scenario replay, and ranking logic are internally consistent and that the recommendation is robust to the risk-aversion weights tested. It does not show that spot will always win: the result depends on the offer catalog, the two replayed weather years, the synthetic load profiles, and the fact that the holdout year's price level happened to make fixed offers relatively expensive. The €46 regret for the house is a realistic reminder that a good forecast decision can still lose to a fixed contract in the actual year.

---

## 10. Limitations

1. **The offer catalog is a single snapshot.** Prices, margins, and campaign terms are from the scrape date, not the offers available when the holdout year began. A real household could have signed different terms.
2. **Two replayed years are not a distribution.** The between-scenario spread is coarse, and the scenario paths are historical analogues rather than a probabilistic weather forecast. More development years or a weather generator would improve the risk estimate.
3. **The price model forecasts one hour ahead.** A full-year path is assembled by driving it with replayed fundamentals, so it inherits the one-hour error process and the validation-estimated ρ rather than a long-horizon price model. The high holdout NLL and narrow intervals show this limitation directly.
4. **Load profiles are synthetic.** They are calibrated to annual kWh and use simple household shapes; a real household's hourly consumption, and therefore its spot or hybrid bill, will differ.
5. **The common-hour intersection trims the sample.** The first and last holdout hours cannot be priced from both a scenario load and a delivery-hour price; source gaps reduce the common set from 8,604 to 8,357 hours for the Phase 4 model and 8,304 for the promoted price-history model.
6. **The predicted holdout price table is an oracle.** It consumes realised holdout fundamentals one hour ahead and is not used for ranking. It is a diagnostic only.
7. **The Phase 4 variance head is overconfident out of sample.** Nominal 95% intervals cover 74%; the winter week covers 40.5%. The promoted price-history model largely fixes this (93.4% and 87.5%), but its Gaussian tails still understate the most extreme winter hours.
8. **Model selection is unstable.** The selected candidate's best epoch ranges from 2 to 138 across folds, and the NLL margin over the runner-up is smaller than the fold-to-fold standard deviation. Seed averaging or ensembling is the next step, not a finished result.
9. **The holdout comparisons are post-hoc.** The holdout year had already been read for the frozen 32×16 model, so the width comparison and the price-history confirmation are descriptive benchmarks, not new unbiased selections.

---

## 11. Reproduction

```bash
# Tests
uv run pytest -q

# Phase 3 / Phase 4 pipeline
uv run python scripts/build_dataset.py
uv run python scripts/build_splits.py
uv run python scripts/ablate_features.py
uv run python scripts/select_model.py
uv run python scripts/train_final_model.py
uv run python scripts/backtest_contracts.py

# Iteration 2: price-history evaluation, selection, and promotion
uv run python scripts/evaluate_price_history.py
uv run python scripts/evaluate_uncertainty.py
uv run python scripts/select_model.py --tiers price_history \
  --widths "32,16;64,32;128,64" \
  --output data/3y/models/model_selection_price_history.json
uv run python scripts/train_final_model.py
uv run python scripts/backtest_contracts.py

# Post-hoc width comparison on the holdout (Phase 4 domain model)
uv run python scripts/compare_holdout_widths.py

# Phase 5 figures
uv run python scripts/plot_forecast_uncertainty.py
uv run python scripts/plot_calibration.py
uv run python scripts/plot_contract_costs.py
```

Key artifacts:

| Artifact | Path |
| --- | --- |
| Selected configuration and fold scores | `data/3y/models/model_selection.json` (promoted `price_history` 128×64); `model_selection_price_history.json` records the tier-specific run |
| Final checkpoint and metadata | `data/3y/models/heteroscedastic_final.pt`, `final_model.json` |
| Predicted and realised holdout prices | `data/3y/models/holdout_spot_prices.parquet`, `holdout_realized_prices.parquet` |
| Contract backtest | `data/3y/evaluation/contract_backtest.json`, `contract_rankings.csv` |
| Archived Phase 4 domain model | `data/3y/models/domain_32x16/`, `data/3y/evaluation/domain_32x16_contract_backtest.json`, `domain_32x16_contract_rankings.csv` |
| Price-history and recalibration records | `data/3y/models/price_history_evaluation.json`, `uncertainty_recalibration.json` |
| Width comparison | `reports/holdout_width_comparison.json`, `data/3y/models/width_comparison/` |
| Plain-language comparison | `HOLDOUT_COMPARISON.md` |
| Figures | `reports/figures/*.png`, `reports/figures/*.svg` |
| Diagnostic records | `reports/*.json` |

---

## 12. Iteration 2: price-history promotion and holdout confirmation

The Phase 4 model's holdout failure — 95% coverage of 74% and a 1.0 c/kWh level bias — was a regime shift, not a variance-scale error: on the twelve development folds the same model's raw 95% coverage was 94.3%, and online variance scaling moved it by only a few points. The model had no input that could tell it the price level had moved. Iteration 2 added ten past-only spot-price features — current hour, 1h/2h/24h/168h lags, the 1h change, and 24h/168h trailing means and standard deviations — and reran selection on the development folds only.

### 12.1 Selection and final fit

On the same 17,346 complete-case development rows across the twelve folds, the `price_history` tier improved every width and the widest network won:

| Width | Validation NLL | Validation RMSE | Validation MAE |
| --- | ---: | ---: | ---: |
| 32×16 | 0.3157 | 1.6234 | 0.9034 |
| 64×32 | 0.2453 | 1.5699 | 0.8568 |
| **128×64** | **0.2064** | **1.5395** | **0.8410** |

The promoted configuration is `price_history` 128×64, trained on the full development window in 21 epochs with ρ = 0.2627. On the shared 17,105-row comparison the `domain` tier's validation NLL was 1.0794, so the promotion is a wide margin rather than a tie. The final fit and metadata are `data/3y/models/heteroscedastic_final.pt` and `final_model.json`; the earlier artifacts remain under `data/3y/models/domain_32x16/`.

### 12.2 Holdout confirmation

The holdout was read once for the promoted model, after selection. Because the holdout had already been used for the Phase 4 diagnostics and the width comparison, this is a post-hoc confirmation rather than an untouched final exam.

| Metric | `domain` 32×16 | `price_history` 128×64 |
| --- | ---: | ---: |
| Holdout rows | 8,604 | 8,604 |
| NLL (VAT-exclusive native) | 4.929 | **0.393** |
| RMSE (c/kWh) | 3.953 | **1.425** |
| MAE (c/kWh) | 2.508 | **0.828** |
| 50% coverage | 33.3% | **53.0%** |
| 80% coverage | 57.8% | **81.4%** |
| 90% coverage | 68.1% | **89.5%** |
| 95% coverage | 74.0% | **93.4%** |

The calibration failure disappears: the curve is close to the diagonal at every level, slightly conservative at 50% and 80% and slightly narrow at 90% and 95%. The level bias falls from +1.00 to +0.31 c/kWh (mean prediction 5.47 vs mean target 5.77), and the current-price feature lets both the mean and the variance move with the price level, which is exactly the mechanism the Phase 4 five-percent miss lacked.

![Holdout calibration, promoted price-history model](reports/figures/calibration_holdout.png)

The two contrasting weeks improve correspondingly: the freezing low-wind winter week now has MAE 3.86 c/kWh and 87.5% within the 95% band (was 12.68 and 40.5%), and the windy summer week has MAE 0.33 and 100% coverage (was 1.65 and 100%).

The contract backtest is rerun end-to-end with the promoted model. Price-history completeness drops 53 development hours, so the common comparison set is 8,304 rather than 8,357 hours. Spot remains the recommendation at every λ for both profiles; the apartment realizes €267 against a €221 expected bill, with zero regret and perfect rank correlation, while the house realizes €1,833 against €1,353 expected and €1,782 for the best fixed offer — a €51/yr (2.9%) regret, with Spearman 0.881 at λ ≤ 1 and 0.952 at λ = 1.645. The realized bills still exceed the 95% worst cases (€239 and €1,621) because the holdout price level exceeded both replayed development years, but the decision itself is unchanged and the point forecasts are far closer to reality than the Phase 4 model's.

![Expected and 95% worst-case annual cost, promoted price-history model](reports/figures/contract_cost_envelope.png)

### 12.3 What this changes and what it does not

It changes the production model: `data/3y/models/model_selection.json` now points to `price_history` 128×64, and the figures and backtest records in the repository are regenerated from it. It does not turn the holdout into an unbiased estimate — the year has been read repeatedly — and it does not remove the remaining limitations: one-hour-ahead forecasts, two replayed weather years, a single offer snapshot, and synthetic loads all still bound the result. A heavy-tailed or regime-conditioned likelihood remains the next modelling step for intervals that hold up under a price spike, since Gaussian tails still understate the extreme winter hours even at 93.4% aggregate coverage.

## 13. Conclusion

The project delivers a complete, reproducible pipeline from raw Finnish grid data to a household contract recommendation. The probabilistic model is trained by Gaussian maximum likelihood, selected on twelve chronological validation folds, frozen before the holdout is read, and used before the year starts through replayed development-year scenarios. The contract simulator applies Finnish VAT, AR(1) hourly error correlation, fixed/spot/hybrid billing rules, and a risk-aversion ranking.

The Phase 4 result was nuanced: spot was the recommendation at every risk weight for both profiles, and the apartment result was optimal, but the detached-house result was a €46/yr regret and the model's intervals were badly overconfident (95% coverage 74%). Iteration 2 diagnosed that overconfidence as a missing price-level signal and fixed it: adding past-only spot-price features and reselecting chose a 34-feature 128×64 model whose holdout NLL falls from 4.93 to 0.39 and whose 95% coverage rises from 74.0% to 93.4%, while keeping the same contract recommendation (house regret €51/yr). The decision framework is sound and now rests on a measurably better-calibrated price model. What remains is tail behaviour under price spikes, multi-seed selection stability, and a richer scenario distribution.
