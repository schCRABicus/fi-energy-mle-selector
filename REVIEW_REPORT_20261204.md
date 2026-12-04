# Code Review Report — 2026-12-04

Scope: `README.md`, `TODO.md`, and the source code for every completed TODO item (Phases 1–4 up to the cost calculators).

## Summary

The repository fetches three years of Finnish grid, weather, and price data, builds 24 features, trains a deterministic and a heteroscedastic (mean + variance) MLP, and turns retail offers plus a household load profile into an expected annual cost and its standard deviation. Assumed load: one person running batch scripts, so concurrency was not reviewed.

**TODO assessment:** The plan is reasonable and well ordered. Every completed item exists in the code with tests: the `Softplus + 1e-4` variance head, weight decay and dropout defaults, 12 walk-forward folds, leakage checks, and the cost formulas. All 491 offline tests pass. The clipped-normal formula in the hybrid calculator was checked against a Monte Carlo simulation and is correct. The plan's gaps are findings 1–3, 7, and 8.

**Verdict:** The completed items are fine to keep. Fix 1, 2, and 3 before building the Phase 4 ranking, and 4, 5, 7, and 8 while doing it.

**Lean:** about −500 lines possible.

## Action items

### Must fix (before Phase 4 ranking)

- [x] **1. Add the VAT conversion for spot prices.** Multiply the spot mean and standard deviation by `1 + vat(t)`, where the rate depends on the date (24% before 2024-09-01, 25.5% after). Make the calculators reject offers with `vat_included = false`. Add this step to `TODO.md`.
- [x] **2. Replace the independent-hours standard deviation.** Estimate monthly cost-error variance from validation-fold residuals, or use a block bootstrap. Update the Phase 4 formula in `TODO.md`.
- [x] **3. Remove look-ahead from the Phase 4 backtest.** Build the yearly forecast only from inputs known on the contract start date, for example scenario runs of development-year weather and grid data mapped onto the holdout calendar. Write this rule into `TODO.md`.

### Should fix

- [x] **4.** Standardize the target before the Gaussian NLL, or raise `VARIANCE_FLOOR` to a physically sensible value, then re-run the ablation.
- [x] **5.** Calibrate load profiles on the 12-month holdout window, or scale partial years by the component's full-year share instead of its hour share.
- [x] **6.** Make `build_training_dataset` reject any input whose consecutive timestamps are not exactly 1 hour apart.
- [x] **7.** Freeze the feature tier, hidden widths, and config from validation results only, and record that in `TODO.md`. Read the holdout only in Phase 4.
- [x] **8.** Add a TODO item to train the final heteroscedastic model and write the holdout `spot_price_c_kwh` / `spot_price_std_c_kwh` table. State the offer-snapshot date limitation in the final report.
- [x] **9.** Add a seeded Monte Carlo test for `_clip_normal_moments` with σ > 0.
- [x] **10.** Merge the baseline and heteroscedastic estimators and training loops behind a shared base that takes the loss, network class, and checkpoint format as parameters (about −250 lines).
- [x] **11.** Move the duplicated script helpers into `scripts/_cli.py` (about −150 lines).

### Nice to have

- [x] **12.** Delete `main.py` (−17 lines).
- [x] **13.** Drop the calculator registry argument and the three per-model wrapper functions (about −80 lines).

## Findings

### Must fix

#### 1. Spot costs leave out VAT

`src/fi_energy/contracts/costs/calculator/spot.py:L36-41`, `src/fi_energy/contracts/offers.py:L368`

- **What this is:** The spot calculator adds the retailer margin to the predicted spot price and multiplies by kWh.
- **Problem:** The model predicts prices without VAT, while every offer in `configs/offers.json` includes VAT. Nothing converts between the two, and `vat_included` is never read. The holdout mean is 5.82 c/kWh before VAT, so the 25.5% VAT is about 1.48 c/kWh. For the 18,000 kWh house, that makes spot about €270 a year too cheap.
- **Fix:** Add one VAT step before the calculator that multiplies the mean and the standard deviation by `1 + vat(t)`. Make the rate depend on the date (24% before 2024-09-01, then 25.5%). Have the calculator refuse offers where `vat_included` is false.
- **If we skip it:** Spot and hybrid offers win rankings they should lose.

#### 2. The risk penalty will be close to zero

`src/fi_energy/contracts/costs/calculator/spot.py:L19-23, L42-50`; the same assumption is in `hybrid.py:L108-121`

- **What this is:** The annual standard deviation is `sqrt(Σ (q_t σ_t)²)`, which treats every hour's price error as independent.
- **Problem:** Price errors stick together for days and weeks: a cold, windless week is wrong in every hour of it. The 8,760 hourly errors therefore do not cancel out. With σ ≈ 4 c/kWh and about 2 kWh/h, the formula gives roughly €7.5 a year on a bill of about €1,300. A 1 c/kWh shift in the yearly average alone moves that bill by €180. At λ = 1.645 the penalty is about €12, so no λ in the TODO will change the ranking.
- **Fix:** Take the residuals from the validation folds, compute the real spread of monthly cost errors, and use that instead of the hourly sum. Bootstrapping whole blocks of residuals also works.
- **If we skip it:** The project's main claim, recommendations under user-defined risk preferences, cannot be shown.

#### 3. The backtest plan uses information a buyer would not have

`TODO.md` Phase 4, `src/fi_energy/features/dataset.py:L24-25`

- **What this is:** The model predicts the next hour's price from fundamentals observed in the current hour: wind, temperature, nuclear output, and flows.
- **Problem:** To choose a 12-month contract on 2025-12-01, you would need the realized wind and weather of the whole of 2026. Feeding the actual holdout features to the model gives a forecast that already knows the year's weather. The "expected cost" will then match the realized cost far better than any real forecast could.
- **Fix:** In Phase 4, build the yearly forecast from inputs known when the contract starts. For example, run the model on the development years' weather and grid data mapped onto the holdout calendar, and use the spread across those scenarios as uncertainty.
- **If we skip it:** The backtest looks good because it was set up to.

### Should fix

#### 4. Variance floor is in raw c/kWh units

`src/fi_energy/training/mlp/heteroscedastic/network.py:L39, L80-81`

- **What this is:** The network never predicts a variance below `1e-4`.
- **Problem:** The target is not standardized, so the smallest possible standard deviation is 0.01 c/kWh. A 3 c/kWh miss at that floor costs about 45,000 in negative log-likelihood (NLL) for one hour. The README already blames such hours for the holdout NLL jumping from 1.2 to 5.2. Finding 2 also feeds σ straight into costs.
- **Fix:** Standardize the target before computing NLL, or raise the floor to a physically sensible value such as 0.05 (c/kWh)². Then re-run the ablation.
- **If we skip it:** σ is too confident exactly in the hours that matter.

#### 5. Annual load target is wrong for the holdout year

`src/fi_energy/profiles/load_profile.py:L436-444`

- **What this is:** A partial calendar year is scaled by its share of hours.
- **Problem:** 2026 is missing December, which is a heavy heating month, but the missing energy is cut only by the hour share. The remaining winter months get inflated. On a synthetic temperature series, the house uses 18,627 kWh in Dec 2025–Nov 2026, while a full calendar window gives 17,997.
- **Fix:** For Phase 4, calibrate the profile on the 12-month holdout window itself. Alternatively, scale partial years by the component's share in a full year instead of by hour count.
- **If we skip it:** House costs are about 3.5% too high, with extra weight on winter, which slightly favours fixed offers.

#### 6. The next-hour target relies on rows being consecutive, and the check cannot catch it

`src/fi_energy/features/dataset.py:L198-200, L269-277`

- **What this is:** The target is the next row's price, and `target_is_next_hour` compares that shift against the same shift.
- **Problem:** `validate_hourly_table` does not require consecutive or sorted hours. If an input is missing one hour, the target for the row before the gap is the price two hours ahead, and the check still passes. The rolling temperature means are wrong in the same way.
- **Fix:** In `build_training_dataset`, reject any input where consecutive timestamps are not exactly 1 hour apart.
- **If we skip it:** A hand-filtered or badly refreshed input produces a wrong target without any error.

#### 7. The holdout is used more than once

README "Baseline MLP" and "Three-tier feature ablation"; `TODO.md` Phase 4

- **Problem:** The ablation already compared feature tiers on the holdout, and the README suggests confirming the hidden-layer width "once on the holdout". Phase 4 then backtests on the same 12 months. If any choice is made from those numbers, the backtest is no longer clean.
- **Fix:** Freeze the tier, width, and config using only validation results. Read the holdout only in Phase 4.

#### 8. The TODO skips the step that Phase 4 and Phase 5 need

- **Problem:** Nothing trains the final heteroscedastic model and saves holdout predictions (expected price and σ per hour). The README itself says "a dedicated … training script and checkpoint workflow remain". The offers are also a snapshot from 2026-11-28, which are prices for 2027, not the prices a buyer saw in December 2025.
- **Fix:** Add a TODO item: "train the final model and write the `spot_price_c_kwh` / `spot_price_std_c_kwh` table for the holdout". State the offer-date limitation in the final report.

#### 9. The clipped hybrid formula has no test with real uncertainty

`tests/test_contract_costs.py:L169-184`

- **Problem:** The cap test uses σ = 0, so the truncated-normal math in `hybrid.py:L126-161` is never exercised. It is correct today; a Monte Carlo run matched it to 3–4 decimals.
- **Fix:** Add one test that compares `_clip_normal_moments` against a seeded simulation, for example with mean 0.5, σ 1, and bounds (−1, 1).

#### 10. The baseline and heteroscedastic models are near copies

`src/fi_energy/training/mlp/baseline/model.py:L60-299` vs `src/fi_energy/training/mlp/heteroscedastic/model.py:L69-327`; `baseline/network.py:L63-135` vs `heteroscedastic/network.py:L83-157`

- **Problem:** `fit`, `save`, `load`, `to_dict`, `__post_init__`, and the training loop with early stopping are the same apart from the loss and the network class. A fix to checkpoint loading or early stopping has to be made twice.
- **Fix:** Use one shared training loop that receives a `loss(batch)` function, and one estimator base class that takes the network class and checkpoint format as parameters. That removes about 250 lines.

#### 11. Script helpers are copied across files

`scripts/*.py`

- **Problem:** `_iso` appears in 9 files, `_display` in 8, `_write_json` in 4, `_parse_folds` in 3, and `_parse_hidden` in 2.
- **Fix:** Move them into one small `scripts/_cli.py`. That removes about 150 lines.

### Nice to have

#### 12. Leftover PyCharm stub

`main.py` — delete it (−17 lines).

#### 13. The cost API has more layers than anything uses

`src/fi_energy/contracts/costs/calculator/api.py`, `annual.py:L41-47`

- **Problem:** An abstract base class, a template class, a dispatcher with a swappable registry, and four wrapper functions all exist. Only the tests swap the registry.
- **Fix:** Keep the dispatcher with a fixed mapping plus `annual_contract_cost`, and drop the registry argument and the three per-model wrappers (about −80 lines).

## Not checked

The data fetchers, HTTP clients, `sahkonhinta.py`, `fetch_all.py`, and `refresh_data.py` were only skimmed. `data/` was not available locally, so finding 5 uses synthetic temperatures and no numbers were re-run on real data.
