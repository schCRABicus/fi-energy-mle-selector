# Modeling: networks, ablation, selection, and final fit

Phase 3 trains deterministic and probabilistic networks on the chronological
walk-forward folds. Phase 4 selects one configuration on validation data only,
then refits it on the full development window before the holdout is read. The
scientific narrative is in [`REPORT.md`](../REPORT.md); this guide covers how the
code is organised and how to reproduce each step. Sections below describe the
Phase 4 `domain`-tier selection; Iteration 2 later promoted a 34-feature
`price_history` 128×64 model, documented in
[Iteration 2](#iteration-2-price-history-promotion).

## Baseline MLP (PyTorch)

The baseline lives in [`src/fi_energy/training/mlp/baseline/`](../src/fi_energy/training/mlp/baseline/), organised by domain: `network.py` holds the network definition (`BaselineNeuralNetwork`), while `model.py` holds the fitted estimator `BaselineModel` (whose `fit` classmethod trains it). `BaselineModel` and `HeteroscedasticModel` both subclass `MLPEstimator` in [`src/fi_energy/training/mlp/estimator.py`](../src/fi_energy/training/mlp/estimator.py), which owns the shared fitting recipe, the seeded Adam loop with early stopping (`train_network`), and checkpoint save/load. The shared `MLPConfig`, the `TrainingHistory` / `RegressionMetrics` / `DistributionMetrics` records, the pyarrow-to-tensor conversions, and the deterministic-training context manager live one level up in [`src/fi_energy/training/mlp/`](../src/fi_energy/training/mlp/) so every MLP variant reuses them. It is a fully connected ReLU network (default 64 → 32 → 1) trained with `nn.MSELoss()` and Adam. `BaselineModel.fit(training, validation, config=...)` fits a `FeatureScaler` on the training rows only, standardises both tables with those frozen statistics, and trains on the training rows while the validation month drives early stopping; the weights from the best validation epoch are restored. The target stays in c/kWh, so `BaselineModel.evaluate` reports RMSE and MAE directly.

Determinism comes from four choices: CPU-only execution, seeded weight initialisation, a seeded per-epoch shuffle order, and `torch.use_deterministic_algorithms(True)` while the network trains. Two calls with the same tables and `MLPConfig` therefore produce identical weights and losses. The config carries the hidden widths, learning rate, batch size, epoch cap, patience, `min_delta`, weight decay, dropout, and seed.

[`scripts/train_baseline.py`](../scripts/train_baseline.py) walks the 12 folds, seeding fold *k* with `--seed + k`, and writes per-fold metrics:

```text
data/3y/models/
├── baseline_mlp_metrics.json  # fold windows, metrics, scaler statistics, summary, checks
├── baseline_tuning.json       # ranked hyperparameter comparison
└── checkpoints/               # optional, with --checkpoint-dir
    └── fold_01.pt             # best-epoch weights + scaler + config + history
```

```bash
uv run python scripts/train_baseline.py
uv run python scripts/train_baseline.py --folds 1-3 --hidden 32 --epochs 100
uv run python scripts/train_baseline.py --checkpoint-dir data/3y/models/checkpoints
uv run python scripts/tune_baseline_hyperparameters.py --folds 1-3
```

Checkpoints are plain `BaselineModel.save` / `BaselineModel.load` round trips: the payload carries the `state_dict` plus the scaler and feature list, so a fold model can be restored without retraining. [`scripts/tune_baseline_hyperparameters.py`](../scripts/tune_baseline_hyperparameters.py) fits a grid of hidden widths, learning rates, batch sizes, and weight decays across the folds and ranks them by mean validation RMSE; the default grid compares capacity (`16,8`, `32,16`, `64,32`, `128,64`) at the training script's defaults.

Each fold records its training and validation windows, epochs run, best epoch, validation MSE, RMSE, MAE, the fitted `FeatureScaler` statistics, and the RMSE of a constant "training-mean" predictor. The summary reports mean ± standard deviation across folds plus a validation-row-weighted RMSE. Folds come from `fold_tables`, so the holdout is never read. On the current dataset the baseline reaches **2.97 ± 0.90 c/kWh** validation RMSE (3.10 c/kWh weighted) and beats the constant predictor in all 12 folds; these numbers are the reference point for the heteroscedastic model and the feature-ablation study. A default grid sweep run with [`scripts/tune_baseline_hyperparameters.py`](../scripts/tune_baseline_hyperparameters.py) ranks `128,64` at **2.84 ± 0.75 c/kWh** on the same validation folds, ahead of the shipped `64,32` default; that is a selection result on the validation folds, not a holdout estimate, and the chosen width should be confirmed once on the holdout before being treated as final.

See [`src/fi_energy/training/README.md`](../src/fi_energy/training/README.md) for the glossary (fold, RMSE, fit, and the rest), fold diagram, module map, and a step-by-step description of the training algorithm.

## Heteroscedastic price network (PyTorch)

[`src/fi_energy/training/mlp/heteroscedastic/network.py`](../src/fi_energy/training/mlp/heteroscedastic/network.py) defines `HeteroscedasticPriceNet`, the probabilistic model this project is built around. A shared ReLU trunk splits into two linear heads; `forward` returns `(mean, variance)` per row, with `variance = Softplus(variance_head) + 1e-4` so the variance is always strictly positive and never below the floor. The custom `gaussian_nll_loss(mean, variance, target)` is the mean of `0.5 * ((y − μ)² / σ² + ln σ²)`, the negative log-likelihood of `y ~ N(μ(x), σ²(x))` up to a constant. The network and loss are exported from `fi_energy.training`.

`HeteroscedasticModel` (in [`src/fi_energy/training/mlp/heteroscedastic/model.py`](../src/fi_energy/training/mlp/heteroscedastic/model.py)) is the fitted analogue of `BaselineModel`. `HeteroscedasticModel.fit(training, validation, config=...)` fits the scaler on the training rows only, standardises the target with the training mean and standard deviation (stored as `target_statistics`), trains the network with Adam against Gaussian NLL, early-stops on the validation NLL, and restores the best epoch's weights. `predict` maps the moments back to c/kWh and (c/kWh)², and `evaluate` returns a `DistributionMetrics` record with NLL, RMSE, MAE, and the predicted moments, all in c/kWh. Because the network sees a standardised target, the `1e-4` variance floor is `1e-4 · σ_target²` in (c/kWh)² instead of a fixed 0.01 c/kWh standard deviation. Checkpoints use the format `fi_energy.heteroscedastic_price_net`, version 2; version 1 checkpoints (raw target) are rejected.

To stop the variance head memorising noise across the 24 features, the network applies dropout (`0.1`) after every hidden ReLU and `fit` defaults Adam to weight decay `1e-4`; an explicit `MLPConfig` overrides both. The deterministic baseline keeps both at `0`, so its results are unchanged.

## Three-tier feature ablation

> The numbers in this section were produced before the heteroscedastic model standardised its target. Re-run [`scripts/ablate_features.py`](../scripts/ablate_features.py) before relying on the NLL comparison; the variance-head overconfidence described below is the failure that change targets.

[`src/fi_energy/features/catalog.py`](../src/fi_energy/features/catalog.py) registers three nested feature tiers defined under [`src/fi_energy/features/tiers/`](../src/fi_energy/features/tiers/), with the deterministic expansion in [`tiers/expanded.py`](../src/fi_energy/features/tiers/expanded.py), for [`scripts/ablate_features.py`](../scripts/ablate_features.py):

| Tier | Features | Contents |
| --- | ---: | --- |
| `basic` | 6 | `wind_mw`, `consumption_mw`, `helsinki_temperature_c`, `sin_hour`, `cos_hour`, `is_weekend` |
| `domain` | 24 | the full Phase 2 dataset |
| `expanded` | 84 | the 24 domain features plus 1h/24h/168h lags of the 12 raw fundamentals and squared terms for all 24 features |

Lags are exact timestamp lookups, not row shifts, so a missing intermediate hour stays null and row `t` can only read timestamps before `t`. Every tier is fitted on the same 25,590 complete-case rows; all 12 walk-forward folds early-stop on their validation month, and each tier's fold-12 model predicts the same 8,485-row common-complete-case holdout once. The holdout contains 8,604 rows before the expanded lag features are applied; 119 rows lack at least one 1h/24h/168h lag and are excluded so that all three tiers are scored on identical rows.

```bash
uv run python scripts/ablate_features.py
uv run python scripts/ablate_features.py --folds 1-3 --epochs 100
```

The script writes `data/3y/models/feature_ablation.json` with per-fold validation metrics, per-month holdout diagnostics, and the comparison below.

`Validation NLL` and `Validation RMSE` are means over the 12 walk-forward folds: each fold trains on every month before its validation month, early-stops on that month, and contributes one score. `Test NLL` and `Test RMSE` come from a single pass of the fold-12 model (trained through 2025-10 and early-stopped on 2025-11) over the 12-month holdout; the test set is never used for early stopping or tier selection. Lower is better for both metrics. NLL is a Gaussian log-likelihood penalty, not a c/kWh quantity, and can be negative; RMSE is in c/kWh and is the direct point-forecast error. The two answer different questions: RMSE ignores the variance head, while NLL rewards an accurate mean and a calibrated variance and can be dominated by one overconfident hour. There is no absolute "good" NLL; compare tiers and baselines on the same rows. Values are shown to three decimals because that is the stored precision, not because the third decimal is statistically meaningful: validation fold-to-fold standard deviations are about 0.3–0.9 NLL and 1.0–1.1 c/kWh, so tier differences below roughly 0.1 are weak evidence on their own. For scale, the deterministic baseline in the previous section reaches 2.97 ± 0.90 c/kWh validation RMSE; the best heteroscedastic tier here is 3.08, so "best of these three" is not yet "better than the baseline" on point error.

| Tier | Features | Validation NLL | Validation RMSE | Test NLL | Test RMSE |
| --- | ---: | ---: | ---: | ---: | ---: |
| basic | 6 | 1.330 | 3.530 | **2.107** | 4.511 |
| domain | 24 | 1.245 | 3.252 | 5.212 | **4.281** |
| expanded | 84 | **1.209** | **3.078** | 5.923 | 4.435 |

### Aggregate validation metrics

The 12 fold means; weighted columns weight each fold by its validation-row count:

| Tier | Features | Val NLL mean ± std | Val RMSE mean ± std | Weighted NLL | Weighted RMSE | Val MAE | Mean variance | Best epoch |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| basic | 6 | 1.330 ± 0.336 | 3.530 ± 1.051 | 1.332 | 3.683 | 2.295 | 13.619 | 87.2 |
| domain | 24 | 1.245 ± 0.850 | 3.252 ± 0.986 | 1.253 | 3.399 | 2.086 | 9.734 | 46.4 |
| expanded | 84 | 1.209 ± 0.921 | 3.078 ± 1.072 | 1.218 | 3.258 | 1.976 | 7.684 | 28.7 |

### Holdout read by the fold-12 model

| Tier | Features | Test NLL | Test RMSE | Test MAE | Mean target | Mean prediction | Mean variance |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| basic | 6 | 2.107 | 4.511 | 2.803 | 5.824 | 4.624 | 14.779 |
| domain | 24 | 5.211 | 4.281 | 2.961 | 5.824 | 5.973 | 16.435 |
| expanded | 84 | 5.923 | 4.435 | 2.996 | 5.824 | 6.451 | 12.535 |

Per-fold validation metrics and per-month holdout diagnostics are recorded in `data/3y/models/feature_ablation.json`; [`REPORT.md`](../REPORT.md) §6 carries the benchmark narrative.

On the 8,485 common holdout rows, the domain set gives the best point accuracy: 4.28 c/kWh, about 5% better than the basic set and 3.5% better than the expanded set. The expanded set is worst on holdout NLL, consistent with uncurated lags and polynomials overfitting. The 6-feature model has the lowest holdout NLL, however, because the larger networks' variance heads predict near-zero variance for a handful of holdout hours and incur enormous NLL penalties; the domain and expanded monthly NLL spike in March–June, and the expanded set also spikes in November. Validation NLL ranks the expanded set first, so the holdout read reverses the validation ranking. The ablation therefore supports the domain features on point accuracy, not on calibration: variance-head overconfidence remains a modelling issue for the Phase 5 diagnostics.

## Model selection (validation only)

In train/validation/test terms, each fold's training prefix is the training set, its validation month is the validation set, and the 12-month holdout is the out-of-time test set. The development window as a whole is not a training set: it contains both training and validation months and is used for the final refit.

[`src/fi_energy/evaluation/selection.py`](../src/fi_energy/evaluation/selection.py) scores every candidate on the same twelve walk-forward validation months. [`scripts/select_model.py`](../scripts/select_model.py) sweeps the three feature tiers against widths `32×16`, `64×32`, and `128×64`; all nine candidates see the same 17,105 development complete-case rows, each fold fits its own `FeatureScaler`, and the selection metric is the lowest mean Gaussian validation NLL, with mean RMSE as the tie-break. The development window is read through Parquet filters and the holdout is never opened, so `model_selection.json` records `holdout_read: false`.

```bash
uv run python scripts/select_model.py
```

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

The selected configuration in this nine-candidate sweep is `domain`, 32×16. The margin over `expanded` 32×16 is only 0.005 NLL, well inside the 0.37 fold-to-fold standard deviation, so this is a decision made under uncertainty rather than a decisive result. The selected candidate is also unstable across folds: its best epoch ranges from 2 to 138, and folds 8–9 stop at epoch 2 after 27 epochs, with fold 9 contributing the worst NLL (2.124) and RMSE (5.688). The selection is still holdout-clean and uses one pre-declared metric for all candidates. Iteration 2 later reran the sweep with a price-history tier and promoted `price_history` 128×64; that selection supersedes this one.

The same run computes the out-of-fold standardised residuals `(y − μ) / σ` (8,565 rows) and estimates the AR(1) error autocorrelation, `ρ = 0.8442`, which the cost calculators use for the spot variance.

## Final model and the holdout read (Phase 4 baseline)

This section documents the Phase 4 `domain` 32×16 fit. The promoted production model is refit and confirmed in [Iteration 2](#iteration-2-price-history-promotion) below.

[`scripts/train_final_model.py`](../scripts/train_final_model.py) reads `model_selection.json`, refits the selected configuration on the full 24-month development window, and only then reads the holdout. The epoch budget is the last walk-forward fold's best epoch (56); the final fit uses the development window as both training and validation data, with early stopping disabled beyond that budget.

```bash
uv run python scripts/train_final_model.py
```

| Quantity | Value |
| --- | ---: |
| Development rows | 17,399 |
| Features | 24 (`domain`) |
| Epoch budget | 56 |
| Error autocorrelation ρ | 0.8442 |
| Holdout rows | 8,604 |
| Holdout NLL | 4.929 |
| Holdout RMSE | 3.953 c/kWh |
| Holdout MAE | 2.508 c/kWh |
| Holdout mean target | 5.773 c/kWh |
| Holdout mean prediction | 4.771 c/kWh |
| Holdout mean variance | 7.134 (c/kWh)² |

The script writes `heteroscedastic_final.pt`, `final_model.json`, and two delivery-hour price tables: `holdout_spot_prices.parquet` (`timestamp_utc`, `spot_price_c_kwh`, `spot_price_std_c_kwh`) and `holdout_realized_prices.parquet` (`timestamp_utc`, `spot_price_c_kwh`), both VAT-inclusive.

The holdout is materially harder than validation: NLL rises from 1.08 to 4.93 and the model underpredicts the year's mean price by about 1.0 c/kWh. That is an out-of-sample distribution shift, not a selection leak, and it is why the predicted holdout table is only a diagnostic. It is also an **oracle** path: the next-hour model consumes realised holdout fundamentals an hour ahead, which a household does not know at contract start. Offer rankings therefore never use it; they use the scenario replays in [Evaluation](evaluation.md).

## Iteration 2: price-history promotion

The Phase 4 holdout gap was a regime shift that the `domain` model could not see coming, because none of its 24 features carries the current price level. [`src/fi_energy/features/catalog.py`](../src/fi_energy/features/catalog.py) therefore registers a `price_history` tier defined in [`tiers/price_history.py`](../src/fi_energy/features/tiers/price_history.py), with its generated columns built there: the 24 domain features plus ten past-only spot-price features (current hour, 1h/2h/24h/168h lags, the 1h change, and 24h/168h trailing means and population standard deviations). Every lag is an exact timestamp lookup, so missing intermediate hours stay null and no future row can enter an input. The tier definition and its leakage tests are described in [Features](features.md#price-history-features-iteration-2).

Selection reruns the same twelve-fold protocol on the price-history tier, using `prepare_feature_table` to append the generated columns before the common complete-case filter. On 17,346 development rows:

```bash
uv run python scripts/select_model.py --tiers price_history \
  --widths "32,16;64,32;128,64" \
  --output data/3y/models/model_selection_price_history.json
```

| Width | Mean validation NLL | Mean validation RMSE | Mean validation MAE |
| --- | ---: | ---: | ---: |
| 32×16 | 0.3157 | 1.6234 | 0.9034 |
| 64×32 | 0.2453 | 1.5699 | 0.8568 |
| **128×64** | **0.2064** | **1.5395** | **0.8410** |

`price_history` 128×64 is promoted; the promoted record is copied to `model_selection.json`, and `model_selection_price_history.json` keeps the tier-specific run as provenance. [`scripts/train_final_model.py`](../scripts/train_final_model.py) then refits it on the full development window (17,346 rows, 34 features, 21 epochs) and reads the holdout once, producing ρ = 0.2627 and the same set of checkpoint and price-table artifacts.

| Quantity | `domain` 32×16 | `price_history` 128×64 |
| --- | ---: | ---: |
| Holdout rows | 8,604 | 8,604 |
| Holdout NLL (VAT-exclusive native) | 4.929 | **0.393** |
| Holdout RMSE | 3.953 c/kWh | **1.425 c/kWh** |
| Holdout MAE | 2.508 c/kWh | **0.828 c/kWh** |
| 50 / 80 / 90 / 95% coverage | 33.3 / 57.8 / 68.1 / 74.0% | **53.0 / 81.4 / 89.5 / 93.4%** |

The calibration failure disappears because the current-price input lets both the mean and the variance track the price level. The contract backtest is rerun on 8,304 common hours (53 fewer than the domain model because price-history completeness drops a few development hours); spot remains the recommendation at every risk weight for both profiles, with a €51/yr regret for the detached house. The holdout had already been read for the Phase 4 diagnostics and the width comparison, so this is a post-hoc confirmation, not an untouched test-set result. `scripts/evaluate_uncertainty.py` and the archived `domain_32x16` artifacts preserve the earlier comparison; the full write-up is in [`REPORT.md`](../REPORT.md) §12.
