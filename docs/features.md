# Features, dataset, splits, and load profiles

Phase 2 turns the cleaned Phase 1 table into the 24-feature training dataset,
the chronological walk-forward split, and the two household load profiles used
by the contract simulator. Iteration 2 adds ten past-only spot-price features on
top of the 24; the resulting 34-feature `price_history` tier is the production
model.

## Phase 2 feature table

[`scripts/build_features.py`](../scripts/build_features.py) derives model features from the cleaned Phase 1 table and writes a timestamped feature table under `data/<window>/features/`:

```text
data/3y/features/
├── hourly_features.parquet  # timestamp_utc + registered derived features
└── manifest.json            # lineage, policy, null counts, and statistics
```

```bash
uv run python scripts/build_features.py
uv run python scripts/build_features.py --dry-run
uv run python scripts/build_features.py --input data/3y/combined/hourly_clean.parquet \
    --output data/3y/features/hourly_features.parquet
```

The wind computations produce `wind_penetration_ratio` (`wind_mw / consumption_mw`, the hourly share of consumption met by wind) and `wind_capacity_factor` (`wind_mw / wind_capacity_mw`). Negative wind readings are clipped to zero for the ratios because generation cannot be negative; the Phase 1 `wind_mw` column is left untouched and the correction count is recorded in the manifest. Null inputs propagate, and a zero denominator becomes null instead of infinity. Source columns are not duplicated — only `timestamp_utc` plus derived features are stored.

The thermal computations derive demand features from `helsinki_temperature_c`. `heating_degree_hours` is `max(0, 17 - T)`: each row covers one hour, so the value is also the degree-hours accumulated in that hour, zero on mild hours and null when the temperature is missing. `temp_rolling_24h` and `temp_rolling_72h` are trailing means of the Helsinki temperature (the current hour plus the preceding 23 or 71), so they capture thermal inertia without looking into the future. Null readings inside a window are skipped, and the rolling features stay null until a full window of history exists. The 17 °C base temperature and the rolling policy are recorded in both `manifest.json` and the Parquet schema metadata.

The interaction computation multiplies `wind_penetration_ratio` by `heating_degree_hours` to produce `wind_temp_interaction`, which is high on cold hours with a large wind share. Note that this is the product as implemented: a cold, *low-wind* scarcity signal would require `(1 - wind_penetration_ratio) * heating_degree_hours`, so the current feature should be read as a cold-and-windy interaction rather than a scarcity indicator. Its spec is declared after both inputs, and the catalog rejects any ordering that places it before them. A null in either input yields a null interaction.

The calendar computations convert each UTC timestamp to `Europe/Helsinki` local time before extracting calendar parts, because Finnish demand and day-ahead prices follow local wall-clock time and public holidays are local calendar days. `sin_hour`/`cos_hour` encode hour of day on a 24-hour circle (midnight at angle zero), `sin_month`/`cos_month` encode month on a 12-month circle (January at angle zero), `is_weekend` flags Saturday and Sunday, and `is_fi_public_holiday` flags Finnish public holidays from the `holidays` package (`country="FI"`). All six are stored as `float32` 0/1 flags or sine/cosine values; the timezone and holiday country are recorded in the manifest and Parquet metadata.

The feature vocabulary is split into three layers. [`features/models.py`](../src/fi_energy/features/models.py) defines the basic data classes: a `FeatureComputation` declares its `inputs` and implements `_compute(table)`, and its `compute()` validates the table and required columns and enforces a nullable-`float32` output; it owns no specs and no diagnostics. A `FeatureSpec` carries the feature `name`, a `description`, and exactly one `computation` (or `None` for an observed source column); its `inputs` derive from the computation. A `FeatureTier` carries a tier's ordered specs and optional generated specs and augmenter. [`features/specs.py`](../src/fi_energy/features/specs.py) declares every spec once, in dependency order: `SOURCE_SPECS` are the 12 observed Phase 1 columns, `DERIVED_SPECS` are the 12 computed features, and `STORED_SPECS` combines them into the stored dataset vocabulary. Computations live one per module in [`features/computations/`](../src/fi_energy/features/computations/), with shared column names and array helpers in [`computations/_support.py`](../src/fi_energy/features/computations/_support.py). Adding a feature means adding one computation module and one spec constant.

[`features/catalog.py`](../src/fi_energy/features/catalog.py) stays thin: `DEFAULT_CATALOG = FeatureCatalog(STORED_SPECS, FEATURE_TIER_REGISTRY)` assembles the shared specs and tiers, and the module exposes `compute_features(catalog, table)`, `build_features(catalog, source)`, and `describe_features(catalog, source, features)` as free functions. Catalog construction rejects duplicate spec names, duplicate tier keys, and a computed spec that consumes a feature defined later. `build_features` validates the UTC hourly timestamp grid, requires only the inputs the selected computations actually consume, and returns `timestamp_utc` plus every computed feature. Reporting is a separate concern: [`features/diagnostics.py`](../src/fi_energy/features/diagnostics.py) summarises the wind, thermal, and calendar source domains, and only domains whose features are present in the catalog are reported.

The model-selection tiers (`basic`, `domain`, `expanded`, `price_history`) each have a module under [`src/fi_energy/features/tiers/`](../src/fi_energy/features/tiers/), and [`tiers/__init__.py`](../src/fi_energy/features/tiers/__init__.py) assembles the registry that `DEFAULT_CATALOG` carries. A tier references the same spec objects as `specs.py` — for example `BASIC_SPECS` is built from the source and calendar specs — so renaming a feature happens once. Each tier is defined by its ordered `specs` — the full model input list — plus, when it adds on-demand columns, the `generated_specs` and the augmenter that builds them. The expanded tier and its lag/squared specs and generator live in [`tiers/expanded.py`](../src/fi_energy/features/tiers/expanded.py), and the price-history tier and generator live in [`tiers/price_history.py`](../src/fi_energy/features/tiers/price_history.py). See [Modeling](modeling.md) for the tiers.

## Training dataset (24 features + next-hour target)

[`scripts/build_dataset.py`](../scripts/build_dataset.py) assembles the complete training table from the cleaned Phase 1 output. [`src/fi_energy/features/specs.py`](../src/fi_energy/features/specs.py) defines the 24 stored features, and [`src/fi_energy/features/dataset.py`](../src/fi_energy/features/dataset.py) assembles them with the next-hour target:

| Group | Columns |
| --- | --- |
| Raw fundamentals (12) | `wind_mw`, `wind_capacity_mw`, `consumption_mw`, `nuclear_mw`, `hydro_mw`, `se1_flow_mw`, `se3_flow_mw`, `ee_flow_mw`, `helsinki_temperature_c`, `vaasa_temperature_c`, `oulu_temperature_c`, `helsinki_radiation_wm2` |
| Derived (12) | `wind_penetration_ratio`, `wind_capacity_factor`, `heating_degree_hours`, `temp_rolling_24h`, `temp_rolling_72h`, `wind_temp_interaction`, `sin_hour`, `cos_hour`, `sin_month`, `cos_month`, `is_weekend`, `is_fi_public_holiday` |

The target is `spot_price_next_hour_c_kwh`: the FI day-ahead price at `timestamp + 1 hour`, VAT-exclusive in `c/kWh`. Every feature is observed at `timestamp`, so the final source row has no label and is dropped. Sparse wind-speed columns are deliberately excluded from the 24 features so that complete-case filtering keeps every recent hour.

```text
data/3y/dataset/
├── hourly_dataset.parquet  # timestamp_utc + 24 features + target (zstd)
├── hourly_dataset.csv      # optional CSV copy (--csv)
└── manifest.json           # lineage, target definition, row counts, checks, statistics
```

```bash
uv run python scripts/build_dataset.py            # Parquet only
uv run python scripts/build_dataset.py --csv      # Parquet + CSV
uv run python scripts/build_dataset.py --input data/3y/combined/hourly_clean.parquet \
    --output data/3y/dataset/hourly_dataset.parquet
```

The builder uses a strict complete-case policy: any row with a null, NaN, or infinite feature or target is dropped, and no imputation happens at this stage. The current build keeps 26,047 of 26,359 cleaned rows: 71 leading rows lack a full 72-hour thermal window, the final row has no next-hour price, and 240 interior rows fall in source outages (Helsinki temperature and radiation, Vaasa and Oulu temperature, nuclear/hydro, and four hours of wind capacity). Timestamps stay unique and ascending; the gaps left by dropped rows are visible in the timestamp deltas.

`build_training_dataset` returns a `DatasetBuild` with the table and four leakage checks, and raises if any check fails:

- `target_absent_from_features` — neither `spot_price_c_kwh` nor the next-hour target appears among the 24 features.
- `target_absent_from_specs` — no feature spec consumes either price column.
- `features_ignore_future_rows` — recomputing every derived feature on a truncated prefix reproduces the full-table values exactly.
- `target_is_next_hour` — the target array equals the spot price shifted one hour, with a null in the final row.

The Parquet file also carries the feature list, target definition, and check results as `fi_energy.*` schema metadata; `manifest.json` adds per-feature null counts, min/mean/max, and the complete-case policy.

## Price-history features (Iteration 2)

`price_history` extends the 24 domain features with ten past-only spot-price columns: `spot_price_lag_0h`, `spot_price_lag_1h`, `spot_price_lag_2h`, `spot_price_lag_24h`, `spot_price_lag_168h`, `spot_price_change_1h`, `spot_price_mean_24h`, `spot_price_std_24h`, `spot_price_mean_168h`, and `spot_price_std_168h`. They are generated on demand by `prepare_feature_table` in [`src/fi_energy/evaluation/selection.py`](../src/fi_energy/evaluation/selection.py). The tier is defined in [`src/fi_energy/features/tiers/price_history.py`](../src/fi_energy/features/tiers/price_history.py), its generated specs and columns are defined there, and [`tiers/__init__.py`](../src/fi_energy/features/tiers/__init__.py) registers it with the other tiers for `DEFAULT_CATALOG`.

The lags are exact timestamp lookups against the cleaned price series, not row shifts, so a missing intermediate hour stays null instead of silently reading an older row, and a feature at hour `t` can only read prices at or before `t`. The rolling means and standard deviations use the previous 24 or 168 hours; the change uses the 1h lag. There is no future-row access, and the target itself is excluded from the features.

These are derived at selection and replay time rather than stored in the Phase 2 `hourly_dataset.parquet`, so `build_dataset.py` and the 24-feature dataset are unchanged. The tier's complete-case development table has 17,346 of 17,399 rows; the holdout keeps all 8,604 hours. The promoted `price_history` 128×64 model is documented in [Modeling](modeling.md#iteration-2-price-history-promotion), and the leakage tests are in [`tests/test_price_history.py`](../tests/test_price_history.py).

## Chronological split (walk-forward + holdout)

[`src/fi_energy/training/splits.py`](../src/fi_energy/training/splits.py) defines the Phase 3 model-selection split. The target is the next hour's spot price, so adjacent rows are near duplicates; a random or season-stratified split would leak and inflate accuracy. The plan is therefore blocked in time:

| Window | UTC range | Months | Purpose |
| --- | --- | ---: | --- |
| Development | 2023-12-01 → 2025-12-01 | 24 | expanding-window walk-forward folds and final fitting |
| Holdout | 2025-12-01 → 2026-12-01 | 12 | out-of-time test split for backtests and post-hoc confirmations, including December–February |

The development window is cut into 12 one-month folds. Fold *k* trains on everything from 2023-12-01 up to its validation month and validates that month, so the training prefix grows from 12 to 23 months and every calendar month from December 2024 through November 2025 is validated exactly once. Model selection sees a full seasonal cycle and a mean ± standard deviation across folds, instead of tuning early stopping on one winter block. The holdout is the most recent 12 months, spans all four seasons, and is never used for fitting, scaling, or early stopping; in train/validation/test terms it is the test set, while each fold's validation month is the validation set. The Phase 4 annual-cost comparison is therefore a genuine 12-month backtest. The holdout has since been read for post-hoc model comparisons, so results reported on it are descriptive confirmations rather than a single untouched test run.

`assign_splits` labels every row with a role and, for validation rows, a fold:

- `train_only` — development rows before the first validation block (8,719 rows). Training data for every fold.
- `validation` — the 12 validation months (8,680 rows). Each belongs to exactly one fold and is also training data for later folds, so fold *k* trains on `train_only` plus `validation` rows whose `split_fold` is below *k*.
- `test` — the 12-month holdout (8,604 rows, 98.2% of its hours).
- `excluded` — the 44-hour November 2023 stub before the plan starts.

[`scripts/build_splits.py`](../scripts/build_splits.py) materialises the plan:

```text
data/3y/splits/
├── hourly_split_assignments.parquet  # timestamp_utc + split_role + split_fold
├── hourly_split_assignments.csv      # optional CSV copy (--csv)
├── train.parquet                     # 24-month development rows with all features
├── test.parquet                      # 12-month holdout rows with all features
└── split_plan.json                   # spec, fold windows, counts, coverage, checks
```

```bash
uv run python scripts/build_splits.py
uv run python scripts/build_splits.py --csv
uv run python scripts/build_splits.py --input data/3y/dataset/hourly_dataset.parquet \
    --output data/3y/splits/hourly_split_assignments.parquet
```

The plan is declared by `DEFAULT_SPLIT` (a frozen `TimeSplitSpec`) and rebuilt deterministically from the same dataset. Construction rejects non-month-aligned or out-of-order windows and windows that cannot tile exactly; for example, `validation_months=2` produces six two-month folds, while a 12-month remainder and five-month blocks are rejected.

`train.parquet` (17,399 × 28) holds the 24-month development window — `train_only` plus `validation` rows — with every dataset column plus `split_role` and `split_fold`; filter `split_fold` to reproduce the 12 walk-forward folds during model selection, and train the final model on the whole file. `test.parquet` (8,604 × 28) is the held-out 12-month test split. The 44-hour November 2023 stub is in neither file, and the two files never overlap. `hourly_split_assignments.parquet` remains the thin three-column index over the full dataset.

`fold_tables(table, k)` returns one fold's `(training, validation)` tables by half-open UTC windows, and `development_table` / `holdout_table` return the two outermost windows. `FeatureScaler.fit(table, STORED_COLUMNS)` estimates one `ColumnStatistics(column, mean, stddev)` per feature, keyed by column name, and returns a frozen, serialisable scaler; `scaler.standardize(table)` replays `(x − mean) / scale` on those columns and leaves the timestamp and target untouched. Fit it on each fold's training rows and standardise that fold's validation rows, then fit once more on the full development window for the holdout model. `scale` is the population standard deviation (`ddof=0`), or 1 for a zero-variance column, which then becomes all zeros.

The 14 plan checks recorded in `split_plan.json` confirm that every row is assigned, roles match their windows, fold assignments are consistent, folds tile the development window without gaps or overlap, training ends before validation, every fold has validation rows, the development window covers 24 months, the holdout covers all 12 calendar months, the holdout is 12 months long, `train.parquet` matches the development row count, `test.parquet` matches the holdout row count, train precedes test, the two tables cover every planned row, and every validation fold appears in train.

## Household load profiles

[`src/fi_energy/profiles/load_profile.py`](../src/fi_energy/profiles/load_profile.py) defines the two standard household profiles used by the Phase 4 contract simulator:

| Key | Label | Annual energy | Household | Hot water | Electric heating |
| --- | --- | ---: | ---: | ---: | ---: |
| `apartment_2500` | Apartment, no electric heating | 2,500 kWh | 100% | 0% | 0% |
| `detached_house_18000` | Electrically heated detached house | 18,000 kWh | 28% | 17% | 56% |

The apartment's metered electricity is household consumption only, because space heating and hot water are supplied by the building. The detached house splits 5,000 kWh of appliances and lighting, 3,000 kWh of electric hot water, and 10,000 kWh of electric space heating.

[`scripts/build_load_profiles.py`](../scripts/build_load_profiles.py) lays both profiles on the training dataset's hourly grid:

```text
data/3y/profiles/
├── hourly_load_profiles.parquet  # timestamp_utc + <key>_hourly_kwh per profile
├── hourly_load_profiles.csv      # optional CSV copy (--csv)
└── manifest.json                 # model, component split, annual totals, checks
```

```bash
uv run python scripts/build_load_profiles.py
uv run python scripts/build_load_profiles.py --csv
uv run python scripts/build_load_profiles.py --input data/3y/dataset/hourly_dataset.parquet \
    --output data/3y/profiles/hourly_load_profiles.parquet
```

The model is deliberately simple and documented rather than fitted:

- Household and hot-water load follow local `Europe/Helsinki` wall-clock shapes with a modest morning rise, a pronounced evening peak, and a low overnight base; weekends start later and stay flatter. Household load carries a ±12% seasonal lighting term and hot water ±6%.
- Space heating is proportional to `max(0, 17 °C − T)` after a six-hour trailing mean of `helsinki_temperature_c`, so the house responds to real weather while the apartment does not. On the 3-year window the house's January mean is 4.0× its July mean; the apartment's ratio is 1.27.
- Every component is scaled so a fully covered UTC calendar year totals its target kWh; interior gaps from the complete-case dataset are absorbed by scaling up the remaining hours. A partial year at the window edge gets the share of the annual target that the same calendar span (month, day, hour) holds in the fully covered years, so a December-only edge year is scaled to a winter share, not to a flat share by hours (2023 and 2026 in the current build). If no year is fully covered, the builder falls back to the share by hours.
- The builder rejects missing/null temperature values, non-hourly or unsorted timestamps, and any profile whose raw component sums to zero. The returned checks confirm preserved timestamps, no nulls/NaN/infinities, non-negative consumption, and met annual targets.

`profile_table(build, key)` extracts one profile as `timestamp_utc` + `hourly_kwh` for the Phase 4 cost calculators. `profile_annual_totals(build)` reports the realised energy per profile and calendar year. The current build keeps each full year at exactly 2,500 / 18,000 kWh and records every total in `manifest.json`.
