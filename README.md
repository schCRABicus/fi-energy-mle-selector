# Finnish Retail Electricity Contract Selector via Probabilistic Deep Learning (MLE)

A probabilistic deep learning framework that forecasts hourly Finnish electricity spot price distributions using 
**Maximum Likelihood Estimation (MLE)** and recommends optimal retail electricity contracts (Fixed, 100% Wind Fixed, 
Spot, Wind Spot, and Hybrid/*Kulutusvaikutus*) under user-defined risk preferences.

## Mathematical Formulation

Instead of deterministic point predictions, a Heteroscedastic Multi-Layer Perceptron (MLP) predicts both the 
conditional mean $\mu_\theta(x_t)$ and variance $\sigma_\theta^2(x_t)$ of hourly Nord Pool FI spot prices:

$$y_t \mid x_t \sim \mathcal{N}\big(\mu_\theta(x_t),\, \sigma_\theta^2(x_t)\big)$$

The network is trained by minimizing the exact **Gaussian Negative Log-Likelihood (NLL)**:

$$\mathcal{L}_{\text{NLL}}(\theta) = \frac{1}{N} \sum_{t=1}^{N} \left( \frac{\big(y_t - \mu_\theta(x_t)\big)^2}{2\sigma_\theta^2(x_t)} + \frac{1}{2}\ln \sigma_\theta^2(x_t) \right)$$

## Data Sources (Finland)
- **Grid Supply, Wind, Nuclear, Hydro & Cross-Border Flows:** Fingrid Open Data (`data.fingrid.fi`)
- **Regional Weather (Temperature, Wind Speed, Radiation):** FMI Open Data (`en.ilmatieteenlaitos.fi/open-data`)
- **Day-Ahead Spot Prices (FI Area):** Nord Pool / ENTSO-E data via the Energy-Charts API (`api.energy-charts.info`); `sahkonhintatanaan.fi` is no longer online
- **Retail Contract Offers:** Finnish Energy Authority (`sahkonhinta.fi`)

## Repository Structure
```text
├── src/
│   └── fi_energy/    # Installable package, imported as `fi_energy` (editable via `uv sync`)
│       ├── datasets/ # Data-source adapters: shared contract + per-source fetchers
│       │   ├── api.py        # FetchRequest and DataSourceFetcher protocol
│       │   ├── http_client.py# HTTP client with retries (httpx + tenacity)
│       │   ├── utils.py      # Window validation, resampling, local Parquet loading
│       │   ├── alignment.py  # UTC hourly validation, outer-join, gap filling
│       │   ├── fingrid/      # Fingrid client, shared series fetcher, per-dataset fetchers
│       │   │   └── data/     # Committed 1-day Parquet snapshots for offline runs
│       │   ├── fmi/          # FMI WFS client and city weather fetcher
│       │   │   └── data/     # Committed 1-day Parquet snapshots for offline runs
│       │   └── energy_charts/# Energy-Charts client and Nord Pool spot-price fetcher
│       │       └── data/     # Committed 1-day Parquet snapshots for offline runs
│       ├── features/         # Phase 2 feature engineering (catalog, groups, 24-feature dataset)
│       ├── training/         # Phase 3 splits, scaling, baseline and heteroscedastic networks
│       ├── profiles/         # Standard Finnish household hourly load profiles
│       ├── contracts/        # Offer domain model, sahkonhinta.fi adapter, annual cost calculators
│       └── evaluation/       # Validation-only selection, scenario replay, ex-ante backtest, risk-aware ranking
├── tests/            # Offline unit tests and live API integration tests
├── scripts/          # Reproducible pipelines (data, features, training, model selection, final fit, backtest); shared CLI helpers in `_cli.py`
├── configs/          # Retail offer catalog
├── data/             # Hourly datasets, feature tables, and manifests (git-ignored)
├── reports/          # Phase 5 figures, diagnostic JSON records, and width-comparison output
├── pyproject.toml    # Project metadata, dependencies, packaging, pytest configuration
├── uv.lock           # Locked dependency versions
├── REPORT.md         # Final report: MLE derivation, features, benchmarks, backtest
├── HOLDOUT_COMPARISON.md  # Plain-language 32×16 vs 64×32 holdout comparison
├── README.md
└── TODO.md           # Project roadmap and implementation checklist
```

## Local Development

### Prerequisites
- [`uv`](https://docs.astral.sh/uv/) — manages the Python 3.14 interpreter and the virtualenv.
- A free Fingrid Open Data API key from [`data.fingrid.fi`](https://data.fingrid.fi) — only needed for live Fingrid data and integration tests.
- FMI Open Data and the Energy-Charts spot-price API need no credentials.

### 1. Install dependencies

```bash
git clone <repo-url>
cd fi-energy-mle-selector
uv sync
```

`uv sync` creates `.venv/`, installs the locked runtime and `dev` dependencies (including pytest), and installs this project itself in editable mode, so `import fi_energy` works from anywhere inside `uv run`. Add or change dependencies with `uv add <package>` / `uv add --dev <package>` — never edit `uv.lock` by hand. Prefix every command with `uv run` so it executes inside `.venv/`.

### 2. Configure credentials

Create a `.env` file in the project root (it is git-ignored):

```bash
printf 'FINGRID_API_KEY=your-api-key\n' > .env
```

Fetchers receive the key as a constructor argument; the live integration tests load `.env` through `python-dotenv`.

### 3. Run the tests

```bash
uv run pytest                       # full suite; live tests skip without FINGRID_API_KEY
uv run pytest -m "not integration"  # offline unit tests only
uv run pytest -m integration -rs    # all live tests (network; Fingrid also needs the key)
```

Run a single file or test:

```bash
uv run pytest tests/test_fingrid_wind_fetcher.py -q
uv run pytest tests/test_fingrid_wind_fetcher.py::test_fetch_from_local_reads_bundled_sample
```

Unit tests never touch the network: fetcher tests read the committed snapshots under `src/fi_energy/datasets/fingrid/data/`, `src/fi_energy/datasets/fmi/data/`, and `src/fi_energy/datasets/energy_charts/data/` (all covering 2024-03-01), and client tests serve scripted responses through `httpx.MockTransport`. The Fingrid snapshots hold the raw cadence: 96 quarter-hour samples for wind generation, consumption, and each cross-border flow, 24 hourly samples for wind capacity, and 958 roughly-90-second samples for nuclear and hydro. Each FMI snapshot holds 24 hourly rows for one city, and the spot-price snapshot holds 24 hourly FI prices. Only the integration tests hit the real APIs (a handful of requests, with automatic retry/backoff), so avoid running them in tight loops against the free-tier quota.

### 4. Fetch data from a specific fetcher

Each dataset has a fetcher under `src/fi_energy/datasets/<source>/`. The Fingrid fetchers all share the same constructor and request API; swap the class name in the snippet below.

| Fetcher | Dataset | Series | Output column | Saved name |
| --- | --- | --- | --- | --- |
| `FingridWindFetcher` | 75 | Wind power generation | `wind_mw` | `wind_production` |
| `FingridWindCapacityFetcher` | 268 | Installed wind capacity | `wind_capacity_mw` | `wind_capacity` |
| `FingridConsumptionFetcher` | 124 | National electricity consumption (MWh/h ≈ MW) | `consumption_mw` | `electricity_consumption` |
| `FingridNuclearFetcher` | 188 | Nuclear power production | `nuclear_mw` | `nuclear_production` |
| `FingridHydroFetcher` | 191 | Hydro power production | `hydro_mw` | `hydro_production` |
| `FingridSE1FlowFetcher` | 60 | Finland ↔ Northern Sweden flow (positive = export) | `se1_flow_mw` | `se1_flow` |
| `FingridSE3FlowFetcher` | 61 | Finland ↔ Central Sweden flow (positive = export) | `se3_flow_mw` | `se3_flow` |
| `FingridEEFlowFetcher` | 55 | Finland ↔ Estonia flow (positive = export) | `ee_flow_mw` | `ee_flow` |

```bash
uv run python - <<'PY'
import os
from datetime import UTC, datetime

from dotenv import load_dotenv

from fi_energy.datasets import FetchRequest, FingridWindFetcher

# Explicit path: load_dotenv() cannot introspect a file path when run via stdin.
load_dotenv(".env")

fetcher = FingridWindFetcher(os.environ["FINGRID_API_KEY"])
request = FetchRequest(
    start_utc=datetime(2024, 3, 1, tzinfo=UTC),
    end_utc=datetime(2024, 3, 2, tzinfo=UTC),
    resolution="1h",  # "15min", "30min", or "1h"
)
table = fetcher.fetch(request)

print(table)
print(table.slice(0, 3).to_pylist())
PY
```

Notes:
- Windows are half-open `[start_utc, end_utc)` and must be timezone-aware.
- Fingrid serves 15-minute consumption, wind generation, and cross-border flow samples after 13 June 2023 (hourly before that), and roughly 90-second (formerly 3-minute) real-time nuclear and hydro samples. `resolution="1h"` returns hourly means, `resolution="15min"` aggregates everything into quarter-hours, and the raw cadence is never exposed below `15min`.
- Flow values follow Fingrid's sign convention: positive is transmission from Finland to the neighbouring zone, negative is import into Finland.
- Multi-year ranges are paginated automatically and retried on Fingrid rate limits, so a 3-year window only needs one request object.
- `fetch` always calls the remote API. `fetch_from_local` returns data from the bundled snapshot when it exists and falls back to `fetch` otherwise, so the same request works offline.
- The bundled snapshots live at `src/fi_energy/datasets/fingrid/data/` (`wind_sample.parquet`, `wind_capacity_sample.parquet`, `consumption_sample.parquet`, `nuclear_sample.parquet`, `hydro_sample.parquet`, `se1_flow_sample.parquet`, `se3_flow_sample.parquet`, `ee_flow_sample.parquet`) and cover 2024-03-01 only. Override any of them with `local_path="path/to/snapshot.parquet"` or disable it with `local_path=None`.
- Output tables are built against `fetcher.expected_schema`, so `table.schema == fetcher.expected_schema` holds for every fetch.
- To persist a table, write it to Parquet with pyarrow: `import pyarrow.parquet as pq; pq.write_table(table, "data/wind.parquet")` (create `data/` first).

#### FMI weather (Helsinki, Vaasa, Oulu)

`FmiWeatherFetcher` takes a city name instead of an API key and returns `timestamp_utc`, `temperature_c`, `wind_speed_ms`, and `radiation_wm2`.

| City | Weather station | Radiation station |
| --- | --- | --- |
| `helsinki` (alias `kaisaniemi`) | Helsinki Kaisaniemi (100971) | Helsinki Kumpula (101004) |
| `vaasa` | Vaasa Klemettilä (101485) | Seinäjoki Pelmaa (101486) |
| `oulu` | Oulu Vihreäsaari (101794) | Oulu Vihreäsaari (101794) |

```bash
uv run python - <<'PY'
from datetime import UTC, datetime

from fi_energy.datasets import FetchRequest, FmiWeatherFetcher

request = FetchRequest(
    start_utc=datetime(2024, 3, 1, tzinfo=UTC),
    end_utc=datetime(2024, 3, 2, tzinfo=UTC),
)
for city in ("helsinki", "vaasa", "oulu"):
    with FmiWeatherFetcher(city) as fetcher:
        table = fetcher.fetch(request)
    print(fetcher.source_name, table.num_rows)
    print(table.slice(0, 3).to_pylist())
PY
```

Notes:
- FMI Open Data requires no API key. Only `resolution="1h"` is supported.
- Radiation comes from the nearest station with a multi-year record, which is why Vaasa uses Seinäjoki Pelmaa rather than a station inside the city. Values are FMI's one-minute global-radiation sample at the top of each hour (`GLOB_1MIN`, `timestep=60`), not an hourly mean. Small negative values at night are sensor offset and are preserved.
- FMI caps one WFS request at 31 days for hourly weather and 7 days for radiation, so `FmiClient` chunks long windows automatically. A 3-year radiation pull issues about 157 requests per city and can take minutes.
- Long downloads show a status tracker with one progress bar per stage (`weather`, `radiation`) on stderr: chunk count, percent, elapsed time, ETA, and observations so far. It is enabled automatically on an interactive terminal; pass `show_progress=True` to force it in logs or `show_progress=False` to silence it. `scripts/fetch_all.py` enables progress bars only in sequential mode (`--jobs 1`), because parallel bars would interleave.
- Missing observations become null values in the output table.
- `fetch_from_local` reads `src/fi_energy/datasets/fmi/data/<city>_sample.parquet` and falls back to the remote API when that snapshot is missing. Override it with `local_path="path/to/snapshot.parquet"` or disable it with `local_path=None`.

#### Nord Pool FI spot prices

`NordPoolSpotFetcher` returns hourly day-ahead spot prices as `timestamp_utc` and `spot_price_c_kwh`. It reads the FI bidding zone by default (`bzn="FI"`).

```bash
uv run python - <<'PY'
from datetime import UTC, datetime

from fi_energy.datasets import FetchRequest, NordPoolSpotFetcher

request = FetchRequest(
    start_utc=datetime(2024, 3, 1, tzinfo=UTC),
    end_utc=datetime(2024, 3, 2, tzinfo=UTC),
)
with NordPoolSpotFetcher() as fetcher:
    table = fetcher.fetch(request)
print(fetcher.source_name, table.num_rows)
print(table.slice(0, 3).to_pylist())
PY
```

Notes:
- `sahkonhintatanaan.fi` is offline, so prices come from the Energy-Charts API (`api.energy-charts.info`), which mirrors the ENTSO-E / Nord Pool day-ahead series and needs no API key. Prices are converted from EUR/MWh to `c/kWh` (`EUR/MWh ÷ 10`) and exclude VAT; a consumer spot contract adds VAT and the retailer margin.
- Any window is a single Energy-Charts request: a 3-year pull returns 26,304 hourly values in roughly two seconds.
- Finland switched its day-ahead market to 15-minute time units on 2025-10-01, and Energy-Charts returns quarter-hour prices from then on. The fetcher averages each hour's quarters into one `c/kWh` value (a missing quarter is ignored; an hour with no prices stays null), so the output remains hourly across the whole window.
- Energy-Charts data is licensed for private and internal use; see the `license_info` field in API responses.
- Missing prices become null values in the output table.
- `fetch_from_local` reads `src/fi_energy/datasets/energy_charts/data/fi_spot_sample.parquet` and falls back to the remote API when that snapshot is missing. Override it with `local_path="path/to/snapshot.parquet"` or disable it with `local_path=None`.

#### Full Phase 1 pull

[`scripts/fetch_all.py`](scripts/fetch_all.py) fetches every series over one shared UTC hourly window (three years ending at the current complete hour by default), verifies that each table sits on the same hourly grid, and saves each run under `data/<window>/`:

```text
data/
└── 3y/
    ├── manifest.json
    ├── fingrid/
    │   ├── wind_production.parquet
    │   ├── wind_capacity.parquet
    │   ├── electricity_consumption.parquet
    │   ├── nuclear_production.parquet
    │   ├── hydro_production.parquet
    │   ├── se1_flow.parquet
    │   ├── se3_flow.parquet
    │   └── ee_flow.parquet
    ├── fmi/
    │   ├── helsinki_weather.parquet
    │   ├── vaasa_weather.parquet
    │   └── oulu_weather.parquet
    ├── energy_charts/spot_price_fi.parquet
    ├── combined/
    │   ├── hourly.parquet        # raw outer join: every window hour
    │   └── hourly_clean.parquet  # short gaps filled, boundary rows trimmed
    ├── features/                 # Phase 2 derived feature table (build_features.py)
    ├── dataset/                  # Phase 2 training dataset (build_dataset.py)
    └── profiles/                 # Household load profiles (build_load_profiles.py)
```

The window directory is `3y` for a three-calendar-year window, or the exact hour count such as `24h` for other ranges. Dataset filenames are purpose-based; the manifest keeps the fetcher lineage (e.g. `fingrid_75`) alongside the clear name. `combined/hourly_clean.parquet` is the finalized Phase 1 table: leading and trailing rows where any feature is null are dropped, then interior runs of one or two missing hours (a gap shorter than three hours) are filled by linear interpolation. Longer interior gaps stay null; `manifest.json` records the filled counts, boundary rows removed, and remaining nulls per column.

```bash
uv run python scripts/fetch_all.py
uv run python scripts/fetch_all.py --skip-existing            # resume
uv run python scripts/fetch_all.py --jobs 1                   # sequential
uv run python scripts/fetch_all.py --start 2023-01-01 --end 2026-01-01
uv run python scripts/fetch_all.py --years 2 --output-dir /tmp/fi-energy
```

Bounds are ISO timestamps, interpreted as UTC when no offset is given, and rounded down to the hour. `--end` defaults to the current UTC hour, `--start` defaults to `--years` (3) before the end, and the window is half-open `[start_utc, end_utc)`. `--output-dir` is the base directory; each run writes to `<output-dir>/<window>/`. Sources are fetched concurrently with up to `--jobs` workers (default 4), with per-group caps: Fingrid series stay serial to respect the free-tier rate limit, up to three FMI cities run at once, and Energy-Charts is a single request. The FMI cities are scheduled first, so their multi-minute pulls overlap the Fingrid leg. `--jobs 1` restores a fully sequential pull and re-enables the FMI progress bars, which are suppressed when several sources run at once. `--skip-existing` reuses a source Parquet file that was written for the exact same window bounds, which resumes an interrupted pull without mixing in stale hours from a different trailing window; `--no-combined` skips the combined and cleaned outputs.

The script exits immediately if `FINGRID_API_KEY` is missing. Individual source failures are recorded and the run continues; a partial run exits with status 1, writes `manifest.json` with the `failures` list, and skips the combined/cleaned tables. Every source table is checked for exact UTC hourly timestamps, duplicate timestamps, and rows outside the window. `combined/hourly.parquet` contains every hour in the window; missing observations become nulls for that source's columns, and FMI columns are prefixed by city (`helsinki_temperature_c`, etc.). `src/fi_energy/datasets/alignment.py` provides the reusable `trailing_window`, `hourly_index`, `validate_hourly_table`, `align_hourly`, `interpolate_short_gaps`, and `drop_incomplete_boundary_rows` helpers.

The FMI leg is slower because FMI caps radiation requests at seven days; a 3-year city takes about five minutes (measured 5.2 minutes for Helsinki over 2022–2024), so with several workers the total run is roughly bounded by the slowest FMI city rather than the sum of all series. Fingrid series are fetched one at a time so the free-tier rate limit is not exceeded; a higher-tier key can raise `GROUP_LIMITS["fingrid"]` in the script. The spot leg is a single request and finishes in seconds.

#### Refreshing an existing window

[`scripts/refresh_data.py`](scripts/refresh_data.py) appends only the hours after the last cleaned row instead of re-pulling the whole window. It fetches the same twelve sources for `[last_cleaned_hour + 1h, current UTC hour)`, overwrites any existing source rows from that cutoff onward, rebuilds `combined/hourly.parquet` and `combined/hourly_clean.parquet`, and rewrites `manifest.json` with the new window and refresh metadata.

```bash
uv run python scripts/refresh_data.py                       # append everything since the last cleaned hour
uv run python scripts/refresh_data.py --start 2026-11-21T19:00:00Z --end 2026-11-28T13:00:00Z
```

The refresh must refetch a little earlier than the old tail: a source outage can make the cleaned table end earlier than the raw data, and `drop_incomplete_boundary_rows` trims that boundary. In the 2026-11-28 refresh the raw sources already covered 2026-11-26 04:00, but the cleaned table stopped at 2026-11-21 18:00 because Helsinki Kaisaniemi's wind sensor went silent at 2026-11-21 19:00. The script detected the null wind speeds and filled those hours from FMI station Harmaja (100969), the nearest Helsinki station with a complete record; only gaps are filled and the count (`helsinki_wind_fallback_values`) is recorded in the manifest. Existing values are never overwritten. The resulting cleaned table runs from 2023-11-26 05:00 to 2026-11-28 11:00 UTC.

#### Phase 2 feature table

[`scripts/build_features.py`](scripts/build_features.py) derives model features from the cleaned Phase 1 table and writes a timestamped feature table under `data/<window>/features/`:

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

The wind group contains `wind_penetration_ratio` (`wind_mw / consumption_mw`, the hourly share of consumption met by wind) and `wind_capacity_factor` (`wind_mw / wind_capacity_mw`). Negative wind readings are clipped to zero for the ratios because generation cannot be negative; the Phase 1 `wind_mw` column is left untouched and the correction count is recorded in the manifest. Null inputs propagate, and a zero denominator becomes null instead of infinity. Source columns are not duplicated — only `timestamp_utc` plus derived features are stored, so later feature groups extend the same table.

The thermal group derives demand features from `helsinki_temperature_c`. `heating_degree_hours` is `max(0, 17 - T)`: each row covers one hour, so the value is also the degree-hours accumulated in that hour, zero on mild hours and null when the temperature is missing. `temp_rolling_24h` and `temp_rolling_72h` are trailing means of the Helsinki temperature (the current hour plus the preceding 23 or 71), so they capture thermal inertia without looking into the future. Null readings inside a window are skipped, and the rolling features stay null until a full window of history exists. The 17 °C base temperature and the rolling policy are recorded in both `manifest.json` and the Parquet schema metadata.

The interaction group multiplies `wind_penetration_ratio` by `heating_degree_hours` to produce `wind_temp_interaction`, which is high on cold hours with a large wind share. Note that this is the product as implemented: a cold, *low-wind* scarcity signal would require `(1 - wind_penetration_ratio) * heating_degree_hours`, so the current feature should be read as a cold-and-windy interaction rather than a scarcity indicator. It is declared after both producer groups; the catalog rejects any ordering or `subset(...)` that drops one of its inputs. A null in either input yields a null interaction.

The calendar group converts each UTC timestamp to `Europe/Helsinki` local time before extracting calendar parts, because Finnish demand and day-ahead prices follow local wall-clock time and public holidays are local calendar days. `sin_hour`/`cos_hour` encode hour of day on a 24-hour circle (midnight at angle zero), `sin_month`/`cos_month` encode month on a 12-month circle (January at angle zero), `is_weekend` flags Saturday and Sunday, and `is_fi_public_holiday` flags Finnish public holidays from the `holidays` package (`country="FI"`). All six are stored as `float32` 0/1 flags or sine/cosine values; the timezone and holiday country are recorded in the manifest and Parquet metadata.

Feature groups live in `src/fi_energy/features/groups/`; the spec/group/catalog DSL and build helpers stay at the package root. A `FeatureSpec` carries per-feature metadata (name, inputs, description) and a concrete `FeatureGroup` declares its `name` plus a tuple of specs, implements `_compute(table)`, and inherits `compute()`, which validates the inputs, enforces an append-only nullable-`float32` output contract, and owns the group's diagnostics. Group membership is not duplicated on the spec; `FeatureCatalog` in `src/fi_energy/features/catalog.py` owns it. The catalog is an ordered, validated set of groups: it rejects duplicate group or feature names and rejects a group that consumes a feature produced later, so a group may consume features from any earlier group. `DEFAULT_CATALOG` lists the groups used by the default build, `catalog.compute(table)` applies them in order, and `catalog.subset(...)` selects groups for Phase 3's ablation tiers while re-checking dependencies. Adding a group means adding one module and one entry to `DEFAULT_CATALOG`. The Phase 3 ablation tiers and the lag/polynomial expansion live in `src/fi_energy/features/ablation.py`, described below.

#### Training dataset (24 features + next-hour target)

[`scripts/build_dataset.py`](scripts/build_dataset.py) assembles the complete training table from the cleaned Phase 1 output. `src/fi_energy/features/dataset.py` defines exactly 24 features:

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

#### Chronological split (walk-forward + holdout)

[`src/fi_energy/training/splits.py`](src/fi_energy/training/splits.py) defines the Phase 3 model-selection split. The target is the next hour's spot price, so adjacent rows are near duplicates; a random or season-stratified split would leak and inflate accuracy. The plan is therefore blocked in time:

| Window | UTC range | Months | Purpose |
| --- | --- | ---: | --- |
| Development | 2023-12-01 → 2025-12-01 | 24 | expanding-window walk-forward folds and final fitting |
| Holdout | 2025-12-01 → 2026-12-01 | 12 | single-shot backtest, including December–February |

The development window is cut into 12 one-month folds. Fold *k* trains on everything from 2023-12-01 up to its validation month and validates that month, so the training prefix grows from 12 to 23 months and every calendar month from December 2024 through November 2025 is validated exactly once. Model selection sees a full seasonal cycle and a mean ± standard deviation across folds, instead of tuning early stopping on one winter block. The holdout is the most recent 12 months, spans all four seasons, and is never used for fitting, scaling, or early stopping; the Phase 4 annual-cost comparison is therefore a genuine 12-month backtest.

`assign_splits` labels every row with a role and, for validation rows, a fold:

- `train_only` — development rows before the first validation block (8,719 rows). Training data for every fold.
- `validation` — the 12 validation months (8,680 rows). Each belongs to exactly one fold and is also training data for later folds, so fold *k* trains on `train_only` plus `validation` rows whose `split_fold` is below *k*.
- `test` — the 12-month holdout (8,604 rows, 98.2% of its hours).
- `excluded` — the 44-hour November 2023 stub before the plan starts.

`scripts/build_splits.py` materialises the plan:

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

`train.parquet` (17,399 × 28) holds the 24-month development window — `train_only` plus `validation` rows — with every dataset column plus `split_role` and `split_fold`; filter `split_fold` to reproduce the 12 walk-forward folds during model selection, and train the final model on the whole file. `test.parquet` (8,604 × 28) is the untouched 12-month holdout. The 44-hour November 2023 stub is in neither file, and the two files never overlap. `hourly_split_assignments.parquet` remains the thin three-column index over the full dataset.

`fold_tables(table, k)` returns one fold's `(training, validation)` tables by half-open UTC windows, and `development_table` / `holdout_table` return the two outermost windows. `FeatureScaler.fit(table, FEATURE_COLUMNS)` estimates one `ColumnStatistics(column, mean, stddev)` per feature, keyed by column name, and returns a frozen, serialisable scaler; `scaler.standardize(table)` replays `(x − mean) / scale` on those columns and leaves the timestamp and target untouched. Fit it on each fold's training rows and standardise that fold's validation rows, then fit once more on the full development window for the holdout model. `scale` is the population standard deviation (`ddof=0`), or 1 for a zero-variance column, which then becomes all zeros.

The 14 plan checks recorded in `split_plan.json` confirm that every row is assigned, roles match their windows, fold assignments are consistent, folds tile the development window without gaps or overlap, training ends before validation, every fold has validation rows, the development window covers 24 months, the holdout covers all 12 calendar months, the holdout is 12 months long, `train.parquet` matches the development row count, `test.parquet` matches the holdout row count, train precedes test, the two tables cover every planned row, and every validation fold appears in train.

#### Baseline MLP (PyTorch)

The baseline lives in [`src/fi_energy/training/mlp/baseline/`](src/fi_energy/training/mlp/baseline/), organised by domain: `network.py` holds the network definition (`BaselineNeuralNetwork`), while `model.py` holds the fitted estimator `BaselineModel` (whose `fit` classmethod trains it). `BaselineModel` and `HeteroscedasticModel` both subclass `MLPEstimator` in [`src/fi_energy/training/mlp/estimator.py`](src/fi_energy/training/mlp/estimator.py), which owns the shared fitting recipe, the seeded Adam loop with early stopping (`train_network`), and checkpoint save/load. The shared `MLPConfig`, the `TrainingHistory` / `RegressionMetrics` / `DistributionMetrics` records, the pyarrow-to-tensor conversions, and the deterministic-training context manager live one level up in [`src/fi_energy/training/mlp/`](src/fi_energy/training/mlp/) so every MLP variant reuses them. It is a fully connected ReLU network (default 64 → 32 → 1) trained with `nn.MSELoss()` and Adam. `BaselineModel.fit(training, validation, config=...)` fits a `FeatureScaler` on the training rows only, standardises both tables with those frozen statistics, and trains on the training rows while the validation month drives early stopping; the weights from the best validation epoch are restored. The target stays in c/kWh, so `BaselineModel.evaluate` reports RMSE and MAE directly.

Determinism comes from four choices: CPU-only execution, seeded weight initialisation, a seeded per-epoch shuffle order, and `torch.use_deterministic_algorithms(True)` while the network trains. Two calls with the same tables and `MLPConfig` therefore produce identical weights and losses. The config carries the hidden widths, learning rate, batch size, epoch cap, patience, `min_delta`, weight decay, dropout, and seed.

`scripts/train_baseline.py` walks the 12 folds, seeding fold *k* with `--seed + k`, and writes per-fold metrics:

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

Checkpoints are plain `BaselineModel.save` / `BaselineModel.load` round trips: the payload carries the `state_dict` plus the scaler and feature list, so a fold model can be restored without retraining. `scripts/tune_baseline_hyperparameters.py` fits a grid of hidden widths, learning rates, batch sizes, and weight decays across the folds and ranks them by mean validation RMSE; the default grid compares capacity (`16,8`, `32,16`, `64,32`, `128,64`) at the training script's defaults.

Each fold records its training and validation windows, epochs run, best epoch, validation MSE, RMSE, MAE, the fitted `FeatureScaler` statistics, and the RMSE of a constant "training-mean" predictor. The summary reports mean ± standard deviation across folds plus a validation-row-weighted RMSE. Folds come from `fold_tables`, so the holdout is never read. On the current dataset the baseline reaches **2.97 ± 0.90 c/kWh** validation RMSE (3.10 c/kWh weighted) and beats the constant predictor in all 12 folds; these numbers are the reference point for the heteroscedastic model and the feature-ablation study. A default grid sweep run with `scripts/tune_baseline_hyperparameters.py` ranks `128,64` at **2.84 ± 0.75 c/kWh** on the same validation folds, ahead of the shipped `64,32` default; that is a selection result on the validation folds, not a holdout estimate, and the chosen width should be confirmed once on the holdout before being treated as final.

See [`src/fi_energy/training/README.md`](src/fi_energy/training/README.md) for the glossary (fold, RMSE, fit, and the rest), fold diagram, module map, and a step-by-step description of the training algorithm.

#### Heteroscedastic price network (PyTorch)

[`src/fi_energy/training/mlp/heteroscedastic/network.py`](src/fi_energy/training/mlp/heteroscedastic/network.py) defines `HeteroscedasticPriceNet`, the probabilistic model this project is built around. A shared ReLU trunk splits into two linear heads; `forward` returns `(mean, variance)` per row, with `variance = Softplus(variance_head) + 1e-4` so the variance is always strictly positive and never below the floor. The custom `gaussian_nll_loss(mean, variance, target)` is the mean of `0.5 * ((y − μ)² / σ² + ln σ²)`, the negative log-likelihood of `y ~ N(μ(x), σ²(x))` up to a constant. The network and loss are exported from `fi_energy.training`.

`HeteroscedasticModel` (in `src/fi_energy/training/mlp/heteroscedastic/model.py`) is the fitted analogue of `BaselineModel`. `HeteroscedasticModel.fit(training, validation, config=...)` fits the scaler on the training rows only, standardises the target with the training mean and standard deviation (stored as `target_statistics`), trains the network with Adam against Gaussian NLL, early-stops on the validation NLL, and restores the best epoch's weights. `predict` maps the moments back to c/kWh and (c/kWh)², and `evaluate` returns a `DistributionMetrics` record with NLL, RMSE, MAE, and the predicted moments, all in c/kWh. Because the network sees a standardised target, the `1e-4` variance floor is `1e-4 · σ_target²` in (c/kWh)² instead of a fixed 0.01 c/kWh standard deviation. Checkpoints use the format `fi_energy.heteroscedastic_price_net`, version 2; version 1 checkpoints (raw target) are rejected.

To stop the variance head memorising noise across the 24 features, the network applies dropout (`0.1`) after every hidden ReLU and `fit` defaults Adam to weight decay `1e-4`; an explicit `MLPConfig` overrides both. The deterministic baseline keeps both at `0`, so its results are unchanged.

#### Three-tier feature ablation

> The numbers in this section were produced before the heteroscedastic model standardised its target. Re-run `scripts/ablate_features.py` before relying on the NLL comparison; the variance-head overconfidence described below is the failure that change targets.

[`src/fi_energy/features/ablation.py`](src/fi_energy/features/ablation.py) defines three nested feature sets and the deterministic expansion used by `scripts/ablate_features.py`:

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

<details>
<summary><strong>Validation metrics for all 12 folds</strong></summary>

| Fold | Validation month | Rows | Basic NLL | Basic RMSE | Domain NLL | Domain RMSE | Expanded NLL | Expanded RMSE |
| ---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 2024-12 | 575 | 1.227 | 3.326 | 1.133 | 3.228 | 1.139 | 3.094 |
| 2 | 2025-01 | 744 | 1.291 | 3.505 | 0.954 | 3.183 | 0.893 | 2.593 |
| 3 | 2025-02 | 672 | 1.520 | 3.410 | 0.737 | 2.664 | 0.647 | 2.380 |
| 4 | 2025-03 | 744 | 1.196 | 3.575 | 0.853 | 3.363 | 1.065 | 2.979 |
| 5 | 2025-04 | 720 | 1.669 | 5.207 | 1.263 | 3.966 | 1.152 | 3.718 |
| 6 | 2025-05 | 744 | 1.183 | 2.930 | 0.822 | 2.184 | 0.646 | 2.095 |
| 7 | 2025-06 | 720 | 1.212 | 3.227 | 0.800 | 3.150 | 0.802 | 3.088 |
| 8 | 2025-07 | 718 | 1.014 | 1.629 | 1.030 | 1.734 | 0.990 | 1.828 |
| 9 | 2025-08 | 744 | 2.228 | 5.587 | 3.888 | 5.707 | 4.077 | 6.046 |
| 10 | 2025-09 | 720 | 1.050 | 3.420 | 1.133 | 3.024 | 0.887 | 2.784 |
| 11 | 2025-10 | 744 | 1.191 | 3.919 | 1.113 | 3.752 | 1.122 | 3.345 |
| 12 | 2025-11 | 720 | 1.177 | 2.627 | 1.212 | 3.068 | 1.089 | 2.982 |

</details>

<details>
<summary><strong>Aggregate validation and test metrics</strong></summary>

Validation summary (the 12 fold means; weighted columns weight each fold by its validation-row count):

| Tier | Features | Val NLL mean ± std | Val RMSE mean ± std | Weighted NLL | Weighted RMSE | Val MAE | Mean variance | Best epoch |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| basic | 6 | 1.330 ± 0.336 | 3.530 ± 1.051 | 1.332 | 3.683 | 2.295 | 13.619 | 87.2 |
| domain | 24 | 1.245 ± 0.850 | 3.252 ± 0.986 | 1.253 | 3.399 | 2.086 | 9.734 | 46.4 |
| expanded | 84 | 1.209 ± 0.921 | 3.078 ± 1.072 | 1.218 | 3.258 | 1.976 | 7.684 | 28.7 |

Holdout read by the fold-12 model:

| Tier | Features | Test NLL | Test RMSE | Test MAE | Mean target | Mean prediction | Mean variance |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| basic | 6 | 2.107 | 4.511 | 2.803 | 5.824 | 4.624 | 14.779 |
| domain | 24 | 5.211 | 4.281 | 2.961 | 5.824 | 5.973 | 16.435 |
| expanded | 84 | 5.923 | 4.435 | 2.996 | 5.824 | 6.451 | 12.535 |

</details>

<details>
<summary><strong>Holdout metrics by month</strong></summary>

Months are calendar months across the holdout, ordered chronologically. Each appears once because the holdout spans exactly 12 months.

| Holdout month | Rows | Basic NLL | Basic RMSE | Domain NLL | Domain RMSE | Expanded NLL | Expanded RMSE |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2025-12 | 742 | 1.330 | 2.744 | 1.323 | 3.235 | 1.178 | 3.676 |
| 2026-01 | 744 | 2.402 | 4.292 | 4.377 | 3.734 | 2.004 | 3.629 |
| 2026-02 | 672 | 2.286 | 6.885 | 3.118 | 6.614 | 3.282 | 6.816 |
| 2026-03 | 743 | 1.000 | 2.018 | 9.609 | 1.916 | 18.199 | 1.586 |
| 2026-04 | 720 | 2.655 | 3.835 | 12.770 | 4.140 | 7.587 | 3.363 |
| 2026-05 | 744 | 2.668 | 3.699 | 11.570 | 4.208 | 8.318 | 3.460 |
| 2026-06 | 720 | 1.775 | 3.368 | 6.624 | 3.196 | 8.670 | 2.857 |
| 2026-07 | 744 | 1.233 | 2.819 | 1.367 | 2.356 | 2.195 | 2.719 |
| 2026-08 | 744 | 1.324 | 3.240 | 1.403 | 3.409 | 1.748 | 3.819 |
| 2026-09 | 720 | 2.436 | 4.852 | 1.905 | 5.510 | 2.177 | 5.977 |
| 2026-10 | 531 | 1.717 | 3.861 | 2.172 | 5.853 | 2.791 | 7.383 |
| 2026-11 | 661 | 4.664 | 8.779 | 5.430 | 5.442 | 12.534 | 5.502 |

Months with fewer rows reflect gaps in the source series and the common-complete-case filter.

</details>

On the 8,485 common holdout rows, the domain set gives the best point accuracy: 4.28 c/kWh, about 5% better than the basic set and 3.5% better than the expanded set. The expanded set is worst on holdout NLL, consistent with uncurated lags and polynomials overfitting. The 6-feature model has the lowest holdout NLL, however, because the larger networks' variance heads predict near-zero variance for a handful of holdout hours and incur enormous NLL penalties; the domain and expanded monthly NLL spike in March–June, and the expanded set also spikes in November. Validation NLL ranks the expanded set first, so the holdout read reverses the validation ranking. The ablation therefore supports the domain features on point accuracy, not on calibration: variance-head overconfidence remains a modelling issue for the Phase 5 diagnostics.

The fold-level heteroscedastic selection and final-checkpoint workflow now lives in the Phase 4 sections below (`scripts/select_model.py` and `scripts/train_final_model.py`).

#### Household load profiles

[`src/fi_energy/profiles/load_profile.py`](src/fi_energy/profiles/load_profile.py) defines the two standard household profiles used by the Phase 4 contract simulator:

| Key | Label | Annual energy | Household | Hot water | Electric heating |
| --- | --- | ---: | ---: | ---: | ---: |
| `apartment_2500` | Apartment, no electric heating | 2,500 kWh | 100% | 0% | 0% |
| `detached_house_18000` | Electrically heated detached house | 18,000 kWh | 28% | 17% | 56% |

The apartment's metered electricity is household consumption only, because space heating and hot water are supplied by the building. The detached house splits 5,000 kWh of appliances and lighting, 3,000 kWh of electric hot water, and 10,000 kWh of electric space heating.

`scripts/build_load_profiles.py` lays both profiles on the training dataset's hourly grid:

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

#### Retail offer catalog

[`configs/offers.json`](configs/offers.json) holds eight household offers digitized from the sahkonhinta.fi consumer API (operated by Energiavirasto): two fixed, two 100% wind fixed, one spot, one 100% wind spot, and two hybrid *kulutusvaikutus* products. Each offer records its provider, contract term, energy source, prices, and provenance (product id, product URL, raw API pricing model); the top level records the postal code and retrieval timestamp.

```bash
uv run python scripts/digitize_offers.py                       # live API, postal code 00100
uv run python scripts/digitize_offers.py --input /tmp/products.json \
    --retrieved-at 2026-11-28T12:48:50Z
```

The script fetches `/api/productlist/{postal_code}` (or reads a saved payload) and keeps the curated product ids in `SELECTION`, paired with the comparison category each one represents. `src/fi_energy/contracts/offers.py` defines the strict schema: top-level `schema_version`, `source`, and `offers`. Prices are VAT-inclusive — monthly fee in EUR/month, fixed and hybrid energy prices in c/kWh, and spot retailer margin in c/kWh. Hybrid offers carry a `consumption_impact` block defining `spot_timing_deviation` (consumption-weighted spot price minus the monthly average spot price) with a factor, optional estimate and typical range, and an optional cap. `load_offer_catalog` validates the file and returns typed domain objects for the Phase 4 cost calculators; the adapter rejects discounted listings, company-only products, and any price component other than exactly one `Monthly` plus one `General`.

#### Contract cost calculators

[`src/fi_energy/contracts/costs/`](src/fi_energy/contracts/costs/) turns an offer plus a household load profile into an expected annual cost and its standard deviation. The package separates validated inputs (`CostInputs`), output models (`ContractCost`, `MonthlyContractCost`), and billing helpers. The [`costs/calculator/`](src/fi_energy/contracts/costs/calculator/) subpackage holds the `ContractCostCalculator` interface and one implementation per pricing model — `FixedAnnualCostCalculator`, `SpotAnnualCostCalculator`, and `HybridAnnualCostCalculator` — plus `AnnualContractCostCalculator`, which dispatches on `offer.pricing_model`.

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

The calculators are pure: they do not fit a model or choose a contract. `spot_table` is the caller's forecast or realized price path. A fair backtest uses only inputs known at contract start (see the next three sections), and the offer catalog is a single snapshot from its retrieval date, not the offers available when the holdout year began.

#### Model selection (validation only)

[`src/fi_energy/evaluation/selection.py`](src/fi_energy/evaluation/selection.py) scores every candidate on the same twelve walk-forward validation months. `scripts/select_model.py` sweeps the three feature tiers against widths `32×16`, `64×32`, and `128×64`; all nine candidates see the same 17,105 development complete-case rows, each fold fits its own `FeatureScaler`, and the selection metric is the lowest mean Gaussian validation NLL, with mean RMSE as the tie-break. The development window is read through Parquet filters and the holdout is never opened, so `model_selection.json` records `holdout_read: false`.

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

The frozen configuration is `domain`, 32×16. The margin over `expanded` 32×16 is only 0.005 NLL, well inside the 0.37 fold-to-fold standard deviation, so this is a decision made under uncertainty rather than a decisive result. The selected candidate is also unstable across folds: its best epoch ranges from 2 to 138, and folds 8–9 stop at epoch 2 after 27 epochs, with fold 9 contributing the worst NLL (2.124) and RMSE (5.688). The selection is still holdout-clean and uses one pre-declared metric for all candidates.

The same run computes the out-of-fold standardised residuals `(y − μ) / σ` (8,565 rows) and estimates the AR(1) error autocorrelation, `ρ = 0.8442`, which the cost calculators use for the spot variance.

#### Final model and the one-time holdout read

`scripts/train_final_model.py` reads `model_selection.json`, refits the frozen configuration on the full 24-month development window, and only then reads the holdout once. The epoch budget is the last walk-forward fold's best epoch (56); the final fit uses the development window as both training and validation data, with early stopping disabled beyond that budget.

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

The holdout is materially harder than validation: NLL rises from 1.08 to 4.93 and the model underpredicts the year's mean price by about 1.0 c/kWh. That is an out-of-sample distribution shift, not a selection leak, and it is why the predicted holdout table is only a diagnostic. It is also an **oracle** path: the next-hour model consumes realised holdout fundamentals an hour ahead, which a household does not know at contract start. Offer rankings therefore never use it; they use the scenario replays below.

#### Ex-ante contract backtest

[`src/fi_energy/evaluation/scenarios.py`](src/fi_energy/evaluation/scenarios.py) replays each development year onto the holdout calendar. A holdout hour is matched to a development row by local `Europe/Helsinki` `(month, day, hour, UTC offset)`, never by realised holdout weather, wind, or load; calendar features are then recomputed from the holdout timestamp. [`src/fi_energy/evaluation/backtest.py`](src/fi_energy/evaluation/backtest.py) drives the frozen model once per scenario, rebuilds each household load profile from that scenario's replayed weather, prices every offer under every scenario, and combines the scenario costs with the law of total variance: `E = mean(E_s)`, `Var = mean(Var_s) + mean((E_s − E)²)`.

```bash
uv run python scripts/backtest_contracts.py
```

The run uses two 12-month scenarios (`development_year_1`: 2023-12 → 2024-12, `development_year_2`: 2024-12 → 2025-12). Source gaps and the delivery-hour boundary trim the comparison to 8,357 of the 8,604 holdout hours. Offers are ranked by `E[cost] + λ · SD[cost]` and then scored against the bill each offer really produced on the holdout:

| Profile | λ | Recommended | E[€/yr] | SD[€/yr] | Realized[€/yr] | Best realized | Regret[€/yr] | Spearman |
| --- | ---: | :--- | ---: | ---: | ---: | :--- | ---: | ---: |
| apartment 2,500 kWh | 0 | `helen-oy-porssisahko` | 217 | 15 | 268 | `helen-oy-porssisahko` | 0 | 1.000 |
| apartment 2,500 kWh | 0.5 | `helen-oy-porssisahko` | 217 | 15 | 268 | `helen-oy-porssisahko` | 0 | 1.000 |
| apartment 2,500 kWh | 1.0 | `helen-oy-porssisahko` | 217 | 15 | 268 | `helen-oy-porssisahko` | 0 | 1.000 |
| apartment 2,500 kWh | 1.645 | `helen-oy-porssisahko` | 217 | 15 | 268 | `helen-oy-porssisahko` | 0 | 1.000 |
| detached house 18,000 kWh | 0 | `helen-oy-porssisahko` | 1,326 | 189 | 1,840 | `korpelan-energia-oy-korpela-kesto-kiintea-24-kk` | 46 | 0.881 |
| detached house 18,000 kWh | 0.5 | `helen-oy-porssisahko` | 1,326 | 189 | 1,840 | `korpelan-energia-oy-korpela-kesto-kiintea-24-kk` | 46 | 0.881 |
| detached house 18,000 kWh | 1.0 | `helen-oy-porssisahko` | 1,326 | 189 | 1,840 | `korpelan-energia-oy-korpela-kesto-kiintea-24-kk` | 46 | 0.881 |
| detached house 18,000 kWh | 1.645 | `helen-oy-porssisahko` | 1,326 | 189 | 1,840 | `korpelan-energia-oy-korpela-kesto-kiintea-24-kk` | 46 | 0.952 |

Spot is recommended at every risk aversion for both profiles. For the apartment the recommendation is exactly right: it realizes €268/yr, the lowest bill, with zero regret and perfect rank correlation. For the house the recommendation is still the best ex-ante choice, but it realizes €1,840/yr against €1,794/yr for the 24-month fixed Korpela offer — a €46/yr (2.5%) regret. The realised spot bill is about 39% above the €1,326 forecast because the holdout price level was higher than the replayed development years; fixed offers were nonetheless priced even higher ex ante (the cheapest fixed expectation was €1,747), and at λ = 1.645 spot's 95% worst case of €1,638 remained below that. The house ranking's Spearman rises from 0.881 to 0.952 at λ = 1.645 because the risk penalty pushes the wind-spot offer below the fixed Korpela offer, matching the realized order more closely.

The JSON and CSV records are `data/3y/evaluation/contract_backtest.json` and `contract_rankings.csv`; the CSV carries every offer's forecast rank, realized rank, expected, standard deviation, risk score, realized cost, and regret for each profile and λ. `fi_energy.evaluation.backtest.LIMITATIONS` records the caveats below, and the JSON embeds them alongside the protocol and checks.

Key limitations, in addition to the stage-specific notes above:

- The offer catalog is a single snapshot from its scrape date, not the set of offers actually available when the holdout year began; prices, margins, and campaign terms may differ from what a household could have signed.
- Two replayed years cannot represent the full distribution of weather, wind, and load. The between-scenario spread is coarse, and the paths are historical analogues rather than a probabilistic weather forecast.
- The price network forecasts the next hour only. A full-year path inherits its one-hour error process and the validation-estimated ρ, not a long-horizon price model.
- Load profiles are synthetic shapes calibrated to annual kWh; a real household's hourly consumption, and therefore its spot or hybrid bill, will differ.
- The first and last holdout hours cannot be priced from both a scenario load and a delivery-hour price, so the backtest trims to the hours every scenario and profile covers; source gaps reduce the common set further to 8,357 hours.

#### Phase 5 diagnostics and final report

[`REPORT.md`](REPORT.md) is the final write-up: the Gaussian MLE derivation, the 24-feature Finnish-grid rationale, validation selection and ablation benchmarks, holdout calibration, contract cost formulas, and the ex-ante backtest with its limitations. The Phase 5 figures are produced by three scripts that share [`scripts/_plotting.py`](scripts/_plotting.py) for the validated palette and chart styling:

- [`scripts/plot_forecast_uncertainty.py`](scripts/plot_forecast_uncertainty.py) draws `mean ± 1.96σ` for the coldest low-wind winter week and the windiest warm summer week. The weeks are selected reproducibly by `select_contrast_weeks` in [`src/fi_energy/evaluation/diagnostics.py`](src/fi_energy/evaluation/diagnostics.py), which requires complete local-calendar weeks.
- [`scripts/plot_calibration.py`](scripts/plot_calibration.py) plots nominal Gaussian confidence against empirical holdout coverage using `calibration_curve`.
- [`scripts/plot_contract_costs.py`](scripts/plot_contract_costs.py) plots expected annual cost, the 95% worst case (`expected + 1.645σ`), and the realized bill for every offer and both household profiles.
- [`scripts/compare_holdout_widths.py`](scripts/compare_holdout_widths.py) reruns the 64×32 domain candidate on the holdout, at both a matched 56-epoch budget and the pipeline’s 190-epoch budget, and writes `reports/holdout_width_comparison.json`. [`HOLDOUT_COMPARISON.md`](HOLDOUT_COMPARISON.md) is the plain-language write-up.

```bash
uv run python scripts/plot_forecast_uncertainty.py
uv run python scripts/plot_calibration.py
uv run python scripts/plot_contract_costs.py
uv run python scripts/compare_holdout_widths.py
```

Each run writes a PNG and SVG under `reports/figures/` and a JSON record under `reports/`. The holdout forecast is materially overconfident: nominal 90% intervals cover 68.1% of hours and nominal 95% intervals cover 74.0%. The winter week (30 Jan – 5 Feb 2026, −14.2 °C, 1,768 MW mean wind) covers 40.5% with MAE 12.68 c/kWh; the summer week (6–12 Aug 2026, +17.2 °C, 3,286 MW) covers 100% with MAE 1.65. The contract envelope shows spot's expected and 95% worst-case bills below every fixed alternative for both profiles, with the realized house bill landing between them. The uncertainty plot is an oracle diagnostic — it consumes realized holdout fundamentals — and is not the path used to rank offers.

The post-hoc width check does not change the selected model. At a matched 56-epoch budget, 64×32 has a slightly lower MAE (2.46 vs 2.51 c/kWh native) but worse NLL (7.97 vs 4.93), RMSE (4.09 vs 3.95), level bias, and 95% coverage (67.4% vs 74.0%). At the pipeline's 190-epoch budget it degrades further (NLL 13.63, coverage 60.2%). The holdout has now been used for a second comparison, so [`HOLDOUT_COMPARISON.md`](HOLDOUT_COMPARISON.md) labels the result descriptive rather than a new unbiased selection.

The diagnostic logic is unit-tested in [`tests/test_evaluation_diagnostics.py`](tests/test_evaluation_diagnostics.py); `uv run pytest -q` covers the full suite.


### 5. Add a new fetcher

1. For another Fingrid numeric series, subclass `FingridSeriesFetcher` and supply the dataset id, value column, schema, and local snapshot path (see `FingridNuclearFetcher`); it already implements `source_name`, `expected_schema`, `fetch`, and `fetch_from_local`. For other sources, create `src/fi_energy/datasets/<source>/<source>_fetcher.py` implementing the `DataSourceFetcher` protocol from `src/fi_energy/datasets/api.py`; reuse `src/fi_energy/datasets/utils.py` for window validation, resolution lookup, bucket averaging, and local Parquet loading.
2. Export it from the subpackage's `__init__.py` and from `src/fi_energy/datasets/__init__.py`.
3. Add an offline Parquet fixture for fetcher tests, serve scripted HTTP responses through `httpx.MockTransport` for client tests, and add a live test marked `@pytest.mark.integration` that skips when its credentials are missing (see `tests/test_fingrid_wind_fetcher.py`, `tests/test_fingrid_wind_capacity_fetcher.py`, `tests/test_fingrid_client.py`, and the `tests/test_fingrid_*_integration.py` files).