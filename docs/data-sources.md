# Data sources and Phase 1 ingestion

Phase 1 pulls three years of Finnish grid, weather, and spot-price data onto one
UTC hourly index. Each source has a fetcher under
[`src/fi_energy/datasets/`](../src/fi_energy/datasets/); the shared contracts live
in `api.py` (fetch request and protocol), `http_client.py` (retries), and
`utils.py` (window validation, resampling, local Parquet loading). Alignment and
gap filling are in `alignment.py`.

| Source | Data | Fetcher |
| --- | --- | --- |
| Fingrid Open Data | Wind generation and capacity, consumption, nuclear, hydro, cross-border flows to SE1/SE3/EE | `Fingrid*Fetcher` |
| FMI Open Data | Hourly temperature, wind speed, and radiation for Helsinki, Vaasa, and Oulu | `FmiWeatherFetcher` |
| Energy-Charts | Nord Pool FI day-ahead spot prices | `NordPoolSpotFetcher` |
| sahkonhinta.fi | Retail contract offers (Phase 4) | `scripts/digitize_offers.py` |

## Fingrid grid series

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

## FMI weather (Helsinki, Vaasa, Oulu)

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
- Long downloads show a status tracker with one progress bar per stage (`weather`, `radiation`) on stderr: chunk count, percent, elapsed time, ETA, and observations so far. It is enabled automatically on an interactive terminal; pass `show_progress=True` to force it in logs or `show_progress=False` to silence it. [`scripts/fetch_all.py`](../scripts/fetch_all.py) enables progress bars only in sequential mode (`--jobs 1`), because parallel bars would interleave.
- Missing observations become null values in the output table.
- `fetch_from_local` reads `src/fi_energy/datasets/fmi/data/<city>_sample.parquet` and falls back to the remote API when that snapshot is missing. Override it with `local_path="path/to/snapshot.parquet"` or disable it with `local_path=None`.

## Nord Pool FI spot prices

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

## Full Phase 1 pull

[`scripts/fetch_all.py`](../scripts/fetch_all.py) fetches every series over one shared UTC hourly window (three years ending at the current complete hour by default), verifies that each table sits on the same hourly grid, and saves each run under `data/<window>/`:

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

The script exits immediately if `FINGRID_API_KEY` is missing. Individual source failures are recorded and the run continues; a partial run exits with status 1, writes `manifest.json` with the `failures` list, and skips the combined/cleaned tables. Every source table is checked for exact UTC hourly timestamps, duplicate timestamps, and rows outside the window. `combined/hourly.parquet` contains every hour in the window; missing observations become nulls for that source's columns, and FMI columns are prefixed by city (`helsinki_temperature_c`, etc.). [`src/fi_energy/datasets/alignment.py`](../src/fi_energy/datasets/alignment.py) provides the reusable `trailing_window`, `hourly_index`, `validate_hourly_table`, `align_hourly`, `interpolate_short_gaps`, and `drop_incomplete_boundary_rows` helpers.

The FMI leg is slower because FMI caps radiation requests at seven days; a 3-year city takes about five minutes (measured 5.2 minutes for Helsinki over 2022–2024), so with several workers the total run is roughly bounded by the slowest FMI city rather than the sum of all series. Fingrid series are fetched one at a time so the free-tier rate limit is not exceeded; a higher-tier key can raise `GROUP_LIMITS["fingrid"]` in the script. The spot leg is a single request and finishes in seconds.

## Refreshing an existing window

[`scripts/refresh_data.py`](../scripts/refresh_data.py) appends only the hours after the last cleaned row instead of re-pulling the whole window. It fetches the same twelve sources for `[last_cleaned_hour + 1h, current UTC hour)`, overwrites any existing source rows from that cutoff onward, rebuilds `combined/hourly.parquet` and `combined/hourly_clean.parquet`, and rewrites `manifest.json` with the new window and refresh metadata.

```bash
uv run python scripts/refresh_data.py                       # append everything since the last cleaned hour
uv run python scripts/refresh_data.py --start 2026-11-21T19:00:00Z --end 2026-11-28T13:00:00Z
```

The refresh must refetch a little earlier than the old tail: a source outage can make the cleaned table end earlier than the raw data, and `drop_incomplete_boundary_rows` trims that boundary. In the 2026-11-28 refresh the raw sources already covered 2026-11-26 04:00, but the cleaned table stopped at 2026-11-21 18:00 because Helsinki Kaisaniemi's wind sensor went silent at 2026-11-21 19:00. The script detected the null wind speeds and filled those hours from FMI station Harmaja (100969), the nearest Helsinki station with a complete record; only gaps are filled and the count (`helsinki_wind_fallback_values`) is recorded in the manifest. Existing values are never overwritten. The resulting cleaned table runs from 2023-11-26 05:00 to 2026-11-28 11:00 UTC.
