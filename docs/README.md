# Documentation

Start with the [root README](../README.md) for the overview and quickstart. The
guides below go deeper by pipeline phase.

## Guides

| Guide | What it covers |
| --- | --- |
| [Data sources and Phase 1](data-sources.md) | Fingrid, FMI, and Energy-Charts fetchers; bundled snapshots; the full pull; incremental refresh |
| [Features, dataset, splits, and load profiles](features.md) | The 24-feature catalog, complete-case dataset, chronological walk-forward split, and household load profiles |
| [Modeling](modeling.md) | Baseline and heteroscedastic networks, the three-tier ablation, validation-only selection, and the final fit |
| [Evaluation](evaluation.md) | Retail offer catalog, VAT, annual cost calculators, forecast-vs-actual contract backtest, and Phase 5 diagnostics |

## Results and project records

- [`REPORT.md`](../REPORT.md) — the scientific write-up: MLE derivation, features, benchmarks, backtest, and limitations.
- [`HOLDOUT_COMPARISON.md`](../HOLDOUT_COMPARISON.md) — historical plain-language 32×16 vs 64×32 domain-tier holdout comparison.
- [`TODO.md`](../TODO.md) — phase-by-phase implementation record.
- [`CONTRIBUTING.md`](../CONTRIBUTING.md) — development setup, tests, and how to add a data source.

## Repository layout

```text
├── src/
│   └── fi_energy/    # Installable package, imported as `fi_energy` (editable via `uv sync`)
│       ├── datasets/ # Data-source adapters: shared contract + per-source fetchers
│       │   ├── api.py        # FetchRequest and DataSourceFetcher protocol
│       │   ├── http_client.py # HTTP client with retries (httpx + tenacity)
│       │   ├── utils.py      # Window validation, resampling, local Parquet loading
│       │   ├── alignment.py  # UTC hourly validation, outer-join, gap filling
│       │   ├── fingrid/      # Fingrid client, shared series fetcher, per-dataset fetchers
│       │   │   └── data/     # Committed 1-day Parquet snapshots for offline runs
│       │   ├── fmi/          # FMI WFS client and city weather fetcher
│       │   │   └── data/     # Committed 1-day Parquet snapshots for offline runs
│       │   └── energy_charts/ # Energy-Charts client and Nord Pool spot-price fetcher
│       │       └── data/     # Committed 1-day Parquet snapshots for offline runs
│       ├── features/         # Phase 2 feature engineering (shared specs, computations, catalog, tiers, 24-feature dataset)
│       ├── training/         # Phase 3 splits, scaling, baseline and heteroscedastic networks
│       ├── profiles/         # Standard Finnish household hourly load profiles
│       ├── contracts/        # Offer domain model, sahkonhinta.fi adapter, annual cost calculators
│       └── evaluation/       # Validation-only selection, scenario replay, forecast-vs-actual backtest, risk-aware ranking
├── tests/            # Offline unit tests and live API integration tests
├── scripts/          # Reproducible pipelines (data, features, training, model selection, final fit, backtest); shared CLI helpers in `_cli.py`
├── configs/          # Retail offer catalog
├── data/             # Hourly datasets, feature tables, and manifests (git-ignored)
├── reports/          # Phase 5 figures, diagnostic JSON records, and width-comparison output
├── docs/             # Detailed pipeline guides (this directory)
├── pyproject.toml    # Project metadata, dependencies, packaging, pytest configuration
├── uv.lock           # Locked dependency versions
├── REPORT.md         # Final report: MLE derivation, features, benchmarks, backtest
├── HOLDOUT_COMPARISON.md  # Historical 32×16 vs 64×32 domain-tier holdout comparison
├── CONTRIBUTING.md   # Local setup, tests, and contributor guide
├── README.md
└── TODO.md           # Project roadmap and implementation checklist
```
