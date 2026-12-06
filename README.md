# Finnish Retail Electricity Contract Selector via Probabilistic Deep Learning (MLE)

A probabilistic deep learning framework that forecasts hourly Finnish electricity spot-price distributions and recommends retail electricity contracts (Fixed, 100% Wind Fixed, Spot, 100% Wind Spot, and Hybrid/*Kulutusvaikutus*) under user-defined risk preferences.

A heteroscedastic MLP predicts both the conditional mean $\mu_\theta(x_t)$ and variance $\sigma_\theta^2(x_t)$ of the Nord Pool FI spot price and is trained by Gaussian negative log-likelihood. The configuration is selected on twelve chronological walk-forward validation folds and frozen before any holdout evaluation; the following 12-month holdout is the out-of-time test set. Contract recommendations are made before the year starts by replaying development-year weather and load scenarios; realised holdout weather is never an input. Because the holdout has since been consulted for later model comparisons, its results are reported as post-hoc confirmations rather than a single unbiased final exam.

## Headline results

| Result | Value |
| --- | --- |
| Selected configuration | `price_history` features (34), 128×64 MLP |
| Validation (12 folds) | mean Gaussian NLL 0.206; RMSE 1.539 c/kWh |
| Holdout (8,604 hours) | NLL 0.393; RMSE 1.425 c/kWh; MAE 0.828 c/kWh |
| Holdout calibration | nominal 90% intervals cover 89.5%; nominal 95% cover 93.4% |
| Apartment, 2,500 kWh/yr | spot recommended; expected €221/yr; realised €267/yr; regret €0; Spearman ρ 1.000 |
| Detached house, 18,000 kWh/yr | spot recommended; expected €1,353/yr; realised €1,833/yr; regret €51/yr; Spearman ρ 0.881–0.952 |

*Expected* is the forecast annual bill from the two replayed development-year scenarios; *realised* is the actual bill the same offer produces on the holdout price path. *Regret* is the realised bill minus the cheapest realised offer, so zero regret means the recommendation turned out to be the cheapest option. *Spearman ρ* is the rank correlation between the forecast and realised orderings of the eight offers (1.0 = identical order). See the [evaluation guide](docs/evaluation.md#forecast-vs-actual-contract-backtest) for the full table and definitions.

The promoted model's holdout calibration is close to nominal and it tracks the holdout price level far better than the earlier `domain` 32×16 baseline, which underpriced the year and covered only 74% at the 95% level. Spot is the recommendation for both profiles because every fixed offer had a higher forecast bill; the house still costs €51/yr more than the cheapest fixed offer after the fact. See [REPORT.md](REPORT.md) §12 for the promotion and its post-hoc confirmation, and [HOLDOUT_COMPARISON.md](HOLDOUT_COMPARISON.md) for the earlier, now-historical 32×16 vs 64×32 domain comparison.

## Model in one equation

For each hour $t$, features $x_t$ are observed and the target $y_t$ is the spot price one hour later:

$$y_t \mid x_t \sim \mathcal{N}\big(\mu_\theta(x_t),\, \sigma_\theta^2(x_t)\big)$$

$$\mathcal{L}_{\text{NLL}}(\theta) = \frac{1}{N} \sum_{t=1}^{N} \left( \frac{\big(y_t - \mu_\theta(x_t)\big)^2}{2\sigma_\theta^2(x_t)} + \frac{1}{2}\ln \sigma_\theta^2(x_t) \right)$$

The derivation, target standardisation, and AR(1) error model are in [REPORT.md](REPORT.md) §3.

## Quickstart

Requires [`uv`](https://docs.astral.sh/uv/) and, for live data, a free [Fingrid Open Data](https://data.fingrid.fi) API key. FMI Open Data and Energy-Charts need no credentials.

```bash
git clone <repo-url>
cd fi-energy-mle-selector
uv sync

printf 'FINGRID_API_KEY=your-api-key\n' > .env

uv run python scripts/fetch_all.py
uv run python scripts/build_features.py
uv run python scripts/build_dataset.py
uv run python scripts/build_splits.py
uv run python scripts/build_load_profiles.py
uv run python scripts/select_model.py --tiers price_history \
  --widths "32,16;64,32;128,64" \
  --output data/3y/models/model_selection_price_history.json
cp data/3y/models/model_selection_price_history.json data/3y/models/model_selection.json
uv run python scripts/train_final_model.py
uv run python scripts/backtest_contracts.py
```

The pipeline writes generated data under `data/3y/`, model artifacts under `data/3y/models/`, and evaluation records under `data/3y/evaluation/`. The offer catalog in `configs/offers.json` is committed, so the contract backtest needs no network access. Committed 1-day source snapshots let the unit tests run offline.

Optional Phase 5 diagnostics and the post-hoc width comparison:

```bash
uv run python scripts/plot_forecast_uncertainty.py
uv run python scripts/plot_calibration.py
uv run python scripts/plot_contract_costs.py
uv run python scripts/compare_holdout_widths.py
```

See [CONTRIBUTING.md](CONTRIBUTING.md) for test commands and development setup.

## How it works

1. **Ingest** — pull Fingrid grid data, FMI weather, and Nord Pool spot prices onto one UTC hourly index, fill short gaps, and record every correction in a manifest. [Data sources](docs/data-sources.md)
2. **Engineer** — derive 24 features (wind ratios, thermal demand, calendar encodings, and raw fundamentals) and build the next-hour target with leakage checks. [Features](docs/features.md)
3. **Model** — train a deterministic baseline and a heteroscedastic MLP that predicts mean and variance by Gaussian NLL. [Modeling](docs/modeling.md)
4. **Select and freeze** — score candidate tiers and widths on twelve walk-forward validation folds, freeze the winner, then evaluate the holdout; later model comparisons are reported as post-hoc confirmations.
5. **Backtest** — replay development-year weather and load on the holdout calendar, price every offer including Finnish VAT and AR(1) hourly error correlation, and rank by `E[cost] + λ · SD[cost]`. [Evaluation](docs/evaluation.md)

## Data sources

- **Grid:** Fingrid Open Data — wind generation and capacity, consumption, nuclear, hydro, and flows to SE1/SE3/EE.
- **Weather:** FMI Open Data — hourly temperature, wind speed, and radiation for Helsinki, Vaasa, and Oulu.
- **Prices:** Energy-Charts (ENTSO-E / Nord Pool mirror) — FI day-ahead spot prices in `c/kWh`.
- **Offers:** sahkonhinta.fi consumer API — eight retail offers digitized into `configs/offers.json`.

## Documentation

| Document | Contents |
| --- | --- |
| [REPORT.md](REPORT.md) | Scientific write-up: MLE derivation, feature rationale, benchmarks, holdout diagnostics, backtest, limitations |
| [HOLDOUT_COMPARISON.md](HOLDOUT_COMPARISON.md) | Historical plain-language 32×16 vs 64×32 domain-tier holdout comparison |
| [docs/data-sources.md](docs/data-sources.md) | Fetchers, snapshots, full pull, incremental refresh |
| [docs/features.md](docs/features.md) | Feature catalog, dataset, chronological split, load profiles |
| [docs/modeling.md](docs/modeling.md) | Networks, ablation, model selection, final fit |
| [docs/evaluation.md](docs/evaluation.md) | Offers, VAT, cost calculators, forecast-vs-actual backtest, diagnostics |
| [CONTRIBUTING.md](CONTRIBUTING.md) | Local setup, tests, adding a data source |
| [TODO.md](TODO.md) | Phase-by-phase implementation record |

## Project layout

```text
├── src/fi_energy/   # installable package: datasets, features, training, profiles, contracts, evaluation
├── scripts/         # reproducible pipelines and Phase 5 plots
├── configs/         # retail offer catalog
├── data/            # generated datasets, features, and model artifacts (git-ignored)
├── reports/         # Phase 5 figures and diagnostic JSON records
├── tests/           # offline unit tests and live API integration tests
├── docs/            # detailed pipeline guides
├── REPORT.md        # scientific write-up
├── HOLDOUT_COMPARISON.md
├── CONTRIBUTING.md
├── README.md
└── TODO.md
```

## Limitations

- **Tail calibration is still imperfect.** The promoted model covers 93.4% at the nominal 95% level, but Gaussian tails still understate the most extreme winter hours; the earlier `domain` model covered only 74% and is retained as the failure case.
- **One holdout year.** The holdout has been read for several post-hoc comparisons, so holdout results are descriptive rather than a single unbiased test. Selection margins can also be smaller than the fold-to-fold standard deviation, and the best epoch is unstable across folds.
- **No seed averaging.** Ensembling or averaging across seeds is the most obvious stability improvement and is not implemented.
- **The contract backtest uses two replayed development years**, not a probabilistic weather forecast; the between-scenario spread is coarse.
- **The offer catalog is a single snapshot**, and load profiles are synthetic shapes calibrated to annual kWh.
- **The width comparison and price-history confirmation are post-hoc** — the holdout had already been read for the initial selected model.

Full caveats are in [REPORT.md](REPORT.md) §10.
