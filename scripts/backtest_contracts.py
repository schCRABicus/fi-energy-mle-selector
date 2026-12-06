#!/usr/bin/env python3
"""Rank retail offers before the year starts across risk-aversion weights.

The final model is driven only by replayed development-year inputs on the
holdout calendar, never by realised holdout weather, wind, or load. Each
scenario also rebuilds a household load profile from its own weather. Offers
are priced per scenario, combined with the law of total variance, and ranked by
``E[cost] + lambda * SD[cost]`` for the risk-aversion weights in
``--risk-aversions``. The recommendation is then compared with the bill the
offer really produced on the held-out year.
"""

from __future__ import annotations

import argparse
import csv
import json
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq

from fi_energy.contracts.costs.inputs import LOAD_KWH_COLUMN
from fi_energy.contracts.offers import load_offer_catalog
from fi_energy.datasets.alignment import TIMESTAMP_COLUMN
from fi_energy.evaluation.backtest import BacktestResult, run_backtest
from fi_energy.evaluation.scenarios import build_replay_scenarios
from fi_energy.evaluation.selection import prepare_feature_table
from fi_energy.features.ablation import FEATURE_TIER_REGISTRY
from fi_energy.profiles.load_profile import DEFAULT_PROFILES
from fi_energy.training import DEFAULT_SPLIT, HeteroscedasticModel

from _cli import ROOT, display, iso, write_json


_DEFAULT_INPUT = ROOT / "data" / "3y" / "dataset" / "hourly_dataset.parquet"
_DEFAULT_SOURCE = ROOT / "data" / "3y" / "combined" / "hourly_clean.parquet"
_DEFAULT_MODELS = ROOT / "data" / "3y" / "models"
_DEFAULT_OFFERS = ROOT / "configs" / "offers.json"
_DEFAULT_LOADS = ROOT / "data" / "3y" / "profiles" / "hourly_load_profiles.parquet"
_DEFAULT_OUTPUT = ROOT / "data" / "3y" / "evaluation" / "contract_backtest.json"
_TEMPERATURE_COLUMN = "helsinki_temperature_c"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Backtest offer rankings on replayed development-year scenarios "
            "and compare them with realised holdout costs."
        )
    )
    parser.add_argument("--input", type=Path, default=_DEFAULT_INPUT)
    parser.add_argument("--source", type=Path, default=_DEFAULT_SOURCE)
    parser.add_argument(
        "--models",
        type=Path,
        default=_DEFAULT_MODELS,
        help="Directory holding heteroscedastic_final.pt and final_model.json.",
    )
    parser.add_argument("--offers", type=Path, default=_DEFAULT_OFFERS)
    parser.add_argument("--loads", type=Path, default=_DEFAULT_LOADS)
    parser.add_argument("--output", type=Path, default=_DEFAULT_OUTPUT)
    parser.add_argument(
        "--csv",
        type=Path,
        default=None,
        help="Optional per-offer ranking CSV (default: beside the JSON).",
    )
    parser.add_argument(
        "--risk-aversions",
        default="0,0.5,1,1.645",
        help="Comma-separated risk-aversion weights (default: 0,0.5,1,1.645).",
    )
    parser.add_argument(
        "--block-months",
        type=int,
        default=12,
        help="Length of each replayed development block (default: 12).",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    input_path = args.input.expanduser().resolve()
    source_path = args.source.expanduser().resolve()
    models = args.models.expanduser().resolve()
    offers_path = args.offers.expanduser().resolve()
    loads_path = args.loads.expanduser().resolve()
    output_path = args.output.expanduser().resolve()
    csv_path = (
        args.csv.expanduser().resolve()
        if args.csv is not None
        else output_path.with_name("contract_rankings.csv")
    )
    for path in (input_path, source_path, offers_path, loads_path):
        if not path.is_file():
            raise SystemExit(f"Input not found: {path}")
    checkpoint_path = models / "heteroscedastic_final.pt"
    metadata_path = models / "final_model.json"
    for path in (checkpoint_path, metadata_path):
        if not path.is_file():
            raise SystemExit(f"Model artifact not found: {path}")

    try:
        risk_aversions = _parse_risk_aversions(args.risk_aversions)
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        model = HeteroscedasticModel.load(checkpoint_path)
        tier_key = str(metadata["tier"]["key"])
        tier = next(
            (item for item in FEATURE_TIER_REGISTRY if item.key == tier_key),
            None,
        )
        if tier is None:
            raise ValueError(f"Unknown selected tier {tier_key!r}.")
        if model.feature_columns != tier.columns:
            raise ValueError(
                "The checkpoint features do not match the metadata tier."
            )
        rho = float(metadata["error_autocorrelation"])
        catalog = load_offer_catalog(offers_path)
        development = _read_window(
            input_path,
            DEFAULT_SPLIT.development_start_utc,
            DEFAULT_SPLIT.development_end_utc,
        )
        source = pq.read_table(source_path)
        # A generated tier such as price_history needs its columns built
        # before the calendar replay can copy them onto the holdout calendar.
        development_prepared = prepare_feature_table(
            development, source, tier
        )
        predicted = pq.read_table(models / "holdout_spot_prices.parquet")
        realized_prices = pq.read_table(models / "holdout_realized_prices.parquet")
        realized_loads = _realized_loads(loads_path)
    except (OSError, KeyError, pa.ArrowException, TypeError, ValueError) as exc:
        raise SystemExit(f"Backtest setup failed: {exc}") from exc

    delivery = predicted[TIMESTAMP_COLUMN].to_pylist()
    issue = [timestamp - timedelta(hours=1) for timestamp in delivery]
    replay_columns = tuple(
        dict.fromkeys((*model.feature_columns, _TEMPERATURE_COLUMN))
    )
    try:
        scenarios = build_replay_scenarios(
            development_prepared,
            issue,
            replay_columns,
            development_start_utc=DEFAULT_SPLIT.development_start_utc,
            development_end_utc=DEFAULT_SPLIT.development_end_utc,
            block_months=args.block_months,
        )
        result = run_backtest(
            model,
            scenarios,
            catalog.offers,
            DEFAULT_PROFILES,
            realized_prices,
            realized_loads,
            risk_aversions,
            error_autocorrelation=rho,
        )
    except (pa.ArrowException, TypeError, ValueError) as exc:
        raise SystemExit(f"Backtest failed: {exc}") from exc

    checks = result.checks()
    failed = [name for name, ok in checks.items() if not ok]
    if failed:
        raise SystemExit("Backtest check(s) failed: " + ", ".join(failed))

    generated_at = datetime.now(UTC)
    payload = {
        "generated_at_utc": iso(generated_at),
        "status": "ok",
        "protocol": {
            "ex_ante": (
                "every forecast input is a development-year value replayed "
                "onto the holdout calendar; realised holdout weather, wind, "
                "load, and prices never enter a forecast"
            ),
            "calendar": (
                "month, day, hour, and UTC offset select the development row; "
                "calendar features are recomputed from the holdout timestamp"
            ),
            "prices": (
                "the frozen next-hour model predicts each scenario's delivery "
                "hour; VAT is added before costing"
            ),
            "scenario_combination": (
                "law of total variance: E = mean(E_s), "
                "Var = mean(Var_s) + mean((E_s - E)^2)"
            ),
            "ranking": "E[cost] + lambda * SD[cost]",
            "realized_scoring": (
                "realised holdout price path and published load profiles, "
                "same delivery hours as every scenario"
            ),
        },
        "model": {
            "checkpoint": str(checkpoint_path),
            "tier": tier.key,
            "feature_count": len(tier.columns),
            "hidden_sizes": metadata["selection"]["hidden_sizes"],
            "development_rows": development_prepared.num_rows,
            "error_autocorrelation": rho,
            "selection": metadata["selection"],
        },
        "risk_aversions": list(risk_aversions),
        "offers": [
            {
                "id": offer.id,
                "provider": offer.provider,
                "product_name": offer.product_name,
                "category": offer.category.value,
                "pricing_model": offer.pricing_model.value,
                "monthly_fee_eur": offer.prices.monthly_fee_eur,
                "energy_price_c_kwh": offer.prices.energy_price_c_kwh,
                "spot_margin_c_kwh": offer.prices.spot_margin_c_kwh,
            }
            for offer in catalog.offers
        ],
        "catalog": {
            "path": str(offers_path),
            "source": catalog.source.name,
            "operator": catalog.source.operator,
            "retrieved_at_utc": iso(catalog.source.retrieved_at),
            "note": (
                "The catalog is a single snapshot, not the offers available "
                "at the start of the holdout year."
            ),
        },
        "checks": checks,
        **result.to_dict(),
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    write_json(output_path, payload)
    _write_rankings(csv_path, result)
    _print_result(result, output_path, csv_path)
    return 0


def _read_window(
    path: Path,
    start_utc: datetime,
    end_utc: datetime,
) -> pa.Table:
    return pq.read_table(
        path,
        filters=[
            (TIMESTAMP_COLUMN, ">=", start_utc),
            (TIMESTAMP_COLUMN, "<", end_utc),
        ],
    )


def _realized_loads(path: Path) -> dict[str, pa.Table]:
    table = pq.read_table(path)
    loads: dict[str, pa.Table] = {}
    for profile in DEFAULT_PROFILES:
        if profile.column not in table.column_names:
            raise ValueError(
                f"Load table has no {profile.column!r} column."
            )
        loads[profile.key] = pa.table(
            {
                TIMESTAMP_COLUMN: table[TIMESTAMP_COLUMN],
                LOAD_KWH_COLUMN: table[profile.column],
            }
        )
    return loads


def _parse_risk_aversions(text: str) -> tuple[float, ...]:
    values = []
    for part in text.split(","):
        part = part.strip()
        if not part:
            continue
        value = float(part)
        if value < 0.0:
            raise ValueError("Risk-aversion weights must be non-negative.")
        values.append(value)
    if not values:
        raise ValueError("--risk-aversions must list at least one weight.")
    if len(set(values)) != len(values):
        raise ValueError("--risk-aversions must not repeat a weight.")
    return tuple(values)


def _write_rankings(path: Path, result: BacktestResult) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f"{path.name}.tmp")
    with temporary.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                "profile",
                "risk_aversion",
                "forecast_rank",
                "realized_rank",
                "offer_id",
                "expected_eur",
                "std_eur",
                "risk_score_eur",
                "realized_eur",
                "regret_eur",
            ]
        )
        for profile in result.profiles:
            for ranking in profile.rankings:
                best = ranking.best_realized.realized_eur
                for offer in ranking.ranked:
                    writer.writerow(
                        [
                            profile.profile_key,
                            f"{ranking.risk_aversion:g}",
                            offer.forecast_rank,
                            f"{offer.realized_rank:g}",
                            offer.offer_id,
                            f"{offer.expected_eur:.2f}",
                            f"{offer.std_eur:.2f}",
                            f"{offer.risk_score:.2f}",
                            f"{offer.realized_eur:.2f}",
                            f"{offer.realized_eur - best:.2f}",
                        ]
                    )
    temporary.replace(path)


def _print_result(
    result: BacktestResult,
    output_path: Path,
    csv_path: Path,
) -> None:
    print(
        f"scenarios {len(result.scenarios)} replayed development years  "
        f"delivery hours {result.hours:,}  "
        f"rho {result.error_autocorrelation:.4f}"
    )
    for scenario in result.scenarios:
        print(
            f"  {scenario.key:<18} {scenario.label:<18} "
            f"{scenario.rows:,} rows"
        )
    for profile in result.profiles:
        print(
            f"{profile.profile_key}  {profile.annual_kwh:,.0f} kWh/yr  "
            f"{profile.hours:,} hours"
        )
        print(
            "  lambda  recommended                    expected   sd  "
            "realized  best realized  regret   rho_s"
        )
        for ranking in profile.rankings:
            recommendation = ranking.recommended
            best = ranking.best_realized
            print(
                f"  {ranking.risk_aversion:>6g}  "
                f"{recommendation.offer_id:<30} "
                f"{recommendation.expected_eur:>8.0f} "
                f"{recommendation.std_eur:>4.0f} "
                f"{recommendation.realized_eur:>9.0f} "
                f"{best.offer_id:>13} "
                f"{best.realized_eur:>9.0f} "
                f"{ranking.regret_eur:>7.0f} "
                f"{ranking.spearman:>7.3f}",
                flush=True,
            )
    print(f"wrote     {display(output_path)}")
    print(f"          {display(csv_path)}", flush=True)


if __name__ == "__main__":
    raise SystemExit(main())
