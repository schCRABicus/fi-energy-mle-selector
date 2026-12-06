#!/usr/bin/env python3
"""Compare the price-history feature tier on the validation folds only.

The run is deliberately confined to the twenty-four-month development window:
the holdout is never read. ``domain`` (the current 24 features) and
``price_history`` (those 24 plus past-only spot-price lags and rolling
moments) are trained on the same twelve expanding-window folds and scored on
the same complete-case rows. A previous-hour persistence baseline is scored
on the same validation rows with a constant Gaussian variance fitted on each
fold's training residuals.

The output is a JSON report, not a new frozen model. A tier that wins here can
be promoted through ``select_model.py`` and read the holdout once, afterwards.
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq

from fi_energy.datasets.alignment import TIMESTAMP_COLUMN
from fi_energy.evaluation.selection import (
    OptionScore,
    prepare_common_table,
    score_option,
    select_best,
)
from fi_energy.features.ablation import (
    FEATURE_TIER_REGISTRY,
    PRICE_HISTORY_TIER,
    FeatureTier,
)
from fi_energy.features.dataset import (
    SOURCE_TARGET_COLUMN,
    TARGET_COLUMN,
)
from fi_energy.training import (
    DEFAULT_SPLIT,
    MLPConfig,
    build_folds,
    fold_tables,
)

from _cli import ROOT, display, iso, write_json


_DEFAULT_INPUT = ROOT / "data" / "3y" / "dataset" / "hourly_dataset.parquet"
_DEFAULT_SOURCE = ROOT / "data" / "3y" / "combined" / "hourly_clean.parquet"
_DEFAULT_SELECTION = ROOT / "data" / "3y" / "models" / "model_selection.json"
_DEFAULT_OUTPUT = ROOT / "data" / "3y" / "models" / "price_history_evaluation.json"

_DOMAIN_TIER = next(
    tier for tier in FEATURE_TIER_REGISTRY if tier.key == "domain"
)
_EXPANDED_TIER = next(
    tier for tier in FEATURE_TIER_REGISTRY if tier.key == "expanded"
)
_PERSISTENCE_COLUMN = "spot_price_lag_0h"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Compare the domain and price-history feature tiers on the "
            "walk-forward validation folds. The holdout is never read."
        )
    )
    parser.add_argument("--input", type=Path, default=_DEFAULT_INPUT)
    parser.add_argument("--source", type=Path, default=_DEFAULT_SOURCE)
    parser.add_argument("--selection", type=Path, default=_DEFAULT_SELECTION)
    parser.add_argument("--output", type=Path, default=_DEFAULT_OUTPUT)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    input_path = args.input.expanduser().resolve()
    source_path = args.source.expanduser().resolve()
    selection_path = args.selection.expanduser().resolve()
    output_path = args.output.expanduser().resolve()
    for path in (input_path, source_path, selection_path):
        if not path.is_file():
            raise SystemExit(f"Input not found: {path}")

    try:
        config = _load_selected_config(selection_path)
        development = _read_development(input_path)
        source = pq.read_table(source_path)
        # Include the expanded tier in the common-row filter so the domain
        # score is comparable with the frozen selection run, which used the
        # expanded tier's complete cases.
        common = prepare_common_table(
            development, source, (_EXPANDED_TIER, PRICE_HISTORY_TIER)
        )
        tiers = (_DOMAIN_TIER, PRICE_HISTORY_TIER)
        for tier in tiers:
            missing = [
                name for name in tier.columns if name not in common.column_names
            ]
            if missing:
                raise ValueError(
                    f"Tier {tier.key!r} is missing: " + ", ".join(missing)
                )
    except (OSError, pa.ArrowException, KeyError, TypeError, ValueError) as exc:
        raise SystemExit(f"Price-history evaluation setup failed: {exc}") from exc

    generated_at = datetime.now(UTC)
    _print_header(input_path, source_path, common, config, tiers)

    options: list[OptionScore] = []
    for tier in tiers:
        score = score_option(
            common, tier, config.hidden_sizes, config
        )
        options.append(score)
        _print_score(score)

    persistence = _persistence_scores(common)
    _print_persistence(persistence)
    selected = select_best(options)

    checks = _checks(options, common, persistence)
    failed = [name for name, ok in checks.items() if not ok]
    if failed:
        raise SystemExit("Price-history check(s) failed: " + ", ".join(failed))

    payload = {
        "generated_at_utc": iso(generated_at),
        "status": "ok",
        "holdout_read": False,
        "protocol": {
            "window": (
                "the twenty-four-month development window only; the holdout "
                "is not read"
            ),
            "folds": (
                "twelve expanding-window monthly walk-forward folds; every "
                "candidate trains on the same prefix and validates on the "
                "same month"
            ),
            "common_rows": (
                "domain and price-history models use the same complete-case "
                "rows; the filter also includes the expanded tier's columns "
                "so the domain score matches the frozen selection sample"
            ),
            "price_features": (
                "past-only spot prices: current hour, 1h/2h/24h/168h lags, "
                "1h change, and 24h/168h rolling mean and standard deviation"
            ),
            "persistence": (
                "previous-hour price predicts the next-hour target; its "
                "Gaussian standard deviation is fitted on the fold's training "
                "residuals"
            ),
        },
        "config": config.to_dict(),
        "common_rows": {
            "rows": common.num_rows,
            "first_utc": iso(common[TIMESTAMP_COLUMN][0].as_py()),
            "last_utc": iso(common[TIMESTAMP_COLUMN][-1].as_py()),
        },
        "tiers": [score.to_dict() for score in options],
        "persistence": persistence,
        "selection": {
            "metric": "lowest mean validation Gaussian NLL",
            "selected": selected.tier_key,
            "options": [score.tier_key for score in options],
        },
        "comparison": _comparison(options, persistence),
        "checks": checks,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    write_json(output_path, payload)
    _print_summary(options, persistence, output_path)
    return 0


def _read_development(path: Path) -> pa.Table:
    spec = DEFAULT_SPLIT
    return pq.read_table(
        path,
        filters=[
            (TIMESTAMP_COLUMN, ">=", spec.development_start_utc),
            (TIMESTAMP_COLUMN, "<", spec.development_end_utc),
        ],
    )


def _load_selected_config(path: Path) -> MLPConfig:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError("Selection JSON must be an object.")
    if payload.get("status") != "ok":
        raise ValueError("Selection run did not finish successfully.")
    if payload.get("holdout_read") is not False:
        raise ValueError(
            "Selection JSON must record that the holdout was not read."
        )
    selected = payload["selected"]
    base = selected["config"]
    return MLPConfig(
        **{
            **base,
            "hidden_sizes": tuple(selected["hidden_sizes"]),
        }
    )


def _persistence_scores(table: pa.Table) -> dict[str, Any]:
    folds = []
    for fold in build_folds(DEFAULT_SPLIT):
        training, validation = fold_tables(
            table, fold.index, DEFAULT_SPLIT
        )
        training_prediction = _values(training[_PERSISTENCE_COLUMN])
        training_target = _values(training[TARGET_COLUMN])
        training_residuals = [
            target - prediction
            for prediction, target in zip(
                training_prediction, training_target, strict=True
            )
        ]
        variance = statistics.fmean(
            residual * residual for residual in training_residuals
        )
        if variance <= 0.0:
            raise ValueError(
                f"Fold {fold.index} has zero persistence variance."
            )
        prediction = _values(validation[_PERSISTENCE_COLUMN])
        target = _values(validation[TARGET_COLUMN])
        residuals = [
            actual - forecast
            for forecast, actual in zip(prediction, target, strict=True)
        ]
        rows = len(residuals)
        folds.append(
            {
                "fold": fold.index,
                "rows": rows,
                "training_variance": variance,
                "nll": statistics.fmean(
                    0.5 * (residual**2 / variance + math.log(variance))
                    for residual in residuals
                ),
                "rmse": math.sqrt(
                    statistics.fmean(residual**2 for residual in residuals)
                ),
                "mae": statistics.fmean(abs(residual) for residual in residuals),
            }
        )
    return {
        "label": "previous-hour price, constant Gaussian variance",
        "column": _PERSISTENCE_COLUMN,
        "folds": folds,
        "summary": _summary(folds),
    }


def _summary(folds: list[dict[str, Any]]) -> dict[str, float | int]:
    rows = [fold["rows"] for fold in folds]

    def mean(name: str) -> float:
        return statistics.fmean(float(fold[name]) for fold in folds)

    return {
        "folds": len(folds),
        "validation_rows": sum(rows),
        "nll_mean": mean("nll"),
        "rmse_mean": mean("rmse"),
        "mae_mean": mean("mae"),
        "weighted_nll": _weighted_mean(
            [float(fold["nll"]) for fold in folds], rows
        ),
        "weighted_rmse": math.sqrt(
            _weighted_mean(
                [float(fold["rmse"]) ** 2 for fold in folds], rows
            )
        ),
    }


def _comparison(
    options: list[OptionScore],
    persistence: dict[str, Any],
) -> dict[str, Any]:
    by_tier = {score.tier_key: score for score in options}
    domain = by_tier["domain"]
    price = by_tier["price_history"]
    persistence_summary = persistence["summary"]
    return {
        "price_minus_domain": {
            "nll": price.mean_nll - domain.mean_nll,
            "rmse": price.mean_rmse - domain.mean_rmse,
            "mae": price.mean_mae - domain.mean_mae,
        },
        "domain_minus_persistence": {
            "nll": domain.mean_nll - persistence_summary["nll_mean"],
            "rmse": domain.mean_rmse - persistence_summary["rmse_mean"],
            "mae": domain.mean_mae - persistence_summary["mae_mean"],
        },
        "price_minus_persistence": {
            "nll": price.mean_nll - persistence_summary["nll_mean"],
            "rmse": price.mean_rmse - persistence_summary["rmse_mean"],
            "mae": price.mean_mae - persistence_summary["mae_mean"],
        },
    }


def _checks(
    options: list[OptionScore],
    common: pa.Table,
    persistence: dict[str, Any],
) -> dict[str, bool]:
    fold_indices = tuple(fold.index for fold in build_folds(DEFAULT_SPLIT))
    return {
        "both_tiers_scored": len(options) == 2,
        "every_fold_scored": all(
            tuple(fold.fold for fold in score.folds) == fold_indices
            for score in options
        ),
        "common_rows_are_shared": common.num_rows > 0,
        "metrics_are_finite": all(
            math.isfinite(fold.nll)
            and math.isfinite(fold.rmse)
            and math.isfinite(fold.mae)
            for score in options
            for fold in score.folds
        )
        and all(
            math.isfinite(fold["nll"])
            and math.isfinite(fold["rmse"])
            and math.isfinite(fold["mae"])
            for fold in persistence["folds"]
        ),
        "price_tier_excludes_targets": (
            TARGET_COLUMN not in PRICE_HISTORY_TIER.columns
            and SOURCE_TARGET_COLUMN not in PRICE_HISTORY_TIER.columns
        ),
        "persistence_uses_a_past_price": _PERSISTENCE_COLUMN
        in PRICE_HISTORY_TIER.columns,
    }


def _values(column: pa.ChunkedArray | pa.Array) -> list[float]:
    values = column.to_pylist()
    if any(value is None for value in values):
        raise ValueError("Validation rows must be complete cases.")
    return [float(value) for value in values]


def _weighted_mean(values: list[float], weights: list[int]) -> float:
    return sum(
        value * weight
        for value, weight in zip(values, weights, strict=True)
    ) / sum(weights)


def _print_header(
    input_path: Path,
    source_path: Path,
    common: pa.Table,
    config: MLPConfig,
    tiers: tuple[FeatureTier, ...],
) -> None:
    print(f"dataset   {display(input_path)}  development only, holdout unread")
    print(f"lags from {display(source_path)}")
    print(
        f"rows      {common.num_rows:,} common complete cases  "
        f"{len(build_folds(DEFAULT_SPLIT))} folds"
    )
    print(
        f"config    hidden {config.hidden_sizes}  lr {config.learning_rate:g}  "
        f"batch {config.batch_size}  epochs {config.max_epochs}  "
        f"patience {config.patience}  weight decay {config.weight_decay:g}  "
        f"dropout {config.dropout:g}"
    )
    print(
        "tiers     "
        + "  ".join(f"{tier.key}={len(tier.columns)}" for tier in tiers),
        flush=True,
    )


def _print_score(score: OptionScore) -> None:
    print(
        f"  {score.label:<20} "
        + " ".join(f"{fold.nll:6.3f}" for fold in score.folds)
        + f"   mean NLL {score.mean_nll:7.4f} +/- {score.nll_std:.4f}  "
        f"RMSE {score.mean_rmse:6.3f}  MAE {score.mean_mae:6.3f}",
        flush=True,
    )


def _print_persistence(persistence: dict[str, Any]) -> None:
    summary = persistence["summary"]
    print(
        f"  {persistence['label']:<46} "
        f"mean NLL {summary['nll_mean']:7.4f}  "
        f"RMSE {summary['rmse_mean']:6.3f}  "
        f"MAE {summary['mae_mean']:6.3f}",
        flush=True,
    )


def _print_summary(
    options: list[OptionScore],
    persistence: dict[str, Any],
    output_path: Path,
) -> None:
    by_tier = {score.tier_key: score for score in options}
    domain = by_tier["domain"]
    price = by_tier["price_history"]
    persistence_summary = persistence["summary"]
    print(
        f"delta     price_history - domain: "
        f"NLL {price.mean_nll - domain.mean_nll:+.4f}  "
        f"RMSE {price.mean_rmse - domain.mean_rmse:+.4f}  "
        f"MAE {price.mean_mae - domain.mean_mae:+.4f}"
    )
    print(
        f"          domain - persistence: "
        f"NLL {domain.mean_nll - persistence_summary['nll_mean']:+.4f}  "
        f"RMSE {domain.mean_rmse - persistence_summary['rmse_mean']:+.4f}  "
        f"MAE {domain.mean_mae - persistence_summary['mae_mean']:+.4f}"
    )
    print(f"wrote     {display(output_path)}", flush=True)


if __name__ == "__main__":
    raise SystemExit(main())
