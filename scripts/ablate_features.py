#!/usr/bin/env python3
"""Run the three-tier feature ablation on the holdout test year.

The same heteroscedastic network and training recipe are applied to three
nested feature sets:

1. ``basic``: six direct supply, demand, weather, and calendar signals.
2. ``domain``: the 24-feature Phase 2 dataset.
3. ``expanded``: the 24 domain features plus lagged raw fundamentals and
   squared terms, i.e. uncurated features intended to overfit.

Models are selected on the twelve walk-forward validation months. The final
model in every tier is trained through the penultimate development month and
early-stopped on the last validation month, so the holdout year is read only
once, after every tier has been fitted and scored on validation.
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from fi_energy.datasets.alignment import TIMESTAMP_COLUMN
from fi_energy.features import (
    BASIC_FEATURE_COLUMNS,
    EXPANDED_LAG_HOURS,
    FEATURE_TIERS,
    TARGET_COLUMN,
    FeatureTier,
    augment_with_expanded_features,
    complete_cases,
)
from fi_energy.training import (
    DEFAULT_DROPOUT,
    DEFAULT_SPLIT,
    DEFAULT_WEIGHT_DECAY,
    HeteroscedasticModel,
    MLPConfig,
    build_folds,
    fold_tables,
    holdout_table,
)

ROOT = Path(__file__).resolve().parents[1]

_DEFAULT_INPUT = ROOT / "data" / "3y" / "dataset" / "hourly_dataset.parquet"
_DEFAULT_SOURCE = (
    ROOT / "data" / "3y" / "combined" / "hourly_clean.parquet"
)
_DEFAULT_OUTPUT = ROOT / "data" / "3y" / "models" / "feature_ablation.json"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Fit the heteroscedastic price network on three feature tiers, "
            "select on the walk-forward validation folds, and compare "
            "Gaussian NLL and RMSE on the held-out test year."
        )
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=_DEFAULT_INPUT,
        help=(
            "24-feature dataset Parquet "
            f"(default: {_display(_DEFAULT_INPUT)})."
        ),
    )
    parser.add_argument(
        "--source",
        type=Path,
        default=_DEFAULT_SOURCE,
        help=(
            "Aligned hourly source with the raw fundamentals used for lags "
            f"(default: {_display(_DEFAULT_SOURCE)})."
        ),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=_DEFAULT_OUTPUT,
        help=f"Ablation JSON (default: {_display(_DEFAULT_OUTPUT)}).",
    )
    parser.add_argument(
        "--folds",
        default="all",
        help='Folds to run: "all", "1,2,3", or "2-4" (default: all).',
    )
    parser.add_argument(
        "--hidden",
        default="64,32",
        help="Comma-separated hidden layer widths (default: 64,32).",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=200,
        help="Maximum epochs (default: 200).",
    )
    parser.add_argument(
        "--patience",
        type=int,
        default=25,
        help=(
            "Epochs without validation improvement before stopping "
            "(default: 25)."
        ),
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=256,
        help="Mini-batch size (default: 256).",
    )
    parser.add_argument(
        "--learning-rate",
        type=float,
        default=1e-3,
        help="Adam learning rate (default: 0.001).",
    )
    parser.add_argument(
        "--min-delta",
        type=float,
        default=1e-5,
        help="Minimum validation-loss improvement (default: 0.00001).",
    )
    parser.add_argument(
        "--weight-decay",
        type=float,
        default=DEFAULT_WEIGHT_DECAY,
        help=f"Adam weight decay (default: {DEFAULT_WEIGHT_DECAY:g}).",
    )
    parser.add_argument(
        "--dropout",
        type=float,
        default=DEFAULT_DROPOUT,
        help=(
            "Hidden-layer dropout probability "
            f"(default: {DEFAULT_DROPOUT:g})."
        ),
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Base seed; fold k uses seed + k (default: 42).",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    input_path = args.input.expanduser().resolve()
    source_path = args.source.expanduser().resolve()
    output_path = args.output.expanduser().resolve()
    for path in (input_path, source_path):
        if not path.is_file():
            raise SystemExit(f"Input table not found: {path}")

    try:
        dataset = pq.read_table(input_path)
        source = pq.read_table(source_path)
        config = MLPConfig(
            hidden_sizes=_parse_hidden(args.hidden),
            learning_rate=args.learning_rate,
            batch_size=args.batch_size,
            max_epochs=args.epochs,
            patience=args.patience,
            min_delta=args.min_delta,
            weight_decay=args.weight_decay,
            dropout=args.dropout,
            seed=args.seed,
        )
        folds = build_folds(DEFAULT_SPLIT)
        selected = _parse_folds(args.folds, len(folds))
        tiers = FEATURE_TIERS
        augmented = augment_with_expanded_features(dataset, source)
        common = complete_cases(augmented, tiers[-1].columns)
    except (OSError, pa.ArrowException, TypeError, ValueError) as exc:
        raise SystemExit(f"Feature ablation setup failed: {exc}") from exc

    _validate_tiers(augmented, tiers)
    if common.num_rows == 0:
        raise SystemExit("The common complete-case table has no rows.")

    generated_at = datetime.now(UTC)
    _print_header(input_path, source_path, common, config, selected, tiers)

    records: list[dict[str, Any]] = []
    final_models: dict[str, HeteroscedasticModel] = {}
    for tier in tiers:
        tier_records, final_model = _run_tier(
            common,
            tier,
            folds,
            selected,
            config,
        )
        records.append(
            {
                "key": tier.key,
                "label": tier.label,
                "description": tier.description,
                "feature_columns": list(tier.columns),
                "feature_count": len(tier.columns),
                "folds": tier_records,
                "validation_summary": _summarise(tier_records),
            }
        )
        final_models[tier.key] = final_model
        _print_tier_summary(records[-1])

    test = holdout_table(common, DEFAULT_SPLIT)
    for record in records:
        model = final_models[record["key"]]
        metrics = model.evaluate(test)
        record["test_metrics"] = metrics.to_dict()
        record["test_by_month"] = _monthly_metrics(model, test)
        record["test_window"] = {
            "start_utc": _iso(DEFAULT_SPLIT.holdout_start_utc),
            "end_utc": _iso(DEFAULT_SPLIT.holdout_end_utc),
            "rows": test.num_rows,
            "first_utc": _iso(pc.min(test[TIMESTAMP_COLUMN]).as_py()),
            "last_utc": _iso(pc.max(test[TIMESTAMP_COLUMN]).as_py()),
        }
        record["final_config"] = model.config.to_dict()
        record["final_history"] = model.history.to_dict()

    ranking = _rank(records)
    checks = _checks(records, test, selected)
    failed = [name for name, ok in checks.items() if not ok]
    if failed:
        raise SystemExit("Ablation check(s) failed: " + ", ".join(failed))

    payload = {
        "generated_at_utc": _iso(generated_at),
        "status": "ok",
        "source": {
            "dataset": str(input_path),
            "lag_source": str(source_path),
            "dataset_rows": dataset.num_rows,
            "common_complete_case_rows": common.num_rows,
            "first_utc": _iso(common[TIMESTAMP_COLUMN][0].as_py()),
            "last_utc": _iso(common[TIMESTAMP_COLUMN][-1].as_py()),
        },
        "split": DEFAULT_SPLIT.to_dict(),
        "config": config.to_dict(),
        "seed_policy": "fold seed = base seed + fold index",
        "protocol": {
            "selection": (
                "twelve expanding-window monthly walk-forward folds; the "
                "validation month early-stops the network"
            ),
            "test": (
                "the 12-month holdout immediately after the development "
                "window, predicted once by each tier's final fold-12 model"
            ),
            "final_model": (
                "trained on the fold-12 training prefix and early-stopped on "
                "the final validation month (2025-11)"
            ),
            "common_rows": (
                "all tiers use the same rows: the 24-feature dataset filtered "
                "to rows where every expanded-tier feature is finite"
            ),
            "basic_features": list(BASIC_FEATURE_COLUMNS),
            "expanded_features": (
                "lagged raw fundamentals at "
                f"{', '.join(str(h) for h in EXPANDED_LAG_HOURS)} hours plus "
                "squared versions of the 24 domain features"
            ),
            "basic_feature_rationale": (
                "one direct signal per channel (wind supply, consumption, "
                "Helsinki temperature, hour-of-day sine/cosine, weekend) with "
                "no ratios, rolling windows, or interactions"
            ),
        },
        "tiers": records,
        "comparison": ranking,
        "checks": checks,
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    _write_json(output_path, payload)
    _print_comparison(records, ranking, checks, output_path)
    return 0


def _validate_tiers(
    dataset: pa.Table,
    tiers: tuple[FeatureTier, ...],
) -> None:
    if tuple(len(tier.columns) for tier in tiers) != (6, 24, 84):
        raise RuntimeError(
            "Expected 6, 24, and 84 features; got "
            + ", ".join(str(len(tier.columns)) for tier in tiers)
            + "."
        )
    for tier in tiers:
        if TARGET_COLUMN in tier.columns:
            raise RuntimeError(f"Tier {tier.key!r} contains the target.")
        if len(set(tier.columns)) != len(tier.columns):
            raise RuntimeError(f"Tier {tier.key!r} has duplicate features.")
        missing = [
            name for name in tier.columns if name not in dataset.column_names
        ]
        if missing:
            raise RuntimeError(
                f"Tier {tier.key!r} is missing: " + ", ".join(missing)
            )
    if not set(tiers[0].columns) <= set(tiers[1].columns):
        raise RuntimeError(
            "The basic tier must be a subset of the domain tier."
        )
    if not set(tiers[1].columns) <= set(tiers[2].columns):
        raise RuntimeError(
            "The domain tier must be a subset of the expanded tier."
        )


def _run_tier(
    table: pa.Table,
    tier: FeatureTier,
    folds: tuple[Any, ...],
    selected: tuple[int, ...],
    config: MLPConfig,
) -> tuple[list[dict[str, Any]], HeteroscedasticModel]:
    records: list[dict[str, Any]] = []
    final_model: HeteroscedasticModel | None = None
    for index in selected:
        fold = folds[index - 1]
        fold_config = replace(config, seed=config.seed + index)
        training, validation = fold_tables(table, index, DEFAULT_SPLIT)
        fitted = HeteroscedasticModel.fit(
            training,
            validation,
            config=fold_config,
            feature_columns=tier.columns,
            target_column=TARGET_COLUMN,
        )
        metrics = fitted.evaluate(validation)
        records.append(
            {
                "fold": index,
                "seed": fold_config.seed,
                "training_rows": training.num_rows,
                "validation_rows": validation.num_rows,
                "training_window": _window(
                    fold.training_start_utc,
                    fold.training_end_utc,
                    training,
                ),
                "validation_window": _window(
                    fold.validation_start_utc,
                    fold.validation_end_utc,
                    validation,
                ),
                "epochs_run": fitted.history.epochs_run,
                "best_epoch": fitted.history.best_epoch,
                "best_validation_nll": fitted.history.best_validation_loss,
                "metrics": metrics.to_dict(),
                "scaler_matches_training": _scaler_matches_training(
                    fitted,
                    training,
                ),
            }
        )
        _print_fold(tier, records[-1])
        if index == folds[-1].index:
            final_model = fitted

    if final_model is None:
        final_index = folds[-1].index
        training, validation = fold_tables(table, final_index, DEFAULT_SPLIT)
        final_model = HeteroscedasticModel.fit(
            training,
            validation,
            config=replace(config, seed=config.seed + final_index),
            feature_columns=tier.columns,
            target_column=TARGET_COLUMN,
        )
    return records, final_model


def _monthly_metrics(
    model: HeteroscedasticModel,
    table: pa.Table,
) -> list[dict[str, Any]]:
    local = pc.cast(
        table[TIMESTAMP_COLUMN],
        pa.timestamp("us", tz="Europe/Helsinki"),
    )
    months = pc.month(local)
    records: list[dict[str, Any]] = []
    for month in range(1, 13):
        subset = table.filter(pc.equal(months, month))
        if subset.num_rows == 0:
            continue
        metrics = model.evaluate(subset)
        records.append(
            {
                "month": month,
                "rows": subset.num_rows,
                **metrics.to_dict(),
            }
        )
    return records


def _summarise(records: list[dict[str, Any]]) -> dict[str, Any]:
    nlls = [record["metrics"]["nll"] for record in records]
    rmses = [record["metrics"]["rmse"] for record in records]
    maes = [record["metrics"]["mae"] for record in records]
    variances = [record["metrics"]["mean_variance"] for record in records]
    rows = [record["validation_rows"] for record in records]
    return {
        "folds": len(records),
        "validation_rows": sum(rows),
        "nll_mean": statistics.fmean(nlls),
        "nll_std": statistics.stdev(nlls) if len(nlls) > 1 else None,
        "rmse_mean": statistics.fmean(rmses),
        "rmse_std": statistics.stdev(rmses) if len(rmses) > 1 else None,
        "mae_mean": statistics.fmean(maes),
        "mae_std": statistics.stdev(maes) if len(maes) > 1 else None,
        "mean_variance": statistics.fmean(variances),
        "weighted_nll": _weighted_mean(nlls, rows),
        "weighted_rmse": math.sqrt(
            _weighted_mean([value**2 for value in rmses], rows)
        ),
        "mean_best_epoch": statistics.fmean(
            record["best_epoch"] for record in records
        ),
        "mean_epochs_run": statistics.fmean(
            record["epochs_run"] for record in records
        ),
    }


def _weighted_mean(values: list[float], weights: list[int]) -> float:
    return sum(
        value * weight for value, weight in zip(values, weights, strict=True)
    ) / sum(weights)


def _rank(records: list[dict[str, Any]]) -> dict[str, Any]:
    by_validation = sorted(
        records,
        key=lambda record: (
            record["validation_summary"]["nll_mean"],
            record["validation_summary"]["rmse_mean"],
        ),
    )
    by_test_nll = sorted(
        records, key=lambda record: record["test_metrics"]["nll"]
    )
    by_test_rmse = sorted(
        records, key=lambda record: record["test_metrics"]["rmse"]
    )
    return {
        "validation_nll": [record["key"] for record in by_validation],
        "test_nll": [record["key"] for record in by_test_nll],
        "test_rmse": [record["key"] for record in by_test_rmse],
    }


def _checks(
    records: list[dict[str, Any]],
    test: pa.Table,
    selected: tuple[int, ...],
) -> dict[str, bool]:
    return {
        "every_tier_trained": len(records) == 3,
        "every_selected_fold_trained": all(
            tuple(record["fold"] for record in tier["folds"]) == selected
            for tier in records
        ),
        "validation_metrics_are_finite": all(
            math.isfinite(record["metrics"]["nll"])
            and math.isfinite(record["metrics"]["rmse"])
            for tier in records
            for record in tier["folds"]
        ),
        "test_metrics_are_finite": all(
            math.isfinite(tier["test_metrics"]["nll"])
            and math.isfinite(tier["test_metrics"]["rmse"])
            for tier in records
        ),
        "test_has_rows": test.num_rows > 0,
        "test_follows_development": (
            pc.min(test[TIMESTAMP_COLUMN]).as_py()
            >= DEFAULT_SPLIT.development_end_utc
        ),
        "scalers_fit_on_training_rows_only": all(
            record["scaler_matches_training"]
            for tier in records
            for record in tier["folds"]
        ),
        "tiers_are_nested": (
            set(records[0]["feature_columns"])
            <= set(records[1]["feature_columns"])
            <= set(records[2]["feature_columns"])
        ),
        "no_tier_contains_the_target": all(
            TARGET_COLUMN not in tier["feature_columns"] for tier in records
        ),
    }


def _scaler_matches_training(
    fitted: HeteroscedasticModel,
    training: pa.Table,
) -> bool:
    for column in fitted.scaler.columns:
        observed = pc.mean(training[column.column]).as_py()
        if observed != column.mean:
            return False
    return True


def _window(
    start: datetime,
    end: datetime,
    table: pa.Table,
) -> dict[str, Any]:
    return {
        "start_utc": _iso(start),
        "end_utc": _iso(end),
        "rows": table.num_rows,
        "first_utc": _iso(pc.min(table[TIMESTAMP_COLUMN]).as_py()),
        "last_utc": _iso(pc.max(table[TIMESTAMP_COLUMN]).as_py()),
    }


def _print_header(
    input_path: Path,
    source_path: Path,
    table: pa.Table,
    config: MLPConfig,
    selected: tuple[int, ...],
    tiers: tuple[FeatureTier, ...],
) -> None:
    print(f"dataset   {_display(input_path)}  {table.num_rows:,} common rows")
    print(f"lags from {_display(source_path)}")
    print(
        f"config    hidden {_hidden_label(config.hidden_sizes)}  "
        f"lr {config.learning_rate:g}  batch {config.batch_size}  "
        f"epochs {config.max_epochs}  patience {config.patience}  "
        f"weight decay {config.weight_decay:g}  dropout {config.dropout:g}",
        flush=True,
    )
    print(f"folds     {_fold_label(selected)}")
    print(
        "tiers     "
        + "  ".join(f"{tier.key}={len(tier.columns)}" for tier in tiers),
        flush=True,
    )


def _print_fold(tier: FeatureTier, record: dict[str, Any]) -> None:
    metrics = record["metrics"]
    print(
        f"  {tier.key:<9} fold {record['fold']:>2}  "
        f"best {record['best_epoch']:>3}/{record['epochs_run']:<3}  "
        f"val NLL {metrics['nll']:>7.4f}  "
        f"val RMSE {metrics['rmse']:>7.4f}",
        flush=True,
    )


def _print_tier_summary(record: dict[str, Any]) -> None:
    summary = record["validation_summary"]
    print(
        f"  {record['key']:<9} features {record['feature_count']:>2}  "
        f"validation NLL {summary['nll_mean']:.4f} "
        f"+/- {summary['nll_std'] or 0.0:.4f}  "
        f"RMSE {summary['rmse_mean']:.4f}",
        flush=True,
    )


def _print_comparison(
    records: list[dict[str, Any]],
    ranking: dict[str, Any],
    checks: dict[str, bool],
    output_path: Path,
) -> None:
    print(
        "test      tier       features  test NLL  test RMSE  "
        "test MAE  mean var"
    )
    ordered = sorted(
        records, key=lambda item: item["test_metrics"]["nll"]
    )
    for record in ordered:
        metrics = record["test_metrics"]
        print(
            f"          {record['key']:<9} {record['feature_count']:>8}  "
            f"{metrics['nll']:>8.4f}  {metrics['rmse']:>9.4f}  "
            f"{metrics['mae']:>8.4f}  {metrics['mean_variance']:>8.4f}"
        )
    print(
        "ranking   validation NLL: "
        + " < ".join(ranking["validation_nll"])
        + "   test NLL: "
        + " < ".join(ranking["test_nll"])
        + "   test RMSE: "
        + " < ".join(ranking["test_rmse"])
    )
    print(f"checks    {sum(checks.values())}/{len(checks)} ok")
    print(f"wrote     {_display(output_path)}", flush=True)


def _parse_folds(text: str, fold_count: int) -> tuple[int, ...]:
    value = text.strip().lower()
    if value == "all":
        return tuple(range(1, fold_count + 1))
    selected: set[int] = set()
    try:
        for part in value.split(","):
            part = part.strip()
            if not part:
                raise ValueError("empty fold selection")
            if "-" in part:
                start_text, end_text = part.split("-", 1)
                start, end = int(start_text), int(end_text)
                if start > end:
                    raise ValueError(f"reversed fold range {part!r}")
                selected.update(range(start, end + 1))
            else:
                selected.add(int(part))
    except ValueError as exc:
        raise SystemExit(
            f"Invalid --folds value {text!r}; use 'all', '1,2,3', or '2-4'."
        ) from exc
    invalid = sorted(
        index for index in selected if not 1 <= index <= fold_count
    )
    if invalid:
        raise SystemExit(
            f"Fold(s) outside 1..{fold_count}: "
            + ", ".join(str(index) for index in invalid)
        )
    if not selected:
        raise SystemExit("Select at least one fold.")
    return tuple(sorted(selected))


def _parse_hidden(text: str) -> tuple[int, ...]:
    try:
        sizes = tuple(int(part) for part in text.split(",") if part.strip())
    except ValueError as exc:
        raise SystemExit(
            f"Invalid --hidden value {text!r}; use e.g. 64,32."
        ) from exc
    if not sizes:
        raise SystemExit("--hidden must list at least one layer width.")
    return sizes


def _hidden_label(sizes: tuple[int, ...]) -> str:
    return "x".join(str(size) for size in sizes)


def _fold_label(selected: tuple[int, ...]) -> str:
    if selected == tuple(range(1, len(selected) + 1)):
        return f"all {len(selected)}"
    return ",".join(str(index) for index in selected)


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    temporary = path.with_name(f"{path.name}.tmp")
    temporary.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def _display(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(ROOT))
    except ValueError:
        return str(path)


def _iso(timestamp: datetime) -> str:
    return timestamp.astimezone(UTC).isoformat().replace("+00:00", "Z")


if __name__ == "__main__":
    raise SystemExit(main())
