#!/usr/bin/env python3
"""Train the deterministic MLP baseline across the walk-forward folds."""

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
from fi_energy.features import FEATURE_COLUMNS, TARGET_COLUMN
from fi_energy.training import (
    DEFAULT_SPLIT,
    MLPConfig,
    BaselineModel,
    build_folds,
    fit_baseline_mlp,
    fold_tables,
)

ROOT = Path(__file__).resolve().parents[1]

_DEFAULT_INPUT = ROOT / "data" / "3y" / "dataset" / "hourly_dataset.parquet"
_DEFAULT_OUTPUT = (
    ROOT / "data" / "3y" / "models" / "baseline_mlp_metrics.json"
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Fit the deterministic PyTorch MLP baseline on every "
            "walk-forward training prefix, early-stop on the fold's "
            "validation month, and write per-fold and summary metrics."
        )
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=_DEFAULT_INPUT,
        help=(
            "Training dataset Parquet "
            f"(default: {_display(_DEFAULT_INPUT)})."
        ),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=_DEFAULT_OUTPUT,
        help=(
            "Metrics JSON path "
            f"(default: {_display(_DEFAULT_OUTPUT)})."
        ),
    )
    parser.add_argument(
        "--checkpoint-dir",
        type=Path,
        default=None,
        help=(
            "Directory for per-fold .pt checkpoints of the best-epoch "
            "weights (default: metrics only)."
        ),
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
        "--epochs", type=int, default=200, help="Maximum epochs (default: 200)."
    )
    parser.add_argument(
        "--patience",
        type=int,
        default=25,
        help="Epochs without validation improvement before stopping (default: 25).",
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
        default=0.0,
        help="Adam weight decay (default: 0).",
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
    output_path = args.output.expanduser().resolve()
    checkpoint_dir = (
        args.checkpoint_dir.expanduser().resolve()
        if args.checkpoint_dir is not None
        else None
    )
    if not input_path.is_file():
        raise SystemExit(f"Input table not found: {input_path}")

    try:
        dataset = pq.read_table(input_path)
        config = MLPConfig(
            hidden_sizes=_parse_hidden(args.hidden),
            learning_rate=args.learning_rate,
            batch_size=args.batch_size,
            max_epochs=args.epochs,
            patience=args.patience,
            min_delta=args.min_delta,
            weight_decay=args.weight_decay,
            seed=args.seed,
        )
        folds = build_folds(DEFAULT_SPLIT)
        selected = _parse_folds(args.folds, len(folds))
    except (OSError, pa.ArrowException, TypeError, ValueError) as exc:
        raise SystemExit(f"Baseline training failed: {exc}") from exc

    missing = [
        name
        for name in (TIMESTAMP_COLUMN, *FEATURE_COLUMNS, TARGET_COLUMN)
        if name not in dataset.column_names
    ]
    if missing:
        raise SystemExit("Dataset is missing column(s): " + ", ".join(missing))
    if dataset.num_rows == 0:
        raise SystemExit("Dataset has no rows.")

    generated_at = datetime.now(UTC)
    _print_header(input_path, config, selected)
    if checkpoint_dir is not None:
        checkpoint_dir.mkdir(parents=True, exist_ok=True)
        print(f"weights   {_display(checkpoint_dir)}", flush=True)
    records: list[dict[str, Any]] = []
    for index in selected:
        fold = folds[index - 1]
        fold_config = replace(config, seed=config.seed + index)
        checkpoint_path = (
            checkpoint_dir / f"fold_{index:02d}.pt"
            if checkpoint_dir is not None
            else None
        )
        try:
            training, validation = fold_tables(dataset, index)
            fitted = fit_baseline_mlp(
                training,
                validation,
                config=fold_config,
                feature_columns=FEATURE_COLUMNS,
                target_column=TARGET_COLUMN,
            )
            metrics = fitted.evaluate(validation)
            checks = {
                "scaler_matches_training_rows": _scaler_matches_training(
                    fitted, training
                ),
                "predictions_are_finite": math.isfinite(metrics.rmse)
                and math.isfinite(metrics.mae),
                "best_epoch_within_run": 1
                <= fitted.history.best_epoch
                <= fitted.history.epochs_run,
            }
            if checkpoint_path is not None:
                fitted.save(checkpoint_path)
                checks["checkpoint_written"] = checkpoint_path.is_file()
        except (OSError, TypeError, ValueError, RuntimeError) as exc:
            raise SystemExit(f"Fold {index} failed: {exc}") from exc

        constant_rmse = _constant_baseline_rmse(training, validation)
        record = {
            "fold": index,
            "seed": fold_config.seed,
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
            "best_validation_mse": fitted.history.best_validation_loss,
            "metrics": metrics.to_dict(),
            "constant_baseline_rmse": round(constant_rmse, 6),
            "scaler": fitted.scaler.to_dict(),
            "checkpoint": (
                _display(checkpoint_path)
                if checkpoint_path is not None
                else None
            ),
            "checks": checks,
        }
        records.append(record)
        if not all(checks.values()):
            failed = [name for name, ok in checks.items() if not ok]
            raise SystemExit(
                f"Fold {index} check(s) failed: " + ", ".join(failed)
            )
        _print_fold(record)

    summary = _summary(records)
    checks = _plan_checks(records, selected)
    failed = [name for name, ok in checks.items() if not ok]
    if failed:
        raise SystemExit("Baseline check(s) failed: " + ", ".join(failed))

    plan = {
        "generated_at_utc": _iso(generated_at),
        "status": "ok",
        "source": {
            "path": str(input_path),
            "rows": dataset.num_rows,
            "first_utc": _iso(dataset[TIMESTAMP_COLUMN][0].as_py()),
            "last_utc": _iso(dataset[TIMESTAMP_COLUMN][-1].as_py()),
        },
        "split": DEFAULT_SPLIT.to_dict(),
        "config": config.to_dict(),
        "checkpoints": (
            str(checkpoint_dir) if checkpoint_dir is not None else None
        ),
        "seed_policy": "fold seed = base seed + fold index",
        "folds": records,
        "summary": summary,
        "checks": checks,
        "definitions": {
            "model": "fully connected ReLU MLP, single output, nn.MSELoss",
            "target": (
                "next-hour spot price in c/kWh; left unscaled so RMSE and "
                "MAE are directly readable"
            ),
            "scaling": (
                "FeatureScaler fitted on each fold's training rows only, "
                "then replayed on that fold's validation rows"
            ),
            "constant_baseline": (
                "predict the training target mean for every validation row"
            ),
            "validation_loss": (
                "holder for early stopping only; the holdout is not touched"
            ),
        },
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    _write_json(output_path, plan)
    _print_summary(summary, records, checks, output_path)
    return 0


def _print_header(
    input_path: Path,
    config: MLPConfig,
    selected: tuple[int, ...],
) -> None:
    print(f"source    {_display(input_path)}", flush=True)
    print(
        f"config    hidden {_hidden_label(config.hidden_sizes)}  "
        f"lr {config.learning_rate:g}  batch {config.batch_size}  "
        f"epochs {config.max_epochs}  patience {config.patience}  "
        f"seed {config.seed}",
        flush=True,
    )
    print(f"folds     {_fold_label(selected)}", flush=True)
    print(
        "  fold  validation     train rows  val rows  best ep  "
        "val RMSE  val MAE  const RMSE",
        flush=True,
    )


def _print_fold(record: dict[str, Any]) -> None:
    validation = record["validation_window"]
    print(
        f"  {record['fold']:>4}  {_month(validation['start_utc']):<13}  "
        f"{record['training_window']['rows']:>10,}  "
        f"{validation['rows']:>8,}  "
        f"{record['best_epoch']:>7}  "
        f"{record['metrics']['rmse']:>8.4f}  "
        f"{record['metrics']['mae']:>7.4f}  "
        f"{record['constant_baseline_rmse']:>10.4f}",
        flush=True,
    )


def _print_summary(
    summary: dict[str, Any],
    records: list[dict[str, Any]],
    checks: dict[str, bool],
    output_path: Path,
) -> None:
    folds = len(records)
    print(
        f"summary   {folds} folds  "
        f"RMSE {_plus_minus(summary['rmse_mean'], summary['rmse_std'])} c/kWh  "
        f"MAE {_plus_minus(summary['mae_mean'], summary['mae_std'])} c/kWh  "
        f"weighted RMSE {summary['weighted_rmse']:.4f}",
        flush=True,
    )
    print(
        f"baseline  beats the constant predictor in "
        f"{summary['beats_constant_baseline_folds']}/{folds} folds",
        flush=True,
    )
    print(
        f"checks    {sum(checks.values())}/{len(checks)} ok",
        flush=True,
    )
    print(f"wrote     {_display(output_path)}", flush=True)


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


def _constant_baseline_rmse(
    training: pa.Table,
    validation: pa.Table,
) -> float:
    mean = pc.mean(training[TARGET_COLUMN]).as_py()
    targets = validation[TARGET_COLUMN].to_pylist()
    return math.sqrt(
        statistics.fmean((value - mean) ** 2 for value in targets)
    )


def _scaler_matches_training(
    fitted: BaselineModel,
    training: pa.Table,
) -> bool:
    for column in fitted.scaler.columns:
        observed = pc.mean(training[column.column]).as_py()
        if observed != column.mean:
            return False
    return True


def _summary(records: list[dict[str, Any]]) -> dict[str, Any]:
    rmses = [record["metrics"]["rmse"] for record in records]
    maes = [record["metrics"]["mae"] for record in records]
    rows = [record["validation_window"]["rows"] for record in records]
    mses = [value**2 for value in rmses]
    return {
        "folds": len(records),
        "validation_rows": sum(rows),
        "rmse_mean": statistics.fmean(rmses),
        "rmse_std": statistics.stdev(rmses) if len(rmses) > 1 else None,
        "mae_mean": statistics.fmean(maes),
        "mae_std": statistics.stdev(maes) if len(maes) > 1 else None,
        "weighted_rmse": math.sqrt(
            sum(mse * count for mse, count in zip(mses, rows, strict=True))
            / sum(rows)
        ),
        "mean_best_epoch": statistics.fmean(
            record["best_epoch"] for record in records
        ),
        "mean_epochs_run": statistics.fmean(
            record["epochs_run"] for record in records
        ),
        "beats_constant_baseline_folds": sum(
            record["metrics"]["rmse"] < record["constant_baseline_rmse"]
            for record in records
        ),
    }


def _plan_checks(
    records: list[dict[str, Any]],
    selected: tuple[int, ...],
) -> dict[str, bool]:
    development_end = DEFAULT_SPLIT.development_end_utc
    development_start = DEFAULT_SPLIT.development_start_utc
    return {
        "every_selected_fold_trained": tuple(
            record["fold"] for record in records
        )
        == selected,
        "fold_metrics_are_finite": all(
            math.isfinite(record["metrics"]["rmse"])
            and math.isfinite(record["metrics"]["mae"])
            and math.isfinite(record["best_validation_mse"])
            for record in records
        ),
        "validation_follows_training": all(
            _parse_iso(record["training_window"]["last_utc"])
            < _parse_iso(record["validation_window"]["start_utc"])
            for record in records
        ),
        "validation_stays_inside_development": all(
            _parse_iso(record["validation_window"]["end_utc"])
            <= development_end
            for record in records
        ),
        "training_starts_at_development_start": all(
            _parse_iso(record["training_window"]["start_utc"])
            == development_start
            for record in records
        ),
        "all_fold_checks_passed": all(
            all(record["checks"].values()) for record in records
        ),
    }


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
    invalid = sorted(index for index in selected if not 1 <= index <= fold_count)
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


def _parse_iso(text: str) -> datetime:
    return datetime.fromisoformat(text.replace("Z", "+00:00"))


def _month(start_iso: str) -> str:
    return _parse_iso(start_iso).strftime("%Y-%m")


def _hidden_label(sizes: tuple[int, ...]) -> str:
    return ",".join(str(size) for size in sizes)


def _fold_label(selected: tuple[int, ...]) -> str:
    if len(selected) == 1:
        return str(selected[0])
    if selected == tuple(
        range(selected[0], selected[0] + len(selected))
    ):
        return f"{selected[0]}-{selected[-1]}"
    return ",".join(str(index) for index in selected)


def _plus_minus(mean: float, std: float | None) -> str:
    return f"{mean:.4f}" if std is None else f"{mean:.4f} ± {std:.4f}"


if __name__ == "__main__":
    raise SystemExit(main())