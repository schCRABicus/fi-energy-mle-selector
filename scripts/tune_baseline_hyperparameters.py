#!/usr/bin/env python3
"""Tune baseline MLP hyperparameters across the walk-forward folds."""

from __future__ import annotations

import argparse
import itertools
import json
import math
import statistics
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq

from fi_energy.datasets.alignment import TIMESTAMP_COLUMN
from fi_energy.features import FEATURE_COLUMNS, TARGET_COLUMN
from fi_energy.training import (
    DEFAULT_SPLIT,
    MLPConfig,
    build_folds,
    fit_baseline_mlp,
    fold_tables,
)

ROOT = Path(__file__).resolve().parents[1]

_DEFAULT_INPUT = ROOT / "data" / "3y" / "dataset" / "hourly_dataset.parquet"
_DEFAULT_OUTPUT = (
    ROOT / "data" / "3y" / "models" / "baseline_tuning.json"
)
_DEFAULT_HIDDEN_GRID = "16,8;32,16;64,32;128,64"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Fit every combination of the requested hyperparameters on the "
            "selected walk-forward folds, rank the configurations by mean "
            "validation RMSE, and write the comparison to JSON."
        )
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=_DEFAULT_INPUT,
        help=f"Dataset Parquet (default: {_display(_DEFAULT_INPUT)}).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=_DEFAULT_OUTPUT,
        help=f"Comparison JSON (default: {_display(_DEFAULT_OUTPUT)}).",
    )
    parser.add_argument(
        "--folds",
        default="all",
        help='Folds to run: "all", "1,2,3", or "2-4" (default: all).',
    )
    parser.add_argument(
        "--hidden-grid",
        default=_DEFAULT_HIDDEN_GRID,
        help=(
            "Semicolon-separated hidden-size candidates, each a comma-"
            "separated width list (default: "
            f"{_DEFAULT_HIDDEN_GRID})."
        ),
    )
    parser.add_argument(
        "--learning-rate-grid",
        default="0.001",
        help="Semicolon-separated Adam learning rates (default: 0.001).",
    )
    parser.add_argument(
        "--batch-size-grid",
        default="256",
        help="Semicolon-separated mini-batch sizes (default: 256).",
    )
    parser.add_argument(
        "--weight-decay-grid",
        default="0",
        help="Semicolon-separated weight-decay values (default: 0).",
    )
    parser.add_argument(
        "--epochs", type=int, default=200, help="Maximum epochs (default: 200)."
    )
    parser.add_argument(
        "--patience",
        type=int,
        default=25,
        help="Epochs without improvement before stopping (default: 25).",
    )
    parser.add_argument(
        "--min-delta",
        type=float,
        default=1e-5,
        help="Minimum validation-loss improvement (default: 0.00001).",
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
    if not input_path.is_file():
        raise SystemExit(f"Input table not found: {input_path}")

    try:
        hidden_grid = _parse_hidden_grid(args.hidden_grid)
        learning_rates = _parse_float_grid(
            args.learning_rate_grid, "--learning-rate-grid"
        )
        batch_sizes = _parse_int_grid(
            args.batch_size_grid, "--batch-size-grid"
        )
        weight_decays = _parse_float_grid(
            args.weight_decay_grid, "--weight-decay-grid"
        )
        dataset = pq.read_table(input_path)
        folds = build_folds(DEFAULT_SPLIT)
        selected = _parse_folds(args.folds, len(folds))
    except (OSError, pa.ArrowException, TypeError, ValueError) as exc:
        raise SystemExit(f"Tuning setup failed: {exc}") from exc

    missing = [
        name
        for name in (TIMESTAMP_COLUMN, *FEATURE_COLUMNS, TARGET_COLUMN)
        if name not in dataset.column_names
    ]
    if missing:
        raise SystemExit("Dataset is missing column(s): " + ", ".join(missing))
    if dataset.num_rows == 0:
        raise SystemExit("Dataset has no rows.")

    candidates = _candidates(
        hidden_grid,
        learning_rates,
        batch_sizes,
        weight_decays,
        args,
    )
    generated_at = datetime.now(UTC)
    _print_header(input_path, selected, candidates)

    results: list[dict[str, Any]] = []
    for number, config in enumerate(candidates, start=1):
        fold_records: list[dict[str, Any]] = []
        for index in selected:
            fold_config = replace(config, seed=config.seed + index)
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
            except (TypeError, ValueError, RuntimeError) as exc:
                raise SystemExit(
                    f"Candidate {number}, fold {index} failed: {exc}"
                ) from exc
            fold_records.append(
                {
                    "fold": index,
                    "seed": fold_config.seed,
                    "train_rows": training.num_rows,
                    "validation_rows": validation.num_rows,
                    "rmse": metrics.rmse,
                    "mae": metrics.mae,
                    "epochs_run": fitted.history.epochs_run,
                    "best_epoch": fitted.history.best_epoch,
                }
            )
        summary = _summarize(fold_records)
        results.append(
            {
                "config": config.to_dict(),
                "summary": summary,
                "folds": fold_records,
            }
        )
        _print_candidate(number, len(candidates), config, summary)

    results.sort(
        key=lambda result: (
            result["summary"]["rmse_mean"],
            result["summary"]["weighted_rmse"],
        )
    )
    for rank, result in enumerate(results, start=1):
        result["rank"] = rank

    payload = {
        "generated_at_utc": _iso(generated_at),
        "status": "ok",
        "source": {
            "path": str(input_path),
            "rows": dataset.num_rows,
            "first_utc": _iso(dataset[TIMESTAMP_COLUMN][0].as_py()),
            "last_utc": _iso(dataset[TIMESTAMP_COLUMN][-1].as_py()),
        },
        "split": DEFAULT_SPLIT.to_dict(),
        "selection_metric": (
            "mean validation RMSE across the selected folds "
            "(lower is better)"
        ),
        "seed_policy": "fold seed = base seed + fold index",
        "search_space": {
            "hidden_sizes": [list(sizes) for sizes in hidden_grid],
            "learning_rates": list(learning_rates),
            "batch_sizes": list(batch_sizes),
            "weight_decays": list(weight_decays),
        },
        "fixed": {
            "max_epochs": args.epochs,
            "patience": args.patience,
            "min_delta": args.min_delta,
            "seed": args.seed,
            "folds": list(selected),
        },
        "results": results,
        "best": {
            "rank": 1,
            "config": results[0]["config"],
            "summary": results[0]["summary"],
        },
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    _write_json(output_path, payload)
    _print_best(results[0], output_path)
    return 0


def _candidates(
    hidden_grid: tuple[tuple[int, ...], ...],
    learning_rates: tuple[float, ...],
    batch_sizes: tuple[int, ...],
    weight_decays: tuple[float, ...],
    args: argparse.Namespace,
) -> tuple[MLPConfig, ...]:
    return tuple(
        MLPConfig(
            hidden_sizes=hidden_sizes,
            learning_rate=learning_rate,
            batch_size=batch_size,
            max_epochs=args.epochs,
            patience=args.patience,
            min_delta=args.min_delta,
            weight_decay=weight_decay,
            seed=args.seed,
        )
        for hidden_sizes, learning_rate, batch_size, weight_decay in (
            itertools.product(
                hidden_grid,
                learning_rates,
                batch_sizes,
                weight_decays,
            )
        )
    )


def _print_header(
    input_path: Path,
    selected: tuple[int, ...],
    candidates: tuple[MLPConfig, ...],
) -> None:
    print(f"source    {_display(input_path)}", flush=True)
    print(f"folds     {_fold_label(selected)}", flush=True)
    print(f"candidates {len(candidates)}", flush=True)
    print(
        "  cand  hidden        lr         batch  wd       "
        "RMSE mean ± std         weighted  MAE      epochs",
        flush=True,
    )


def _print_candidate(
    number: int,
    total: int,
    config: MLPConfig,
    summary: dict[str, Any],
) -> None:
    print(
        f"  {number:>4}/{total:<3}  "
        f"{_hidden_label(config.hidden_sizes):<12}  "
        f"{config.learning_rate:<9g}  "
        f"{config.batch_size:>5}  "
        f"{config.weight_decay:<7g}  "
        f"{_plus_minus(summary['rmse_mean'], summary['rmse_std']):<22}  "
        f"{summary['weighted_rmse']:>8.4f}  "
        f"{summary['mae_mean']:>7.4f}  "
        f"{summary['mean_epochs_run']:>6.1f}",
        flush=True,
    )


def _print_best(result: dict[str, Any], output_path: Path) -> None:
    summary = result["summary"]
    config = result["config"]
    print(
        f"best      hidden {_hidden_label(tuple(config['hidden_sizes']))}  "
        f"lr {config['learning_rate']:g}  batch {config['batch_size']}  "
        f"wd {config['weight_decay']:g}  "
        f"RMSE {_plus_minus(summary['rmse_mean'], summary['rmse_std'])} c/kWh",
        flush=True,
    )
    print(f"wrote     {_display(output_path)}", flush=True)


def _summarize(records: list[dict[str, Any]]) -> dict[str, Any]:
    rmses = [record["rmse"] for record in records]
    maes = [record["mae"] for record in records]
    rows = [record["validation_rows"] for record in records]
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


def _parse_hidden_grid(text: str) -> tuple[tuple[int, ...], ...]:
    grid: list[tuple[int, ...]] = []
    try:
        for part in _grid_parts(text):
            sizes = tuple(
                int(value) for value in part.split(",") if value.strip()
            )
            if not sizes:
                raise ValueError("empty hidden-size candidate")
            grid.append(sizes)
    except ValueError as exc:
        raise SystemExit(
            f"Invalid --hidden-grid value {text!r}; use e.g. "
            "'16,8;32,16;64,32'."
        ) from exc
    if not grid:
        raise SystemExit("--hidden-grid must list at least one candidate.")
    return tuple(grid)


def _parse_float_grid(text: str, option: str) -> tuple[float, ...]:
    try:
        values = tuple(float(part) for part in _grid_parts(text))
    except ValueError as exc:
        raise SystemExit(
            f"Invalid {option} value {text!r}; use semicolon-separated "
            "numbers."
        ) from exc
    if not values:
        raise SystemExit(f"{option} must list at least one value.")
    return values


def _parse_int_grid(text: str, option: str) -> tuple[int, ...]:
    try:
        values = tuple(int(part) for part in _grid_parts(text))
    except ValueError as exc:
        raise SystemExit(
            f"Invalid {option} value {text!r}; use semicolon-separated "
            "integers."
        ) from exc
    if not values:
        raise SystemExit(f"{option} must list at least one value.")
    return values


def _grid_parts(text: str) -> tuple[str, ...]:
    return tuple(part.strip() for part in text.split(";") if part.strip())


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


def _hidden_label(sizes: tuple[int, ...]) -> str:
    return ",".join(str(size) for size in sizes)


def _fold_label(selected: tuple[int, ...]) -> str:
    if len(selected) == 1:
        return str(selected[0])
    if selected == tuple(range(selected[0], selected[0] + len(selected))):
        return f"{selected[0]}-{selected[-1]}"
    return ",".join(str(index) for index in selected)


def _plus_minus(mean: float, std: float | None) -> str:
    return f"{mean:.4f}" if std is None else f"{mean:.4f} ± {std:.4f}"


if __name__ == "__main__":
    raise SystemExit(main())