#!/usr/bin/env python3
"""Freeze the Phase 4 model on walk-forward validation folds only.

Every candidate pair of feature tier and hidden width is trained on the same
expanding-window folds and scored by Gaussian NLL on the validation month.
Selection never opens the holdout: the dataset is read with a Parquet filter
that stops at ``development_end_utc``, and the selected configuration's error
autocorrelation is estimated from its out-of-fold residuals.

The selected tier, width, configuration, and ``rho`` are written to
``model_selection.json`` for the final-training and backtest scripts.
"""

from __future__ import annotations

import argparse
import math
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from fi_energy.datasets.alignment import TIMESTAMP_COLUMN
from fi_energy.evaluation.selection import (
    OptionScore,
    out_of_fold_residuals,
    prepare_feature_table,
    score_option,
    select_best,
    validation_autocorrelation,
)
from fi_energy.features.ablation import FEATURE_TIERS, FeatureTier
from fi_energy.training import DEFAULT_SPLIT, MLPConfig, build_folds

from _cli import ROOT, display, iso, write_json


_DEFAULT_INPUT = ROOT / "data" / "3y" / "dataset" / "hourly_dataset.parquet"
_DEFAULT_SOURCE = ROOT / "data" / "3y" / "combined" / "hourly_clean.parquet"
_DEFAULT_OUTPUT = ROOT / "data" / "3y" / "models" / "model_selection.json"
_FOLD_INDICES = tuple(fold.index for fold in build_folds(DEFAULT_SPLIT))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Select the Phase 4 feature tier and network width on the "
            "walk-forward validation folds. The holdout is never read."
        )
    )
    parser.add_argument(
        "--input", type=Path, default=_DEFAULT_INPUT, help="Dataset Parquet."
    )
    parser.add_argument(
        "--source", type=Path, default=_DEFAULT_SOURCE, help="Lag source Parquet."
    )
    parser.add_argument(
        "--output", type=Path, default=_DEFAULT_OUTPUT, help="Selection JSON."
    )
    parser.add_argument(
        "--widths",
        default="32,16;64,32;128,64",
        help="Candidate hidden widths, semicolon-separated (default: all three).",
    )
    parser.add_argument(
        "--tiers",
        default="basic,domain,expanded",
        help="Candidate tiers, comma-separated (default: all three).",
    )
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--patience", type=int, default=25)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--min-delta", type=float, default=1e-5)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument(
        "--seed", type=int, default=42, help="Base seed; fold k uses seed + k."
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
        widths = _parse_widths(args.widths)
        tiers = _parse_tiers(args.tiers)
        config = MLPConfig(
            learning_rate=args.learning_rate,
            batch_size=args.batch_size,
            max_epochs=args.epochs,
            patience=args.patience,
            min_delta=args.min_delta,
            weight_decay=args.weight_decay,
            dropout=args.dropout,
            seed=args.seed,
        )
        development = _read_development(input_path)
        source = pq.read_table(source_path)
        prepared = {
            tier.key: _common_rows(development, source) for tier in tiers
        }
    except (OSError, pa.ArrowException, TypeError, ValueError) as exc:
        raise SystemExit(f"Model selection setup failed: {exc}") from exc

    generated_at = datetime.now(UTC)
    _print_header(input_path, source_path, prepared, config, widths, tiers)

    scores: list[OptionScore] = []
    for tier in tiers:
        table = prepared[tier.key]
        for hidden_sizes in widths:
            score = score_option(table, tier, hidden_sizes, config)
            scores.append(score)
            _print_score(score)

    selected = select_best(scores)
    tier = next(item for item in tiers if item.key == selected.tier_key)
    residuals = out_of_fold_residuals(
        prepared[tier.key], tier, selected.hidden_sizes, config
    )
    rho = validation_autocorrelation(residuals)
    selected_config = replace(
        config, hidden_sizes=selected.hidden_sizes
    )

    checks = _checks(scores, selected, rho)
    failed = [name for name, ok in checks.items() if not ok]
    if failed:
        raise SystemExit("Selection check(s) failed: " + ", ".join(failed))

    payload = {
        "generated_at_utc": iso(generated_at),
        "status": "ok",
        "selection_metric": (
            "lowest mean Gaussian NLL across the twelve walk-forward "
            "validation months; ties break on mean RMSE"
        ),
        "holdout_read": False,
        "split": DEFAULT_SPLIT.to_dict(),
        "source": {
            "dataset": str(input_path),
            "lag_source": str(source_path),
            "development_rows": development.num_rows,
            "rows_by_tier": {
                key: table.num_rows for key, table in prepared.items()
            },
        },
        "base_config": config.to_dict(),
        "width_candidates": [list(width) for width in widths],
        "tier_candidates": [item.key for item in tiers],
        "seed_policy": "fold seed = base seed + fold index",
        "options": [score.to_dict() for score in scores],
        "selected": {
            **selected.to_dict(),
            "feature_columns": list(tier.columns),
            "config": selected_config.to_dict(),
            "residual_rows": len(residuals),
        },
        "error_autocorrelation": rho,
        "checks": checks,
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    write_json(output_path, payload)
    _print_selected(selected, rho, output_path)
    return 0


def _read_development(path: Path) -> pa.Table:
    """Reads only rows before the holdout start."""
    spec = DEFAULT_SPLIT
    return pq.read_table(
        path,
        filters=[
            (TIMESTAMP_COLUMN, ">=", spec.development_start_utc),
            (TIMESTAMP_COLUMN, "<", spec.development_end_utc),
        ],
    )


def _common_rows(
    development: pa.Table,
    source: pa.Table,
) -> pa.Table:
    """
    Returns one row set for every candidate.

    The expanded tier is the most demanding, so its complete cases are the
    common set; each candidate then uses only its own columns on those rows.
    This keeps the NLL comparison from being confounded by a different sample.
    """
    widest = FEATURE_TIERS[-1]
    return prepare_feature_table(development, source, widest)


def _parse_widths(text: str) -> tuple[tuple[int, ...], ...]:
    widths: list[tuple[int, ...]] = []
    for part in text.split(";"):
        sizes = tuple(
            int(value) for value in part.split(",") if value.strip()
        )
        if not sizes or any(size < 1 for size in sizes):
            raise ValueError(
                f"Invalid --widths entry {part!r}; use e.g. 64,32."
            )
        if sizes in widths:
            raise ValueError(f"Duplicate --widths entry {part!r}.")
        widths.append(sizes)
    if not widths:
        raise ValueError("--widths must list at least one layer stack.")
    return tuple(widths)


def _parse_tiers(text: str) -> tuple[FeatureTier, ...]:
    keys = [part.strip() for part in text.split(",") if part.strip()]
    known = {tier.key: tier for tier in FEATURE_TIERS}
    unknown = sorted(set(keys) - set(known))
    if unknown:
        raise ValueError(
            "Unknown tier(s): " + ", ".join(unknown) + "; available: "
            + ", ".join(known)
        )
    if not keys:
        raise ValueError("--tiers must name at least one tier.")
    if len(set(keys)) != len(keys):
        raise ValueError("--tiers must not repeat a tier.")
    return tuple(known[key] for key in keys)


def _checks(
    scores: list[OptionScore],
    selected: OptionScore,
    rho: float,
) -> dict[str, bool]:
    return {
        "every_candidate_scored": len(scores) >= 1,
        "every_fold_scored": all(
            tuple(fold.fold for fold in score.folds) == _FOLD_INDICES
            for score in scores
        ),
        "selection_has_lowest_nll": all(
            selected.mean_nll <= score.mean_nll for score in scores
        ),
        "metrics_are_finite": all(
            math.isfinite(fold.nll) and math.isfinite(fold.rmse)
            for score in scores
            for fold in score.folds
        ),
        "autocorrelation_is_valid": math.isfinite(rho) and 0.0 <= rho < 1.0,
        "nll_spread_is_reported": all(
            math.isfinite(score.nll_std) for score in scores
        ),
    }


def _print_header(
    input_path: Path,
    source_path: Path,
    prepared: dict[str, pa.Table],
    config: MLPConfig,
    widths: tuple[tuple[int, ...], ...],
    tiers: tuple[FeatureTier, ...],
) -> None:
    print(f"dataset   {display(input_path)}  development only, holdout unread")
    print(f"lags from {display(source_path)}")
    print(
        f"folds     {len(_FOLD_INDICES)} expanding-window months  "
        f"candidates {len(tiers) * len(widths)}"
    )
    print(
        "rows      "
        + "  ".join(f"{key}={table.num_rows:,}" for key, table in prepared.items())
    )
    print(
        f"config    lr {config.learning_rate:g}  batch {config.batch_size}  "
        f"epochs {config.max_epochs}  patience {config.patience}  "
        f"weight decay {config.weight_decay:g}  dropout {config.dropout:g}",
        flush=True,
    )


def _print_score(score: OptionScore) -> None:
    print(
        f"  {score.label:<20} "
        + " ".join(f"{fold.nll:6.3f}" for fold in score.folds)
        + f"   mean NLL {score.mean_nll:7.4f} +/- {score.nll_std:.4f}  "
        f"RMSE {score.mean_rmse:6.3f}",
        flush=True,
    )


def _print_selected(
    selected: OptionScore,
    rho: float,
    output_path: Path,
) -> None:
    print(
        f"selected  {selected.label}  mean validation NLL "
        f"{selected.mean_nll:.4f}  RMSE {selected.mean_rmse:.4f}"
    )
    print(
        f"rho       {rho:.4f} from {len(selected.folds)} folds of "
        "standardised residuals"
    )
    print(f"wrote     {display(output_path)}", flush=True)


if __name__ == "__main__":
    raise SystemExit(main())
