#!/usr/bin/env python3
"""Benchmark candidate hidden widths on the holdout year.

This is a post-hoc comparison, not a second model-selection run. The selected
configuration was already frozen and the holdout was already read once for it;
re-evaluating another width on the same holdout makes that year a test set for
a descriptive comparison, not an untouched final exam.

Two budgets are reported for each width:

* ``selection_policy`` uses the same rule as ``train_final_model.py``: probe
  the last walk-forward fold and train the final network for that best epoch.
* ``matched`` trains every candidate for the selected model's epoch budget,
  so the width comparison is not confounded by a different number of passes.

Artifacts are written per variant under ``--artifact-directory`` so the
predicted and realised holdout paths can be inspected or fed to the contract
backtest.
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
import pyarrow.parquet as pq

from fi_energy.datasets.alignment import TIMESTAMP_COLUMN
from fi_energy.evaluation.diagnostics import calibration_curve
from fi_energy.evaluation.selection import (
    fit_final_model,
    predicted_price_table,
    prepare_feature_table,
    realized_price_table,
)
from fi_energy.features.ablation import FEATURE_TIER_REGISTRY, FeatureTier
from fi_energy.features.dataset import TARGET_COLUMN
from fi_energy.training import (
    DEFAULT_SPLIT,
    HeteroscedasticModel,
    MLPConfig,
    build_folds,
)

from _cli import ROOT, display, iso, write_json


_DEFAULT_INPUT = ROOT / "data" / "3y" / "dataset" / "hourly_dataset.parquet"
_DEFAULT_SOURCE = ROOT / "data" / "3y" / "combined" / "hourly_clean.parquet"
_DEFAULT_SELECTION = ROOT / "data" / "3y" / "models" / "model_selection.json"
_DEFAULT_MODELS = ROOT / "data" / "3y" / "models"
_DEFAULT_ARTIFACTS = ROOT / "data" / "3y" / "models" / "width_comparison"
_DEFAULT_OUTPUT = ROOT / "reports" / "holdout_width_comparison.json"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Compare candidate hidden widths on the holdout, using both the "
            "selection-policy epoch budget and a matched budget."
        )
    )
    parser.add_argument("--input", type=Path, default=_DEFAULT_INPUT)
    parser.add_argument("--source", type=Path, default=_DEFAULT_SOURCE)
    parser.add_argument("--selection", type=Path, default=_DEFAULT_SELECTION)
    parser.add_argument(
        "--models",
        type=Path,
        default=_DEFAULT_MODELS,
        help="Directory holding the selected model's final_model.json.",
    )
    parser.add_argument(
        "--artifacts",
        type=Path,
        default=_DEFAULT_ARTIFACTS,
        help="Directory for per-variant checkpoints and holdout tables.",
    )
    parser.add_argument("--output", type=Path, default=_DEFAULT_OUTPUT)
    parser.add_argument(
        "--widths",
        default="32,16;64,32",
        help="Semicolon-separated hidden widths (default: 32,16;64,32).",
    )
    parser.add_argument(
        "--matched-epochs",
        type=int,
        default=None,
        help="Shared epoch budget (default: selected final model's budget).",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    input_path = args.input.expanduser().resolve()
    source_path = args.source.expanduser().resolve()
    selection_path = args.selection.expanduser().resolve()
    models = args.models.expanduser().resolve()
    artifacts = args.artifacts.expanduser().resolve()
    output_path = args.output.expanduser().resolve()
    for path in (input_path, source_path, selection_path):
        if not path.is_file():
            raise SystemExit(f"Input not found: {path}")

    try:
        selection = _load_selection(selection_path)
        tier = _selected_tier(selection)
        config = _config_from(selection["selected"]["config"])
        rho = float(selection["error_autocorrelation"])
        widths = _parse_widths(args.widths)
        if tuple(selection["selected"]["hidden_sizes"]) not in widths:
            raise ValueError(
                "The selected width must be among --widths so the comparison "
                "has a reference."
            )
        matched_epochs = args.matched_epochs or _selected_epoch_budget(
            models / "final_model.json"
        )
        if matched_epochs < 1:
            raise ValueError("--matched-epochs must be positive.")
        development = _read_window(
            input_path,
            DEFAULT_SPLIT.development_start_utc,
            DEFAULT_SPLIT.development_end_utc,
        )
        holdout = _read_window(
            input_path,
            DEFAULT_SPLIT.holdout_start_utc,
            DEFAULT_SPLIT.holdout_end_utc,
        )
        source = pq.read_table(source_path)
        development_prepared = prepare_feature_table(
            development, source, tier
        )
        holdout_prepared = prepare_feature_table(holdout, source, tier)
    except (OSError, KeyError, pa.ArrowException, TypeError, ValueError) as exc:
        raise SystemExit(f"Width comparison setup failed: {exc}") from exc

    print(
        f"tier      {tier.key} ({len(tier.columns)} features)  "
        f"rho {rho:.4f}",
        flush=True,
    )
    print(
        f"rows      {development_prepared.num_rows:,} development  "
        f"{holdout_prepared.num_rows:,} holdout",
        flush=True,
    )
    print(
        f"budgets   matched {matched_epochs} epochs  "
        "plus each width's selection-policy budget",
        flush=True,
    )

    variants: list[dict[str, Any]] = []
    for width in widths:
        validation = _validation_score(selection, tier.key, width)
        print(f"fitting   {_label(width)} selection-policy budget", flush=True)
        model, epochs = fit_final_model(
            development_prepared, tier, width, config
        )
        variants.append(
            _measure_variant(
                model,
                holdout_prepared,
                tier,
                width,
                budget="selection_policy",
                epochs=epochs,
                validation=validation,
                artifacts=artifacts,
                rho=rho,
                selection_path=selection_path,
            )
        )
        if epochs != matched_epochs:
            print(
                f"fitting   {_label(width)} matched {matched_epochs} epochs",
                flush=True,
            )
            matched = _fit_at_budget(
                development_prepared, tier, width, config, matched_epochs
            )
            variants.append(
                _measure_variant(
                    matched,
                    holdout_prepared,
                    tier,
                    width,
                    budget="matched",
                    epochs=matched_epochs,
                    validation=validation,
                    artifacts=artifacts,
                    rho=rho,
                    selection_path=selection_path,
                )
            )

    _check_monotone_epochs(variants)
    payload = {
        "generated_at_utc": iso(datetime.now(UTC)),
        "status": "ok",
        "protocol": {
            "post_hoc": True,
            "note": (
                "The selected 32x16 model had already read this holdout year. "
                "This comparison is descriptive and must not be treated as a "
                "new unbiased selection."
            ),
            "selection_metric_recorded": selection["selection_metric"],
            "holdout_read_during_original_selection": selection["holdout_read"],
            "matched_epoch_budget": matched_epochs,
        },
        "split": DEFAULT_SPLIT.to_dict(),
        "source": {
            "dataset": str(input_path),
            "lag_source": str(source_path),
            "development_rows": development_prepared.num_rows,
            "holdout_rows": holdout_prepared.num_rows,
        },
        "tier": {
            "key": tier.key,
            "label": tier.label,
            "feature_count": len(tier.columns),
        },
        "error_autocorrelation": rho,
        "variants": variants,
    }
    write_json(output_path, payload)
    _print_table(variants)
    print(f"wrote     {display(output_path)}", flush=True)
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


def _load_selection(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError("Selection JSON must be an object.")
    if payload.get("status") != "ok":
        raise ValueError("Selection run did not finish successfully.")
    if payload.get("holdout_read") is not False:
        raise ValueError(
            "Selection JSON must record that the holdout was not read during "
            "selection."
        )
    for key in ("selected", "error_autocorrelation", "options"):
        if key not in payload:
            raise ValueError(f"Selection JSON has no {key!r} field.")
    return payload


def _selected_tier(selection: dict[str, Any]) -> FeatureTier:
    key = str(selection["selected"]["tier"])
    tier = next(
        (item for item in FEATURE_TIER_REGISTRY if item.key == key), None
    )
    if tier is None:
        raise ValueError(f"Selected tier {key!r} is unknown.")
    return tier


def _config_from(payload: dict[str, Any]) -> MLPConfig:
    return MLPConfig(
        **{
            **payload,
            "hidden_sizes": tuple(payload["hidden_sizes"]),
        }
    )


def _selected_epoch_budget(path: Path) -> int:
    payload = json.loads(path.read_text(encoding="utf-8"))
    epochs = int(payload["epoch_budget"])
    if epochs < 1:
        raise ValueError("Selected final model has a non-positive epoch budget.")
    return epochs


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


def _validation_score(
    selection: dict[str, Any],
    tier_key: str,
    width: tuple[int, ...],
) -> dict[str, Any] | None:
    for option in selection["options"]:
        if (
            option.get("tier") == tier_key
            and tuple(option.get("hidden_sizes", ())) == width
        ):
            return {
                "mean_nll": float(option["mean_nll"]),
                "nll_std": float(option["nll_std"]),
                "mean_rmse": float(option["mean_rmse"]),
                "mean_mae": float(option["mean_mae"]),
                "folds": len(option["folds"]),
            }
    return None


def _fit_at_budget(
    table: pa.Table,
    tier: FeatureTier,
    hidden_sizes: tuple[int, ...],
    config: MLPConfig,
    epochs: int,
) -> HeteroscedasticModel:
    """Fits on the development window for a fixed number of epochs."""
    last_fold = build_folds(DEFAULT_SPLIT)[-1]
    final_config = replace(
        config,
        hidden_sizes=tuple(hidden_sizes),
        max_epochs=epochs,
        patience=epochs + 1,
        seed=config.seed + last_fold.index,
    )
    return HeteroscedasticModel.fit(
        table,
        table,
        config=final_config,
        feature_columns=tier.columns,
        target_column=TARGET_COLUMN,
    )


def _measure_variant(
    model: HeteroscedasticModel,
    holdout: pa.Table,
    tier: FeatureTier,
    hidden_sizes: tuple[int, ...],
    *,
    budget: str,
    epochs: int,
    validation: dict[str, Any] | None,
    artifacts: Path,
    rho: float,
    selection_path: Path,
) -> dict[str, Any]:
    label = f"{_label(hidden_sizes)}_{budget}"
    native = model.evaluate(holdout)
    predicted = predicted_price_table(model, holdout)
    realized = realized_price_table(holdout)
    if (
        predicted[TIMESTAMP_COLUMN].to_pylist()
        != realized[TIMESTAMP_COLUMN].to_pylist()
    ):
        raise ValueError(f"{label}: predicted and realised timestamps differ.")
    vat = _distribution_metrics(
        predicted["spot_price_c_kwh"].to_pylist(),
        predicted["spot_price_std_c_kwh"].to_pylist(),
        realized["spot_price_c_kwh"].to_pylist(),
    )
    points = calibration_curve(
        predicted["spot_price_c_kwh"].to_pylist(),
        predicted["spot_price_std_c_kwh"].to_pylist(),
        realized["spot_price_c_kwh"].to_pylist(),
    )
    coverage = {
        f"{point.nominal:g}": point.empirical
        for point in points
        if point.nominal in (0.5, 0.8, 0.9, 0.95)
    }
    directory = artifacts / label
    checkpoint, predicted_path, realized_path, metadata_path = _write_artifacts(
        directory,
        model,
        predicted,
        realized,
        tier,
        hidden_sizes,
        epochs,
        budget,
        native.to_dict(),
        vat,
        rho,
        selection_path,
    )
    return {
        "label": label,
        "hidden_sizes": list(hidden_sizes),
        "budget": budget,
        "epochs": epochs,
        "best_epoch": model.history.best_epoch,
        "history_epochs_run": model.history.epochs_run,
        "validation": validation,
        "holdout_native": native.to_dict(),
        "holdout_vat": vat,
        "calibration": {
            "points": [point.to_dict() for point in points],
            "coverage": coverage,
        },
        "target_statistics": model.target_statistics.to_dict(),
        "artifacts": {
            "checkpoint": str(checkpoint),
            "holdout_spot_prices": str(predicted_path),
            "holdout_realized_prices": str(realized_path),
            "metadata": str(metadata_path),
        },
    }


def _distribution_metrics(
    mean: list[float],
    std: list[float],
    actual: list[float],
) -> dict[str, float | int]:
    if not len(mean) == len(std) == len(actual):
        raise ValueError("Mean, std, and realised prices must have equal length.")
    if not mean:
        raise ValueError("At least one holdout row is required.")
    count = len(mean)
    errors = [value - centre for centre, value in zip(mean, actual, strict=True)]
    absolute = [abs(error) for error in errors]
    nll = sum(
        0.5
        * (
            (error**2) / (spread**2)
            + math.log(spread**2)
        )
        for error, spread in zip(errors, std, strict=True)
    ) / count
    mse = sum(error**2 for error in errors) / count
    target_mean = statistics.fmean(actual)
    target_variance = sum(
        (value - target_mean) ** 2 for value in actual
    ) / count
    ordered = sorted(absolute)
    return {
        "rows": count,
        "nll": nll,
        "rmse": math.sqrt(mse),
        "mae": statistics.fmean(absolute),
        "median_absolute_error": statistics.median(absolute),
        "p95_absolute_error": ordered[math.ceil(0.95 * count) - 1],
        "max_absolute_error": ordered[-1],
        "bias_actual_minus_prediction": statistics.fmean(errors),
        "r2": 1.0 - mse / target_variance if target_variance > 0.0 else 0.0,
        "mean_prediction": statistics.fmean(mean),
        "mean_target": target_mean,
        "mean_predicted_std": statistics.fmean(std),
    }


def _write_artifacts(
    directory: Path,
    model: HeteroscedasticModel,
    predicted: pa.Table,
    realized: pa.Table,
    tier: FeatureTier,
    hidden_sizes: tuple[int, ...],
    epochs: int,
    budget: str,
    native: dict[str, Any],
    vat: dict[str, Any],
    rho: float,
    selection_path: Path,
) -> tuple[Path, Path, Path, Path]:
    directory.mkdir(parents=True, exist_ok=True)
    checkpoint = directory / "heteroscedastic_final.pt"
    predicted_path = directory / "holdout_spot_prices.parquet"
    realized_path = directory / "holdout_realized_prices.parquet"
    metadata_path = directory / "final_model.json"
    model.save(checkpoint)
    _write_parquet(predicted_path, predicted)
    _write_parquet(realized_path, realized)
    write_json(
        metadata_path,
        {
            "generated_at_utc": iso(datetime.now(UTC)),
            "status": "ok",
            "benchmark": {
                "post_hoc": True,
                "budget": budget,
                "note": (
                    "Descriptive holdout comparison; the original selection "
                    "used validation folds only."
                ),
            },
            "checkpoint": str(checkpoint),
            "selection": {
                "path": str(selection_path),
                "tier": tier.key,
                "hidden_sizes": list(hidden_sizes),
            },
            "tier": {
                "key": tier.key,
                "label": tier.label,
                "feature_columns": list(tier.columns),
                "feature_count": len(tier.columns),
            },
            "config": model.config.to_dict(),
            "epoch_budget": epochs,
            "error_autocorrelation": rho,
            "split": DEFAULT_SPLIT.to_dict(),
            "holdout": {
                "rows": predicted.num_rows,
                "metrics": native,
                "vat_inclusive_metrics": vat,
                "predicted_table": str(predicted_path),
                "realized_table": str(realized_path),
            },
        },
    )
    return checkpoint, predicted_path, realized_path, metadata_path


def _write_parquet(path: Path, table: pa.Table) -> None:
    temporary = path.with_name(f"{path.name}.tmp")
    try:
        pq.write_table(table, temporary)
        temporary.replace(path)
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise


def _check_monotone_epochs(variants: list[dict[str, Any]]) -> None:
    """Keeps the report honest: a matched row must really share the budget."""
    matched = {
        variant["epochs"]
        for variant in variants
        if variant["budget"] == "matched"
    }
    if len(matched) > 1:
        raise ValueError("Matched variants do not share one epoch budget.")


def _label(width: tuple[int, ...]) -> str:
    return "x".join(str(size) for size in width)


def _print_table(variants: list[dict[str, Any]]) -> None:
    print()
    print(
        f"{'variant':<32} {'epochs':>6} {'NLL':>8} {'RMSE':>7} "
        f"{'MAE':>7} {'bias':>7} {'95% cov':>8}"
    )
    for variant in variants:
        native = variant["holdout_native"]
        coverage = variant["calibration"]["coverage"]["0.95"]
        print(
            f"{variant['label']:<32} {variant['epochs']:>6} "
            f"{native['nll']:>8.3f} {native['rmse']:>7.3f} "
            f"{native['mae']:>7.3f} "
            f"{variant['holdout_vat']['bias_actual_minus_prediction']:>7.3f} "
            f"{coverage:>7.1%}"
        )


if __name__ == "__main__":
    raise SystemExit(main())
