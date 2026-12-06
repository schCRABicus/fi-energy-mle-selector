#!/usr/bin/env python3
"""Recalibrate predictive uncertainty on the validation folds only.

The heteroscedastic network's variance head is overconfident. This script fits
the frozen ``domain`` and ``price_history`` configurations on the twelve
expanding-window development folds and compares four ways of turning the raw
mean and standard deviation into predictive intervals:

* the raw Gaussian model;
* a Gaussian whose variance is multiplied by ``mean(z**2)``, fitted on earlier
  out-of-sample folds;
* a constant-variance Gaussian with the same mean, using the earlier folds'
  mean squared error; and
* split-conformal intervals from earlier folds' absolute standardised
  residuals.

Fold 1 has no earlier validation month, so its calibration statistics come
from that fold's training residuals. Later folds use only earlier validation
folds, which keeps the comparison online and causally ordered. The holdout is
never read: once a correction wins here, it can be confirmed on the holdout.
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from statistics import NormalDist
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq
import torch

from fi_energy.datasets.alignment import TIMESTAMP_COLUMN
from fi_energy.evaluation.recalibration import (
    conformal_quantile,
    constant_variance,
    variance_scale,
)
from fi_energy.evaluation.selection import (
    fit_fold_model,
    prepare_common_table,
)
from fi_energy.features.ablation import (
    FEATURE_TIER_REGISTRY,
    PRICE_HISTORY_TIER,
    FeatureTier,
)
from fi_energy.features.dataset import TARGET_COLUMN
from fi_energy.training import (
    DEFAULT_SPLIT,
    MLPConfig,
    build_folds,
)
from fi_energy.training.mlp.heteroscedastic.model import HeteroscedasticModel
from fi_energy.training.mlp.tensors import target_vector

from _cli import ROOT, display, iso, write_json


_DEFAULT_INPUT = ROOT / "data" / "3y" / "dataset" / "hourly_dataset.parquet"
_DEFAULT_SOURCE = ROOT / "data" / "3y" / "combined" / "hourly_clean.parquet"
_DEFAULT_SELECTION = ROOT / "data" / "3y" / "models" / "model_selection.json"
_DEFAULT_OUTPUT = (
    ROOT / "data" / "3y" / "models" / "uncertainty_recalibration.json"
)
_LEVELS: tuple[float, ...] = (0.50, 0.80, 0.90, 0.95)
_METHODS = (
    "raw_gaussian",
    "variance_scaled",
    "constant_variance",
    "conformal",
)
_NORMAL = NormalDist()

_DOMAIN_TIER = next(
    tier for tier in FEATURE_TIER_REGISTRY if tier.key == "domain"
)
_EXPANDED_TIER = next(
    tier for tier in FEATURE_TIER_REGISTRY if tier.key == "expanded"
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Compare raw, variance-scaled, constant-variance, and "
            "conformal uncertainty on the development folds. The holdout is "
            "never read."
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
        common = prepare_common_table(
            development,
            source,
            (_EXPANDED_TIER, PRICE_HISTORY_TIER),
        )
        tiers = (_DOMAIN_TIER, PRICE_HISTORY_TIER)
    except (OSError, pa.ArrowException, KeyError, TypeError, ValueError) as exc:
        raise SystemExit(f"Recalibration setup failed: {exc}") from exc

    generated_at = datetime.now(UTC)
    _print_header(input_path, common, config, tiers)

    reports = []
    for tier in tiers:
        report = _evaluate_tier(common, tier, config.hidden_sizes, config)
        reports.append(report)
        _print_tier(report)

    checks = _checks(reports)
    failed = [name for name, ok in checks.items() if not ok]
    if failed:
        raise SystemExit("Recalibration check(s) failed: " + ", ".join(failed))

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
                "twelve expanding-window monthly walk-forward folds; each "
                "tier is trained and scored on the same complete-case rows"
            ),
            "calibration": (
                "fold 1 calibrates on its training residuals; fold k > 1 "
                "calibrates on validation folds 1..k-1 only"
            ),
            "methods": {
                "raw_gaussian": "the model's own mean and variance",
                "variance_scaled": (
                    "variance multiplied by mean(z**2) from earlier "
                    "out-of-sample standardized residuals"
                ),
                "constant_variance": (
                    "the same mean with one variance equal to the earlier "
                    "out-of-sample mean squared error"
                ),
                "conformal": (
                    "symmetric intervals mean +/- q * std, with q the "
                    "split-conformal quantile of earlier absolute "
                    "standardized residuals"
                ),
            },
            "conformal_nll": (
                "not reported: a conformal interval is not a normalized "
                "likelihood, so Gaussian NLL would not be comparable"
            ),
        },
        "config": config.to_dict(),
        "common_rows": {
            "rows": common.num_rows,
            "first_utc": iso(common[TIMESTAMP_COLUMN][0].as_py()),
            "last_utc": iso(common[TIMESTAMP_COLUMN][-1].as_py()),
        },
        "levels": list(_LEVELS),
        "tiers": reports,
        "checks": checks,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    write_json(output_path, payload)
    print(f"wrote     {display(output_path)}", flush=True)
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


def _evaluate_tier(
    table: pa.Table,
    tier: FeatureTier,
    hidden_sizes: tuple[int, ...],
    config: MLPConfig,
) -> dict[str, Any]:
    folds: list[dict[str, Any]] = []
    prior_standardized: list[float] = []
    prior_absolute: list[float] = []
    prior_squared_error: list[float] = []
    calibration_source = "training residuals"

    for fold in build_folds(DEFAULT_SPLIT):
        fitted, training, validation = fit_fold_model(
            table,
            tier,
            fold.index,
            hidden_sizes,
            config,
        )
        train_mean, train_variance, train_target = _predictions(
            fitted, training
        )
        validation_mean, validation_variance, validation_target = (
            _predictions(fitted, validation)
        )

        if fold.index > 1:
            calibration_source = (
                f"validation folds 1..{fold.index - 1}"
            )
            source_standardized = prior_standardized
            source_absolute = prior_absolute
            source_squared_error = prior_squared_error
            calibration_rows = len(prior_standardized)
        else:
            source_standardized = _standardized(
                train_mean, train_variance, train_target
            )
            source_absolute = [abs(value) for value in source_standardized]
            source_squared_error = [
                (actual - mean) ** 2
                for mean, actual in zip(
                    train_mean, train_target, strict=True
                )
            ]
            calibration_rows = len(source_standardized)

        scale = variance_scale(source_standardized)
        fixed_variance = constant_variance(source_squared_error)
        quantiles = {
            str(level): conformal_quantile(source_absolute, level)
            for level in _LEVELS
        }

        validation_standardized = _standardized(
            validation_mean, validation_variance, validation_target
        )
        validation_squared_error = [
            (actual - mean) ** 2
            for mean, actual in zip(
                validation_mean, validation_target, strict=True
            )
        ]

        record = {
            "fold": fold.index,
            "rows": len(validation_target),
            "calibration": {
                "source": calibration_source,
                "rows": calibration_rows,
                "variance_scale": scale,
                "constant_variance": fixed_variance,
                "conformal_quantiles": quantiles,
            },
            "rmse": _rmse(validation_squared_error),
            "mae": statistics.fmean(
                abs(actual - mean)
                for mean, actual in zip(
                    validation_mean, validation_target, strict=True
                )
            ),
            "methods": {
                "raw_gaussian": _gaussian_method(
                    validation_mean,
                    validation_variance,
                    validation_target,
                ),
                "variance_scaled": _gaussian_method(
                    validation_mean,
                    [value * scale for value in validation_variance],
                    validation_target,
                ),
                "constant_variance": _gaussian_method(
                    validation_mean,
                    [fixed_variance] * len(validation_target),
                    validation_target,
                ),
                "conformal": _conformal_method(
                    validation_mean,
                    validation_variance,
                    validation_target,
                    quantiles,
                ),
            },
        }
        folds.append(record)

        prior_standardized.extend(validation_standardized)
        prior_absolute.extend(
            abs(value) for value in validation_standardized
        )
        prior_squared_error.extend(validation_squared_error)

    return {
        "tier": tier.key,
        "label": tier.label,
        "feature_count": len(tier.columns),
        "hidden_sizes": list(hidden_sizes),
        "folds": folds,
        "summary": _tier_summary(folds),
    }


def _predictions(
    model: HeteroscedasticModel,
    table: pa.Table,
) -> tuple[list[float], list[float], list[float]]:
    mean, variance = model.predict(table)
    target = target_vector(table, TARGET_COLUMN).squeeze(1)
    mean_values = mean.to(torch.float64).tolist()
    variance_values = variance.to(torch.float64).tolist()
    target_values = target.to(torch.float64).tolist()
    if not (
        len(mean_values) == len(variance_values) == len(target_values)
    ):
        raise ValueError("Predictions and targets have different lengths.")
    return mean_values, variance_values, target_values


def _standardized(
    mean: Sequence[float],
    variance: Sequence[float],
    target: Sequence[float],
) -> list[float]:
    return [
        (actual - centre) / math.sqrt(spread)
        for centre, spread, actual in zip(
            mean, variance, target, strict=True
        )
    ]


def _gaussian_method(
    mean: Sequence[float],
    variance: Sequence[float],
    target: Sequence[float],
) -> dict[str, Any]:
    if any(value <= 0.0 for value in variance):
        raise ValueError("Variance must be strictly positive.")
    nll = statistics.fmean(
        0.5 * ((actual - centre) ** 2 / spread + math.log(spread))
        for centre, spread, actual in zip(
            mean, variance, target, strict=True
        )
    )
    std = [math.sqrt(value) for value in variance]
    return {
        "nll": nll,
        "coverage": _coverage_by_level(mean, std, target),
        "width_95": statistics.fmean(
            2.0 * _NORMAL.inv_cdf(0.975) * value for value in std
        ),
    }


def _conformal_method(
    mean: Sequence[float],
    variance: Sequence[float],
    target: Sequence[float],
    quantiles: dict[str, float],
) -> dict[str, Any]:
    std = [math.sqrt(value) for value in variance]
    return {
        "coverage": {
            level: _covered(
                mean,
                [quantiles[level] * value for value in std],
                target,
                1.0,
            )
            for level in quantiles
        },
        "width_95": statistics.fmean(
            2.0 * quantiles["0.95"] * value for value in std
        ),
    }


def _coverage_by_level(
    mean: Sequence[float],
    std: Sequence[float],
    target: Sequence[float],
) -> dict[str, int]:
    return {
        str(level): _covered(
            mean,
            std,
            target,
            _NORMAL.inv_cdf(0.5 + level / 2.0),
        )
        for level in _LEVELS
    }


def _covered(
    mean: Sequence[float],
    std: Sequence[float],
    target: Sequence[float],
    z: float,
) -> int:
    return sum(
        1
        for centre, spread, actual in zip(
            mean, std, target, strict=True
        )
        if abs(actual - centre) <= z * spread
    )


def _tier_summary(folds: list[dict[str, Any]]) -> dict[str, Any]:
    rows = sum(fold["rows"] for fold in folds)
    methods = {}
    for method in _METHODS:
        records = [fold["methods"][method] for fold in folds]
        method_summary = {
            "coverage": {
                level: {
                    "nominal": float(level),
                    "empirical": sum(
                        record["coverage"][level] for record in records
                    )
                    / rows,
                    "covered": sum(
                        record["coverage"][level] for record in records
                    ),
                    "rows": rows,
                }
                for level in records[0]["coverage"]
            },
            "width_95_mean": statistics.fmean(
                record["width_95"] for record in records
            ),
        }
        if "nll" in records[0]:
            method_summary["nll_mean"] = statistics.fmean(
                record["nll"] for record in records
            )
        methods[method] = method_summary

    return {
        "folds": len(folds),
        "validation_rows": rows,
        "rmse_mean": statistics.fmean(fold["rmse"] for fold in folds),
        "mae_mean": statistics.fmean(fold["mae"] for fold in folds),
        "methods": methods,
        "calibration": {
            "variance_scale_mean": statistics.fmean(
                fold["calibration"]["variance_scale"] for fold in folds
            ),
            "variance_scale_min": min(
                fold["calibration"]["variance_scale"] for fold in folds
            ),
            "variance_scale_max": max(
                fold["calibration"]["variance_scale"] for fold in folds
            ),
        },
    }


def _rmse(squared_errors: Sequence[float]) -> float:
    return math.sqrt(statistics.fmean(squared_errors))


def _checks(reports: list[dict[str, Any]]) -> dict[str, bool]:
    fold_indices = tuple(fold.index for fold in build_folds(DEFAULT_SPLIT))
    return {
        "both_tiers_evaluated": len(reports) == 2,
        "every_fold_scored": all(
            tuple(fold["fold"] for fold in report["folds"])
            == fold_indices
            for report in reports
        ),
        "online_calibration_order": all(
            report["folds"][0]["calibration"]["source"]
            == "training residuals"
            and all(
                fold["calibration"]["source"]
                == f"validation folds 1..{fold['fold'] - 1}"
                for fold in report["folds"][1:]
            )
            for report in reports
        ),
        "calibration_rows_are_available": all(
            fold["calibration"]["rows"] > 0
            for report in reports
            for fold in report["folds"]
        ),
        "variance_scale_is_positive": all(
            fold["calibration"]["variance_scale"] > 0.0
            for report in reports
            for fold in report["folds"]
        ),
        "metrics_are_finite": all(
            math.isfinite(value)
            for report in reports
            for fold in report["folds"]
            for value in (
                fold["rmse"],
                fold["mae"],
                fold["methods"]["raw_gaussian"]["nll"],
                fold["methods"]["variance_scaled"]["nll"],
                fold["methods"]["constant_variance"]["nll"],
                fold["methods"]["conformal"]["width_95"],
            )
        ),
        "coverage_is_in_range": all(
            0.0 <= point["empirical"] <= 1.0
            for report in reports
            for method in report["summary"]["methods"].values()
            for point in method["coverage"].values()
        ),
    }


def _print_header(
    input_path: Path,
    common: pa.Table,
    config: MLPConfig,
    tiers: tuple[FeatureTier, ...],
) -> None:
    print(f"dataset   {display(input_path)}  development only, holdout unread")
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


def _print_tier(report: dict[str, Any]) -> None:
    print(f"\n{report['tier']} ({report['feature_count']} features)")
    print(
        f"  point error: RMSE {report['summary']['rmse_mean']:.4f}  "
        f"MAE {report['summary']['mae_mean']:.4f}"
    )
    header = (
        f"  {'method':<18} {'NLL':>8}  "
        + "  ".join(f"cov{int(level * 100):>3}" for level in _LEVELS)
        + "  width95"
    )
    print(header)
    for method in _METHODS:
        summary = report["summary"]["methods"][method]
        nll = (
            f"{summary['nll_mean']:8.4f}"
            if "nll_mean" in summary
            else f"{'—':>8}"
        )
        coverage = "  ".join(
            f"{summary['coverage'][str(level)]['empirical'] * 100:6.1f}%"
            for level in _LEVELS
        )
        print(
            f"  {method:<18} {nll}  {coverage}  "
            f"{summary['width_95_mean']:7.3f}"
        )
    print(
        f"  online variance scale: "
        f"mean {report['summary']['calibration']['variance_scale_mean']:.3f}  "
        f"range {report['summary']['calibration']['variance_scale_min']:.3f}"
        f"–{report['summary']['calibration']['variance_scale_max']:.3f}",
        flush=True,
    )


if __name__ == "__main__":
    raise SystemExit(main())
