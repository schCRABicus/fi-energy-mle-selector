"""
Validation-only selection and final fitting of the Phase 4 price model.

The feature tier, hidden width, and training configuration are frozen from the
twelve expanding-window validation folds. The holdout year never enters this
module's scores: every function here takes development data and fold tables,
and the holdout is read once, afterwards, by the caller that predicts on it.

The final model is trained on the full development window. The epoch budget is
the last fold's best epoch, chosen on the validation month immediately before
the holdout; with no later month left to early-stop on, the final fit uses the
development window as both training and validation data and runs for that
fixed budget.
"""

from __future__ import annotations

import math
import statistics
from collections.abc import Sequence
from dataclasses import dataclass, replace
from datetime import datetime

import pyarrow as pa
import pyarrow.compute as pc

from fi_energy.contracts.costs.uncertainty import estimate_error_autocorrelation
from fi_energy.contracts.costs.vat import add_fi_vat
from fi_energy.datasets.alignment import TIMESTAMP_COLUMN
from fi_energy.evaluation.scenarios import shift_to_delivery
from fi_energy.features.ablation import (
    FeatureTier,
    augment_for_tier,
    complete_cases,
)
from fi_energy.features.dataset import TARGET_COLUMN
from fi_energy.training.mlp.config import MLPConfig
from fi_energy.training.mlp.heteroscedastic.model import HeteroscedasticModel
from fi_energy.training.mlp.tensors import target_vector
from fi_energy.training.splits import (
    DEFAULT_SPLIT,
    TimeSplitSpec,
    build_folds,
    development_table,
    fold_tables,
)

__all__ = [
    "DEFAULT_HIDDEN_WIDTHS",
    "FoldScore",
    "OptionScore",
    "OutOfFoldResiduals",
    "fit_final_model",
    "fit_fold_model",
    "option_label",
    "out_of_fold_residuals",
    "predicted_price_table",
    "prepare_common_table",
    "prepare_feature_table",
    "realized_price_table",
    "score_option",
    "select_best",
    "validation_autocorrelation",
]

DEFAULT_HIDDEN_WIDTHS: tuple[tuple[int, ...], ...] = (
    (32, 16),
    (64, 32),
    (128, 64),
)
"""Candidate network widths: one narrow, one default, one wide."""


@dataclass(frozen=True, slots=True)
class FoldScore:
    """One fold's validation error for one candidate configuration."""

    fold: int
    rows: int
    nll: float
    rmse: float
    mae: float
    best_epoch: int
    epochs_run: int

    def __post_init__(self) -> None:
        if self.fold < 1:
            raise ValueError("Fold index must be at least 1.")
        if self.rows < 1:
            raise ValueError("Fold score must cover at least one row.")
        for name in ("nll", "rmse", "mae"):
            if not math.isfinite(getattr(self, name)):
                raise ValueError(f"Fold {self.fold} has a non-finite {name}.")

    def to_dict(self) -> dict[str, float | int]:
        """Returns a JSON-serialisable record."""
        return {
            "fold": self.fold,
            "rows": self.rows,
            "nll": self.nll,
            "rmse": self.rmse,
            "mae": self.mae,
            "best_epoch": self.best_epoch,
            "epochs_run": self.epochs_run,
        }


@dataclass(frozen=True, slots=True)
class OptionScore:
    """One ``(feature tier, hidden width)`` candidate scored on every fold."""

    tier_key: str
    hidden_sizes: tuple[int, ...]
    folds: tuple[FoldScore, ...]

    def __post_init__(self) -> None:
        if not self.tier_key.strip():
            raise ValueError("A scored option needs a tier key.")
        if not self.hidden_sizes or any(size < 1 for size in self.hidden_sizes):
            raise ValueError("Hidden widths must be positive integers.")
        if not self.folds:
            raise ValueError("A scored option needs at least one fold.")

    @property
    def label(self) -> str:
        """Returns a compact human-readable name."""
        return option_label(self.tier_key, self.hidden_sizes)

    @property
    def mean_nll(self) -> float:
        """Returns the unweighted mean validation NLL across folds."""
        return statistics.fmean(fold.nll for fold in self.folds)

    @property
    def nll_std(self) -> float:
        """Returns the across-fold sample standard deviation of the NLL."""
        return (
            statistics.stdev(fold.nll for fold in self.folds)
            if len(self.folds) > 1
            else 0.0
        )

    @property
    def mean_rmse(self) -> float:
        """Returns the unweighted mean validation RMSE across folds."""
        return statistics.fmean(fold.rmse for fold in self.folds)

    @property
    def mean_mae(self) -> float:
        """Returns the unweighted mean validation MAE across folds."""
        return statistics.fmean(fold.mae for fold in self.folds)

    def to_dict(self) -> dict[str, object]:
        """Returns a JSON-serialisable record."""
        return {
            "tier": self.tier_key,
            "hidden_sizes": list(self.hidden_sizes),
            "label": self.label,
            "mean_nll": self.mean_nll,
            "nll_std": self.nll_std,
            "mean_rmse": self.mean_rmse,
            "mean_mae": self.mean_mae,
            "folds": [fold.to_dict() for fold in self.folds],
        }


@dataclass(frozen=True, slots=True)
class OutOfFoldResiduals:
    """Standardised validation residuals, one row per development hour."""

    timestamps: tuple[datetime, ...]
    standardized: tuple[float, ...]

    def __post_init__(self) -> None:
        if len(self.timestamps) != len(self.standardized):
            raise ValueError(
                "Residuals and timestamps must have the same length."
            )
        if not self.timestamps:
            raise ValueError("At least one residual is required.")
        if any(
            later <= earlier
            for earlier, later in zip(self.timestamps, self.timestamps[1:])
        ):
            raise ValueError("Residuals must be in strictly ascending time.")

    def __len__(self) -> int:
        return len(self.timestamps)


def option_label(tier_key: str, hidden_sizes: tuple[int, ...]) -> str:
    """Returns ``tier + hidden widths`` as one label, e.g. ``domain 64,32``."""
    return f"{tier_key} {'x'.join(str(size) for size in hidden_sizes)}"


def prepare_feature_table(
    dataset: pa.Table,
    source: pa.Table,
    tier: FeatureTier,
) -> pa.Table:
    """
    Returns the complete-case rows for ``tier``.

    Generated tier columns are built from ``source`` when they are absent from
    ``dataset``. Rows missing any tier feature or the target are dropped.
    """
    if not isinstance(dataset, pa.Table):
        raise TypeError(
            f"dataset must be a pyarrow Table, got {type(dataset).__name__}."
        )
    augmented = augment_for_tier(dataset, source, tier)
    return complete_cases(augmented, (*tier.columns, TARGET_COLUMN))


def prepare_common_table(
    dataset: pa.Table,
    source: pa.Table,
    tiers: Sequence[FeatureTier],
) -> pa.Table:
    """
    Returns the rows complete for every candidate tier.

    All candidates must be scored on the same sample, otherwise a tier that
    demands longer lags looks better or worse only because it was evaluated on
    different hours. Every candidate's generated columns are built first, then
    rows missing any candidate feature or the target are dropped.
    """
    if not isinstance(dataset, pa.Table):
        raise TypeError(
            f"dataset must be a pyarrow Table, got {type(dataset).__name__}."
        )
    if not tiers:
        raise ValueError("At least one feature tier is required.")
    table = dataset
    for tier in tiers:
        table = augment_for_tier(table, source, tier)
    columns = tuple(
        dict.fromkeys(
            name for tier in tiers for name in tier.columns
        )
    )
    return complete_cases(table, (*columns, TARGET_COLUMN))


def fit_fold_model(
    table: pa.Table,
    tier: FeatureTier,
    fold_index: int,
    hidden_sizes: tuple[int, ...],
    config: MLPConfig,
    spec: TimeSplitSpec = DEFAULT_SPLIT,
) -> tuple[HeteroscedasticModel, pa.Table, pa.Table]:
    """
    Fits one fold and returns ``(model, training, validation)``.

    The seed is ``config.seed + fold_index`` so two folds never share the same
    initial weights. The scaler and early-stopping signal come from the fold's
    training prefix and validation month only.
    """
    training, validation = fold_tables(table, fold_index, spec)
    fitted = HeteroscedasticModel.fit(
        training,
        validation,
        config=replace(
            config,
            hidden_sizes=tuple(hidden_sizes),
            seed=config.seed + fold_index,
        ),
        feature_columns=tier.columns,
        target_column=TARGET_COLUMN,
    )
    return fitted, training, validation


def score_option(
    table: pa.Table,
    tier: FeatureTier,
    hidden_sizes: tuple[int, ...],
    config: MLPConfig,
    spec: TimeSplitSpec = DEFAULT_SPLIT,
) -> OptionScore:
    """
    Scores one candidate on every walk-forward validation fold.

    ``table`` must already be complete for ``tier`` (see
    :func:`prepare_feature_table`). Callers must only pass development rows.
    """
    folds: list[FoldScore] = []
    for fold in build_folds(spec):
        fitted, _, validation = fit_fold_model(
            table, tier, fold.index, hidden_sizes, config, spec
        )
        metrics = fitted.evaluate(validation)
        folds.append(
            FoldScore(
                fold=fold.index,
                rows=validation.num_rows,
                nll=metrics.nll,
                rmse=metrics.rmse,
                mae=metrics.mae,
                best_epoch=fitted.history.best_epoch,
                epochs_run=fitted.history.epochs_run,
            )
        )
    return OptionScore(
        tier_key=tier.key,
        hidden_sizes=tuple(hidden_sizes),
        folds=tuple(folds),
    )


def select_best(scores: Sequence[OptionScore]) -> OptionScore:
    """
    Returns the candidate with the lowest mean validation NLL.

    Ties break on mean RMSE, then tier key and width, so selection is
    deterministic.
    """
    if not scores:
        raise ValueError("At least one scored option is required.")
    return min(
        scores,
        key=lambda score: (
            score.mean_nll,
            score.mean_rmse,
            score.tier_key,
            score.hidden_sizes,
        ),
    )


def out_of_fold_residuals(
    table: pa.Table,
    tier: FeatureTier,
    hidden_sizes: tuple[int, ...],
    config: MLPConfig,
    spec: TimeSplitSpec = DEFAULT_SPLIT,
) -> OutOfFoldResiduals:
    """
    Returns each validation fold's standardised residuals in time order.

    A residual is ``(actual - mean) / std`` at the forecast issue hour. Folds
    are contiguous months, so the concatenated series preserves hour-to-hour
    adjacency within a month and across fold boundaries.
    """
    timestamps: list[datetime] = []
    standardized: list[float] = []
    for fold in build_folds(spec):
        fitted, _, validation = fit_fold_model(
            table, tier, fold.index, hidden_sizes, config, spec
        )
        mean, variance = fitted.predict(validation)
        target = target_vector(validation, TARGET_COLUMN).squeeze(1)
        residual = (
            (target.to(mean.dtype) - mean) / variance.sqrt()
        ).tolist()
        fold_timestamps = validation[TIMESTAMP_COLUMN].to_pylist()
        rows = sorted(
            zip(fold_timestamps, residual, strict=True),
            key=lambda row: row[0],
        )
        timestamps.extend(row[0] for row in rows)
        standardized.extend(row[1] for row in rows)
    return OutOfFoldResiduals(
        timestamps=tuple(timestamps),
        standardized=tuple(standardized),
    )


def validation_autocorrelation(residuals: OutOfFoldResiduals) -> float:
    """Estimates the AR(1) coefficient of the out-of-fold residuals."""
    return estimate_error_autocorrelation(
        residuals.standardized, residuals.timestamps
    )


def fit_final_model(
    table: pa.Table,
    tier: FeatureTier,
    hidden_sizes: tuple[int, ...],
    config: MLPConfig,
    spec: TimeSplitSpec = DEFAULT_SPLIT,
) -> tuple[HeteroscedasticModel, int]:
    """
    Fits the frozen configuration on the full development window.

    The last fold's validation month sets the epoch budget: its best epoch is
    the number of epochs the final fit runs. Returns ``(model, epochs)``.
    """
    last_fold = build_folds(spec)[-1]
    probe, _, _ = fit_fold_model(
        table, tier, last_fold.index, hidden_sizes, config, spec
    )
    epochs = max(probe.history.best_epoch, 1)

    development = development_table(table, spec)
    if development.num_rows != table.num_rows:
        raise ValueError(
            "Final training expects a development-only table; "
            f"got {table.num_rows} rows but {development.num_rows} are in "
            "the development window."
        )
    final_config = replace(
        config,
        hidden_sizes=tuple(hidden_sizes),
        max_epochs=epochs,
        patience=epochs + 1,
        seed=config.seed + last_fold.index,
    )
    model = HeteroscedasticModel.fit(
        development,
        development,
        config=final_config,
        feature_columns=tier.columns,
        target_column=TARGET_COLUMN,
    )
    return model, epochs


def predicted_price_table(
    model: HeteroscedasticModel,
    table: pa.Table,
    *,
    add_vat: bool = True,
) -> pa.Table:
    """
    Returns predicted delivery-hour prices with their standard deviation.

    Rows of ``table`` are forecast issue hours whose target is the next hour's
    price, so timestamps move forward one hour to the delivery time. Columns
    are ``timestamp_utc``, ``spot_price_c_kwh``, and ``spot_price_std_c_kwh``,
    sorted by time. With ``add_vat`` the moments are VAT-inclusive, matching
    the offer catalog.
    """
    mean, variance = model.predict(table)
    prices = pa.table(
        {
            TIMESTAMP_COLUMN: table[TIMESTAMP_COLUMN],
            "spot_price_c_kwh": pa.array(mean.tolist(), type=pa.float64()),
            "spot_price_std_c_kwh": pa.array(
                variance.sqrt().tolist(), type=pa.float64()
            ),
        }
    )
    prices = shift_to_delivery(prices)
    prices = prices.sort_by(TIMESTAMP_COLUMN)
    return add_fi_vat(prices) if add_vat else prices


def realized_price_table(holdout: pa.Table) -> pa.Table:
    """
    Returns realised delivery-hour prices from the holdout targets.

    Row ``t``'s target is the price at ``t + 1h``; the table uses that delivery
    timestamp. Prices are VAT-inclusive. The standard deviation is omitted
    because a realised path has no forecast uncertainty.
    """
    prices = pa.table(
        {
            TIMESTAMP_COLUMN: holdout[TIMESTAMP_COLUMN],
            "spot_price_c_kwh": holdout[TARGET_COLUMN].cast(pa.float64()),
        }
    )
    prices = shift_to_delivery(prices)
    prices = prices.sort_by(TIMESTAMP_COLUMN)
    return add_fi_vat(prices)


def price_table_summary(prices: pa.Table) -> dict[str, object]:
    """Returns row count, window, and price moments for a price table."""
    return {
        "rows": prices.num_rows,
        "first_utc": _iso(pc.min(prices[TIMESTAMP_COLUMN]).as_py()),
        "last_utc": _iso(pc.max(prices[TIMESTAMP_COLUMN]).as_py()),
        "mean_price_c_kwh": float(
            pc.mean(prices["spot_price_c_kwh"]).as_py()
        ),
        "min_price_c_kwh": float(
            pc.min(prices["spot_price_c_kwh"]).as_py()
        ),
        "max_price_c_kwh": float(
            pc.max(prices["spot_price_c_kwh"]).as_py()
        ),
    }


def _iso(timestamp: datetime) -> str:
    return timestamp.isoformat().replace("+00:00", "Z")
