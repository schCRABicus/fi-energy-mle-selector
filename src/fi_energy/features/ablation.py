"""Feature sets for the Phase 3 ablation and the Iteration 2 price tier.

The ablation asks whether the 24 domain-engineered features generalize better
than a small basic set and than an expanded, uncurated set. This module owns
the three ablation column lists and the deterministic transformations that
build the expanded tier. It also owns the price-history tier: past-only spot
price lags and rolling moments, which are built separately from the expanded
tier so their effect can be measured on its own.
"""

from __future__ import annotations

from dataclasses import dataclass

import pyarrow as pa
import pyarrow.compute as pc

from fi_energy.datasets.alignment import TIMESTAMP_COLUMN
from fi_energy.features.dataset import (
    FEATURE_COLUMNS,
    RAW_FEATURE_COLUMNS,
    SOURCE_TARGET_COLUMN,
)

__all__ = [
    "BASIC_FEATURE_COLUMNS",
    "EXPANDED_LAG_HOURS",
    "FEATURE_TIER_REGISTRY",
    "FEATURE_TIERS",
    "FeatureTier",
    "PRICE_HISTORY_LAG_HOURS",
    "PRICE_HISTORY_ROLLING_HOURS",
    "PRICE_HISTORY_TIER",
    "augment_for_tier",
    "augment_with_expanded_features",
    "augment_with_price_history",
    "complete_cases",
    "expanded_feature_names",
    "price_history_feature_names",
]

BASIC_FEATURE_COLUMNS: tuple[str, ...] = (
    "wind_mw",
    "consumption_mw",
    "helsinki_temperature_c",
    "sin_hour",
    "cos_hour",
    "is_weekend",
)
"""Six direct signals: wind supply, demand, temperature, and calendar."""

EXPANDED_LAG_HOURS: tuple[int, ...] = (1, 24, 168)
"""Exact past horizons, in hours, of the raw fundamentals."""

PRICE_HISTORY_LAG_HOURS: tuple[int, ...] = (0, 1, 2, 24, 168)
"""Exact past horizons, in hours, of the spot price itself."""

PRICE_HISTORY_ROLLING_HOURS: tuple[int, ...] = (24, 168)
"""Trailing windows, in hours, summarised by mean and standard deviation."""

_PRICE_PREFIX = "spot_price"
_PRICE_CHANGE = f"{_PRICE_PREFIX}_change_1h"
_FLOAT32 = pa.float32()


@dataclass(frozen=True, slots=True)
class FeatureTier:
    """One feature set in the ablation, with its fixed column order."""

    key: str
    label: str
    description: str
    columns: tuple[str, ...]


def expanded_feature_names() -> tuple[str, ...]:
    """Returns the lag and squared column names added by the expanded tier."""
    lags = tuple(
        f"{name}_lag_{hours}h"
        for name in RAW_FEATURE_COLUMNS
        for hours in EXPANDED_LAG_HOURS
    )
    squares = tuple(f"{name}_squared" for name in FEATURE_COLUMNS)
    return lags + squares


def price_history_feature_names() -> tuple[str, ...]:
    """Returns the past-only spot-price columns added by the price tier."""
    lags = tuple(
        f"{_PRICE_PREFIX}_lag_{hours}h"
        for hours in PRICE_HISTORY_LAG_HOURS
    )
    moments = tuple(
        f"{_PRICE_PREFIX}_{statistic}_{hours}h"
        for hours in PRICE_HISTORY_ROLLING_HOURS
        for statistic in ("mean", "std")
    )
    return lags + (_PRICE_CHANGE, *moments)


def _feature_tiers() -> tuple[FeatureTier, ...]:
    return (
        FeatureTier(
            key="basic",
            label="6 basic features",
            description=(
                "Direct supply, demand, temperature, and calendar signals; "
                "no domain-engineered ratios, rolling means, or interactions."
            ),
            columns=BASIC_FEATURE_COLUMNS,
        ),
        FeatureTier(
            key="domain",
            label="24 domain-engineered features",
            description=(
                "The complete Phase 2 feature set: 12 raw fundamentals plus "
                "wind ratios, thermal demand, interaction, and calendar "
                "encodings."
            ),
            columns=FEATURE_COLUMNS,
        ),
        FeatureTier(
            key="expanded",
            label="Expanded noisy features",
            description=(
                "The 24 domain features plus 1h/24h/168h lags of the 12 raw "
                "fundamentals and squared terms for every domain feature."
            ),
            columns=FEATURE_COLUMNS + expanded_feature_names(),
        ),
    )


FEATURE_TIERS: tuple[FeatureTier, ...] = _feature_tiers()
"""The three ablation tiers, ordered from smallest to largest."""

PRICE_HISTORY_TIER = FeatureTier(
    key="price_history",
    label="24 domain features + price history",
    description=(
        "The complete Phase 2 feature set plus past-only spot prices: the "
        "current hour, 1h/2h/24h/168h lags, the 1h change, and 24h/168h "
        "rolling means and standard deviations."
    ),
    columns=FEATURE_COLUMNS + price_history_feature_names(),
)
"""The Iteration 2 price-history tier, kept outside the three-tier ablation."""

FEATURE_TIER_REGISTRY: tuple[FeatureTier, ...] = (
    *FEATURE_TIERS,
    PRICE_HISTORY_TIER,
)
"""Every named feature tier, including the Iteration 2 price-history tier."""


def augment_with_expanded_features(
    dataset: pa.Table,
    source: pa.Table,
) -> pa.Table:
    """
    Appends lagged raw fundamentals and squared domain features to ``dataset``.

    Every lag is looked up at the exact timestamp ``t - hours`` in ``source``,
    so a missing intermediate hour stays null instead of silently shifting the
    window. The source values must already be aligned to the same hourly UTC
    index as the dataset. Future rows never enter a lag: row ``t`` can only
    read timestamps strictly before ``t``.

    Raises:
        TypeError: If either argument is not a pyarrow Table.
        ValueError: If a required column is missing or the source is empty.
    """
    if not isinstance(dataset, pa.Table):
        raise TypeError(
            f"dataset must be a pyarrow Table, got {type(dataset).__name__}."
        )
    if not isinstance(source, pa.Table):
        raise TypeError(
            f"source must be a pyarrow Table, got {type(source).__name__}."
        )
    _require_columns(source, (TIMESTAMP_COLUMN, *RAW_FEATURE_COLUMNS))
    _require_columns(dataset, (TIMESTAMP_COLUMN, *FEATURE_COLUMNS))
    if source.num_rows == 0:
        raise ValueError("The lag source has no rows.")

    table = dataset
    for name in RAW_FEATURE_COLUMNS:
        for hours in EXPANDED_LAG_HOURS:
            table = table.append_column(
                f"{name}_lag_{hours}h",
                pc.cast(_lag(source, dataset, name, hours), _FLOAT32),
            )
    for name in FEATURE_COLUMNS:
        column = pc.cast(table[name], _FLOAT32)
        table = table.append_column(
            f"{name}_squared",
            pc.cast(pc.multiply(column, column), _FLOAT32),
        )
    return table


def augment_with_price_history(
    dataset: pa.Table,
    source: pa.Table,
) -> pa.Table:
    """
    Appends past-only spot-price lags and trailing moments to ``dataset``.

    Row ``t`` reads the price at ``t``, ``t - 1h``, ..., ``t - 168h`` from
    ``source`` by exact timestamp lookup. The target of row ``t`` is the price
    at ``t + 1h``, so every added column is observed before the target and the
    next-hour target never becomes an input.

    A lag is null when the exact source hour is absent. Rolling means and
    standard deviations are null unless every hour in the window is present,
    so a gap is never silently skipped. All added columns are ``float32``.

    Raises:
        TypeError: If either argument is not a pyarrow Table.
        ValueError: If a required column is missing or the source is empty.
    """
    if not isinstance(dataset, pa.Table):
        raise TypeError(
            f"dataset must be a pyarrow Table, got {type(dataset).__name__}."
        )
    if not isinstance(source, pa.Table):
        raise TypeError(
            f"source must be a pyarrow Table, got {type(source).__name__}."
        )
    _require_columns(source, (TIMESTAMP_COLUMN, SOURCE_TARGET_COLUMN))
    _require_columns(dataset, (TIMESTAMP_COLUMN,))
    if source.num_rows == 0:
        raise ValueError("The price source has no rows.")

    longest = max((*PRICE_HISTORY_LAG_HOURS, *PRICE_HISTORY_ROLLING_HOURS))
    lags = {
        hours: pc.cast(
            _lag(source, dataset, SOURCE_TARGET_COLUMN, hours), _FLOAT32
        )
        for hours in range(longest + 1)
    }

    table = dataset
    for hours in PRICE_HISTORY_LAG_HOURS:
        table = _append_if_missing(
            table, f"{_PRICE_PREFIX}_lag_{hours}h", lags[hours]
        )
    table = _append_if_missing(
        table,
        _PRICE_CHANGE,
        pc.cast(pc.subtract(lags[0], lags[1]), _FLOAT32),
    )
    for window in PRICE_HISTORY_ROLLING_HOURS:
        mean, stddev = _rolling_moments(lags, window)
        table = _append_if_missing(
            table, f"{_PRICE_PREFIX}_mean_{window}h", mean
        )
        table = _append_if_missing(
            table, f"{_PRICE_PREFIX}_std_{window}h", stddev
        )
    return table


def augment_for_tier(
    dataset: pa.Table,
    source: pa.Table,
    tier: FeatureTier,
) -> pa.Table:
    """
    Builds whichever generated features ``tier`` needs and are absent.

    The expanded and price-history tiers are generated independently, so a
    price-history comparison does not inherit the expanded tier's 84 columns.
    A basic or domain table needs no generation and is returned unchanged.
    """
    if not isinstance(tier, FeatureTier):
        raise TypeError(
            f"tier must be a FeatureTier, got {type(tier).__name__}."
        )
    missing = set(tier.columns) - set(dataset.column_names)
    if not missing:
        return dataset
    table = dataset
    if missing & set(expanded_feature_names()):
        table = augment_with_expanded_features(table, source)
    if missing & set(price_history_feature_names()):
        table = augment_with_price_history(table, source)
    return table


def complete_cases(
    table: pa.Table,
    columns: tuple[str, ...],
) -> pa.Table:
    """Returns rows where every named column is non-null and finite."""
    _require_columns(table, columns)
    mask = pa.array([True] * table.num_rows, type=pa.bool_())
    for name in columns:
        column = table[name]
        valid = pc.is_valid(column)
        if pa.types.is_floating(column.type):
            valid = pc.and_(valid, pc.is_finite(column))
        mask = pc.and_(mask, valid)
    return table.filter(mask)


def _rolling_moments(
    lags: dict[int, pa.ChunkedArray | pa.Array],
    window: int,
) -> tuple[pa.ChunkedArray | pa.Array, pa.ChunkedArray | pa.Array]:
    """Returns the trailing mean and population standard deviation."""
    members = [lags[hours] for hours in range(window)]
    total = members[0]
    for member in members[1:]:
        total = pc.add(total, member)
    divisor = pa.scalar(float(window), type=_FLOAT32)
    mean = pc.divide(total, divisor)

    squared_deviation = None
    for member in members:
        deviation = pc.subtract(member, mean)
        term = pc.multiply(deviation, deviation)
        squared_deviation = (
            term
            if squared_deviation is None
            else pc.add(squared_deviation, term)
        )
    assert squared_deviation is not None
    variance = pc.divide(squared_deviation, divisor)
    return pc.cast(mean, _FLOAT32), pc.cast(pc.sqrt(variance), _FLOAT32)


def _append_if_missing(
    table: pa.Table,
    name: str,
    column: pa.ChunkedArray | pa.Array,
) -> pa.Table:
    if name in table.column_names:
        return table
    return table.append_column(name, column)


def _lag(
    source: pa.Table,
    target: pa.Table,
    column: str,
    hours: int,
) -> pa.ChunkedArray | pa.Array:
    shifted = pc.subtract(
        target[TIMESTAMP_COLUMN],
        pa.scalar(hours * 3600, type=pa.duration("s")),
    )
    indices = pc.index_in(shifted, value_set=source[TIMESTAMP_COLUMN])
    return pc.take(source[column], indices)


def _require_columns(table: pa.Table, names: tuple[str, ...]) -> None:
    missing = [name for name in names if name not in table.column_names]
    if missing:
        raise ValueError("Table is missing column(s): " + ", ".join(missing))
