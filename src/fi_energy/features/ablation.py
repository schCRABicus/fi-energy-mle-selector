"""Feature sets for the Phase 3 three-tier feature ablation.

The ablation asks whether the 24 domain-engineered features generalize better
than a small basic set and than an expanded, uncurated set. This module owns
the three column lists and the deterministic transformations that build the
expanded tier, so the experiment's definitions are testable outside the
training script.
"""

from __future__ import annotations

from dataclasses import dataclass

import pyarrow as pa
import pyarrow.compute as pc

from fi_energy.datasets.alignment import TIMESTAMP_COLUMN
from fi_energy.features.dataset import (
    FEATURE_COLUMNS,
    RAW_FEATURE_COLUMNS,
)

__all__ = [
    "BASIC_FEATURE_COLUMNS",
    "EXPANDED_LAG_HOURS",
    "FEATURE_TIERS",
    "FeatureTier",
    "augment_with_expanded_features",
    "complete_cases",
    "expanded_feature_names",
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
