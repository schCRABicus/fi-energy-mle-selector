"""The expanded tier's lagged raw fundamentals and squared domain features.

The expanded tier is the uncurated comparison arm of the Phase 3 ablation. It
keeps the 24 domain features and appends exact 1h/24h/168h lags of the raw
fundamentals plus a squared term for every domain feature.
"""

from __future__ import annotations

import pyarrow as pa
import pyarrow.compute as pc

from fi_energy.datasets.alignment import TIMESTAMP_COLUMN
from fi_energy.features.schema import FEATURE_COLUMNS, FEATURE_SPECS
from fi_energy.features.schema import RAW_FEATURE_COLUMNS
from fi_energy.features.spec import FeatureSpec
from fi_energy.features.tier import (
    FLOAT32,
    FeatureTier,
    lag_by_timestamp,
    require_columns,
)

__all__ = [
    "EXPANDED_LAG_HOURS",
    "EXPANDED_SPECS",
    "EXPANDED_TIER",
    "augment_with_expanded_features",
    "expanded_feature_names",
    "expanded_specs",
]

EXPANDED_LAG_HOURS: tuple[int, ...] = (1, 24, 168)
"""Exact past horizons, in hours, of the raw fundamentals."""


def expanded_specs() -> tuple[FeatureSpec, ...]:
    """Returns specs for the lag and squared columns added by the tier."""
    lags = tuple(
        FeatureSpec(
            name=f"{name}_lag_{hours}h",
            inputs=(name,),
            description=(
                f"{name} observed {hours} "
                f"hour{'s' if hours != 1 else ''} before the issue time."
            ),
        )
        for name in RAW_FEATURE_COLUMNS
        for hours in EXPANDED_LAG_HOURS
    )
    squares = tuple(
        FeatureSpec(
            name=f"{name}_squared",
            inputs=(name,),
            description=f"{name} squared.",
        )
        for name in FEATURE_COLUMNS
    )
    return lags + squares


def expanded_feature_names() -> tuple[str, ...]:
    """Returns the lag and squared column names added by the expanded tier."""
    return tuple(spec.name for spec in expanded_specs())


_GENERATED_SPECS = expanded_specs()
EXPANDED_SPECS = FEATURE_SPECS + _GENERATED_SPECS
"""The 24 domain specs plus the expanded tier's generated specs."""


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
    require_columns(source, (TIMESTAMP_COLUMN, *RAW_FEATURE_COLUMNS))
    require_columns(dataset, (TIMESTAMP_COLUMN, *FEATURE_COLUMNS))
    if source.num_rows == 0:
        raise ValueError("The lag source has no rows.")

    table = dataset
    for name in RAW_FEATURE_COLUMNS:
        for hours in EXPANDED_LAG_HOURS:
            table = table.append_column(
                f"{name}_lag_{hours}h",
                pc.cast(
                    lag_by_timestamp(source, dataset, name, hours), FLOAT32
                ),
            )
    for name in FEATURE_COLUMNS:
        column = pc.cast(table[name], FLOAT32)
        table = table.append_column(
            f"{name}_squared",
            pc.cast(pc.multiply(column, column), FLOAT32),
        )
    return table


EXPANDED_TIER = FeatureTier(
    key="expanded",
    label="Expanded noisy features",
    description=(
        "The 24 domain features plus 1h/24h/168h lags of the 12 raw "
        "fundamentals and squared terms for every domain feature."
    ),
    specs=EXPANDED_SPECS,
    generated_specs=_GENERATED_SPECS,
    augment=augment_with_expanded_features,
)
