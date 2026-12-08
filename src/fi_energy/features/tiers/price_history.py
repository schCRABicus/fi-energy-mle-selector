"""Past-only spot-price lags and rolling moments for the price-history tier.

These features are generated from the cleaned source table rather than from
the stored training dataset, because the source holds the full price series
while the dataset keeps only the next-hour target. Every column is observed at
or before the forecast issue hour, so the target never becomes an input.
"""

from __future__ import annotations

import pyarrow as pa
import pyarrow.compute as pc

from fi_energy.datasets.alignment import TIMESTAMP_COLUMN
from fi_energy.features.schema import FEATURE_SPECS, SOURCE_TARGET_COLUMN
from fi_energy.features.spec import FeatureSpec
from fi_energy.features.tier import (
    FLOAT32,
    FeatureTier,
    lag_by_timestamp,
    require_columns,
)

__all__ = [
    "PRICE_HISTORY_LAG_HOURS",
    "PRICE_HISTORY_ROLLING_HOURS",
    "PRICE_HISTORY_SPECS",
    "PRICE_HISTORY_TIER",
    "augment_with_price_history",
    "price_history_feature_names",
    "price_history_specs",
]

PRICE_HISTORY_LAG_HOURS: tuple[int, ...] = (0, 1, 2, 24, 168)
"""Exact past horizons, in hours, of the spot price itself."""

PRICE_HISTORY_ROLLING_HOURS: tuple[int, ...] = (24, 168)
"""Trailing windows, in hours, summarised by mean and standard deviation."""

_PRICE_PREFIX = "spot_price"
_PRICE_CHANGE = f"{_PRICE_PREFIX}_change_1h"


def _hours_label(hours: int) -> str:
    return f"{hours} hour{'s' if hours != 1 else ''}"


def price_history_specs() -> tuple[FeatureSpec, ...]:
    """Returns specs for the past-only spot-price columns added by the tier."""
    lags = tuple(
        FeatureSpec(
            name=f"{_PRICE_PREFIX}_lag_{hours}h",
            inputs=(SOURCE_TARGET_COLUMN,),
            description=(
                f"Spot price observed {_hours_label(hours)} before the "
                "issue time."
            ),
        )
        for hours in PRICE_HISTORY_LAG_HOURS
    )
    change = FeatureSpec(
        name=_PRICE_CHANGE,
        inputs=(f"{_PRICE_PREFIX}_lag_0h", f"{_PRICE_PREFIX}_lag_1h"),
        description="Change in spot price over the last hour.",
    )
    moments = tuple(
        FeatureSpec(
            name=f"{_PRICE_PREFIX}_{statistic}_{window}h",
            inputs=tuple(
                f"{_PRICE_PREFIX}_lag_{hours}h" for hours in range(window)
            ),
            description=(
                f"Trailing {_hours_label(window)} spot-price "
                f"{'mean' if statistic == 'mean' else 'population standard deviation'}."
            ),
        )
        for window in PRICE_HISTORY_ROLLING_HOURS
        for statistic in ("mean", "std")
    )
    return (*lags, change, *moments)


def price_history_feature_names() -> tuple[str, ...]:
    """Returns the past-only spot-price columns added by the price tier."""
    return tuple(spec.name for spec in price_history_specs())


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
    require_columns(source, (TIMESTAMP_COLUMN, SOURCE_TARGET_COLUMN))
    require_columns(dataset, (TIMESTAMP_COLUMN,))
    if source.num_rows == 0:
        raise ValueError("The price source has no rows.")

    longest = max((*PRICE_HISTORY_LAG_HOURS, *PRICE_HISTORY_ROLLING_HOURS))
    lags = {
        hours: pc.cast(
            lag_by_timestamp(source, dataset, SOURCE_TARGET_COLUMN, hours),
            FLOAT32,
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
        pc.cast(pc.subtract(lags[0], lags[1]), FLOAT32),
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


def _rolling_moments(
    lags: dict[int, pa.ChunkedArray | pa.Array],
    window: int,
) -> tuple[pa.ChunkedArray | pa.Array, pa.ChunkedArray | pa.Array]:
    """Returns the trailing mean and population standard deviation."""
    members = [lags[hours] for hours in range(window)]
    total = members[0]
    for member in members[1:]:
        total = pc.add(total, member)
    divisor = pa.scalar(float(window), type=FLOAT32)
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
    return pc.cast(mean, FLOAT32), pc.cast(pc.sqrt(variance), FLOAT32)


def _append_if_missing(
    table: pa.Table,
    name: str,
    column: pa.ChunkedArray | pa.Array,
) -> pa.Table:
    if name in table.column_names:
        return table
    return table.append_column(name, column)


_GENERATED_SPECS = price_history_specs()
PRICE_HISTORY_SPECS = FEATURE_SPECS + _GENERATED_SPECS
"""The 24 domain specs plus the price-history tier's generated specs."""


PRICE_HISTORY_TIER = FeatureTier(
    key="price_history",
    label="24 domain features + price history",
    description=(
        "The complete Phase 2 feature set plus past-only spot prices: the "
        "current hour, 1h/2h/24h/168h lags, the 1h change, and 24h/168h "
        "rolling means and standard deviations."
    ),
    specs=PRICE_HISTORY_SPECS,
    generated_specs=_GENERATED_SPECS,
    augment=augment_with_price_history,
)
