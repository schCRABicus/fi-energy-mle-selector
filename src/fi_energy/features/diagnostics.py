"""Data-quality summaries for the Phase 2 feature build.

Diagnostics describe the raw source and the corrections a computation applies;
they are reporting concerns, not feature definitions.
"""

from __future__ import annotations

from typing import Any

import pyarrow as pa
import pyarrow.compute as pc

from fi_energy.features.computations._support import (
    CONSUMPTION_COLUMN,
    COS_HOUR,
    COS_MONTH,
    FLOAT32,
    HEATING_DEGREE_HOURS,
    IS_FI_PUBLIC_HOLIDAY,
    IS_WEEKEND,
    SIN_HOUR,
    SIN_MONTH,
    TEMP_ROLLING_24H,
    TEMP_ROLLING_72H,
    TEMPERATURE_COLUMN,
    TIMESTAMP_COLUMN,
    WIND_CAPACITY_COLUMN,
    WIND_CAPACITY_FACTOR,
    WIND_COLUMN,
    WIND_PENETRATION_RATIO,
    ZERO32,
    fi_holidays,
    heating_degree_hours,
    local_timestamps,
    require_columns,
    require_numeric,
    zero_count,
)

__all__ = [
    "calendar_diagnostics",
    "feature_diagnostics",
    "thermal_demand_diagnostics",
    "wind_ratio_diagnostics",
]

_WIND_FEATURES = frozenset({WIND_PENETRATION_RATIO, WIND_CAPACITY_FACTOR})
_THERMAL_FEATURES = frozenset(
    {HEATING_DEGREE_HOURS, TEMP_ROLLING_24H, TEMP_ROLLING_72H}
)
_CALENDAR_FEATURES = frozenset(
    {SIN_HOUR, COS_HOUR, SIN_MONTH, COS_MONTH, IS_WEEKEND, IS_FI_PUBLIC_HOLIDAY}
)

_WEEKEND_START = 5  # Monday is 0 in pyarrow's day_of_week, so Saturday is 5.


def feature_diagnostics(
    source: pa.Table,
    feature_names: tuple[str, ...],
) -> dict[str, dict[str, Any]]:
    """Returns diagnostics for each source domain present in the catalog."""
    present = set(feature_names)
    diagnostics: dict[str, dict[str, Any]] = {}
    if _WIND_FEATURES <= present:
        diagnostics["wind_ratios"] = wind_ratio_diagnostics(source)
    if _THERMAL_FEATURES <= present:
        diagnostics["thermal_demand"] = thermal_demand_diagnostics(source)
    if _CALENDAR_FEATURES <= present:
        diagnostics["calendar"] = calendar_diagnostics(source)
    return diagnostics


def wind_ratio_diagnostics(source: pa.Table) -> dict[str, Any]:
    """Summarises the corrections applied while computing the wind ratios."""
    require_columns(
        source,
        (WIND_COLUMN, CONSUMPTION_COLUMN, WIND_CAPACITY_COLUMN),
    )
    for name in (WIND_COLUMN, CONSUMPTION_COLUMN, WIND_CAPACITY_COLUMN):
        require_numeric(source, name)

    wind = pc.cast(source[WIND_COLUMN], FLOAT32)
    negative = pc.fill_null(pc.less(wind, ZERO32), False)
    negative_count = int(
        pc.sum(pc.cast(negative, pa.int64())).as_py() or 0
    )
    negative_values = pc.filter(wind, negative)
    negative_min = (
        pc.min(negative_values).as_py() if negative_count else None
    )

    return {
        "negative_wind_count": negative_count,
        "negative_wind_min_mw": negative_min,
        "zero_denominators": {
            WIND_PENETRATION_RATIO: zero_count(source[CONSUMPTION_COLUMN]),
            WIND_CAPACITY_FACTOR: zero_count(source[WIND_CAPACITY_COLUMN]),
        },
    }


def thermal_demand_diagnostics(source: pa.Table) -> dict[str, Any]:
    """Summarises the temperature input and the heating demand it implies."""
    require_columns(source, (TEMPERATURE_COLUMN,))
    require_numeric(source, TEMPERATURE_COLUMN)

    temperature = source[TEMPERATURE_COLUMN]
    degree_hours = heating_degree_hours(temperature)
    heating = pc.fill_null(pc.greater(degree_hours, ZERO32), False)
    return {
        "temperature_nulls": temperature.null_count,
        "heating_hours": int(
            pc.sum(pc.cast(heating, pa.int64())).as_py() or 0
        ),
        "max_heating_degree_hours": (
            None
            if degree_hours.null_count == len(degree_hours)
            else pc.max(degree_hours).as_py()
        ),
    }


def calendar_diagnostics(source: pa.Table) -> dict[str, Any]:
    """Summarises the local calendar and the hours it flags."""
    require_columns(source, (TIMESTAMP_COLUMN,))
    local = local_timestamps(source)
    dates = [value.date() for value in local.to_pylist()]
    calendar = fi_holidays(dates)
    weekend = pc.greater_equal(pc.day_of_week(local), _WEEKEND_START)
    return {
        "weekend_hours": int(
            pc.sum(pc.cast(weekend, pa.int64())).as_py() or 0
        ),
        "holiday_hours": sum(1 for day in dates if day in calendar),
        "distinct_holidays": len(
            {day for day in dates if day in calendar}
        ),
    }
