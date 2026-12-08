"""Shared column names and low-level array helpers for feature computations."""

from __future__ import annotations

import math
from datetime import date

import holidays
import pyarrow as pa
import pyarrow.compute as pc

from fi_energy.datasets.alignment import TIMESTAMP_COLUMN

__all__ = [
    "TIMESTAMP_COLUMN",
]

# Source columns observed at the forecast issue hour.
WIND_COLUMN = "wind_mw"
WIND_CAPACITY_COLUMN = "wind_capacity_mw"
CONSUMPTION_COLUMN = "consumption_mw"
NUCLEAR_COLUMN = "nuclear_mw"
HYDRO_COLUMN = "hydro_mw"
SE1_FLOW_COLUMN = "se1_flow_mw"
SE3_FLOW_COLUMN = "se3_flow_mw"
EE_FLOW_COLUMN = "ee_flow_mw"
TEMPERATURE_COLUMN = "helsinki_temperature_c"
VAASA_TEMPERATURE_COLUMN = "vaasa_temperature_c"
OULU_TEMPERATURE_COLUMN = "oulu_temperature_c"
HELSINKI_RADIATION_COLUMN = "helsinki_radiation_wm2"

# Derived columns.
WIND_PENETRATION_RATIO = "wind_penetration_ratio"
WIND_CAPACITY_FACTOR = "wind_capacity_factor"
HEATING_DEGREE_HOURS = "heating_degree_hours"
TEMP_ROLLING_24H = "temp_rolling_24h"
TEMP_ROLLING_72H = "temp_rolling_72h"
WIND_TEMP_INTERACTION = "wind_temp_interaction"
SIN_HOUR = "sin_hour"
COS_HOUR = "cos_hour"
SIN_MONTH = "sin_month"
COS_MONTH = "cos_month"
IS_WEEKEND = "is_weekend"
IS_FI_PUBLIC_HOLIDAY = "is_fi_public_holiday"

# Domain constants shared by computations and reporting.
HEATING_BASE_TEMPERATURE_C = 17.0
LOCAL_TIMEZONE = "Europe/Helsinki"
HOLIDAY_COUNTRY = "FI"

FLOAT32 = pa.float32()
FLOAT64 = pa.float64()
ZERO32 = pa.scalar(0.0, type=FLOAT32)
ZERO64 = pa.scalar(0.0, type=FLOAT64)
ZERO_INT = pa.scalar(0, type=pa.int64())
NULL32 = pa.scalar(None, type=FLOAT32)
NULL64 = pa.scalar(None, type=FLOAT64)
_HOURS_PER_DAY = 24.0
_MONTHS_PER_YEAR = 12.0
_WEEKEND_START = 5  # Monday is 0 in pyarrow's day_of_week, so Saturday is 5.
_ARRAY_TYPES = (pa.Array, pa.ChunkedArray)


def require_columns(table: pa.Table, names: tuple[str, ...]) -> None:
    """Raises ``ValueError`` naming any absent column."""
    missing = [name for name in names if name not in table.column_names]
    if missing:
        raise ValueError(
            f"Table is missing required column(s): {', '.join(missing)}."
        )


def require_numeric(table: pa.Table, name: str) -> None:
    """Raises ``ValueError`` unless ``name`` holds integer or float values."""
    dtype = table.schema.field(name).type
    if not is_numeric(dtype):
        raise ValueError(
            f"Column {name!r} must be numeric (integer or floating), got "
            f"{dtype}."
        )


def is_numeric(dtype: pa.DataType) -> bool:
    """Returns whether ``dtype`` is an integer or floating Arrow type."""
    return bool(pa.types.is_integer(dtype) or pa.types.is_floating(dtype))


def safe_ratio(
    numerator: pa.Array | pa.ChunkedArray,
    denominator: pa.Array | pa.ChunkedArray,
) -> pa.Array | pa.ChunkedArray:
    """
    Divides two numeric Arrow arrays, returning a float32 ratio.

    Nulls propagate. A zero denominator (including ``-0.0``) becomes null rather
    than infinity. Both operands are cast to float32 before dividing, so integer
    inputs produce fractional results instead of truncated integer division.
    """
    if not isinstance(numerator, _ARRAY_TYPES) or not isinstance(
        denominator, _ARRAY_TYPES
    ):
        raise TypeError(
            "safe_ratio expects pyarrow Array or ChunkedArray inputs, got "
            f"{type(numerator).__name__} and {type(denominator).__name__}."
        )
    if len(numerator) != len(denominator):
        raise ValueError(
            "Numerator and denominator must have the same length, got "
            f"{len(numerator)} and {len(denominator)}."
        )
    for label, value in (("Numerator", numerator), ("Denominator", denominator)):
        if not is_numeric(value.type):
            raise ValueError(
                f"{label} must be numeric (integer or floating), got {value.type}."
            )

    numerator32 = pc.cast(numerator, FLOAT32)
    denominator32 = pc.cast(denominator, FLOAT32)
    zero = pc.equal(denominator32, ZERO32)
    ratio = pc.if_else(zero, NULL32, pc.divide(numerator32, denominator32))
    return pc.cast(ratio, FLOAT32)


def clipped_wind(table: pa.Table) -> pa.ChunkedArray:
    """Returns ``wind_mw`` as float32 with negative readings clipped to zero."""
    wind = pc.cast(table[WIND_COLUMN], FLOAT32)
    # A null comparison yields a null mask, and if_else then keeps the null,
    # so missing wind values are not fabricated as zero generation.
    return pc.cast(
        pc.if_else(pc.less(wind, ZERO32), ZERO32, wind),
        FLOAT32,
    )


def zero_count(column: pa.Array | pa.ChunkedArray) -> int:
    """Returns the number of zero values in a numeric column."""
    denominator = pc.cast(column, FLOAT32)
    return count_true(pc.fill_null(pc.equal(denominator, ZERO32), False))


def count_true(mask: pa.Array | pa.ChunkedArray) -> int:
    """Returns the number of true values in a boolean array."""
    return int(pc.sum(pc.cast(mask, pa.int64())).as_py() or 0)


def heating_degree_hours(
    temperature: pa.Array | pa.ChunkedArray,
    base: float = HEATING_BASE_TEMPERATURE_C,
) -> pa.Array:
    """
    Heating demand in degree-hours: ``max(0, base - temperature)``.

    Each row covers one hour, so a value is also the degree-hours accumulated
    during that hour. Null temperatures stay null.
    """
    delta = pc.subtract(
        pa.scalar(base, type=FLOAT64),
        pc.cast(temperature, FLOAT64),
    )
    return pc.cast(
        # skip_nulls=False so a missing temperature is not reported as a
        # mild hour with zero heating demand.
        pc.max_element_wise(delta, ZERO64, skip_nulls=False),
        FLOAT32,
    )


def trailing_mean(
    values: pa.Array | pa.ChunkedArray,
    window: int,
) -> pa.Array:
    """
    Mean of the ``window`` immediately preceding values, per row.

    The window is right-aligned and ends at the current row, so a feature
    never uses observations from the future. A row is null until ``window``
    rows exist at the start of the series. Null values inside a window are
    skipped and the mean is taken over the remaining observations; a window
    with no observations yields null. The result is ``float32`` and has the
    same length as the input.
    """
    if not isinstance(values, _ARRAY_TYPES):
        raise TypeError(
            "trailing_mean expects a pyarrow Array or ChunkedArray, got "
            f"{type(values).__name__}."
        )
    if isinstance(window, bool) or not isinstance(window, int) or window < 1:
        raise ValueError(
            f"window must be a positive integer, got {window!r}."
        )
    dtype = values.type
    if not is_numeric(dtype):
        raise ValueError(
            f"values must be numeric (integer or floating), got {dtype}."
        )

    if isinstance(values, pa.ChunkedArray):
        values = values.combine_chunks()
    data = pc.cast(values, FLOAT64)
    rows = len(data)
    if rows < window:
        return pa.nulls(rows, type=FLOAT32)

    filled = pc.fill_null(data, ZERO64)
    sums = pc.cumulative_sum(filled)
    counts = pc.cumulative_sum(pc.cast(pc.is_valid(data), pa.int64()))

    # Row i's window covers [i - window + 1, i]; subtracting the cumulative
    # totals through row i - window leaves exactly those rows.
    zero_sums = pc.fill_null(pa.nulls(window, type=FLOAT64), ZERO64)
    zero_counts = pc.fill_null(pa.nulls(window, type=pa.int64()), ZERO_INT)
    window_sums = pc.subtract(
        sums,
        pa.concat_arrays([zero_sums, sums[:-window]]),
    )
    window_counts = pc.subtract(
        counts,
        pa.concat_arrays([zero_counts, counts[:-window]]),
    )

    has_observations = pc.greater(window_counts, ZERO_INT)
    full_window = pa.array(
        [False] * (window - 1) + [True] * (rows - window + 1),
        type=pa.bool_(),
    )
    means = pc.divide(window_sums, pc.cast(window_counts, FLOAT64))
    result = pc.if_else(
        pc.and_(full_window, has_observations),
        means,
        NULL64,
    )
    return pc.cast(result, FLOAT32)


def local_timestamps(table: pa.Table) -> pa.ChunkedArray:
    """Casts the UTC timestamp column to Finnish local time."""
    dtype = table.schema.field(TIMESTAMP_COLUMN).type
    if not pa.types.is_timestamp(dtype) or dtype.tz != "UTC":
        raise ValueError(
            f"Column {TIMESTAMP_COLUMN!r} must be a UTC timestamp, got "
            f"{dtype}."
        )
    if table[TIMESTAMP_COLUMN].null_count:
        raise ValueError(
            f"Column {TIMESTAMP_COLUMN!r} contains null timestamps."
        )
    return pc.cast(
        table[TIMESTAMP_COLUMN],
        pa.timestamp(dtype.unit, tz=LOCAL_TIMEZONE),
    )


def sin(values: pa.Array | pa.ChunkedArray, period: float) -> pa.Array:
    """Returns the sine of ``values`` on a circle of ``period`` units."""
    return pc.sin(_angle(values, period))


def cos(values: pa.Array | pa.ChunkedArray, period: float) -> pa.Array:
    """Returns the cosine of ``values`` on a circle of ``period`` units."""
    return pc.cos(_angle(values, period))


def _angle(
    values: pa.Array | pa.ChunkedArray,
    period: float,
) -> pa.Array:
    return pc.multiply(
        pc.cast(values, FLOAT64),
        pa.scalar(2.0 * math.pi / period, type=FLOAT64),
    )


def fi_holidays(dates: list[date]) -> holidays.HolidayBase:
    """Returns the Finnish public holiday calendar covering ``dates``."""
    years = sorted({value.year for value in dates})
    if not years:
        return holidays.HolidayBase()
    return holidays.country_holidays(HOLIDAY_COUNTRY, years=years)


def holiday_flags(dates: list[date]) -> pa.Array:
    """Returns 1.0 for Finnish public holidays and 0.0 otherwise."""
    calendar = fi_holidays(dates)
    return pa.array(
        [1.0 if value in calendar else 0.0 for value in dates],
        type=FLOAT32,
    )
