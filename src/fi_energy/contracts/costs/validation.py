"""Low-level validation for the pyarrow tables accepted by the calculators."""

from __future__ import annotations

from datetime import UTC, datetime

import pyarrow as pa

from fi_energy.datasets.alignment import TIMESTAMP_COLUMN

__all__ = [
    "require_ascending",
    "require_floating_column",
    "require_table",
    "require_timestamps",
    "require_whole_utc_hour",
    "require_whole_utc_hours",
]


def require_table(
    table: pa.Table,
    name: str,
    required_columns: set[str],
) -> None:
    """Checks that ``table`` is a non-empty pyarrow table with the columns."""
    if not isinstance(table, pa.Table):
        raise TypeError(
            f"{name} must be a pyarrow Table, got {type(table).__name__}."
        )
    if table.num_rows == 0:
        raise ValueError(f"{name} must contain at least one row.")
    missing = sorted(required_columns - set(table.column_names))
    if missing:
        raise ValueError(
            f"{name} is missing required column(s): " + ", ".join(missing)
        )


def require_floating_column(
    table: pa.Table,
    column: str,
    name: str,
) -> None:
    """Checks that ``column`` has a floating-point pyarrow type."""
    dtype = table.schema.field(column).type
    if not pa.types.is_floating(dtype):
        raise TypeError(
            f"{name}.{column} must be floating, got {dtype}."
        )


def require_timestamps(table: pa.Table, name: str) -> list[datetime]:
    """Returns the timestamp column as Python datetimes."""
    dtype = table.schema.field(TIMESTAMP_COLUMN).type
    if not pa.types.is_timestamp(dtype):
        raise TypeError(
            f"{name}.{TIMESTAMP_COLUMN} must be a timestamp, got {dtype}."
        )
    timestamps = table[TIMESTAMP_COLUMN].to_pylist()
    if any(timestamp is None for timestamp in timestamps):
        raise ValueError(f"{name}.{TIMESTAMP_COLUMN} must not contain nulls.")
    return timestamps


def require_whole_utc_hours(
    timestamps: list[datetime],
    name: str,
) -> None:
    """Checks that every timestamp is a whole UTC hour."""
    for timestamp in timestamps:
        require_whole_utc_hour(timestamp, name)


def require_whole_utc_hour(timestamp: datetime, name: str) -> None:
    """Checks that one timestamp is timezone-aware and a whole UTC hour."""
    if not isinstance(timestamp, datetime):
        raise TypeError(
            f"{name}.{TIMESTAMP_COLUMN} values must be datetimes, got "
            f"{type(timestamp).__name__}."
        )
    if timestamp.tzinfo is None or timestamp.utcoffset() is None:
        raise ValueError(
            f"{name}.{TIMESTAMP_COLUMN} values must be timezone-aware."
        )
    utc = timestamp.astimezone(UTC)
    if utc.minute or utc.second or utc.microsecond:
        raise ValueError(
            f"{name}.{TIMESTAMP_COLUMN} value {timestamp.isoformat()} is "
            "not a whole UTC hour."
        )


def require_ascending(timestamps: list[datetime], name: str) -> None:
    """Checks that timestamps are unique and strictly ascending."""
    if any(
        later <= earlier
        for earlier, later in zip(timestamps, timestamps[1:])
    ):
        raise ValueError(
            f"{name}.{TIMESTAMP_COLUMN} values must be unique and strictly "
            "ascending."
        )
