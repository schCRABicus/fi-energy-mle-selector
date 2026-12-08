"""
Forecast scenario inputs by replaying development years on the holdout calendar.

A contract signed at the start of the holdout year cannot know that year's
weather, wind, load, or prices. The model may only see inputs that a household
could observe at contract start: the calendar of the coming year plus data from
the development window. This module builds those inputs by mapping every target
(holdout) timestamp to the development row at the same local calendar position
(month, day, hour, UTC offset). Calendar features are then recomputed for the
target timestamp itself, because the future calendar is known in advance.

The replay deliberately never reads the holdout feature or target columns: the
target table supplies timestamps only, so a caller cannot accidentally leak a
realised weather or price into a forecast.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from zoneinfo import ZoneInfo

import pyarrow as pa
import pyarrow.compute as pc

from fi_energy.datasets.alignment import TIMESTAMP_COLUMN
from fi_energy.features.catalog import FeatureCatalog, compute_features
from fi_energy.features.computations._support import (
    COS_HOUR,
    COS_MONTH,
    IS_FI_PUBLIC_HOLIDAY,
    IS_WEEKEND,
    SIN_HOUR,
    SIN_MONTH,
)
from fi_energy.features.specs import CALENDAR_SPECS

__all__ = [
    "CALENDAR_FEATURE_COLUMNS",
    "LOCAL_TIMEZONE",
    "ReplayScenario",
    "build_replay_scenarios",
    "common_timestamps",
    "recompute_calendar_features",
    "replay_calendar_window",
    "shift_to_delivery",
]

LOCAL_TIMEZONE = "Europe/Helsinki"
CALENDAR_FEATURE_COLUMNS: tuple[str, ...] = (
    SIN_HOUR,
    COS_HOUR,
    SIN_MONTH,
    COS_MONTH,
    IS_WEEKEND,
    IS_FI_PUBLIC_HOLIDAY,
)

_TIMESTAMP_TYPE = pa.timestamp("us", tz="UTC")
_LOCAL = ZoneInfo(LOCAL_TIMEZONE)
_CALENDAR_CATALOG = FeatureCatalog(CALENDAR_SPECS)


@dataclass(frozen=True, slots=True)
class ReplayScenario:
    """One development block replayed onto the holdout calendar."""

    key: str
    label: str
    source_start_utc: datetime
    source_end_utc: datetime
    table: pa.Table

    def __post_init__(self) -> None:
        if not self.key.strip():
            raise ValueError("Scenario key must not be empty.")
        if not self.label.strip():
            raise ValueError("Scenario label must not be empty.")
        if not isinstance(self.table, pa.Table):
            raise TypeError("Scenario table must be a pyarrow Table.")
        if TIMESTAMP_COLUMN not in self.table.column_names:
            raise ValueError(
                f"Scenario table has no {TIMESTAMP_COLUMN!r} column."
            )
        if self.source_start_utc >= self.source_end_utc:
            raise ValueError(
                "Scenario source_start_utc must precede source_end_utc."
            )

    @property
    def rows(self) -> int:
        """Returns the number of replayed target rows."""
        return self.table.num_rows


def build_replay_scenarios(
    development: pa.Table,
    target_timestamps: Sequence[datetime],
    feature_columns: tuple[str, ...],
    *,
    development_start_utc: datetime,
    development_end_utc: datetime,
    block_months: int = 12,
) -> tuple[ReplayScenario, ...]:
    """
    Replays each development block onto ``target_timestamps``.

    The development window is cut into ``block_months``-month blocks from
    ``development_start_utc``. Each block is a separate scenario: target rows
    are matched by local calendar position, and calendar features are
    recomputed from the target timestamp. Timestamps with no matching
    development row are dropped, so scenarios can differ in coverage; use
    :func:`common_timestamps` before comparing costs.

    Raises:
        TypeError: If ``development`` is not a pyarrow Table.
        ValueError: If a feature is missing, the window is malformed, or a
            timestamp is not a whole UTC hour.
    """
    if not isinstance(development, pa.Table):
        raise TypeError(
            f"development must be a pyarrow Table, got "
            f"{type(development).__name__}."
        )
    if not feature_columns:
        raise ValueError("Select at least one feature column.")
    if isinstance(block_months, bool) or not isinstance(block_months, int):
        raise TypeError("block_months must be an integer.")
    if block_months < 1:
        raise ValueError("block_months must be at least 1.")
    _require_columns(development, feature_columns)
    _require_timestamps(target_timestamps)
    start = _require_month_start(development_start_utc, "development_start_utc")
    end = _require_month_start(development_end_utc, "development_end_utc")
    if start >= end:
        raise ValueError(
            "development_start_utc must precede development_end_utc."
        )

    scenarios: list[ReplayScenario] = []
    index = 1
    block_start = start
    while block_start < end:
        block_end = _shift_months(block_start, block_months)
        if block_end > end:
            block_end = end
        window = _window(development, block_start, block_end)
        if window.num_rows:
            replayed = replay_calendar_window(
                window,
                target_timestamps,
                feature_columns,
            )
            replayed = recompute_calendar_features(
                replayed, feature_columns
            )
            scenarios.append(
                ReplayScenario(
                    key=f"development_year_{index}",
                    label=f"{_month_label(block_start)} → {_month_label(block_end)}",
                    source_start_utc=block_start,
                    source_end_utc=block_end,
                    table=replayed,
                )
            )
            index += 1
        block_start = block_end

    if not scenarios:
        raise ValueError(
            "No development block overlapped the requested window."
        )
    return tuple(scenarios)


def replay_calendar_window(
    source: pa.Table,
    target_timestamps: Sequence[datetime],
    columns: tuple[str, ...],
) -> pa.Table:
    """
    Maps target timestamps to ``source`` rows at the same local calendar slot.

    The slot is ``(local month, day, hour, UTC offset)``. A repeated local hour
    at the autumn DST change keeps its first occurrence. Unmatched target
    timestamps are dropped. The result has ``timestamp_utc`` followed by
    ``columns`` in the requested order.
    """
    if not isinstance(source, pa.Table):
        raise TypeError(
            f"source must be a pyarrow Table, got {type(source).__name__}."
        )
    _require_columns(source, (TIMESTAMP_COLUMN, *columns))
    _require_timestamps(target_timestamps)

    lookup: dict[tuple[int, int, int, int], int] = {}
    for row, timestamp in enumerate(source[TIMESTAMP_COLUMN].to_pylist()):
        lookup.setdefault(_calendar_key(timestamp), row)

    matched_rows: list[int] = []
    matched_timestamps: list[datetime] = []
    for timestamp in target_timestamps:
        row = lookup.get(_calendar_key(timestamp))
        if row is None:
            continue
        matched_rows.append(row)
        matched_timestamps.append(timestamp)

    timestamps = pa.array(matched_timestamps, type=_TIMESTAMP_TYPE)
    arrays = [timestamps]
    for column in columns:
        arrays.append(
            pc.take(
                source[column],
                pa.array(matched_rows, type=pa.int64()),
            )
        )
    return pa.Table.from_arrays(
        arrays,
        names=[TIMESTAMP_COLUMN, *columns],
    )


def recompute_calendar_features(
    table: pa.Table,
    feature_columns: tuple[str, ...],
) -> pa.Table:
    """
    Replaces calendar features with values for the table's own timestamps.

    A replayed development row carries the calendar of its source date; the
    holdout calendar is known at contract start and must be used instead. Only
    calendar columns present in ``feature_columns`` are replaced.
    """
    _require_columns(table, (TIMESTAMP_COLUMN, *feature_columns))
    recomputed = compute_features(
        _CALENDAR_CATALOG,
        pa.table({TIMESTAMP_COLUMN: table[TIMESTAMP_COLUMN]}),
    )
    result = table
    for name in CALENDAR_FEATURE_COLUMNS:
        if name not in feature_columns:
            continue
        result = result.set_column(
            result.schema.get_field_index(name),
            name,
            recomputed[name],
        )
    return result


def common_timestamps(tables: Sequence[pa.Table]) -> tuple[datetime, ...]:
    """Returns the sorted timestamps present in every table."""
    if not tables:
        raise ValueError("At least one table is required.")
    common: set[datetime] | None = None
    for table in tables:
        if not isinstance(table, pa.Table):
            raise TypeError("Expected pyarrow tables.")
        timestamps = set(table[TIMESTAMP_COLUMN].to_pylist())
        common = timestamps if common is None else common & timestamps
    assert common is not None
    return tuple(sorted(common))


def shift_to_delivery(
    table: pa.Table,
    *,
    hours: int = 1,
) -> pa.Table:
    """
    Shifts ``timestamp_utc`` forward by ``hours``.

    Model rows describe the forecast issue hour while their target is the price
    one hour later, so a price table built from predictions must move to the
    delivery hour before it is aligned with a load profile.
    """
    if isinstance(hours, bool) or not isinstance(hours, int) or hours < 1:
        raise ValueError("hours must be a positive integer.")
    _require_columns(table, (TIMESTAMP_COLUMN,))
    field = table.schema.field(TIMESTAMP_COLUMN)
    if not pa.types.is_timestamp(field.type) or field.type.tz != "UTC":
        raise ValueError(
            f"{TIMESTAMP_COLUMN!r} must be a UTC timestamp, got {field.type}."
        )
    shifted = [
        timestamp + timedelta(hours=hours)
        for timestamp in table[TIMESTAMP_COLUMN].to_pylist()
    ]
    return table.set_column(
        table.schema.get_field_index(TIMESTAMP_COLUMN),
        TIMESTAMP_COLUMN,
        pa.array(shifted, type=field.type),
    )


def _calendar_key(timestamp: datetime) -> tuple[int, int, int, int]:
    local = timestamp.astimezone(_LOCAL)
    offset = local.utcoffset()
    if offset is None:
        raise ValueError("Local timestamp has no UTC offset.")
    return (
        local.month,
        local.day,
        local.hour,
        int(offset.total_seconds()),
    )


def _window(table: pa.Table, start: datetime, end: datetime) -> pa.Table:
    column = table[TIMESTAMP_COLUMN]
    mask = pc.and_(
        pc.greater_equal(column, pa.scalar(start, type=column.type)),
        pc.less(column, pa.scalar(end, type=column.type)),
    )
    return table.filter(mask)


def _require_columns(table: pa.Table, names: tuple[str, ...]) -> None:
    missing = [name for name in names if name not in table.column_names]
    if missing:
        raise ValueError("Table is missing column(s): " + ", ".join(missing))


def _require_timestamps(timestamps: Sequence[datetime]) -> None:
    if not timestamps:
        raise ValueError("At least one target timestamp is required.")
    for timestamp in timestamps:
        if not isinstance(timestamp, datetime):
            raise TypeError(
                f"Target timestamps must be datetimes, got "
                f"{type(timestamp).__name__}."
            )
        if timestamp.tzinfo is None or timestamp.utcoffset() is None:
            raise ValueError("Target timestamps must be timezone-aware.")
        moment = timestamp.astimezone(UTC)
        if moment.minute or moment.second or moment.microsecond:
            raise ValueError(
                f"Timestamp {moment.isoformat()} is not a whole UTC hour."
            )


def _require_month_start(value: datetime, name: str) -> datetime:
    if not isinstance(value, datetime):
        raise TypeError(f"{name} must be a datetime.")
    if value.tzinfo is None or value.utcoffset() is None:
        raise ValueError(f"{name} must be timezone-aware.")
    moment = value.astimezone(UTC)
    if (
        moment.day != 1
        or moment.hour
        or moment.minute
        or moment.second
        or moment.microsecond
    ):
        raise ValueError(
            f"{name} must fall on the first day of a month at 00:00 UTC."
        )
    return moment


def _shift_months(moment: datetime, months: int) -> datetime:
    index = moment.year * 12 + (moment.month - 1) + months
    return datetime(index // 12, index % 12 + 1, 1, tzinfo=UTC)


def _month_label(moment: datetime) -> str:
    return moment.strftime("%Y-%m")
