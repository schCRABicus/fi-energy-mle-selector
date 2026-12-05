"""
Diagnostics for the probabilistic holdout forecast.

The functions here turn a predicted ``(mean, standard deviation)`` path and the
realised prices into a calibration curve, and pick two contrasting complete
weeks (a freezing, low-wind winter week and a windy summer week) for the
uncertainty-band figure. They contain only the arithmetic and the calendar
selection; plotting lives in ``scripts/``.
"""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, date, datetime, time, timedelta
from statistics import NormalDist, median
from zoneinfo import ZoneInfo

import pyarrow as pa
import pyarrow.compute as pc

from fi_energy.datasets.alignment import TIMESTAMP_COLUMN
from fi_energy.evaluation.scenarios import LOCAL_TIMEZONE

__all__ = [
    "CalibrationPoint",
    "WeekWindow",
    "calibration_curve",
    "select_contrast_weeks",
    "week_rows",
]

_LOCAL = ZoneInfo(LOCAL_TIMEZONE)
_MIN_ROWS_PER_DAY = 23
_WINTER_MONTHS = frozenset({12, 1, 2})
_SUMMER_MONTHS = frozenset({6, 7, 8})


@dataclass(frozen=True, slots=True)
class CalibrationPoint:
    """One nominal confidence level and the share it actually covered."""

    nominal: float
    empirical: float
    z: float
    covered: int
    rows: int

    def to_dict(self) -> dict[str, float | int]:
        """Returns a JSON-serialisable record."""
        return {
            "nominal": self.nominal,
            "empirical": self.empirical,
            "z": self.z,
            "covered": self.covered,
            "rows": self.rows,
        }


@dataclass(frozen=True, slots=True)
class WeekWindow:
    """A complete local-calendar week selected for a diagnostic figure."""

    start_date: date
    end_date: date
    rows: int
    mean_temperature_c: float
    mean_wind_mw: float

    @property
    def start_utc(self) -> datetime:
        """Returns the UTC instant at which the week begins."""
        return datetime.combine(
            self.start_date, time.min, tzinfo=_LOCAL
        ).astimezone(UTC)

    @property
    def end_utc(self) -> datetime:
        """Returns the exclusive UTC end of the week."""
        return datetime.combine(
            self.end_date + timedelta(days=1), time.min, tzinfo=_LOCAL
        ).astimezone(UTC)

    @property
    def label(self) -> str:
        """Returns a short human-readable date range."""
        return (
            f"{self.start_date.day} {self.start_date:%b} – "
            f"{self.end_date.day} {self.end_date:%b} {self.end_date.year}"
        )

    def to_dict(self) -> dict[str, object]:
        """Returns a JSON-serialisable record."""
        return {
            "start_date": self.start_date.isoformat(),
            "end_date": self.end_date.isoformat(),
            "start_utc": self.start_utc.isoformat().replace("+00:00", "Z"),
            "end_utc": self.end_utc.isoformat().replace("+00:00", "Z"),
            "rows": self.rows,
            "mean_temperature_c": self.mean_temperature_c,
            "mean_wind_mw": self.mean_wind_mw,
        }


def calibration_curve(
    mean: Sequence[float],
    std: Sequence[float],
    realized: Sequence[float],
    *,
    levels: Sequence[float] = (
        0.05,
        0.10,
        0.15,
        0.20,
        0.25,
        0.30,
        0.35,
        0.40,
        0.45,
        0.50,
        0.55,
        0.60,
        0.65,
        0.70,
        0.75,
        0.80,
        0.85,
        0.90,
        0.95,
    ),
) -> tuple[CalibrationPoint, ...]:
    """
    Returns nominal-vs-empirical coverage of Gaussian intervals.

    Each level ``L`` becomes the symmetric interval
    ``mean ± z * std`` with ``z = Φ⁻¹((1 + L) / 2)``. The empirical value is
    the share of realised prices inside that interval. A calibrated forecast
    lies on ``empirical = nominal``; overconfidence shows up below the
    diagonal. Inputs must be finite and in one-to-one order, and every ``std``
    must be strictly positive.
    """
    means = _floats(mean, "mean")
    stds = _floats(std, "std")
    actuals = _floats(realized, "realized")
    if not means:
        raise ValueError("At least one row is required.")
    if not len(means) == len(stds) == len(actuals):
        raise ValueError("mean, std, and realized must have equal length.")
    if any(value <= 0.0 for value in stds):
        raise ValueError("std must be strictly positive.")

    checked_levels: list[float] = []
    for level in levels:
        if isinstance(level, bool) or not isinstance(level, (int, float)):
            raise TypeError("levels must be numbers.")
        value = float(level)
        if not 0.0 < value < 1.0:
            raise ValueError("levels must lie strictly between 0 and 1.")
        checked_levels.append(value)
    if not checked_levels:
        raise ValueError("At least one confidence level is required.")
    if len(set(checked_levels)) != len(checked_levels):
        raise ValueError("levels must not repeat.")
    if checked_levels != sorted(checked_levels):
        raise ValueError("levels must be ascending.")

    normal = NormalDist()
    points = []
    for level in checked_levels:
        z = normal.inv_cdf(0.5 + level / 2.0)
        covered = sum(
            1
            for centre, spread, actual in zip(means, stds, actuals, strict=True)
            if abs(actual - centre) <= z * spread
        )
        points.append(
            CalibrationPoint(
                nominal=level,
                empirical=covered / len(means),
                z=z,
                covered=covered,
                rows=len(means),
            )
        )
    return tuple(points)


def select_contrast_weeks(
    table: pa.Table,
    *,
    temperature_column: str = "helsinki_temperature_c",
    wind_column: str = "wind_mw",
    days: int = 7,
) -> tuple[WeekWindow, WeekWindow]:
    """
    Selects a freezing, low-wind winter week and a windy summer week.

    Both weeks must be complete local-calendar weeks: every local date needs
    at least 23 hourly rows, which tolerates the spring-forward hour but not a
    real data gap. Among winter weeks (December–February) the coldest one at or
    below the median weekly wind is chosen; among summer weeks (June–August)
    the windiest one at or above the median weekly temperature is chosen. Ties
    go to the earlier week.
    """
    for column in (TIMESTAMP_COLUMN, temperature_column, wind_column):
        if column not in table.column_names:
            raise ValueError(f"Table has no {column!r} column.")
    if isinstance(days, bool) or not isinstance(days, int):
        raise TypeError("days must be an integer.")
    if days < 1:
        raise ValueError("days must be at least 1.")

    timestamps = table[TIMESTAMP_COLUMN].to_pylist()
    temperatures = _floats(
        table[temperature_column].to_pylist(), temperature_column
    )
    winds = _floats(table[wind_column].to_pylist(), wind_column)
    if not timestamps:
        raise ValueError("At least one row is required.")

    by_day: dict[date, list[int]] = defaultdict(list)
    for index, timestamp in enumerate(timestamps):
        if not isinstance(timestamp, datetime) or timestamp.tzinfo is None:
            raise ValueError("Timestamps must be timezone-aware datetimes.")
        by_day[timestamp.astimezone(_LOCAL).date()].append(index)
    complete_dates = sorted(
        day
        for day, indices in by_day.items()
        if len(indices) >= _MIN_ROWS_PER_DAY
    )

    candidates: list[WeekWindow] = []
    for start_index, first in enumerate(complete_dates):
        window_dates = complete_dates[start_index : start_index + days]
        if len(window_dates) != days:
            break
        if window_dates[-1] != first + timedelta(days=days - 1):
            continue
        indices = [
            index for day in window_dates for index in by_day[day]
        ]
        candidates.append(
            WeekWindow(
                start_date=window_dates[0],
                end_date=window_dates[-1],
                rows=len(indices),
                mean_temperature_c=sum(
                    temperatures[index] for index in indices
                )
                / len(indices),
                mean_wind_mw=sum(winds[index] for index in indices)
                / len(indices),
            )
        )

    winter = [
        week
        for week in candidates
        if _months(week) <= _WINTER_MONTHS
    ]
    summer = [
        week
        for week in candidates
        if _months(week) <= _SUMMER_MONTHS
    ]
    if not winter:
        raise ValueError("No complete winter week found.")
    if not summer:
        raise ValueError("No complete summer week found.")

    winter_wind = median(week.mean_wind_mw for week in winter)
    summer_temperature = median(
        week.mean_temperature_c for week in summer
    )
    cold_calm = min(
        (week for week in winter if week.mean_wind_mw <= winter_wind),
        key=lambda week: (week.mean_temperature_c, week.start_date),
    )
    warm_windy = min(
        (
            week
            for week in summer
            if week.mean_temperature_c >= summer_temperature
        ),
        key=lambda week: (-week.mean_wind_mw, week.start_date),
    )
    if cold_calm == warm_windy:
        raise ValueError("Winter and summer selections must differ.")
    return cold_calm, warm_windy


def week_rows(table: pa.Table, week: WeekWindow) -> pa.Table:
    """Returns the rows inside ``week``, sorted, and requires exact coverage."""
    timestamp_type = table.schema.field(TIMESTAMP_COLUMN).type
    start = pa.scalar(week.start_utc, type=timestamp_type)
    end = pa.scalar(week.end_utc, type=timestamp_type)
    selected = table.filter(
        pc.and_(
            pc.greater_equal(table[TIMESTAMP_COLUMN], start),
            pc.less(table[TIMESTAMP_COLUMN], end),
        )
    ).sort_by(TIMESTAMP_COLUMN)
    if selected.num_rows != week.rows:
        raise ValueError(
            f"Expected {week.rows:,} rows for {week.label}, "
            f"found {selected.num_rows:,}."
        )
    return selected


def _months(week: WeekWindow) -> frozenset[int]:
    return frozenset(
        (
            week.start_date + timedelta(days=offset)
        ).month
        for offset in range((week.end_date - week.start_date).days + 1)
    )


def _floats(values: Sequence[object], name: str) -> list[float]:
    converted = []
    for value in values:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise TypeError(f"{name} must contain numbers.")
        number = float(value)
        if not math.isfinite(number):
            raise ValueError(f"{name} must contain finite values.")
        converted.append(number)
    return converted
