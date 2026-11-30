"""Chronology-preserving train/validation/test splits for the hourly model.

The target is the next hour's spot price, so adjacent rows are near duplicates.
Any random or season-stratified split would leak future information and inflate
accuracy. This module instead provides a month-aligned, expanding-window
walk-forward scheme:

- The **development window** holds all data used for model selection.
- Each **fold** trains on a contiguous prefix of the development window and
  validates on the next ``validation_months`` months. Folds tile the month
  range that follows ``minimum_training_months`` without gaps or overlap, so
  every development month is validated exactly once and every calendar season
  appears in the validation signal.
- The **holdout** is the block immediately after the development window. It is
  never used for fitting, scaling, or early stopping.

Per-row assignment uses four roles:

- ``train_only``: development rows before the first validation block. Training
  data for every fold.
- ``validation``: the months validated by exactly one fold. Also training data
  for later folds, so fold ``k`` trains on ``train_only`` plus ``validation``
  rows with a fold number below ``k``.
- ``test``: holdout rows.
- ``excluded``: rows outside the plan (for example a leading partial month).

``assign_splits`` materialises those roles for reproducibility, while
``fold_tables``, ``development_table``, and ``holdout_table`` select rows by
their half-open UTC windows.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any

import pyarrow as pa
import pyarrow.compute as pc

from fi_energy.datasets.alignment import TIMESTAMP_COLUMN

__all__ = [
    "DEFAULT_SPLIT",
    "EXCLUDED",
    "SPLIT_FOLD_COLUMN",
    "SPLIT_ROLE_COLUMN",
    "TEST",
    "TRAIN_ONLY",
    "VALIDATION",
    "SplitFold",
    "TimeSplitSpec",
    "assign_splits",
    "build_folds",
    "development_table",
    "fold_tables",
    "holdout_table",
    "select_window",
]

TRAIN_ONLY = "train_only"
VALIDATION = "validation"
TEST = "test"
EXCLUDED = "excluded"

SPLIT_ROLE_COLUMN = "split_role"
SPLIT_FOLD_COLUMN = "split_fold"

_TIMESTAMP_TYPE = pa.timestamp("us", tz="UTC")


def _require_timestamp_column(table: pa.Table, column: str) -> None:
    if not isinstance(table, pa.Table):
        raise TypeError(
            f"Expected a pyarrow Table, got {type(table).__name__}."
        )
    if column not in table.column_names:
        raise ValueError(f"Table has no {column!r} column.")
    field = table.schema.field(column)
    if not field.type.equals(_TIMESTAMP_TYPE):
        raise ValueError(
            f"{column!r} must be {_TIMESTAMP_TYPE}, got {field.type}."
        )


def _utc_month(value: datetime, field: str) -> datetime:
    moment = _utc_moment(value, field)
    if (
        moment.day != 1
        or moment.hour
        or moment.minute
        or moment.second
        or moment.microsecond
    ):
        raise ValueError(
            f"{field} must fall on the first day of a month at 00:00 UTC, "
            f"got {moment.isoformat()}."
        )
    return moment


def _utc_moment(value: datetime, field: str) -> datetime:
    if not isinstance(value, datetime):
        raise TypeError(
            f"{field} must be a datetime, got {type(value).__name__}."
        )
    if value.tzinfo is None or value.utcoffset() is None:
        raise ValueError(f"{field} must be timezone-aware.")
    moment = value.astimezone(UTC)
    if moment.minute or moment.second or moment.microsecond:
        raise ValueError(
            f"{field} must be on an exact UTC hour, got {moment.isoformat()}."
        )
    return moment


def _shift_months(moment: datetime, months: int) -> datetime:
    index = moment.year * 12 + (moment.month - 1) + months
    return datetime(index // 12, index % 12 + 1, 1, tzinfo=UTC)


def _months_between(start: datetime, end: datetime) -> int:
    return (end.year * 12 + end.month) - (start.year * 12 + start.month)


def _iso(timestamp: datetime) -> str:
    return timestamp.astimezone(UTC).isoformat().replace("+00:00", "Z")


@dataclass(frozen=True, slots=True)
class TimeSplitSpec:
    """
    Declares a month-aligned walk-forward plan and its holdout.

    All boundaries are inclusive starts and exclusive ends on the first day of
    a month at 00:00 UTC. The validation blocks start ``minimum_training_months``
    after ``development_start_utc`` and tile the rest of the development window
    in ``validation_months``-sized blocks. Construction rejects plans that
    cannot be tiled exactly, so fold boundaries are always deterministic.
    """

    name: str
    development_start_utc: datetime
    development_end_utc: datetime
    holdout_end_utc: datetime
    minimum_training_months: int = 12
    validation_months: int = 1

    def __post_init__(self) -> None:
        if not self.name.strip():
            raise ValueError("Split name must not be empty.")
        for field_name in ("minimum_training_months", "validation_months"):
            value = getattr(self, field_name)
            if isinstance(value, bool) or not isinstance(value, int):
                raise TypeError(
                    f"{field_name} must be an integer, got "
                    f"{type(value).__name__}."
                )
            if value < 1:
                raise ValueError(
                    f"{field_name} must be at least 1, got {value}."
                )

        start = _utc_month(self.development_start_utc, "development_start_utc")
        end = _utc_month(self.development_end_utc, "development_end_utc")
        holdout_end = _utc_month(self.holdout_end_utc, "holdout_end_utc")
        if start >= end:
            raise ValueError(
                "development_start_utc must precede development_end_utc."
            )
        if end >= holdout_end:
            raise ValueError(
                "development_end_utc must precede holdout_end_utc."
            )

        first = _shift_months(start, self.minimum_training_months)
        if first >= end:
            raise ValueError(
                "minimum_training_months must leave at least one validation "
                "fold before development_end_utc."
            )
        span = _months_between(first, end)
        if span % self.validation_months:
            raise ValueError(
                "The development window after minimum_training_months must "
                f"tile into {self.validation_months}-month validation blocks; "
                f"got {span} month(s), which leaves a remainder."
            )

        object.__setattr__(self, "development_start_utc", start)
        object.__setattr__(self, "development_end_utc", end)
        object.__setattr__(self, "holdout_end_utc", holdout_end)

    @property
    def holdout_start_utc(self) -> datetime:
        """Returns the inclusive start of the holdout (the development end)."""
        return self.development_end_utc

    @property
    def development_months(self) -> int:
        """Returns the number of calendar months in the development window."""
        return _months_between(self.development_start_utc, self.development_end_utc)

    @property
    def holdout_months(self) -> int:
        """Returns the number of calendar months in the holdout."""
        return _months_between(self.development_end_utc, self.holdout_end_utc)

    @property
    def first_validation_start_utc(self) -> datetime:
        """Returns the start of the first validation block."""
        return _shift_months(
            self.development_start_utc, self.minimum_training_months
        )

    @property
    def fold_count(self) -> int:
        """Returns the number of walk-forward folds."""
        return (
            _months_between(self.first_validation_start_utc, self.development_end_utc)
            // self.validation_months
        )

    def to_dict(self) -> dict[str, Any]:
        """Returns a JSON-serialisable description of the plan."""
        return {
            "name": self.name,
            "development_start_utc": _iso(self.development_start_utc),
            "development_end_utc": _iso(self.development_end_utc),
            "holdout_start_utc": _iso(self.holdout_start_utc),
            "holdout_end_utc": _iso(self.holdout_end_utc),
            "development_months": self.development_months,
            "holdout_months": self.holdout_months,
            "minimum_training_months": self.minimum_training_months,
            "validation_months": self.validation_months,
            "fold_count": self.fold_count,
        }


@dataclass(frozen=True, slots=True)
class SplitFold:
    """One expanding-window fold: a training prefix and its validation block."""

    index: int
    training_start_utc: datetime
    validation_start_utc: datetime
    validation_end_utc: datetime

    def __post_init__(self) -> None:
        if isinstance(self.index, bool) or not isinstance(self.index, int):
            raise TypeError(
                f"Fold index must be an integer, got {type(self.index).__name__}."
            )
        if self.index < 1:
            raise ValueError(f"Fold index must be at least 1, got {self.index}.")
        training_start = _utc_month(
            self.training_start_utc, "training_start_utc"
        )
        validation_start = _utc_month(
            self.validation_start_utc, "validation_start_utc"
        )
        validation_end = _utc_month(self.validation_end_utc, "validation_end_utc")
        if not training_start < validation_start < validation_end:
            raise ValueError(
                "A fold requires training_start_utc < validation_start_utc < "
                "validation_end_utc."
            )
        object.__setattr__(self, "training_start_utc", training_start)
        object.__setattr__(self, "validation_start_utc", validation_start)
        object.__setattr__(self, "validation_end_utc", validation_end)

    @property
    def training_end_utc(self) -> datetime:
        """Returns the exclusive end of training (the validation start)."""
        return self.validation_start_utc

    @property
    def training_months(self) -> int:
        """Returns the number of calendar months in the training prefix."""
        return _months_between(self.training_start_utc, self.training_end_utc)

    @property
    def validation_months(self) -> int:
        """Returns the number of calendar months in the validation block."""
        return _months_between(self.validation_start_utc, self.validation_end_utc)

    def to_dict(self) -> dict[str, Any]:
        """Returns a JSON-serialisable description of the fold."""
        return {
            "index": self.index,
            "training_start_utc": _iso(self.training_start_utc),
            "training_end_utc": _iso(self.training_end_utc),
            "validation_start_utc": _iso(self.validation_start_utc),
            "validation_end_utc": _iso(self.validation_end_utc),
            "training_months": self.training_months,
            "validation_months": self.validation_months,
        }


# The current dataset spans 2023-11-29 through 2026-11-28. The plan drops the
# leading 44-hour November stub, trains and selects on 24 full months, and
# holds out the most recent 12 months so the Phase 4 backtest covers a winter.
DEFAULT_SPLIT = TimeSplitSpec(
    name="three_year_monthly_walk_forward_v1",
    development_start_utc=datetime(2023, 12, 1, tzinfo=UTC),
    development_end_utc=datetime(2025, 12, 1, tzinfo=UTC),
    holdout_end_utc=datetime(2026, 12, 1, tzinfo=UTC),
    minimum_training_months=12,
    validation_months=1,
)


def build_folds(spec: TimeSplitSpec = DEFAULT_SPLIT) -> tuple[SplitFold, ...]:
    """
    Returns the walk-forward folds declared by ``spec``.

    Fold 1 trains on ``minimum_training_months`` months and validates the next
    block. Each later fold extends the training prefix by one validation block,
    so fold ``k`` never sees any row at or after its validation start.

    Raises:
        TypeError: If ``spec`` is not a ``TimeSplitSpec``.
        RuntimeError: If the spec's tiling invariant is violated during the
            walk (defensive; construction already rejects such specs).
    """
    if not isinstance(spec, TimeSplitSpec):
        raise TypeError(
            f"Expected a TimeSplitSpec, got {type(spec).__name__}."
        )

    folds: list[SplitFold] = []
    start = spec.first_validation_start_utc
    index = 1
    while start < spec.development_end_utc:
        end = _shift_months(start, spec.validation_months)
        if end > spec.development_end_utc:
            raise RuntimeError(
                f"Validation block {index} ends after development_end_utc."
            )
        folds.append(
            SplitFold(
                index=index,
                training_start_utc=spec.development_start_utc,
                validation_start_utc=start,
                validation_end_utc=end,
            )
        )
        start = end
        index += 1
    return tuple(folds)


def select_window(
    table: pa.Table,
    start_utc: datetime,
    end_utc: datetime,
    *,
    timestamp_column: str = TIMESTAMP_COLUMN,
) -> pa.Table:
    """Returns the rows whose timestamp lies in ``[start_utc, end_utc)``."""
    _require_timestamp_column(table, timestamp_column)
    start = _utc_moment(start_utc, "start_utc")
    end = _utc_moment(end_utc, "end_utc")
    if start >= end:
        raise ValueError("start_utc must precede end_utc.")

    column = table[timestamp_column]
    mask = pc.and_(
        pc.greater_equal(column, pa.scalar(start, type=column.type)),
        pc.less(column, pa.scalar(end, type=column.type)),
    )
    return table.filter(mask)


def development_table(
    table: pa.Table,
    spec: TimeSplitSpec = DEFAULT_SPLIT,
    *,
    timestamp_column: str = TIMESTAMP_COLUMN,
) -> pa.Table:
    """Returns every row used for model selection (train plus validation)."""
    return select_window(
        table,
        spec.development_start_utc,
        spec.development_end_utc,
        timestamp_column=timestamp_column,
    )


def holdout_table(
    table: pa.Table,
    spec: TimeSplitSpec = DEFAULT_SPLIT,
    *,
    timestamp_column: str = TIMESTAMP_COLUMN,
) -> pa.Table:
    """Returns the holdout rows, which must never enter fitting or scaling."""
    return select_window(
        table,
        spec.holdout_start_utc,
        spec.holdout_end_utc,
        timestamp_column=timestamp_column,
    )


def fold_tables(
    table: pa.Table,
    fold_index: int,
    spec: TimeSplitSpec = DEFAULT_SPLIT,
    *,
    timestamp_column: str = TIMESTAMP_COLUMN,
) -> tuple[pa.Table, pa.Table]:
    """
    Returns ``(training, validation)`` tables for one 1-based fold.

    Training ends one hour before the validation start, so the fold is strictly
    causal. Both tables keep every column of ``table``.
    """
    if isinstance(fold_index, bool) or not isinstance(fold_index, int):
        raise TypeError(
            f"Fold index must be an integer, got {type(fold_index).__name__}."
        )
    folds = build_folds(spec)
    if not 1 <= fold_index <= len(folds):
        raise ValueError(
            f"Fold index must be between 1 and {len(folds)}, got {fold_index}."
        )
    fold = folds[fold_index - 1]
    training = select_window(
        table,
        fold.training_start_utc,
        fold.training_end_utc,
        timestamp_column=timestamp_column,
    )
    validation = select_window(
        table,
        fold.validation_start_utc,
        fold.validation_end_utc,
        timestamp_column=timestamp_column,
    )
    return training, validation


def assign_splits(
    table: pa.Table,
    spec: TimeSplitSpec = DEFAULT_SPLIT,
    *,
    timestamp_column: str = TIMESTAMP_COLUMN,
) -> pa.Table:
    """
    Appends ``split_role`` and ``split_fold`` to every row.

    ``split_fold`` is null unless the role is ``validation``. The result is a
    deterministic, auditable assignment: fold ``k`` training rows are the
    ``train_only`` rows plus the ``validation`` rows whose fold is below ``k``;
    final training is every ``train_only`` and ``validation`` row; the holdout
    is the ``test`` rows.

    Raises:
        TypeError: If ``table`` is not a pyarrow Table or ``spec`` is invalid.
        ValueError: If the timestamp column is missing or not UTC
            microsecond timestamps, or if either output column already exists.
        RuntimeError: If a development month cannot be mapped onto a fold.
    """
    _require_timestamp_column(table, timestamp_column)
    if not isinstance(spec, TimeSplitSpec):
        raise TypeError(
            f"Expected a TimeSplitSpec, got {type(spec).__name__}."
        )
    for name in (SPLIT_ROLE_COLUMN, SPLIT_FOLD_COLUMN):
        if name in table.column_names:
            raise ValueError(f"Table already has a {name!r} column.")

    first_validation = spec.first_validation_start_utc
    if table[timestamp_column].null_count:
        raise ValueError(
            f"{timestamp_column!r} contains null timestamps."
        )
    roles: list[str] = []
    folds: list[int | None] = []
    for raw_timestamp in table[timestamp_column].to_pylist():
        moment = raw_timestamp.astimezone(UTC)
        if (
            moment < spec.development_start_utc
            or moment >= spec.holdout_end_utc
        ):
            roles.append(EXCLUDED)
            folds.append(None)
        elif moment < first_validation:
            roles.append(TRAIN_ONLY)
            folds.append(None)
        elif moment < spec.development_end_utc:
            month = moment.replace(
                day=1, hour=0, minute=0, second=0, microsecond=0
            )
            offset = _months_between(first_validation, month)
            fold = offset // spec.validation_months + 1
            if not 1 <= fold <= spec.fold_count:
                raise RuntimeError(
                    f"Timestamp {moment.isoformat()} mapped to fold {fold}, "
                    f"outside 1..{spec.fold_count}."
                )
            roles.append(VALIDATION)
            folds.append(fold)
        else:
            roles.append(TEST)
            folds.append(None)

    return table.append_column(
        SPLIT_ROLE_COLUMN, pa.array(roles, type=pa.string())
    ).append_column(
        SPLIT_FOLD_COLUMN, pa.array(folds, type=pa.int16())
    )