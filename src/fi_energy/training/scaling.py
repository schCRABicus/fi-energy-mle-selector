"""Standardise model features with statistics fitted on training rows only.

Fitting moments on a validation or holdout block leaks distributional
information into the model. ``FeatureScaler.fit`` accepts an explicit column
list and is meant to be called with a fold's training table; the resulting
frozen, serialisable ``FeatureScaler`` replays those statistics on validation
and holdout tables through ``standardize``.

The scaler reproduces scikit-learn's ``StandardScaler`` for the selected
columns: population standard deviation (``ddof=0``) and a unit scale for a
zero-variance column, which then becomes an all-zero column rather than a
division by zero.

Statistics are keyed by column name, the same contract the model consumes.
A ``FeatureSpec`` describes how one derived column is computed, not the
identity of a model input (raw columns have no spec), so it is not used here.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import pyarrow as pa
import pyarrow.compute as pc

__all__ = [
    "ColumnStatistics",
    "FeatureScaler",
]

_FLOAT32 = pa.float32()


@dataclass(frozen=True, slots=True)
class ColumnStatistics:
    """The mean and population standard deviation of one feature column."""

    column: str
    mean: float
    stddev: float

    def __post_init__(self) -> None:
        if not self.column.strip():
            raise ValueError("ColumnStatistics column must not be empty.")
        if not math.isfinite(self.mean):
            raise ValueError(
                f"Column {self.column!r} has a non-finite mean."
            )
        if not math.isfinite(self.stddev) or self.stddev < 0.0:
            raise ValueError(
                f"Column {self.column!r} must have a finite non-negative "
                f"standard deviation, got {self.stddev}."
            )

    @property
    def scale(self) -> float:
        """Returns the standardisation divisor (never zero)."""
        return self.stddev if self.stddev > 0.0 else 1.0

    def to_dict(self) -> dict[str, float]:
        """Returns the fitted statistics as plain floats."""
        return {"mean": self.mean, "stddev": self.stddev}


@dataclass(frozen=True, slots=True)
class FeatureScaler:
    """
    An ordered, duplicate-free set of per-column standardisation statistics.
    """

    columns: tuple[ColumnStatistics, ...]

    def __post_init__(self) -> None:
        if isinstance(self.columns, ColumnStatistics):
            raise TypeError(
                "FeatureScaler columns must be a sequence of ColumnStatistics "
                "values, not a single value."
            )
        columns = tuple(self.columns)
        if not columns:
            raise ValueError(
                "FeatureScaler must contain at least one column."
            )
        names: set[str] = set()
        for column in columns:
            if not isinstance(column, ColumnStatistics):
                raise TypeError(
                    "FeatureScaler columns must be ColumnStatistics values, "
                    f"got {type(column).__name__}."
                )
            if column.column in names:
                raise ValueError(
                    f"Duplicate statistics column {column.column!r}."
                )
            names.add(column.column)
        object.__setattr__(self, "columns", columns)

    @classmethod
    def fit(
        cls,
        table: pa.Table,
        columns: tuple[str, ...] | list[str],
    ) -> FeatureScaler:
        """
        Fits per-column mean and population standard deviation.

        Only the rows in ``table`` contribute, so pass a fold's training rows.
        Columns must be floating, non-empty, and free of nulls and non-finite
        values; the complete-case training dataset already satisfies this, and
        rejecting instead of imputing keeps the scaler's provenance exact.

        Raises:
            TypeError: If ``table`` is not a pyarrow Table.
            ValueError: If ``columns`` is malformed, a column is missing,
                non-floating, empty, null-containing, or non-finite.
        """
        names = _column_names(columns)
        _require_columns(table, names)
        statistics: list[ColumnStatistics] = []
        for name in names:
            column = table[name]
            if len(column) == 0:
                raise ValueError(
                    f"Column {name!r} has no rows; fit the scaler on a "
                    "non-empty training table."
                )
            if column.null_count:
                raise ValueError(
                    f"Column {name!r} contains null values; fit the scaler "
                    "on complete training rows."
                )
            if not pc.all(pc.is_finite(column)).as_py():
                raise ValueError(
                    f"Column {name!r} contains a non-finite value."
                )
            mean = pc.mean(column).as_py()
            stddev = pc.stddev(column, ddof=0).as_py()
            if mean is None or stddev is None:
                raise ValueError(
                    f"Column {name!r} has no usable values for scaling."
                )
            statistics.append(
                ColumnStatistics(
                    column=name,
                    mean=float(mean),
                    stddev=float(stddev),
                )
            )
        return cls(tuple(statistics))

    def column(self, name: str) -> ColumnStatistics:
        """Returns the statistics for ``name``, or raises ``KeyError``."""
        for column in self.columns:
            if column.column == name:
                return column
        raise KeyError(f"No statistics for column {name!r}.")

    def to_dict(self) -> dict[str, dict[str, float]]:
        """Returns ``{column: {"mean": ..., "stddev": ...}}``."""
        return {column.column: column.to_dict() for column in self.columns}

    def standardize(self, table: pa.Table) -> pa.Table:
        """
        Returns a copy of ``table`` with the fitted columns as float32.

        ``(x - mean) / scale`` is applied only to the columns named in this
        scaler; every other column, including the timestamp and target, is
        left untouched. A zero-variance column has ``scale == 1`` and becomes
        all zeros.

        Raises:
            TypeError: If ``table`` is not a pyarrow Table.
            ValueError: If a scaled column is missing or not floating.
        """
        if not isinstance(table, pa.Table):
            raise TypeError(
                f"Expected a pyarrow Table, got {type(table).__name__}."
            )
        _require_columns(table, tuple(c.column for c in self.columns))

        for column in self.columns:
            name = column.column
            values = table[name]
            centered = pc.subtract(
                values, pa.scalar(column.mean, type=values.type)
            )
            if column.scale != 1.0:
                centered = pc.divide(
                    centered, pa.scalar(column.scale, type=values.type)
                )
            standardized = pc.cast(centered, _FLOAT32)
            table = table.set_column(
                table.schema.get_field_index(name), name, standardized
            )
        return table


def _column_names(columns: tuple[str, ...] | list[str]) -> tuple[str, ...]:
    if isinstance(columns, str):
        raise TypeError(
            "columns must be a sequence of column names, not a string."
        )
    names = tuple(columns)
    if not names:
        raise ValueError("Select at least one column to scale.")
    if len(set(names)) != len(names):
        raise ValueError("Columns to scale must be unique.")
    for name in names:
        if not isinstance(name, str) or not name.strip():
            raise ValueError(
                f"Column names must be non-empty strings, got {name!r}."
            )
    return names


def _require_columns(table: pa.Table, names: tuple[str, ...]) -> None:
    if not isinstance(table, pa.Table):
        raise TypeError(
            f"Expected a pyarrow Table, got {type(table).__name__}."
        )
    missing = [name for name in names if name not in table.column_names]
    if missing:
        raise ValueError(
            "Table is missing column(s): " + ", ".join(missing)
        )
    for name in names:
        if not pa.types.is_floating(table.schema.field(name).type):
            raise ValueError(
                f"Column {name!r} must be floating, got "
                f"{table.schema.field(name).type}."
            )