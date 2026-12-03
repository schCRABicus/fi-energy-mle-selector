"""Shared argument validation for the MLP package."""

from __future__ import annotations

import math
import pyarrow as pa
from collections.abc import Iterable

__all__ = [
    "dropout_probability",
    "finite_float",
    "hidden_sizes",
    "positive_int",
    "require_table",
]


def positive_int(value: int, name: str) -> int:
    """Returns ``value`` when it is an integer of at least one."""
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(
            f"{name} must be an integer, got {type(value).__name__}."
        )
    if value < 1:
        raise ValueError(f"{name} must be at least 1, got {value}.")
    return value


def finite_float(value: float, name: str) -> float:
    """Returns ``value`` as a finite float."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(
            f"{name} must be a real number, got {type(value).__name__}."
        )
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"{name} must be finite, got {number}.")
    return number


def dropout_probability(value: float, name: str = "dropout") -> float:
    """Returns ``value`` as a finite dropout probability in ``[0, 1)``."""
    probability = finite_float(value, name)
    if not 0.0 <= probability < 1.0:
        raise ValueError(
            f"{name} must be in [0, 1), got {probability}."
        )
    return probability


def hidden_sizes(value: Iterable[int]) -> tuple[int, ...]:
    """Returns a non-empty tuple of positive hidden-layer widths."""
    if isinstance(value, (str, bytes)):
        raise TypeError("hidden_sizes must be a sequence of integers.")
    if isinstance(value, int):
        raise TypeError(
            "hidden_sizes must be a sequence of integers, not a single int."
        )
    try:
        sizes = tuple(value)
    except TypeError as exc:
        raise TypeError(
            "hidden_sizes must be a sequence of integers."
        ) from exc
    if not sizes:
        raise ValueError("hidden_sizes must contain at least one layer.")
    return tuple(
        positive_int(size, "hidden_sizes entry") for size in sizes
    )


def require_table(table: pa.Table, label: str) -> None:
    """Raises unless ``table`` is a non-empty pyarrow Table."""
    if not isinstance(table, pa.Table):
        raise TypeError(
            f"The {label} table must be a pyarrow Table, got "
            f"{type(table).__name__}."
        )
    if table.num_rows == 0:
        raise ValueError(f"The {label} table has no rows.")