"""PyArrow-to-PyTorch conversions used by training and prediction."""

from __future__ import annotations

import pyarrow as pa
import torch

__all__ = ["feature_matrix", "require_table", "target_vector"]


def require_table(table: pa.Table, label: str) -> None:
    """Raises unless ``table`` is a non-empty pyarrow Table."""
    if not isinstance(table, pa.Table):
        raise TypeError(
            f"The {label} table must be a pyarrow Table, got "
            f"{type(table).__name__}."
        )
    if table.num_rows == 0:
        raise ValueError(f"The {label} table has no rows.")


def feature_matrix(
    table: pa.Table,
    names: tuple[str, ...],
) -> torch.Tensor:
    """Returns a ``(rows, features)`` float32 tensor for ``names``."""
    nulls = [name for name in names if table[name].null_count]
    if nulls:
        raise ValueError(
            "Feature column(s) contain null values: " + ", ".join(nulls)
        )
    columns = [table[name].to_pylist() for name in names]
    matrix = torch.tensor(columns, dtype=torch.float32).t().contiguous()
    if not torch.isfinite(matrix).all():
        raise ValueError("Feature values must all be finite.")
    return matrix


def target_vector(table: pa.Table, column: str) -> torch.Tensor:
    """Returns a ``(rows, 1)`` float32 tensor for the target column."""
    if not isinstance(column, str) or not column.strip():
        raise ValueError("target_column must be a non-empty string.")
    if column not in table.column_names:
        raise ValueError(f"Target column {column!r} is missing.")
    values = table[column]
    if not pa.types.is_floating(values.type):
        raise ValueError(
            f"Target column {column!r} must be floating, got {values.type}."
        )
    if values.null_count:
        raise ValueError(f"Target column {column!r} contains null values.")
    target = torch.tensor(values.to_pylist(), dtype=torch.float32)
    if not torch.isfinite(target).all():
        raise ValueError(f"Target column {column!r} must be finite.")
    return target.unsqueeze(1)