"""Pyarrow-to-tensor conversion shared by the MLP estimators.

The estimators standardise a table first, then convert the selected feature
columns and the target into the float32 tensors the networks consume.
"""

from __future__ import annotations

import pyarrow as pa
import torch

__all__ = ["feature_matrix", "target_vector"]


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
