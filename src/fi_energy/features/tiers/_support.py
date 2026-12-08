"""Shared helpers for tier augmenters."""

from __future__ import annotations

import pyarrow as pa
import pyarrow.compute as pc

from fi_energy.datasets.alignment import TIMESTAMP_COLUMN
from fi_energy.features.models import FeatureTier

__all__ = [
    "FLOAT32",
    "augment_for_tier",
    "lag_by_timestamp",
    "require_columns",
]

FLOAT32 = pa.float32()
"""The nullable float dtype shared by every generated feature column."""


def augment_for_tier(
    dataset: pa.Table,
    source: pa.Table,
    tier: FeatureTier,
) -> pa.Table:
    """Compatibility wrapper around :meth:`FeatureTier.apply`."""
    if not isinstance(tier, FeatureTier):
        raise TypeError(
            f"tier must be a FeatureTier, got {type(tier).__name__}."
        )
    return tier.apply(dataset, source)


def lag_by_timestamp(
    source: pa.Table,
    target: pa.Table,
    column: str,
    hours: int,
) -> pa.ChunkedArray | pa.Array:
    """
    Returns ``source[column]`` at ``target.timestamp - hours`` for every row.

    The lookup is by exact timestamp, not by row offset, so a missing
    intermediate hour produces a null instead of silently shifting the window.
    """
    shifted = pc.subtract(
        target[TIMESTAMP_COLUMN],
        pa.scalar(hours * 3600, type=pa.duration("s")),
    )
    indices = pc.index_in(shifted, value_set=source[TIMESTAMP_COLUMN])
    return pc.take(source[column], indices)


def require_columns(table: pa.Table, names: tuple[str, ...]) -> None:
    """Raises ``ValueError`` naming any absent column."""
    missing = [name for name in names if name not in table.column_names]
    if missing:
        raise ValueError("Table is missing column(s): " + ", ".join(missing))
