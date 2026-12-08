"""Feature tiers and the on-demand augmentation they may require.

A tier is a named, ordered column set used for model selection. Some tiers
(directly or indirectly) add generated columns that are not part of the stored
24-feature dataset, such as lagged raw fundamentals, squared terms, or
past-only spot prices. A tier owns the optional augmenter that appends those
columns from a separate source table, so the tier registry stays the single
place that defines a model input set.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import pyarrow as pa
import pyarrow.compute as pc

from fi_energy.datasets.alignment import TIMESTAMP_COLUMN
from fi_energy.features.spec import FeatureSpec

__all__ = [
    "FLOAT32",
    "FeatureTier",
    "TierAugmenter",
    "augment_for_tier",
    "complete_cases",
    "lag_by_timestamp",
    "require_columns",
]

FLOAT32 = pa.float32()
"""The nullable float dtype shared by every generated feature column."""

TierAugmenter = Callable[[pa.Table, pa.Table], pa.Table]
"""Builds a tier's generated columns from ``(dataset, source)``."""


@dataclass(frozen=True, slots=True)
class FeatureTier:
    """
    One named model input set, defined by its feature specs.

    ``specs`` is the full ordered input list the model receives.
    ``generated_specs`` is the subset produced on demand by ``augment``; it is
    empty for a tier whose features are already stored in the training dataset.
    """

    key: str
    label: str
    description: str
    specs: tuple[FeatureSpec, ...]
    generated_specs: tuple[FeatureSpec, ...] = ()
    augment: TierAugmenter | None = None

    def __post_init__(self) -> None:
        if not self.key.strip():
            raise ValueError("A feature tier needs a non-empty key.")
        if not self.label.strip():
            raise ValueError(f"Feature tier {self.key!r} needs a label.")
        if not self.description.strip():
            raise ValueError(
                f"Feature tier {self.key!r} needs a description."
            )

        specs = tuple(self.specs)
        generated = tuple(self.generated_specs)
        object.__setattr__(self, "specs", specs)
        object.__setattr__(self, "generated_specs", generated)
        if not specs:
            raise ValueError(
                f"Feature tier {self.key!r} must list at least one feature."
            )

        names = tuple(spec.name for spec in specs)
        generated_names = tuple(spec.name for spec in generated)
        if len(set(names)) != len(names):
            raise ValueError(
                f"Feature tier {self.key!r} has duplicate feature names."
            )
        if len(set(generated_names)) != len(generated_names):
            raise ValueError(
                f"Feature tier {self.key!r} has duplicate generated feature "
                "names."
            )
        unknown = sorted(set(generated_names) - set(names))
        if unknown:
            raise ValueError(
                f"Feature tier {self.key!r} generates feature(s) absent from "
                f"its specs: {', '.join(unknown)}."
            )
        if generated and self.augment is None:
            raise ValueError(
                f"Feature tier {self.key!r} lists generated features but no "
                "augmenter."
            )

    @property
    def columns(self) -> tuple[str, ...]:
        """Returns the tier's ordered model input column names."""
        return tuple(spec.name for spec in self.specs)

    @property
    def generated_columns(self) -> tuple[str, ...]:
        """Returns the names of the columns built by ``augment``."""
        return tuple(spec.name for spec in self.generated_specs)

    def apply(self, dataset: pa.Table, source: pa.Table) -> pa.Table:
        """
        Returns ``dataset`` with this tier's generated columns present.

        A tier whose generated columns are all present is returned unchanged,
        so tiers can be applied in sequence without duplicating columns. Tiers
        with no generated columns ignore ``source``.
        """
        if not isinstance(dataset, pa.Table):
            raise TypeError(
                f"dataset must be a pyarrow Table, got "
                f"{type(dataset).__name__}."
            )
        if not isinstance(source, pa.Table):
            raise TypeError(
                f"source must be a pyarrow Table, got "
                f"{type(source).__name__}."
            )
        if self.augment is None or not self.generated_columns:
            return dataset
        if all(
            name in dataset.column_names for name in self.generated_columns
        ):
            return dataset
        return self.augment(dataset, source)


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


def complete_cases(
    table: pa.Table,
    columns: tuple[str, ...],
) -> pa.Table:
    """Returns rows where every named column is non-null and finite."""
    require_columns(table, columns)
    mask = pa.array([True] * table.num_rows, type=pa.bool_())
    for name in columns:
        column = table[name]
        valid = pc.is_valid(column)
        if pa.types.is_floating(column.type):
            valid = pc.and_(valid, pc.is_finite(column))
        mask = pc.and_(mask, valid)
    return table.filter(mask)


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
