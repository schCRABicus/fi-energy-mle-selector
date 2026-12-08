"""Core feature-engineering data models.

A :class:`FeatureComputation` computes exactly one derived column from the
columns it names as inputs. A :class:`FeatureSpec` is the declarative entry for
one feature column: its name, description, and the computation that builds it
(if any). A :class:`FeatureTier` is a named model input set built from specs.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, ClassVar

import pyarrow as pa

__all__ = [
    "FeatureComputation",
    "FeatureSpec",
    "FeatureTier",
    "TierAugmenter",
]

TierAugmenter = Callable[[pa.Table, pa.Table], pa.Table]
"""Builds a tier's generated columns from ``(dataset, source)``."""


class FeatureComputation(ABC):
    """Computes one feature column from a fixed set of input columns.

    Concrete computations declare ``inputs`` as a class attribute and
    implement ``_compute``. ``compute`` checks the table and input columns
    before delegating, so a computation never runs against an incomplete
    table.
    """

    inputs: ClassVar[tuple[str, ...]]

    def __init_subclass__(cls, **kwargs: Any) -> None:
        super().__init_subclass__(**kwargs)
        inputs = cls.__dict__.get("inputs")
        if not isinstance(inputs, tuple) or not inputs:
            raise TypeError(
                f"{cls.__name__} must declare a non-empty tuple 'inputs'."
            )
        if not all(
            isinstance(name, str) and name.strip() for name in inputs
        ):
            raise TypeError(
                f"{cls.__name__} inputs must be non-empty strings."
            )
        if len(set(inputs)) != len(inputs):
            raise TypeError(f"{cls.__name__} declares duplicate inputs.")

    def compute(self, table: pa.Table) -> pa.Array | pa.ChunkedArray:
        """Returns this computation's column, aligned row-for-row with table."""
        if not isinstance(table, pa.Table):
            raise TypeError(
                f"Expected a pyarrow Table, got {type(table).__name__}."
            )
        missing = [
            name for name in self.inputs if name not in table.column_names
        ]
        if missing:
            raise ValueError(
                "Table is missing required column(s): " + ", ".join(missing)
            )
        return self._compute(table)

    @abstractmethod
    def _compute(self, table: pa.Table) -> pa.Array | pa.ChunkedArray:
        """Computes the output column; ``compute`` has validated the inputs."""


@dataclass(frozen=True, slots=True)
class FeatureSpec:
    """
    Declares one feature column and, when derived, how it is computed.

    A source column has ``computation=None`` because it already exists in the
    input table. A derived feature names its computation, and ``inputs`` is
    read from that computation. The computation is excluded from equality,
    hashing, and repr so a spec is identified by its name and metadata.
    """

    name: str
    description: str
    computation: FeatureComputation | None = field(
        default=None,
        compare=False,
        hash=False,
        repr=False,
    )

    def __post_init__(self) -> None:
        if not self.name:
            raise ValueError("Feature name must not be empty.")
        if not self.name.isidentifier():
            raise ValueError(
                f"Feature name {self.name!r} must be a valid Python identifier."
            )
        if not self.description.strip():
            raise ValueError(
                f"Feature {self.name!r} must declare a non-empty description."
            )
        if self.computation is not None and not isinstance(
            self.computation, FeatureComputation
        ):
            raise TypeError(
                f"Feature {self.name!r} computation must be a "
                f"FeatureComputation, got {type(self.computation).__name__}."
            )

    @property
    def inputs(self) -> tuple[str, ...]:
        """Returns the input columns, or ``()`` for an observed source column."""
        if self.computation is None:
            return ()
        return self.computation.inputs

    @property
    def is_source(self) -> bool:
        """Returns whether this spec describes a column read from the source."""
        return self.computation is None

    def metadata(self) -> dict[str, Any]:
        """Returns the JSON-serialisable lineage metadata for this feature."""
        return {
            "name": self.name,
            "inputs": self.inputs,
            "description": self.description,
        }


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
