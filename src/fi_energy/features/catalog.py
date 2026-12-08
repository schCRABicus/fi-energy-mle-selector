"""The central feature catalog: shared specs and model-selection tiers.

The catalog is a thin registry. All feature definitions live in ``specs.py``
and every tier lives in ``tiers/``; the catalog only assembles them and exposes
the build pipeline as module-level functions.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import timedelta
from typing import Any

import pyarrow as pa
import pyarrow.compute as pc

from fi_energy.datasets.alignment import TIMESTAMP_COLUMN, validate_hourly_table
from fi_energy.features.diagnostics import feature_diagnostics
from fi_energy.features.models import FeatureSpec, FeatureTier
from fi_energy.features.specs import STORED_SPECS
from fi_energy.features.tiers import FEATURE_TIER_REGISTRY

__all__ = [
    "DEFAULT_CATALOG",
    "FeatureCatalog",
    "build_features",
    "compute_features",
    "describe_features",
]

_TIMESTAMP_TYPE = pa.timestamp("us", tz="UTC")


@dataclass(frozen=True, slots=True)
class FeatureCatalog:
    """
    An ordered collection of feature specs and named model input tiers.

    ``specs`` defines the feature vocabulary and its dependency order. A
    computed spec may consume a source column or a feature defined before it;
    construction rejects duplicate feature names and out-of-order
    dependencies. Tiers carry ordered specs and, where needed, the augmenter
    that builds their generated columns.
    """

    specs: tuple[FeatureSpec, ...]
    tiers: tuple[FeatureTier, ...] = ()

    def __post_init__(self) -> None:
        specs = tuple(self.specs)
        tiers = tuple(self.tiers)
        object.__setattr__(self, "specs", specs)
        object.__setattr__(self, "tiers", tiers)
        if not specs:
            raise ValueError(
                "FeatureCatalog must contain at least one feature spec."
            )
        _validate_specs(specs)
        seen_keys: set[str] = set()
        for tier in tiers:
            if tier.key in seen_keys:
                raise ValueError(f"Duplicate feature tier key {tier.key!r}.")
            seen_keys.add(tier.key)

    @property
    def derived_specs(self) -> tuple[FeatureSpec, ...]:
        """Returns the specs that the build computes, in application order."""
        return tuple(spec for spec in self.specs if not spec.is_source)

    @property
    def feature_names(self) -> tuple[str, ...]:
        """Returns every computed feature name in application order."""
        return tuple(spec.name for spec in self.derived_specs)


def compute_features(catalog: FeatureCatalog, table: pa.Table) -> pa.Table:
    """Appends every computed feature column to ``table`` in catalog order."""
    _require_table(table, label="table")
    for spec in catalog.derived_specs:
        if spec.name in table.column_names:
            raise ValueError(
                f"Table already has feature column(s): {spec.name}."
            )
        assert spec.computation is not None
        values = spec.computation.compute(table)
        if not isinstance(values, (pa.Array, pa.ChunkedArray)):
            raise RuntimeError(
                f"Feature {spec.name!r} computation returned "
                f"{type(values).__name__}, not a pyarrow array."
            )
        if len(values) != table.num_rows:
            raise RuntimeError(
                f"Feature {spec.name!r} changed the row count from "
                f"{table.num_rows} to {len(values)}."
            )
        if not values.type.equals(pa.float32()):
            raise RuntimeError(
                f"Feature {spec.name!r} must be float32, got {values.type}."
            )
        table = table.append_column(spec.name, values)
    return table


def build_features(catalog: FeatureCatalog, source: pa.Table) -> pa.Table:
    """
    Builds the timestamped feature table from the cleaned Phase 1 table.

    Computations are applied in catalog order, so a feature can consume a
    source column or any feature defined before it. The output contains
    ``timestamp_utc`` followed by every computed feature; source columns are
    not copied into the feature table. Row count and timestamp order match the
    input.

    Raises:
        TypeError: If ``source`` is not a pyarrow Table.
        ValueError: If the source is empty, a required source column is
            missing, or its timestamp index is null, duplicated, off the UTC
            hour, or not ``timestamp[us, UTC]``.
        RuntimeError: If a computation violates the output contract.
    """
    _require_table(source, label="source")
    if TIMESTAMP_COLUMN not in source.column_names:
        raise ValueError(f"Source table has no {TIMESTAMP_COLUMN!r} column.")
    if source.num_rows == 0:
        raise ValueError("Source table has no rows.")

    timestamp_type = source.schema.field(TIMESTAMP_COLUMN).type
    if not timestamp_type.equals(_TIMESTAMP_TYPE):
        raise ValueError(
            f"{TIMESTAMP_COLUMN!r} must be {_TIMESTAMP_TYPE}, got "
            f"{timestamp_type}."
        )
    timestamps = source[TIMESTAMP_COLUMN].to_pylist()
    if any(timestamp is None for timestamp in timestamps):
        raise ValueError(f"{TIMESTAMP_COLUMN!r} contains null values.")
    validate_hourly_table(
        source,
        start=min(timestamps),
        end=max(timestamps) + timedelta(hours=1),
        label="source",
    )

    missing = _missing_inputs(catalog, source)
    if missing:
        raise ValueError(
            "Source table is missing required column(s): "
            + ", ".join(missing)
        )

    table = compute_features(catalog, source)
    features = table.select([TIMESTAMP_COLUMN, *catalog.feature_names])
    _validate_output(catalog, source, features)
    return features


def describe_features(
    catalog: FeatureCatalog,
    source: pa.Table,
    features: pa.Table,
) -> dict[str, Any]:
    """
    Returns JSON-serialisable lineage, policy, and distribution diagnostics.

    ``source`` is the Phase 1 input; ``features`` is the output of
    ``build_features`` built with this same catalog. Per-feature statistics
    skip nulls. Diagnostics are returned per source domain and only for
    domains whose features are present in the catalog.
    """
    _require_table(source, label="source")
    _require_table(features, label="features")
    input_columns = tuple(
        dict.fromkeys(
            name
            for spec in catalog.specs
            for name in spec.inputs
            if name in source.column_names
        )
    )
    return {
        "rows": features.num_rows,
        "feature_columns": list(catalog.feature_names),
        "features": [spec.metadata() for spec in catalog.derived_specs],
        "statistics": {
            name: _statistics(features[name])
            for name in catalog.feature_names
        },
        "null_values": {
            name: features[name].null_count
            for name in catalog.feature_names
        },
        "input_null_counts": {
            name: source[name].null_count for name in input_columns
        },
        "diagnostics": feature_diagnostics(source, catalog.feature_names),
    }


def _statistics(column: pa.ChunkedArray) -> dict[str, float | int | None]:
    return {
        "null_count": column.null_count,
        "min": pc.min(column).as_py(),
        "max": pc.max(column).as_py(),
        "mean": pc.mean(column).as_py(),
    }


def _validate_output(
    catalog: FeatureCatalog,
    source: pa.Table,
    features: pa.Table,
) -> None:
    expected_columns = [TIMESTAMP_COLUMN, *catalog.feature_names]
    if features.column_names != expected_columns:
        raise RuntimeError(
            f"Feature table columns {features.column_names} do not match "
            f"{expected_columns}."
        )
    if features.num_rows != source.num_rows:
        raise RuntimeError(
            f"Feature table has {features.num_rows} rows but the source has "
            f"{source.num_rows}."
        )
    for name in catalog.feature_names:
        field = features.schema.field(name)
        if not field.type.equals(pa.float32()) or not field.nullable:
            raise RuntimeError(
                f"Feature {name!r} must be a nullable float32, got "
                f"{field.type} (nullable={field.nullable})."
            )


def _require_table(value: object, *, label: str) -> None:
    if not isinstance(value, pa.Table):
        raise TypeError(
            f"Expected {label} to be a pyarrow Table, got "
            f"{type(value).__name__}."
        )


def _missing_inputs(
    catalog: FeatureCatalog,
    source: pa.Table,
) -> list[str]:
    """Returns the inputs the build needs that the source does not provide."""
    produced = set(source.column_names)
    missing: list[str] = []
    for spec in catalog.derived_specs:
        for name in spec.inputs:
            if name not in produced and name not in missing:
                missing.append(name)
        produced.add(spec.name)
    return missing


def _validate_specs(specs: tuple[FeatureSpec, ...]) -> None:
    names = [spec.name for spec in specs]
    duplicates = sorted({name for name in names if names.count(name) > 1})
    if duplicates:
        raise ValueError(
            "Duplicate feature spec name(s): " + ", ".join(duplicates) + "."
        )

    known = set(names)
    available = {spec.name for spec in specs if spec.is_source}
    for spec in specs:
        for name in spec.inputs:
            if name in known and name not in available:
                raise ValueError(
                    f"Feature {spec.name!r} requires feature {name!r} "
                    "before it is produced."
                )
        available.add(spec.name)


DEFAULT_CATALOG = FeatureCatalog(
    STORED_SPECS,
    FEATURE_TIER_REGISTRY,
)
