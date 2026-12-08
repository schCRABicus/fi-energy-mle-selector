from __future__ import annotations

import pyarrow as pa
import pyarrow.compute as pc
import pytest

from fi_energy.features import (
    DEFAULT_CATALOG,
    FEATURE_TIER_REGISTRY,
    FeatureCatalog,
    FeatureComputation,
    FeatureSpec,
    FeatureTier,
    compute_features,
)


class AddA(FeatureComputation):
    inputs = ("x",)

    def _compute(self, table: pa.Table) -> pa.Array:
        return pa.array([1.0] * table.num_rows, type=pa.float32())


class AddB(FeatureComputation):
    inputs = ("a_feature",)

    def _compute(self, table: pa.Table) -> pa.Array:
        values = pc.cast(table["a_feature"], pa.float32())
        return pc.multiply(values, pa.scalar(2.0, pa.float32()))


A_SPEC = FeatureSpec("a_feature", "test", AddA())
B_SPEC = FeatureSpec("b_feature", "test", AddB())


def make_table() -> pa.Table:
    return pa.table({"x": pa.array([1.0, 2.0], type=pa.float32())})


def test_catalog_derives_feature_names_from_computed_specs():
    catalog = FeatureCatalog((A_SPEC, B_SPEC))

    assert catalog.feature_names == ("a_feature", "b_feature")
    assert catalog.derived_specs == (A_SPEC, B_SPEC)


def test_catalog_excludes_source_specs_from_computed_feature_names():
    source = FeatureSpec("x", "source")
    catalog = FeatureCatalog((source, A_SPEC))

    assert catalog.feature_names == ("a_feature",)
    assert [spec.name for spec in catalog.specs] == ["x", "a_feature"]


def test_catalog_normalizes_specs_to_a_tuple():
    catalog = FeatureCatalog([A_SPEC])  # type: ignore[arg-type]

    assert isinstance(catalog.specs, tuple)


def test_catalog_is_immutable():
    catalog = FeatureCatalog((A_SPEC,))

    with pytest.raises(AttributeError):
        catalog.specs = ()  # type: ignore[misc]


def test_catalog_rejects_an_empty_spec_list():
    with pytest.raises(ValueError, match="at least one feature spec"):
        FeatureCatalog(())


def test_catalog_rejects_duplicate_feature_names():
    duplicate = FeatureSpec("a_feature", "other", AddA())

    with pytest.raises(ValueError, match="Duplicate feature spec name"):
        FeatureCatalog((A_SPEC, duplicate))


def test_catalog_rejects_out_of_order_dependencies():
    with pytest.raises(ValueError, match="before it is produced"):
        FeatureCatalog((B_SPEC, A_SPEC))


def test_catalog_allows_a_source_spec_as_an_input():
    catalog = FeatureCatalog((FeatureSpec("x", "source"), A_SPEC))

    assert catalog.feature_names == ("a_feature",)


def test_compute_features_applies_specs_in_order():
    catalog = FeatureCatalog((A_SPEC, B_SPEC))

    result = compute_features(catalog, make_table())

    assert result.column_names == ["x", "a_feature", "b_feature"]
    assert result["b_feature"].to_pylist() == [2.0, 2.0]


def test_compute_features_rejects_an_existing_feature_column():
    table = make_table().append_column(
        "a_feature",
        pa.array([0.5, 0.5], type=pa.float32()),
    )

    with pytest.raises(ValueError, match="already has feature column"):
        compute_features(FeatureCatalog((A_SPEC,)), table)


def test_compute_features_rejects_a_non_table():
    with pytest.raises(TypeError, match="pyarrow Table"):
        compute_features(FeatureCatalog((A_SPEC,)), {})  # type: ignore[arg-type]


def test_compute_features_rejects_a_non_array_result():
    class ReturnsTable(FeatureComputation):
        inputs = ("x",)

        def _compute(self, table: pa.Table) -> pa.Table:  # type: ignore[override]
            return table

    spec = FeatureSpec("bad", "test", ReturnsTable())

    with pytest.raises(RuntimeError, match="not a pyarrow array"):
        compute_features(FeatureCatalog((spec,)), make_table())


def test_compute_features_rejects_a_row_count_change():
    class DropsRows(FeatureComputation):
        inputs = ("x",)

        def _compute(self, table: pa.Table) -> pa.Array:
            return pa.array([1.0], type=pa.float32())

    spec = FeatureSpec("bad", "test", DropsRows())

    with pytest.raises(RuntimeError, match="changed the row count"):
        compute_features(FeatureCatalog((spec,)), make_table())


def test_compute_features_rejects_a_non_float32_result():
    class WrongDtype(FeatureComputation):
        inputs = ("x",)

        def _compute(self, table: pa.Table) -> pa.Array:
            return pa.array([1] * table.num_rows, type=pa.int32())

    spec = FeatureSpec("bad", "test", WrongDtype())

    with pytest.raises(RuntimeError, match="must be float32"):
        compute_features(FeatureCatalog((spec,)), make_table())


def test_default_catalog_contains_the_registered_features():
    assert DEFAULT_CATALOG.feature_names == (
        "wind_penetration_ratio",
        "wind_capacity_factor",
        "heating_degree_hours",
        "temp_rolling_24h",
        "temp_rolling_72h",
        "wind_temp_interaction",
        "sin_hour",
        "cos_hour",
        "sin_month",
        "cos_month",
        "is_weekend",
        "is_fi_public_holiday",
    )
    assert len(DEFAULT_CATALOG.specs) == 24
    assert DEFAULT_CATALOG.specs[0].name == "wind_mw"


def test_default_catalog_contains_every_feature_tier():
    assert [tier.key for tier in DEFAULT_CATALOG.tiers] == [
        "basic",
        "domain",
        "expanded",
        "price_history",
    ]
    assert DEFAULT_CATALOG.tiers == FEATURE_TIER_REGISTRY


def test_catalog_rejects_duplicate_tier_keys():
    tier = FeatureTier(
        key="duplicate",
        label="duplicate",
        description="duplicate",
        specs=(A_SPEC,),
    )

    with pytest.raises(ValueError, match="Duplicate feature tier key"):
        FeatureCatalog((A_SPEC,), (tier, tier))
