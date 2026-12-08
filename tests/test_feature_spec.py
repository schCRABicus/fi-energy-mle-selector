from __future__ import annotations

from dataclasses import FrozenInstanceError

import pyarrow as pa
import pytest

from fi_energy.features.models import FeatureComputation, FeatureSpec


class DummyComputation(FeatureComputation):
    inputs = ("wind_mw", "consumption_mw")

    def _compute(self, table: pa.Table) -> pa.Array:
        return pa.nulls(table.num_rows, type=pa.float32())


def make_spec(**overrides) -> FeatureSpec:
    values = {
        "name": "wind_penetration_ratio",
        "description": "Share of consumption met by wind.",
        "computation": DummyComputation(),
    }
    values.update(overrides)
    return FeatureSpec(**values)


def test_feature_spec_stores_metadata():
    spec = make_spec()

    assert spec.name == "wind_penetration_ratio"
    assert spec.description == "Share of consumption met by wind."
    assert spec.inputs == ("wind_mw", "consumption_mw")
    assert not spec.is_source


def test_feature_spec_reads_inputs_from_its_computation():
    spec = make_spec()

    assert spec.inputs == DummyComputation.inputs


def test_feature_spec_accepts_an_observed_column_with_no_computation():
    spec = FeatureSpec("wind_mw", "Hourly wind generation, MW.")

    assert spec.inputs == ()
    assert spec.is_source
    assert spec.computation is None


def test_feature_spec_metadata_is_json_serialisable():
    spec = make_spec()

    assert spec.metadata() == {
        "name": "wind_penetration_ratio",
        "inputs": ("wind_mw", "consumption_mw"),
        "description": "Share of consumption met by wind.",
    }


def test_feature_spec_equality_ignores_the_computation_instance():
    assert make_spec() == make_spec()


def test_feature_spec_is_immutable():
    spec = make_spec()

    with pytest.raises(FrozenInstanceError):
        spec.name = "other"  # type: ignore[misc]


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"name": ""}, "must not be empty"),
        ({"name": "not-valid"}, "valid Python identifier"),
        ({"description": ""}, "non-empty description"),
        ({"computation": "nope"}, "FeatureComputation"),
    ],
)
def test_feature_spec_rejects_invalid_metadata(overrides, message):
    with pytest.raises((TypeError, ValueError), match=message):
        make_spec(**overrides)
