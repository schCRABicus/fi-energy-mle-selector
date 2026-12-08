from __future__ import annotations

import pyarrow as pa
import pytest

from fi_energy.features.models import FeatureComputation


def make_table() -> pa.Table:
    return pa.table({"x": pa.array([1.0, 2.0], type=pa.float64())})


class DummyComputation(FeatureComputation):
    inputs = ("x",)

    def _compute(self, table: pa.Table) -> pa.Array:
        return pa.array([1.0] * table.num_rows, type=pa.float32())


def test_compute_returns_one_column_aligned_with_the_table():
    result = DummyComputation().compute(make_table())

    assert isinstance(result, pa.Array)
    assert result.type == pa.float32()
    assert result.to_pylist() == [1.0, 1.0]


def test_compute_rejects_missing_input():
    with pytest.raises(ValueError, match="missing required column"):
        DummyComputation().compute(pa.table({"y": [1.0]}))


def test_compute_rejects_non_table():
    with pytest.raises(TypeError, match="pyarrow Table"):
        DummyComputation().compute({})  # type: ignore[arg-type]


def test_compute_validates_before_running():
    calls: list[bool] = []

    class SpyComputation(FeatureComputation):
        inputs = ("missing",)

        def _compute(self, table: pa.Table) -> pa.Array:
            calls.append(True)
            return pa.nulls(table.num_rows, type=pa.float32())

    with pytest.raises(ValueError, match="missing required column"):
        SpyComputation().compute(make_table())

    assert calls == []


@pytest.mark.parametrize(
    ("attrs", "match"),
    [
        ({}, "non-empty tuple 'inputs'"),
        ({"inputs": ()}, "non-empty tuple 'inputs'"),
        ({"inputs": ["x"]}, "non-empty tuple 'inputs'"),
        ({"inputs": "x"}, "non-empty tuple 'inputs'"),
        ({"inputs": ("",)}, "non-empty strings"),
        ({"inputs": ("x", "x")}, "duplicate inputs"),
    ],
)
def test_computation_declaration_validation(
    attrs: dict[str, object],
    match: str,
) -> None:
    with pytest.raises(TypeError, match=match):
        type(
            "BadComputation",
            (FeatureComputation,),
            {"_compute": lambda self, table: table, **attrs},
        )


def test_computation_is_abstract():
    with pytest.raises(TypeError):
        FeatureComputation()  # type: ignore[abstract]
