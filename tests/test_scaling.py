from __future__ import annotations

import math

import pyarrow as pa
import pyarrow.compute as pc
import pytest

from fi_energy.training import ColumnStatistics, FeatureScaler


def float_table(**columns: list[float]) -> pa.Table:
    return pa.table(
        {
            name: pa.array(values, type=pa.float32())
            for name, values in columns.items()
        }
    )


def test_fit_uses_population_statistics():
    scaler = FeatureScaler.fit(float_table(a=[1.0, 2.0, 3.0, 4.0]), ("a",))
    fitted = scaler.column("a")

    assert fitted.mean == pytest.approx(2.5)
    assert fitted.stddev == pytest.approx(math.sqrt(1.25))
    assert fitted.scale == pytest.approx(math.sqrt(1.25))


def test_standardize_centres_and_scales_without_touching_other_columns():
    table = float_table(a=[1.0, 2.0, 3.0, 4.0], b=[10.0, 20.0, 30.0, 40.0])
    scaler = FeatureScaler.fit(table, ("a",))

    scaled = scaler.standardize(table)

    values = scaled["a"].to_pylist()
    assert sum(values) / len(values) == pytest.approx(0.0, abs=1e-6)
    assert pc.stddev(scaled["a"], ddof=0).as_py() == pytest.approx(1.0, abs=1e-6)
    assert scaled["a"].type == pa.float32()
    assert scaled["b"].to_pylist() == [10.0, 20.0, 30.0, 40.0]


def test_zero_variance_columns_become_zeros_without_dividing_by_zero():
    table = float_table(a=[3.0, 3.0, 3.0])
    scaler = FeatureScaler.fit(table, ("a",))

    assert scaler.column("a").stddev == 0.0
    assert scaler.column("a").scale == 1.0
    assert scaler.standardize(table)["a"].to_pylist() == [0.0, 0.0, 0.0]


def test_fitting_and_standardizing_leave_the_input_unchanged():
    table = float_table(a=[1.0, 2.0, 3.0])
    original = table.to_pydict()

    FeatureScaler.fit(table, ("a",)).standardize(table)

    assert table.to_pydict() == original


def test_fit_rejects_missing_non_floating_null_and_empty_columns():
    with pytest.raises(ValueError, match="missing"):
        FeatureScaler.fit(float_table(a=[1.0]), ("b",))
    with pytest.raises(ValueError, match="floating"):
        FeatureScaler.fit(
            pa.table({"a": pa.array([1, 2], type=pa.int64())}), ("a",)
        )
    with pytest.raises(ValueError, match="null"):
        FeatureScaler.fit(
            pa.table({"a": pa.array([1.0, None], type=pa.float32())}), ("a",)
        )
    with pytest.raises(ValueError, match="no rows"):
        FeatureScaler.fit(
            pa.table({"a": pa.array([], type=pa.float32())}), ("a",)
        )


def test_fit_rejects_non_finite_values():
    with pytest.raises(ValueError, match="non-finite"):
        FeatureScaler.fit(float_table(a=[1.0, float("nan")]), ("a",))
    with pytest.raises(ValueError, match="non-finite"):
        FeatureScaler.fit(float_table(a=[1.0, float("inf")]), ("a",))


def test_fit_rejects_malformed_column_lists():
    table = float_table(a=[1.0, 2.0])
    with pytest.raises(TypeError, match="not a string"):
        FeatureScaler.fit(table, "a")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="at least one"):
        FeatureScaler.fit(table, ())
    with pytest.raises(ValueError, match="unique"):
        FeatureScaler.fit(table, ("a", "a"))


def test_standardize_rejects_missing_or_non_floating_columns():
    scaler = FeatureScaler.fit(float_table(a=[1.0, 2.0]), ("a",))

    with pytest.raises(ValueError, match="missing"):
        scaler.standardize(float_table(b=[1.0, 2.0]))
    with pytest.raises(ValueError, match="floating"):
        scaler.standardize(
            pa.table({"a": pa.array([1, 2], type=pa.int64())})
        )
    with pytest.raises(TypeError, match="pyarrow Table"):
        scaler.standardize(  # type: ignore[arg-type]
            float_table(a=[1.0, 2.0]).to_pydict()
        )


def test_column_statistics_validates_statistics():
    with pytest.raises(ValueError, match="non-negative"):
        ColumnStatistics(column="a", mean=0.0, stddev=-1.0)
    with pytest.raises(ValueError, match="finite non-negative"):
        ColumnStatistics(column="a", mean=0.0, stddev=float("nan"))
    with pytest.raises(ValueError, match="non-finite mean"):
        ColumnStatistics(column="a", mean=float("nan"), stddev=1.0)
    with pytest.raises(ValueError, match="must not be empty"):
        ColumnStatistics(column="  ", mean=0.0, stddev=1.0)


def test_feature_scaler_rejects_invalid_collections():
    column = ColumnStatistics(column="a", mean=0.0, stddev=1.0)
    with pytest.raises(ValueError, match="at least one"):
        FeatureScaler(())
    with pytest.raises(ValueError, match="Duplicate"):
        FeatureScaler((column, column))
    with pytest.raises(TypeError, match="sequence"):
        FeatureScaler(column)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="ColumnStatistics"):
        FeatureScaler(("a",))  # type: ignore[arg-type]


def test_scaler_serialises_to_plain_values():
    scaler = FeatureScaler.fit(float_table(a=[1.0, 2.0, 3.0]), ("a",))
    payload = scaler.to_dict()

    assert payload["a"]["mean"] == pytest.approx(2.0)
    assert payload["a"]["stddev"] == pytest.approx(math.sqrt(2 / 3))
    assert set(payload) == {"a"}
    with pytest.raises(KeyError, match="b"):
        scaler.column("b")