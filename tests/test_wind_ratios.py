from __future__ import annotations

import json
import math
from datetime import UTC, datetime, timedelta

import pyarrow as pa
import pytest

from fi_energy.features import (
    FeatureCatalog,
    build_features,
    compute_features,
    describe_features,
)
from fi_energy.features.computations._support import (
    WIND_CAPACITY_FACTOR,
    WIND_PENETRATION_RATIO,
    safe_ratio,
)
from fi_energy.features.diagnostics import wind_ratio_diagnostics
from fi_energy.features.specs import (
    WIND_CAPACITY_FACTOR_SPEC,
    WIND_PENETRATION_RATIO_SPEC,
)

START = datetime(2024, 1, 1, tzinfo=UTC)
UTC_TIMESTAMP = pa.timestamp("us", tz="UTC")
FEATURE_COLUMNS = [WIND_PENETRATION_RATIO, WIND_CAPACITY_FACTOR]
WIND_ONLY_CATALOG = FeatureCatalog((
    WIND_PENETRATION_RATIO_SPEC,
    WIND_CAPACITY_FACTOR_SPEC,
))


def make_table(
    winds: list[float | None],
    consumptions: list[float | None],
    capacities: list[float | None],
    *,
    timestamps: list[datetime] | None = None,
) -> pa.Table:
    schema = pa.schema([
        pa.field("timestamp_utc", UTC_TIMESTAMP, nullable=False),
        pa.field("wind_mw", pa.float32()),
        pa.field("consumption_mw", pa.float32()),
        pa.field("wind_capacity_mw", pa.float32()),
    ])
    rows = len(winds)
    return pa.Table.from_pydict(
        {
            "timestamp_utc": timestamps
            or [START + timedelta(hours=index) for index in range(rows)],
            "wind_mw": winds,
            "consumption_mw": consumptions,
            "wind_capacity_mw": capacities,
        },
        schema=schema,
    )


def test_compute_appends_ratios_in_declaration_order():
    table = make_table([2500.0], [10000.0], [8000.0])

    result = compute_features(WIND_ONLY_CATALOG, table)

    assert result.column_names == [*table.column_names, *FEATURE_COLUMNS]
    assert result[WIND_PENETRATION_RATIO].to_pylist() == [
        pytest.approx(0.25)
    ]
    assert result[WIND_CAPACITY_FACTOR].to_pylist() == [
        pytest.approx(0.3125)
    ]


def test_compute_preserves_source_columns_and_metadata():
    table = make_table([2500.0], [10000.0], [8000.0]).replace_schema_metadata({
        b"k": b"v"
    })
    original_columns = table.column_names

    result = compute_features(WIND_ONLY_CATALOG, table)

    assert result.column_names[: len(original_columns)] == original_columns
    assert result["timestamp_utc"].to_pylist() == table["timestamp_utc"].to_pylist()
    assert result.schema.field("timestamp_utc").type == UTC_TIMESTAMP
    assert not result.schema.field("timestamp_utc").nullable
    assert result.schema.metadata == {b"k": b"v"}
    assert table.column_names == original_columns


def test_compute_propagates_nulls_per_input():
    table = make_table(
        [None, 1000.0, 1000.0],
        [10000.0, None, 10000.0],
        [8000.0, 8000.0, None],
    )

    result = compute_features(WIND_ONLY_CATALOG, table)

    assert result[WIND_PENETRATION_RATIO].to_pylist() == [
        None,
        None,
        pytest.approx(0.1),
    ]
    assert result[WIND_CAPACITY_FACTOR].to_pylist() == [
        None,
        pytest.approx(0.125),
        None,
    ]


def test_compute_nulls_zero_denominators():
    table = make_table([100.0, 100.0], [0.0, 10000.0], [0.0, 8000.0])

    result = compute_features(WIND_ONLY_CATALOG, table)

    penetration = result[WIND_PENETRATION_RATIO].to_pylist()
    capacity_factor = result[WIND_CAPACITY_FACTOR].to_pylist()
    assert penetration[0] is None
    assert capacity_factor[0] is None
    assert penetration[1] == pytest.approx(0.01)
    assert capacity_factor[1] == pytest.approx(0.0125)
    assert all(
        value is None or not math.isinf(value)
        for value in [*penetration, *capacity_factor]
    )


def test_compute_clips_negative_wind_to_zero():
    table = make_table(
        [-32.4, -1.0, 15000.0],
        [10000.0, 10000.0, 10000.0],
        [8000.0, 8000.0, 8000.0],
    )

    result = compute_features(WIND_ONLY_CATALOG, table)

    assert result[WIND_PENETRATION_RATIO].to_pylist()[:2] == [0.0, 0.0]
    assert result[WIND_CAPACITY_FACTOR].to_pylist()[:2] == [0.0, 0.0]
    assert result[WIND_PENETRATION_RATIO].to_pylist()[2] == pytest.approx(1.5)
    assert result[WIND_CAPACITY_FACTOR].to_pylist()[2] == pytest.approx(1.875)
    assert result["wind_mw"].to_pylist()[0] == pytest.approx(-32.4)


def test_compute_keeps_null_wind_while_clipping_neighbours():
    table = make_table([None, -5.0], [10000.0, 10000.0], [8000.0, 8000.0])

    result = compute_features(WIND_ONLY_CATALOG, table)

    assert result[WIND_PENETRATION_RATIO].to_pylist() == [None, 0.0]
    assert result[WIND_CAPACITY_FACTOR].to_pylist() == [None, 0.0]


def test_compute_rejects_missing_input():
    table = pa.table({
        "timestamp_utc": [START],
        "wind_mw": [1.0],
        "consumption_mw": [2.0],
    })

    with pytest.raises(ValueError, match="missing required column"):
        compute_features(WIND_ONLY_CATALOG, table)


def test_compute_rejects_non_numeric_input():
    table = pa.table({
        "timestamp_utc": [START],
        "wind_mw": ["1.0"],
        "consumption_mw": [2.0],
        "wind_capacity_mw": [3.0],
    })

    with pytest.raises(ValueError, match="must be numeric"):
        compute_features(WIND_ONLY_CATALOG, table)


def test_compute_rejects_non_table():
    with pytest.raises(TypeError, match="pyarrow Table"):
        compute_features(WIND_ONLY_CATALOG, {})  # type: ignore[arg-type]


def test_compute_rejects_existing_feature_columns():
    table = make_table([1.0], [2.0], [3.0]).append_column(
        WIND_PENETRATION_RATIO,
        pa.array([0.5], type=pa.float32()),
    )

    with pytest.raises(ValueError, match="already has feature column"):
        compute_features(WIND_ONLY_CATALOG, table)


def test_compute_handles_an_empty_table():
    table = make_table([], [], [])

    result = compute_features(WIND_ONLY_CATALOG, table)

    assert result.num_rows == 0
    assert result.schema.field(WIND_PENETRATION_RATIO).type == pa.float32()
    assert result.schema.field(WIND_CAPACITY_FACTOR).type == pa.float32()
    assert result[WIND_PENETRATION_RATIO].to_pylist() == []


def test_specs_declare_the_wind_ratio_inputs_and_descriptions():
    assert [spec.name for spec in WIND_ONLY_CATALOG.specs] == FEATURE_COLUMNS
    assert WIND_PENETRATION_RATIO_SPEC.inputs == (
        "wind_mw",
        "consumption_mw",
    )
    assert WIND_CAPACITY_FACTOR_SPEC.inputs == (
        "wind_mw",
        "wind_capacity_mw",
    )
    assert all(spec.description.strip() for spec in WIND_ONLY_CATALOG.specs)


def test_build_features_selects_timestamp_and_features():
    table = make_table(
        [2500.0, None],
        [10000.0, 10000.0],
        [8000.0, 8000.0],
    )

    result = build_features(WIND_ONLY_CATALOG, table)

    assert result.column_names == ["timestamp_utc", *FEATURE_COLUMNS]
    assert result.num_rows == table.num_rows
    assert result["timestamp_utc"].to_pylist() == table["timestamp_utc"].to_pylist()


def test_build_features_preserves_source_metadata():
    table = make_table([2500.0], [10000.0], [8000.0]).replace_schema_metadata({
        b"k": b"v"
    })

    result = build_features(WIND_ONLY_CATALOG, table)

    assert result.schema.metadata == {b"k": b"v"}


def test_build_features_rejects_empty_source():
    with pytest.raises(ValueError, match="no rows"):
        build_features(WIND_ONLY_CATALOG, make_table([], [], []))


def test_build_features_rejects_missing_timestamp():
    table = pa.table({
        "wind_mw": [1.0],
        "consumption_mw": [2.0],
        "wind_capacity_mw": [3.0],
    })

    with pytest.raises(ValueError, match="no 'timestamp_utc'"):
        build_features(WIND_ONLY_CATALOG, table)


def test_build_features_rejects_non_utc_timestamp_type():
    table = make_table([1.0], [2.0], [3.0]).set_column(
        0,
        "timestamp_utc",
        pa.array([START], type=pa.timestamp("us", tz="Europe/Helsinki")),
    )

    with pytest.raises(ValueError, match="must be"):
        build_features(WIND_ONLY_CATALOG, table)


def test_build_features_rejects_null_timestamps():
    table = make_table([1.0], [2.0], [3.0]).set_column(
        0,
        "timestamp_utc",
        pa.array([None], type=UTC_TIMESTAMP),
    )

    with pytest.raises(ValueError, match="null values"):
        build_features(WIND_ONLY_CATALOG, table)


def test_build_features_rejects_duplicate_timestamps():
    table = make_table(
        [1.0, 2.0],
        [3.0, 4.0],
        [5.0, 6.0],
        timestamps=[START, START],
    )

    with pytest.raises(ValueError, match="duplicate timestamp"):
        build_features(WIND_ONLY_CATALOG, table)


def test_build_features_rejects_off_grid_timestamps():
    table = make_table(
        [1.0, 2.0, 3.0],
        [4.0, 5.0, 6.0],
        [7.0, 8.0, 9.0],
        timestamps=[
            START,
            START + timedelta(minutes=30),
            START + timedelta(hours=1),
        ],
    )

    with pytest.raises(ValueError, match="hourly grid"):
        build_features(WIND_ONLY_CATALOG, table)


def test_build_features_rejects_non_table():
    with pytest.raises(TypeError, match="pyarrow Table"):
        build_features(WIND_ONLY_CATALOG, {})  # type: ignore[arg-type]


def test_describe_reports_policy_and_statistics():
    table = make_table(
        [-5.0, 1000.0, 2000.0],
        [0.0, 10000.0, 10000.0],
        [8000.0, 0.0, 8000.0],
    )
    features = build_features(WIND_ONLY_CATALOG, table)

    description = describe_features(WIND_ONLY_CATALOG, table, features)

    assert description["rows"] == 3
    assert description["feature_columns"] == FEATURE_COLUMNS
    assert [entry["name"] for entry in description["features"]] == FEATURE_COLUMNS
    assert [entry["inputs"] for entry in description["features"]] == [
        ("wind_mw", "consumption_mw"),
        ("wind_mw", "wind_capacity_mw"),
    ]
    wind_diagnostics = description["diagnostics"]["wind_ratios"]
    assert wind_diagnostics["negative_wind_count"] == 1
    assert wind_diagnostics["negative_wind_min_mw"] == pytest.approx(-5.0)
    assert wind_diagnostics["zero_denominators"] == {
        WIND_PENETRATION_RATIO: 1,
        WIND_CAPACITY_FACTOR: 1,
    }
    assert description["null_values"] == {
        WIND_PENETRATION_RATIO: 1,
        WIND_CAPACITY_FACTOR: 1,
    }
    assert description["input_null_counts"] == {
        "wind_mw": 0,
        "consumption_mw": 0,
        "wind_capacity_mw": 0,
    }
    assert description["statistics"][WIND_PENETRATION_RATIO]["min"] == (
        pytest.approx(0.1)
    )
    assert description["statistics"][WIND_PENETRATION_RATIO]["max"] == (
        pytest.approx(0.2)
    )
    assert description["statistics"][WIND_PENETRATION_RATIO]["mean"] == (
        pytest.approx(0.15)
    )
    assert description["statistics"][WIND_CAPACITY_FACTOR]["min"] == (
        pytest.approx(0.0)
    )
    assert description["statistics"][WIND_CAPACITY_FACTOR]["max"] == (
        pytest.approx(0.25)
    )
    assert description["statistics"][WIND_CAPACITY_FACTOR]["mean"] == (
        pytest.approx(0.125)
    )
    json.dumps(description)


def test_wind_ratios_diagnostics_summarises_the_raw_inputs():
    table = make_table(
        [-32.4, -1.0, 1000.0],
        [0.0, 10000.0, 10000.0],
        [0.0, 0.0, 8000.0],
    )

    diagnostics = wind_ratio_diagnostics(table)

    assert diagnostics["negative_wind_count"] == 2
    assert diagnostics["negative_wind_min_mw"] == pytest.approx(-32.4)
    assert diagnostics["zero_denominators"] == {
        WIND_PENETRATION_RATIO: 1,
        WIND_CAPACITY_FACTOR: 2,
    }


FLOAT32 = pa.float32()


def float32(values: list[float | None]) -> pa.Array:
    return pa.array(values, type=FLOAT32)


def test_safe_ratio_computes_float32_quotients():
    result = safe_ratio(
        float32([1.0, 3.0, None]),
        float32([2.0, 4.0, 2.0]),
    )

    assert result.type.equals(FLOAT32)
    assert result.to_pylist() == [0.5, 0.75, None]


def test_safe_ratio_promotes_integer_inputs():
    result = safe_ratio(
        pa.array([1, 3], type=pa.int64()),
        pa.array([2, 2], type=pa.int64()),
    )

    assert result.type.equals(FLOAT32)
    assert result.to_pylist() == [0.5, 1.5]


@pytest.mark.parametrize("denominator", [0.0, -0.0])
def test_safe_ratio_turns_zero_denominators_into_null(denominator):
    result = safe_ratio(
        float32([1.0, 2.0]),
        float32([denominator, 4.0]),
    )

    values = result.to_pylist()
    assert values[0] is None
    assert values[1] == 0.5
    assert all(value is None or not math.isinf(value) for value in values)


def test_safe_ratio_propagates_null_denominators():
    result = safe_ratio(float32([1.0]), float32([None]))

    assert result.to_pylist() == [None]


def test_safe_ratio_accepts_chunked_arrays():
    numerator = pa.chunked_array([[1.0, 2.0], [3.0]], type=FLOAT32)
    denominator = pa.chunked_array([[2.0], [2.0, 4.0]], type=FLOAT32)

    result = safe_ratio(numerator, denominator)

    assert isinstance(result, pa.ChunkedArray)
    assert result.to_pylist() == [0.5, 1.0, 0.75]


def test_safe_ratio_rejects_length_mismatch():
    with pytest.raises(ValueError, match="same length"):
        safe_ratio(float32([1.0]), float32([1.0, 2.0]))


def test_safe_ratio_rejects_non_numeric_inputs():
    with pytest.raises(ValueError, match="must be numeric"):
        safe_ratio(pa.array(["1"]), float32([2.0]))


def test_safe_ratio_rejects_non_arrow_inputs():
    with pytest.raises(TypeError, match="pyarrow"):
        safe_ratio([1.0], [2.0])  # type: ignore[arg-type]
