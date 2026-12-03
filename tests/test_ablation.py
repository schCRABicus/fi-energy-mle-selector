from __future__ import annotations

import math
from datetime import UTC, datetime, timedelta

import pyarrow as pa
import pyarrow.compute as pc
import pytest

from fi_energy.features import (
    BASIC_FEATURE_COLUMNS,
    EXPANDED_LAG_HOURS,
    FEATURE_COLUMNS,
    FEATURE_TIERS,
    RAW_FEATURE_COLUMNS,
    TARGET_COLUMN,
    augment_with_expanded_features,
    complete_cases,
    expanded_feature_names,
)

START = datetime(2024, 1, 1, tzinfo=UTC)


def _timestamps(hours: list[int]) -> pa.Array:
    return pa.array(
        [START + timedelta(hours=hour) for hour in hours],
        type=pa.timestamp("us", tz="UTC"),
    )


def _source(hours: list[int]) -> pa.Table:
    columns: dict[str, pa.Array] = {
        "timestamp_utc": _timestamps(hours),
    }
    for index, name in enumerate(RAW_FEATURE_COLUMNS):
        columns[name] = pa.array(
            [index * 100.0 + hour for hour in hours],
            type=pa.float32(),
        )
    return pa.table(columns)


def _dataset(hours: list[int]) -> pa.Table:
    columns: dict[str, pa.Array] = {
        "timestamp_utc": _timestamps(hours),
    }
    for index, name in enumerate(FEATURE_COLUMNS):
        columns[name] = pa.array(
            [index + hour / 10.0 for hour in hours],
            type=pa.float32(),
        )
    columns[TARGET_COLUMN] = pa.array(
        [float(hour) for hour in hours],
        type=pa.float32(),
    )
    return pa.table(columns)


def test_tiers_are_nested_and_have_the_expected_sizes():
    tiers = {tier.key: tier for tier in FEATURE_TIERS}

    assert tuple(tiers) == ("basic", "domain", "expanded")
    assert len(tiers["basic"].columns) == 6
    assert len(tiers["domain"].columns) == 24
    assert len(tiers["expanded"].columns) == 84
    assert set(tiers["basic"].columns) <= set(tiers["domain"].columns)
    assert set(tiers["domain"].columns) <= set(tiers["expanded"].columns)
    assert len(expanded_feature_names()) == 60
    assert all(
        TARGET_COLUMN not in tier.columns for tier in FEATURE_TIERS
    )


def test_basic_tier_uses_direct_supply_demand_and_calendar_signals():
    assert BASIC_FEATURE_COLUMNS == (
        "wind_mw",
        "consumption_mw",
        "helsinki_temperature_c",
        "sin_hour",
        "cos_hour",
        "is_weekend",
    )


def test_lag_reads_the_exact_past_hour():
    source = _source([0, 1, 2, 3])
    dataset = _dataset([2, 3])

    augmented = augment_with_expanded_features(dataset, source)

    assert augmented["wind_mw_lag_1h"].to_pylist() == pytest.approx(
        [source["wind_mw"][1].as_py(), source["wind_mw"][2].as_py()]
    )
    assert augmented["wind_mw_lag_24h"].null_count == 2
    assert EXPANDED_LAG_HOURS == (1, 24, 168)


def test_lag_is_null_when_an_intermediate_hour_is_missing():
    source = _source([0, 2, 3])
    dataset = _dataset([2, 3])

    augmented = augment_with_expanded_features(dataset, source)

    # A row-based shift would use hour 0 here; an exact hourly lag must be
    # null because hour 1 is absent from the source.
    assert augmented["wind_mw_lag_1h"][0].as_py() is None
    assert augmented["wind_mw_lag_1h"][1].as_py() == pytest.approx(
        source["wind_mw"][1].as_py()
    )


def test_lag_ignores_future_source_rows():
    dataset = _dataset([2, 3])
    first = _source([0, 1, 2, 3])
    # Only the source row after the last dataset timestamp differs.
    future = pa.table(
        {
            "timestamp_utc": _timestamps([4]),
            **{
                name: pa.array([999_999.0], type=pa.float32())
                for name in RAW_FEATURE_COLUMNS
            },
        }
    )
    second = pa.concat_tables([first, future])

    first_augmented = augment_with_expanded_features(dataset, first)
    second_augmented = augment_with_expanded_features(dataset, second)

    for name in ("wind_mw_lag_1h", "wind_mw_lag_24h"):
        assert first_augmented[name].to_pylist() == second_augmented[
            name
        ].to_pylist()


def test_squared_columns_are_the_square_of_the_domain_feature():
    augmented = augment_with_expanded_features(
        _dataset([2, 3]), _source([0, 1, 2, 3])
    )

    squared = augmented["wind_mw_squared"].to_pylist()
    original = augmented["wind_mw"].to_pylist()
    assert squared == pytest.approx([value**2 for value in original])


def test_complete_cases_drops_null_and_non_finite_rows():
    table = pa.table(
        {
            "a": pa.array([1.0, None, 3.0, 4.0, math.inf], type=pa.float32()),
            "b": pa.array([1.0, 2.0, math.nan, 4.0, 5.0], type=pa.float32()),
        }
    )

    complete = complete_cases(table, ("a", "b"))

    assert complete["a"].to_pylist() == pytest.approx([1.0, 4.0])
    assert complete["b"].to_pylist() == pytest.approx([1.0, 4.0])


def test_augment_rejects_missing_columns_and_empty_sources():
    dataset = _dataset([2])
    source = _source([1, 2])

    with pytest.raises(ValueError, match="missing"):
        augment_with_expanded_features(
            dataset, source.select(["timestamp_utc"])
        )
    with pytest.raises(ValueError, match="missing"):
        augment_with_expanded_features(
            dataset.select(["timestamp_utc"]), source
        )
    with pytest.raises(ValueError, match="no rows"):
        augment_with_expanded_features(dataset, source.slice(0, 0))


def test_complete_cases_requires_every_named_column():
    table = _dataset([2, 3])

    with pytest.raises(ValueError, match="missing"):
        complete_cases(table, ("wind_mw", "not_a_column"))


def test_augment_preserves_the_dataset_rows_and_columns():
    dataset = _dataset([2, 3])
    augmented = augment_with_expanded_features(dataset, _source([0, 1, 2, 3]))

    assert augmented.num_rows == dataset.num_rows
    assert augmented.column_names[: len(dataset.column_names)] == (
        dataset.column_names
    )
    assert pc.equal(
        augmented["timestamp_utc"], dataset["timestamp_utc"]
    ).to_pylist() == [True, True]
