from __future__ import annotations

import statistics
from datetime import UTC, datetime, timedelta

import pyarrow as pa
import pytest

from fi_energy.features import (
    FEATURE_COLUMNS,
    FEATURE_TIER_REGISTRY,
    PRICE_HISTORY_TIER,
    SOURCE_TARGET_COLUMN,
    TARGET_COLUMN,
    augment_for_tier,
    augment_with_price_history,
    price_history_feature_names,
)

START = datetime(2024, 1, 1, tzinfo=UTC)


def _timestamps(hours: list[int]) -> pa.Array:
    return pa.array(
        [START + timedelta(hours=hour) for hour in hours],
        type=pa.timestamp("us", tz="UTC"),
    )


def _price_source(hours: list[int], prices: list[float] | None = None) -> pa.Table:
    values = (
        [float(hour) for hour in hours] if prices is None else prices
    )
    return pa.table(
        {
            "timestamp_utc": _timestamps(hours),
            SOURCE_TARGET_COLUMN: pa.array(values, type=pa.float32()),
        }
    )


def _dataset(hours: list[int]) -> pa.Table:
    columns: dict[str, pa.Array] = {
        "timestamp_utc": _timestamps(hours),
    }
    for index, name in enumerate(FEATURE_COLUMNS):
        columns[name] = pa.array(
            [float(index + hour) for hour in hours],
            type=pa.float32(),
        )
    columns[TARGET_COLUMN] = pa.array(
        [float(hour) for hour in hours],
        type=pa.float32(),
    )
    return pa.table(columns)


def test_price_tier_has_ten_past_only_columns():
    names = price_history_feature_names()

    assert len(names) == 10
    assert len(set(names)) == len(names)
    assert "spot_price_lag_0h" in names
    assert "spot_price_change_1h" in names
    assert "spot_price_mean_24h" in names
    assert "spot_price_std_168h" in names
    assert TARGET_COLUMN not in names
    assert PRICE_HISTORY_TIER.key == "price_history"
    assert len(PRICE_HISTORY_TIER.columns) == len(FEATURE_COLUMNS) + 10
    assert PRICE_HISTORY_TIER in FEATURE_TIER_REGISTRY


def test_lags_read_the_exact_hour_and_the_current_price():
    source = _price_source([0, 1, 2, 3], [10.0, 11.0, 13.0, 17.0])
    dataset = _dataset([2, 3])

    augmented = augment_with_price_history(dataset, source)

    assert augmented["spot_price_lag_0h"].to_pylist() == pytest.approx(
        [13.0, 17.0]
    )
    assert augmented["spot_price_lag_1h"].to_pylist() == pytest.approx(
        [11.0, 13.0]
    )
    assert augmented["spot_price_lag_2h"].to_pylist() == pytest.approx(
        [10.0, 11.0]
    )
    assert augmented["spot_price_change_1h"].to_pylist() == pytest.approx(
        [2.0, 4.0]
    )
    assert augmented["spot_price_lag_24h"].null_count == 2


def test_lag_is_null_when_an_exact_hour_is_missing():
    source = _price_source([0, 2, 3])
    dataset = _dataset([2, 3])

    augmented = augment_with_price_history(dataset, source)

    # A row-based shift would use hour 0 for the first row; exact hourly
    # lookups must return null because hour 1 is absent.
    assert augmented["spot_price_lag_1h"].to_pylist()[0] is None
    assert augmented["spot_price_lag_1h"].to_pylist()[1] == pytest.approx(2.0)
    assert augmented["spot_price_mean_24h"].null_count == 2
    assert augmented["spot_price_std_24h"].null_count == 2


def test_price_history_ignores_future_source_rows():
    dataset = _dataset([2, 3])
    first = _price_source([0, 1, 2, 3], [0.0, 1.0, 2.0, 3.0])
    future = _price_source([4], [999_999.0])
    second = pa.concat_tables([first, future])

    first_augmented = augment_with_price_history(dataset, first)
    second_augmented = augment_with_price_history(dataset, second)

    for name in price_history_feature_names():
        assert first_augmented[name].to_pylist() == second_augmented[
            name
        ].to_pylist()


def test_rolling_mean_and_population_std_cover_the_trailing_window():
    hours = list(range(0, 169))
    source = _price_source(hours)
    dataset = _dataset([23, 167])

    augmented = augment_with_price_history(dataset, source)

    first_window = list(range(0, 24))
    second_window = list(range(0, 168))
    assert augmented["spot_price_mean_24h"][0].as_py() == pytest.approx(
        statistics.fmean(first_window)
    )
    assert augmented["spot_price_std_24h"][0].as_py() == pytest.approx(
        statistics.pstdev(first_window), rel=1e-5
    )
    assert augmented["spot_price_mean_168h"][1].as_py() == pytest.approx(
        statistics.fmean(second_window)
    )
    assert augmented["spot_price_std_168h"][1].as_py() == pytest.approx(
        statistics.pstdev(second_window), rel=1e-5
    )


def test_price_tier_adds_price_columns_without_the_expanded_tier():
    source = _price_source([0, 1, 2, 3])
    dataset = _dataset([2, 3])

    augmented = augment_for_tier(dataset, source, PRICE_HISTORY_TIER)

    assert all(
        name in augmented.column_names
        for name in price_history_feature_names()
    )
    assert "wind_mw_lag_1h" not in augmented.column_names
    assert augmented.num_rows == dataset.num_rows


def test_price_history_requires_a_timestamp_and_source_rows():
    source = _price_source([0, 1])

    with pytest.raises(ValueError, match="missing"):
        augment_with_price_history(
            _dataset([1]).select([TARGET_COLUMN]), source
        )
    with pytest.raises(ValueError, match="missing"):
        augment_with_price_history(
            _dataset([1]), source.select(["timestamp_utc"])
        )
    with pytest.raises(ValueError, match="no rows"):
        augment_with_price_history(_dataset([1]), source.slice(0, 0))
