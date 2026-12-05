from __future__ import annotations

from datetime import UTC, datetime, timedelta

import pyarrow as pa
import pytest

from fi_energy.evaluation.selection import (
    predicted_price_table,
    realized_price_table,
)
from fi_energy.features.dataset import TARGET_COLUMN
from fi_energy.training import HeteroscedasticModel, MLPConfig

TIMESTAMP = pa.timestamp("us", tz="UTC")
FLOAT = pa.float64()
FEATURES = ("wind_mw", "consumption_mw")
VAT_2026 = 1.255


def hourly_table(rows: int = 24) -> pa.Table:
    start = datetime(2026, 10, 1, tzinfo=UTC)
    timestamps = [start + timedelta(hours=index) for index in range(rows)]
    wind = [float(index) / 2.0 for index in range(rows)]
    consumption = [20.0 + float(index) for index in range(rows)]
    target = [5.0 + 0.1 * base + 0.02 * load for base, load in zip(wind, consumption)]
    return pa.table(
        {
            "timestamp_utc": pa.array(timestamps, type=TIMESTAMP),
            "wind_mw": pa.array(wind, type=FLOAT),
            "consumption_mw": pa.array(consumption, type=FLOAT),
            TARGET_COLUMN: pa.array(target, type=FLOAT),
        }
    )


@pytest.fixture(scope="module")
def fitted_model() -> HeteroscedasticModel:
    table = hourly_table()
    training = table.slice(0, 16)
    validation = table.slice(16, 8)
    return HeteroscedasticModel.fit(
        training,
        validation,
        config=MLPConfig(
            hidden_sizes=(4,),
            learning_rate=1e-2,
            batch_size=4,
            max_epochs=4,
            patience=2,
            seed=3,
        ),
        feature_columns=FEATURES,
        target_column=TARGET_COLUMN,
    )


def test_predicted_prices_move_to_delivery_hours_and_include_vat(fitted_model):
    table = hourly_table()

    mean, variance = fitted_model.predict(table)
    prices = predicted_price_table(fitted_model, table)

    assert prices.num_rows == table.num_rows
    assert prices.column_names == [
        "timestamp_utc",
        "spot_price_c_kwh",
        "spot_price_std_c_kwh",
    ]
    assert prices["timestamp_utc"].to_pylist()[0] == datetime(
        2026, 10, 1, 1, tzinfo=UTC
    )
    assert prices["spot_price_c_kwh"].to_pylist() == pytest.approx(
        [value * VAT_2026 for value in mean.tolist()]
    )
    assert prices["spot_price_std_c_kwh"].to_pylist() == pytest.approx(
        [value**0.5 * VAT_2026 for value in variance.tolist()]
    )
    assert all(value > 0.0 for value in prices["spot_price_std_c_kwh"].to_pylist())


def test_predicted_prices_can_stay_vat_exclusive(fitted_model):
    prices = predicted_price_table(fitted_model, hourly_table(), add_vat=False)
    mean, _ = fitted_model.predict(hourly_table())

    assert prices["spot_price_c_kwh"].to_pylist() == pytest.approx(mean.tolist())


def test_realized_prices_use_the_target_and_delivery_hour():
    table = hourly_table()

    realized = realized_price_table(table)

    assert realized.num_rows == table.num_rows
    assert realized.column_names == ["timestamp_utc", "spot_price_c_kwh"]
    assert realized["timestamp_utc"].to_pylist()[0] == datetime(
        2026, 10, 1, 1, tzinfo=UTC
    )
    assert realized["spot_price_c_kwh"].to_pylist() == pytest.approx(
        [
            value * VAT_2026
            for value in table[TARGET_COLUMN].to_pylist()
        ]
    )
