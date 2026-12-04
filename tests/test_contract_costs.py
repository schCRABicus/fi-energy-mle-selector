from __future__ import annotations

from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path

import pyarrow as pa
import pytest

from fi_energy.contracts import (
    CONTRACT_TIMEZONE,
    LOAD_KWH_COLUMN,
    SPOT_PRICE_COLUMN,
    SPOT_PRICE_STD_COLUMN,
    AnnualContractCostCalculator,
    ContractCostCalculator,
    CostInputs,
    FixedAnnualCostCalculator,
    OfferCategory,
    PricingModel,
    annual_contract_cost,
    fixed_annual_cost,
    hybrid_annual_cost,
    load_offer_catalog,
    spot_annual_cost,
)

CONFIG_PATH = Path(__file__).resolve().parents[1] / "configs" / "offers.json"
TIMESTAMP = pa.timestamp("us", tz="UTC")
FLOAT = pa.float64()


def make_table(
    timestamps: list[datetime],
    column: str,
    values: list[float],
) -> pa.Table:
    return pa.table(
        {
            "timestamp_utc": pa.array(timestamps, type=TIMESTAMP),
            column: pa.array(values, type=FLOAT),
        }
    )


def monthly_timestamps() -> list[datetime]:
    return [datetime(2025, month, 1, tzinfo=UTC) for month in range(1, 13)]


def make_spot(
    timestamps: list[datetime],
    means: list[float],
    stds: list[float] | None = None,
) -> pa.Table:
    table = make_table(timestamps, SPOT_PRICE_COLUMN, means)
    if stds is not None:
        table = table.append_column(
            SPOT_PRICE_STD_COLUMN,
            pa.array(stds, type=FLOAT),
        )
    return table


def catalog_offer(category: OfferCategory):
    return load_offer_catalog(CONFIG_PATH).by_category(category)[0]


def test_fixed_annual_cost_charges_rate_and_twelve_monthly_fees():
    offer = catalog_offer(OfferCategory.FIXED)
    timestamps = monthly_timestamps()
    load = make_table(timestamps, LOAD_KWH_COLUMN, [1.0] * 12)

    cost = fixed_annual_cost(offer, load)

    assert cost.offer_id == offer.id
    assert cost.energy_kwh == pytest.approx(12.0)
    assert cost.monthly_fees_eur == pytest.approx(
        offer.prices.monthly_fee_eur * 12
    )
    assert cost.expected_eur == pytest.approx(
        offer.prices.monthly_fee_eur * 12
        + offer.prices.energy_price_c_kwh * 12 / 100
    )
    assert cost.std_eur == 0.0
    assert len(cost.monthly) == 12
    assert cost.monthly[0].month == "2025-01"
    assert cost.monthly[0].monthly_fee_eur == pytest.approx(
        offer.prices.monthly_fee_eur
    )
    assert cost.monthly[0].expected_bill_eur == pytest.approx(
        offer.prices.monthly_fee_eur
        + offer.prices.energy_price_c_kwh / 100
    )


def test_spot_annual_cost_propagates_hourly_standard_deviation():
    offer = catalog_offer(OfferCategory.SPOT)
    timestamps = monthly_timestamps()
    load = make_table(timestamps, LOAD_KWH_COLUMN, [10.0] * 12)
    spot = make_spot(timestamps, [5.0] * 12, [2.0] * 12)

    cost = spot_annual_cost(offer, load, spot)

    assert cost.expected_eur == pytest.approx(
        offer.prices.monthly_fee_eur * 12
        + 12 * 10.0 * (5.0 + offer.prices.spot_margin_c_kwh) / 100
    )
    assert cost.std_eur == pytest.approx(
        (12 * (10.0 * 2.0 / 100) ** 2) ** 0.5
    )
    assert cost.monthly[0].expected_energy_eur == pytest.approx(
        10.0 * (5.0 + offer.prices.spot_margin_c_kwh) / 100
    )


def test_spot_without_uncertainty_is_a_realized_cost():
    offer = catalog_offer(OfferCategory.SPOT)
    timestamps = monthly_timestamps()
    load = make_table(timestamps, LOAD_KWH_COLUMN, [10.0] * 12)
    spot = make_spot(timestamps, [5.0] * 12)

    cost = spot_annual_cost(offer, load, spot)

    assert cost.std_eur == 0.0
    assert cost.expected_eur == pytest.approx(
        offer.prices.monthly_fee_eur * 12
        + 12 * 10.0 * (5.0 + offer.prices.spot_margin_c_kwh) / 100
    )


def two_hour_monthly_inputs() -> tuple[list[datetime], list[float]]:
    timestamps: list[datetime] = []
    values: list[float] = []
    for month in range(1, 13):
        timestamps.extend(
            [
                datetime(2025, month, 1, tzinfo=UTC),
                datetime(2025, month, 1, 1, tzinfo=UTC),
            ]
        )
        values.extend([1.0, 3.0])
    return timestamps, values


def test_hybrid_annual_cost_uses_monthly_consumption_impact():
    offer = catalog_offer(OfferCategory.HYBRID)
    timestamps, values = two_hour_monthly_inputs()
    load = make_table(timestamps, LOAD_KWH_COLUMN, values)
    spot = make_spot(
        timestamps,
        [10.0, 20.0] * 12,
        [1.0, 1.0] * 12,
    )

    cost = hybrid_annual_cost(offer, load, spot)

    assert cost.monthly[0].consumption_impact_c_kwh == pytest.approx(2.5)
    assert cost.expected_eur == pytest.approx(
        offer.prices.monthly_fee_eur * 12
        + 12 * (offer.prices.energy_price_c_kwh + 2.5) * 4.0 / 100
    )
    assert cost.std_eur == pytest.approx((12 * 2 * 0.01**2) ** 0.5)
    assert all(
        item.consumption_impact_c_kwh == pytest.approx(2.5)
        for item in cost.monthly
    )


def test_hybrid_cap_clips_the_consumption_impact():
    offer = catalog_offer(OfferCategory.HYBRID)
    impact = replace(offer.consumption_impact, cap_c_kwh=(-1.0, 1.0))
    offer = replace(offer, consumption_impact=impact)
    timestamps, values = two_hour_monthly_inputs()
    load = make_table(timestamps, LOAD_KWH_COLUMN, values)
    spot = make_spot(timestamps, [10.0, 20.0] * 12)

    cost = hybrid_annual_cost(offer, load, spot)

    assert cost.monthly[0].consumption_impact_c_kwh == pytest.approx(1.0)
    assert cost.expected_eur == pytest.approx(
        offer.prices.monthly_fee_eur * 12
        + 12 * (offer.prices.energy_price_c_kwh + 1.0) * 4.0 / 100
    )
    assert cost.std_eur == 0.0


def test_months_are_grouped_in_utc():
    offer = catalog_offer(OfferCategory.FIXED)
    timestamps = [
        datetime(2025, 1, 31, 23, tzinfo=UTC),
        datetime(2025, 2, 1, 0, tzinfo=UTC),
    ]
    load = make_table(timestamps, LOAD_KWH_COLUMN, [1.0, 1.0])

    cost = fixed_annual_cost(offer, load)

    assert CONTRACT_TIMEZONE == "UTC"
    assert len(cost.monthly) == 2
    assert [item.month for item in cost.monthly] == ["2025-01", "2025-02"]
    assert cost.monthly_fees_eur == pytest.approx(
        offer.prices.monthly_fee_eur * 2
    )


def test_hybrid_handles_a_zero_consumption_month():
    offer = catalog_offer(OfferCategory.HYBRID)
    timestamps = monthly_timestamps()
    load = make_table(timestamps, LOAD_KWH_COLUMN, [0.0] * 12)
    spot = make_spot(timestamps, [5.0] * 12, [1.0] * 12)

    cost = hybrid_annual_cost(offer, load, spot)

    assert cost.expected_eur == pytest.approx(
        offer.prices.monthly_fee_eur * 12
    )
    assert cost.std_eur == 0.0
    assert cost.monthly[0].consumption_impact_c_kwh == 0.0


def test_annual_contract_cost_dispatches_by_pricing_model():
    fixed = catalog_offer(OfferCategory.FIXED)
    spot = catalog_offer(OfferCategory.SPOT)
    timestamps = monthly_timestamps()
    load = make_table(timestamps, LOAD_KWH_COLUMN, [1.0] * 12)
    prices = make_spot(timestamps, [5.0] * 12)

    fixed_cost = annual_contract_cost(fixed, load)
    spot_cost = annual_contract_cost(spot, load, prices)

    assert fixed_cost.pricing_model.value == "fixed"
    assert spot_cost.pricing_model.value == "spot"


def test_spot_and_hybrid_require_a_price_table():
    timestamps = monthly_timestamps()
    load = make_table(timestamps, LOAD_KWH_COLUMN, [1.0] * 12)

    with pytest.raises(ValueError, match="requires a spot_prices table"):
        annual_contract_cost(catalog_offer(OfferCategory.SPOT), load)
    with pytest.raises(ValueError, match="requires a spot_prices table"):
        annual_contract_cost(catalog_offer(OfferCategory.HYBRID), load)


def test_wrong_pricing_model_is_rejected():
    timestamps = monthly_timestamps()
    load = make_table(timestamps, LOAD_KWH_COLUMN, [1.0] * 12)
    prices = make_spot(timestamps, [5.0] * 12)

    with pytest.raises(ValueError, match="expected 'fixed'"):
        fixed_annual_cost(catalog_offer(OfferCategory.SPOT), load)
    with pytest.raises(ValueError, match="expected 'spot'"):
        spot_annual_cost(catalog_offer(OfferCategory.FIXED), load, prices)


def test_spot_timestamps_must_match_load_exactly():
    offer = catalog_offer(OfferCategory.SPOT)
    timestamps = monthly_timestamps()
    load = make_table(timestamps, LOAD_KWH_COLUMN, [1.0] * 12)
    spot = make_spot(timestamps[:-1], [5.0] * 11)

    with pytest.raises(ValueError, match="exactly one row per load row"):
        spot_annual_cost(offer, load, spot)

    shifted = [timestamp.replace(day=2) for timestamp in timestamps]
    spot = make_spot(shifted, [5.0] * 12)
    with pytest.raises(ValueError, match="timestamps must match"):
        spot_annual_cost(offer, load, spot)


def test_load_rejects_negative_and_non_finite_consumption():
    offer = catalog_offer(OfferCategory.FIXED)
    timestamps = monthly_timestamps()

    with pytest.raises(ValueError, match="negative"):
        fixed_annual_cost(
            offer, make_table(timestamps, LOAD_KWH_COLUMN, [-1.0] * 12)
        )
    with pytest.raises(ValueError, match="finite"):
        fixed_annual_cost(
            offer,
            make_table(
                timestamps,
                LOAD_KWH_COLUMN,
                [float("nan")] * 12,
            ),
        )


def test_spot_rejects_negative_standard_deviation():
    offer = catalog_offer(OfferCategory.SPOT)
    timestamps = monthly_timestamps()
    load = make_table(timestamps, LOAD_KWH_COLUMN, [1.0] * 12)
    spot = make_spot(timestamps, [5.0] * 12, [-1.0] * 12)

    with pytest.raises(ValueError, match="non-negative"):
        spot_annual_cost(offer, load, spot)


def test_tables_require_whole_ascending_hours_and_columns():
    offer = catalog_offer(OfferCategory.FIXED)
    timestamps = monthly_timestamps()
    load = make_table(timestamps, LOAD_KWH_COLUMN, [1.0] * 12)

    missing = load.drop_columns([LOAD_KWH_COLUMN])
    with pytest.raises(ValueError, match="missing"):
        fixed_annual_cost(offer, missing)

    half_hour = [timestamp.replace(minute=30) for timestamp in timestamps]
    with pytest.raises(ValueError, match="whole UTC hour"):
        fixed_annual_cost(
            offer,
            make_table(half_hour, LOAD_KWH_COLUMN, [1.0] * 12),
        )

    descending = timestamps[::-1]
    with pytest.raises(ValueError, match="strictly ascending"):
        fixed_annual_cost(
            offer,
            make_table(descending, LOAD_KWH_COLUMN, [1.0] * 12),
        )


def test_calculator_class_matches_the_function_api():
    offer = catalog_offer(OfferCategory.FIXED)
    timestamps = monthly_timestamps()
    load = make_table(timestamps, LOAD_KWH_COLUMN, [1.0] * 12)
    inputs = CostInputs.from_tables(load)

    from_function = fixed_annual_cost(offer, load)
    from_class = FixedAnnualCostCalculator().calculate(offer, inputs)

    assert from_class == from_function


def test_dispatcher_accepts_a_custom_calculator_registry():
    class RecordingCalculator(ContractCostCalculator):
        def __init__(self) -> None:
            self.calls = 0

        def calculate(self, offer, inputs):
            self.calls += 1
            return FixedAnnualCostCalculator().calculate(offer, inputs)

    offer = catalog_offer(OfferCategory.FIXED)
    timestamps = monthly_timestamps()
    load = make_table(timestamps, LOAD_KWH_COLUMN, [1.0] * 12)
    recording = RecordingCalculator()
    dispatcher = AnnualContractCostCalculator(
        {PricingModel.FIXED: recording}
    )

    cost = dispatcher.calculate(offer, CostInputs.from_tables(load))

    assert recording.calls == 1
    assert cost.offer_id == offer.id


def test_dispatcher_rejects_an_unregistered_pricing_model():
    offer = catalog_offer(OfferCategory.FIXED)
    timestamps = monthly_timestamps()
    load = make_table(timestamps, LOAD_KWH_COLUMN, [1.0] * 12)

    with pytest.raises(ValueError, match="Unsupported pricing model"):
        AnnualContractCostCalculator({}).calculate(
            offer,
            CostInputs.from_tables(load),
        )
