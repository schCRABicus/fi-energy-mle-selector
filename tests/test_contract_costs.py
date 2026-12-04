from __future__ import annotations

import random
import statistics
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pyarrow as pa
import pytest

from fi_energy.contracts import (
    CONTRACT_TIMEZONE,
    LOAD_KWH_COLUMN,
    SPOT_PRICE_COLUMN,
    SPOT_PRICE_STD_COLUMN,
    CostInputs,
    FixedAnnualCostCalculator,
    OfferCategory,
    SpotAnnualCostCalculator,
    add_fi_vat,
    annual_contract_cost,
    correlated_variance,
    estimate_error_autocorrelation,
    fi_electricity_vat_rate,
    load_offer_catalog,
)
from fi_energy.contracts.costs.calculator.hybrid import _clip_normal_moments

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

    cost = annual_contract_cost(offer, load)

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

    cost = annual_contract_cost(offer, load, spot)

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

    cost = annual_contract_cost(offer, load, spot)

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

    cost = annual_contract_cost(offer, load, spot)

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

    cost = annual_contract_cost(offer, load, spot)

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

    cost = annual_contract_cost(offer, load)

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

    cost = annual_contract_cost(offer, load, spot)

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
        FixedAnnualCostCalculator().calculate(
            catalog_offer(OfferCategory.SPOT), CostInputs.from_tables(load)
        )
    with pytest.raises(ValueError, match="expected 'spot'"):
        SpotAnnualCostCalculator().calculate(
            catalog_offer(OfferCategory.FIXED),
            CostInputs.from_tables(load, prices),
        )


def test_offers_without_vat_are_rejected():
    offer = replace(catalog_offer(OfferCategory.FIXED), vat_included=False)
    load = make_table(monthly_timestamps(), LOAD_KWH_COLUMN, [1.0] * 12)

    with pytest.raises(ValueError, match="excludes VAT"):
        annual_contract_cost(offer, load)


def test_spot_timestamps_must_match_load_exactly():
    offer = catalog_offer(OfferCategory.SPOT)
    timestamps = monthly_timestamps()
    load = make_table(timestamps, LOAD_KWH_COLUMN, [1.0] * 12)
    spot = make_spot(timestamps[:-1], [5.0] * 11)

    with pytest.raises(ValueError, match="exactly one row per load row"):
        annual_contract_cost(offer, load, spot)

    shifted = [timestamp.replace(day=2) for timestamp in timestamps]
    spot = make_spot(shifted, [5.0] * 12)
    with pytest.raises(ValueError, match="timestamps must match"):
        annual_contract_cost(offer, load, spot)


def test_load_rejects_negative_and_non_finite_consumption():
    offer = catalog_offer(OfferCategory.FIXED)
    timestamps = monthly_timestamps()

    with pytest.raises(ValueError, match="negative"):
        annual_contract_cost(
            offer, make_table(timestamps, LOAD_KWH_COLUMN, [-1.0] * 12)
        )
    with pytest.raises(ValueError, match="finite"):
        annual_contract_cost(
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
        annual_contract_cost(offer, load, spot)


def test_tables_require_whole_ascending_hours_and_columns():
    offer = catalog_offer(OfferCategory.FIXED)
    timestamps = monthly_timestamps()
    load = make_table(timestamps, LOAD_KWH_COLUMN, [1.0] * 12)

    missing = load.drop_columns([LOAD_KWH_COLUMN])
    with pytest.raises(ValueError, match="missing"):
        annual_contract_cost(offer, missing)

    half_hour = [timestamp.replace(minute=30) for timestamp in timestamps]
    with pytest.raises(ValueError, match="whole UTC hour"):
        annual_contract_cost(
            offer,
            make_table(half_hour, LOAD_KWH_COLUMN, [1.0] * 12),
        )

    descending = timestamps[::-1]
    with pytest.raises(ValueError, match="strictly ascending"):
        annual_contract_cost(
            offer,
            make_table(descending, LOAD_KWH_COLUMN, [1.0] * 12),
        )


def test_calculator_class_matches_the_function_api():
    offer = catalog_offer(OfferCategory.FIXED)
    timestamps = monthly_timestamps()
    load = make_table(timestamps, LOAD_KWH_COLUMN, [1.0] * 12)
    inputs = CostInputs.from_tables(load)

    from_function = annual_contract_cost(offer, load)
    from_class = FixedAnnualCostCalculator().calculate(offer, inputs)

    assert from_class == from_function


def consecutive_hours(rows: int) -> list[datetime]:
    start = datetime(2025, 1, 1, tzinfo=UTC)
    return [start + timedelta(hours=index) for index in range(rows)]


def test_correlated_spot_errors_widen_the_annual_standard_deviation():
    offer = catalog_offer(OfferCategory.SPOT)
    timestamps = consecutive_hours(24 * 62)
    load = make_table(timestamps, LOAD_KWH_COLUMN, [2.0] * len(timestamps))
    spot = make_spot(
        timestamps, [5.0] * len(timestamps), [4.0] * len(timestamps)
    )

    independent = annual_contract_cost(offer, load, spot)
    correlated = annual_contract_cost(
        offer, load, spot, error_autocorrelation=0.95
    )

    weight = 2.0 * 4.0 / 100
    assert independent.std_eur == pytest.approx(
        weight * len(timestamps) ** 0.5
    )
    # An AR(1) sum inflates the variance by about (1 + rho) / (1 - rho).
    assert correlated.std_eur == pytest.approx(
        independent.std_eur * (1.95 / 0.05) ** 0.5, rel=0.02
    )
    assert correlated.expected_eur == pytest.approx(independent.expected_eur)
    # Correlation across the month boundary makes the year wider than the
    # months combined as independent.
    combined = sum(item.std_energy_eur**2 for item in correlated.monthly)
    assert correlated.std_eur > combined**0.5


def test_correlated_variance_matches_the_pairwise_sum():
    timestamps = [
        datetime(2025, 1, 1, hour, tzinfo=UTC) for hour in (0, 1, 2, 5)
    ]
    weights = [1.0, -2.0, 0.5, 3.0]
    rho = 0.6

    expected = sum(
        weights[i]
        * weights[j]
        * rho ** abs((timestamps[i] - timestamps[j]).total_seconds() / 3600)
        for i in range(4)
        for j in range(4)
    )

    assert correlated_variance(weights, timestamps, rho) == pytest.approx(
        expected
    )
    assert correlated_variance(weights, timestamps, 0.0) == pytest.approx(
        sum(weight**2 for weight in weights)
    )
    with pytest.raises(ValueError, match="error_autocorrelation"):
        correlated_variance(weights, timestamps, 1.0)


def test_error_autocorrelation_is_recovered_from_an_ar1_series():
    generator = random.Random(3)
    rho = 0.8
    values = [0.0]
    for _ in range(20_000):
        values.append(
            rho * values[-1] + generator.gauss(0.0, (1 - rho**2) ** 0.5)
        )
    timestamps = consecutive_hours(len(values))

    estimate = estimate_error_autocorrelation(values, timestamps)

    assert estimate == pytest.approx(rho, abs=0.02)


def test_hybrid_cap_moments_match_a_clipped_normal_simulation():
    generator = random.Random(11)
    for mean, std, bounds in (
        (0.5, 1.0, (-1.0, 1.0)),
        (2.0, 0.7, (-1.0, 1.0)),
        (-0.3, 3.0, (-2.0, 0.5)),
    ):
        samples = [
            min(max(generator.gauss(mean, std), bounds[0]), bounds[1])
            for _ in range(200_000)
        ]
        expected, spread = _clip_normal_moments(mean, std, bounds)

        assert expected == pytest.approx(statistics.fmean(samples), abs=0.01)
        assert spread == pytest.approx(statistics.pstdev(samples), abs=0.01)


def test_add_fi_vat_uses_the_rate_of_each_local_delivery_day():
    timestamps = [
        datetime(2023, 3, 1, 12, tzinfo=UTC),
        datetime(2024, 8, 31, 20, tzinfo=UTC),
        datetime(2024, 8, 31, 21, tzinfo=UTC),
    ]
    spot = make_spot(timestamps, [10.0, 10.0, -2.0], [1.0, 1.0, 1.0])

    taxed = add_fi_vat(spot)

    assert [fi_electricity_vat_rate(item) for item in timestamps] == [
        0.10,
        0.24,
        0.255,
    ]
    assert taxed[SPOT_PRICE_COLUMN].to_pylist() == pytest.approx(
        [11.0, 12.4, -2.51]
    )
    assert taxed[SPOT_PRICE_STD_COLUMN].to_pylist() == pytest.approx(
        [1.1, 1.24, 1.255]
    )
