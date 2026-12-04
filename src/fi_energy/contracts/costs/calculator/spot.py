"""Annual cost calculator for spot-price offers."""

from __future__ import annotations

import math
from collections.abc import Iterable

from fi_energy.contracts.costs.billing import CENTS_PER_EUR, MonthBucket
from fi_energy.contracts.costs.calculator.base import MonthlyCostCalculator
from fi_energy.contracts.costs.inputs import CostInputs
from fi_energy.contracts.costs.models import MonthlyContractCost
from fi_energy.contracts.costs.uncertainty import correlated_variance
from fi_energy.contracts.offers import PricingModel, RetailOffer

__all__ = ["SpotAnnualCostCalculator"]


class SpotAnnualCostCalculator(MonthlyCostCalculator):
    """
    Prices a spot or 100% wind spot offer.

    The expected monthly energy charge is
    ``sum(q_t * (mu_t + margin)) / 100``. The standard deviation propagates
    ``q_t * sigma_t / 100`` under AR(1)-correlated hourly errors with
    ``inputs.error_autocorrelation``; the annual figure is computed over the
    whole series, so correlation across month boundaries is kept.
    """

    pricing_model = PricingModel.SPOT

    def _monthly_cost(
        self,
        offer: RetailOffer,
        bucket: MonthBucket,
        inputs: CostInputs,
    ) -> MonthlyContractCost:
        margin = offer.spot_margin_c_kwh
        prices = inputs.require_spot_prices()
        expected_energy = math.fsum(
            inputs.load[index].kwh
            * (prices[index].mean_c_kwh + margin)
            / CENTS_PER_EUR
            for index in bucket.indices
        )
        return MonthlyContractCost(
            month=bucket.month,
            energy_kwh=bucket.energy_kwh,
            monthly_fee_eur=offer.prices.monthly_fee_eur,
            expected_energy_eur=expected_energy,
            std_energy_eur=_energy_std(inputs, bucket.indices),
        )

    def _annual_std_energy(
        self,
        offer: RetailOffer,
        inputs: CostInputs,
        monthly: tuple[MonthlyContractCost, ...],
    ) -> float:
        return _energy_std(inputs, range(len(inputs.load)))


def _energy_std(inputs: CostInputs, indices: Iterable[int]) -> float:
    prices = inputs.require_spot_prices()
    indices = tuple(indices)
    weights = [
        inputs.load[index].kwh * prices[index].std_c_kwh / CENTS_PER_EUR
        for index in indices
    ]
    timestamps = [inputs.load[index].timestamp for index in indices]
    return math.sqrt(
        correlated_variance(
            weights, timestamps, inputs.error_autocorrelation
        )
    )
