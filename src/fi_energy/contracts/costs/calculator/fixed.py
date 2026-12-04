"""Annual cost calculator for fixed-price offers."""

from __future__ import annotations

from fi_energy.contracts.costs.billing import CENTS_PER_EUR, MonthBucket
from fi_energy.contracts.costs.calculator.base import MonthlyCostCalculator
from fi_energy.contracts.costs.inputs import CostInputs
from fi_energy.contracts.costs.models import MonthlyContractCost
from fi_energy.contracts.offers import PricingModel, RetailOffer

__all__ = ["FixedAnnualCostCalculator"]


class FixedAnnualCostCalculator(MonthlyCostCalculator):
    """
    Prices a fixed or 100% wind fixed offer.

    The energy charge is ``rate_c_kwh * monthly_kwh / 100`` and the monthly
    fee is charged once per billing month. A fixed offer has no spot-price
    exposure, so its standard deviation is zero.
    """

    pricing_model = PricingModel.FIXED

    def _monthly_cost(
        self,
        offer: RetailOffer,
        bucket: MonthBucket,
        inputs: CostInputs,
    ) -> MonthlyContractCost:
        rate = offer.energy_price_c_kwh
        return MonthlyContractCost(
            month=bucket.month,
            energy_kwh=bucket.energy_kwh,
            monthly_fee_eur=offer.prices.monthly_fee_eur,
            expected_energy_eur=(
                rate * bucket.energy_kwh / CENTS_PER_EUR
            ),
            std_energy_eur=0.0,
        )
