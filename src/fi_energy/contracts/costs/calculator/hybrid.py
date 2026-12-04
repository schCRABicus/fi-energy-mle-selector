"""Annual cost calculator for hybrid offers with kulutusvaikutus."""

from __future__ import annotations

import math

from fi_energy.contracts.costs.billing import CENTS_PER_EUR, MonthBucket
from fi_energy.contracts.costs.calculator.base import MonthlyCostCalculator
from fi_energy.contracts.costs.inputs import CostInputs, SpotPriceHour
from fi_energy.contracts.costs.models import MonthlyContractCost
from fi_energy.contracts.costs.uncertainty import correlated_variance
from fi_energy.contracts.offers import (
    Kulutusvaikutus,
    PricingModel,
    RetailOffer,
)

__all__ = ["HybridAnnualCostCalculator"]

_SQRT_TWO = math.sqrt(2.0)
_SQRT_TWO_PI = math.sqrt(math.tau)


class HybridAnnualCostCalculator(MonthlyCostCalculator):
    """
    Prices a hybrid offer with a monthly consumption-impact adjustment.

    For each billing month the adjustment is
    ``factor * (weighted spot - average spot)``, clipped to the offer's cap
    when one is declared. The monthly energy charge is
    ``(base_rate + adjustment) * monthly_kwh / 100``.

    The expected adjustment and its variance are computed under the model's
    per-hour Gaussian price distribution with AR(1)-correlated errors
    (``inputs.error_autocorrelation``). A cap is applied to the normal
    distribution exactly, not merely to its mean. The adjustment's weights sum
    to zero within a month, so a shift of the whole month's price level
    cancels out; months are therefore combined as independent.
    """

    pricing_model = PricingModel.HYBRID

    def _monthly_cost(
        self,
        offer: RetailOffer,
        bucket: MonthBucket,
        inputs: CostInputs,
    ) -> MonthlyContractCost:
        base_rate = offer.energy_price_c_kwh
        impact = offer.require_consumption_impact()
        prices = inputs.require_spot_prices()
        if bucket.energy_kwh == 0.0:
            return self._empty_month(offer, bucket)

        mean, std = _adjustment_moments(
            inputs,
            prices,
            bucket,
            impact,
        )
        expected_adjustment, std_adjustment = _clip_normal_moments(
            mean,
            std,
            impact.cap_c_kwh,
        )
        return MonthlyContractCost(
            month=bucket.month,
            energy_kwh=bucket.energy_kwh,
            monthly_fee_eur=offer.prices.monthly_fee_eur,
            expected_energy_eur=(
                (base_rate + expected_adjustment)
                * bucket.energy_kwh
                / CENTS_PER_EUR
            ),
            std_energy_eur=(
                std_adjustment * bucket.energy_kwh / CENTS_PER_EUR
            ),
            consumption_impact_c_kwh=expected_adjustment,
        )

    @staticmethod
    def _empty_month(
        offer: RetailOffer,
        bucket: MonthBucket,
    ) -> MonthlyContractCost:
        return MonthlyContractCost(
            month=bucket.month,
            energy_kwh=0.0,
            monthly_fee_eur=offer.prices.monthly_fee_eur,
            expected_energy_eur=0.0,
            std_energy_eur=0.0,
            consumption_impact_c_kwh=0.0,
        )


def _adjustment_moments(
    inputs: CostInputs,
    prices: tuple[SpotPriceHour, ...],
    bucket: MonthBucket,
    impact: Kulutusvaikutus,
) -> tuple[float, float]:
    """Returns the unclipped mean and standard deviation of the adjustment."""
    hours = len(bucket.indices)
    weighted_spot = math.fsum(
        inputs.load[index].kwh * prices[index].mean_c_kwh
        for index in bucket.indices
    ) / bucket.energy_kwh
    average_spot = math.fsum(
        prices[index].mean_c_kwh for index in bucket.indices
    ) / hours
    mean = impact.factor * (weighted_spot - average_spot)
    weights = [
        impact.factor
        * (inputs.load[index].kwh / bucket.energy_kwh - 1.0 / hours)
        * prices[index].std_c_kwh
        for index in bucket.indices
    ]
    std = math.sqrt(
        correlated_variance(
            weights,
            [inputs.load[index].timestamp for index in bucket.indices],
            inputs.error_autocorrelation,
        )
    )
    return mean, std


def _clip_normal_moments(
    mean: float,
    std: float,
    bounds: tuple[float, float] | None,
) -> tuple[float, float]:
    """Returns the mean and standard deviation of ``clip(N(mean, std²))``."""
    if bounds is None:
        return mean, std
    lower, upper = bounds
    if std == 0.0:
        return min(max(mean, lower), upper), 0.0

    alpha = (lower - mean) / std
    beta = (upper - mean) / std
    cdf_alpha = _normal_cdf(alpha)
    cdf_beta = _normal_cdf(beta)
    pdf_alpha = _normal_pdf(alpha)
    pdf_beta = _normal_pdf(beta)

    expected = (
        lower * cdf_alpha
        + upper * (1.0 - cdf_beta)
        + mean * (cdf_beta - cdf_alpha)
        + std * (pdf_alpha - pdf_beta)
    )
    second_moment = (
        lower**2 * cdf_alpha
        + upper**2 * (1.0 - cdf_beta)
        + (mean**2 + std**2) * (cdf_beta - cdf_alpha)
        + std
        * (
            (lower + mean) * pdf_alpha
            - (upper + mean) * pdf_beta
        )
    )
    variance = max(0.0, second_moment - expected**2)
    return expected, math.sqrt(variance)


def _normal_cdf(value: float) -> float:
    return 0.5 * (1.0 + math.erf(value / _SQRT_TWO))


def _normal_pdf(value: float) -> float:
    return math.exp(-0.5 * value**2) / _SQRT_TWO_PI
