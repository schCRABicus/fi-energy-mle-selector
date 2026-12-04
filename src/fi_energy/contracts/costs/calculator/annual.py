"""Dispatcher that selects a calculator from an offer's pricing model."""

from __future__ import annotations

from collections.abc import Mapping

from fi_energy.contracts.costs.calculator.base import (
    ContractCostCalculator,
)
from fi_energy.contracts.costs.calculator.fixed import (
    FixedAnnualCostCalculator,
)
from fi_energy.contracts.costs.calculator.hybrid import (
    HybridAnnualCostCalculator,
)
from fi_energy.contracts.costs.calculator.spot import (
    SpotAnnualCostCalculator,
)
from fi_energy.contracts.costs.inputs import CostInputs
from fi_energy.contracts.costs.models import ContractCost
from fi_energy.contracts.offers import PricingModel, RetailOffer

__all__ = ["AnnualContractCostCalculator"]


_DEFAULT_CALCULATORS: Mapping[PricingModel, ContractCostCalculator] = {
    PricingModel.FIXED: FixedAnnualCostCalculator(),
    PricingModel.SPOT: SpotAnnualCostCalculator(),
    PricingModel.HYBRID: HybridAnnualCostCalculator(),
}


class AnnualContractCostCalculator(ContractCostCalculator):
    """
    Chooses the calculator registered for ``offer.pricing_model``.

    The default registry covers fixed, spot, and hybrid offers. Pass a custom
    mapping to replace or extend that behavior.
    """

    def __init__(
        self,
        calculators: Mapping[PricingModel, ContractCostCalculator] | None = None,
    ) -> None:
        self._calculators = dict(
            _DEFAULT_CALCULATORS if calculators is None else calculators
        )

    def calculate(
        self,
        offer: RetailOffer,
        inputs: CostInputs,
    ) -> ContractCost:
        try:
            calculator = self._calculators[offer.pricing_model]
        except KeyError:
            raise ValueError(
                f"Unsupported pricing model {offer.pricing_model!r}."
            ) from None
        return calculator.calculate(offer, inputs)
