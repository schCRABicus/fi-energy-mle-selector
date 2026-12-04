"""Dispatcher that selects a calculator from an offer's pricing model."""

from __future__ import annotations

from collections.abc import Mapping

import pyarrow as pa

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

__all__ = ["AnnualContractCostCalculator", "annual_contract_cost"]


_CALCULATORS: Mapping[PricingModel, ContractCostCalculator] = {
    PricingModel.FIXED: FixedAnnualCostCalculator(),
    PricingModel.SPOT: SpotAnnualCostCalculator(),
    PricingModel.HYBRID: HybridAnnualCostCalculator(),
}


class AnnualContractCostCalculator(ContractCostCalculator):
    """Chooses the calculator registered for ``offer.pricing_model``."""

    def calculate(
        self,
        offer: RetailOffer,
        inputs: CostInputs,
    ) -> ContractCost:
        return _CALCULATORS[offer.pricing_model].calculate(offer, inputs)


_ANNUAL = AnnualContractCostCalculator()


def annual_contract_cost(
    offer: RetailOffer,
    load: pa.Table,
    spot_prices: pa.Table | None = None,
    *,
    error_autocorrelation: float = 0.0,
) -> ContractCost:
    """Estimates annual cost using the calculator for the offer's model."""
    return _ANNUAL.calculate(
        offer,
        CostInputs.from_tables(
            load,
            spot_prices,
            error_autocorrelation=error_autocorrelation,
        ),
    )
