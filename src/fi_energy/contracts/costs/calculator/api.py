"""Convenience functions over the calculator classes."""

from __future__ import annotations

import pyarrow as pa

from fi_energy.contracts.costs.calculator.annual import (
    AnnualContractCostCalculator,
)
from fi_energy.contracts.costs.calculator.fixed import (
    FixedAnnualCostCalculator,
)
from fi_energy.contracts.costs.calculator.hybrid import (
    HybridAnnualCostCalculator,
)
from fi_energy.contracts.costs.calculator.spot import SpotAnnualCostCalculator
from fi_energy.contracts.costs.inputs import CostInputs
from fi_energy.contracts.costs.models import ContractCost
from fi_energy.contracts.offers import RetailOffer

__all__ = [
    "annual_contract_cost",
    "fixed_annual_cost",
    "hybrid_annual_cost",
    "spot_annual_cost",
]

_FIXED = FixedAnnualCostCalculator()
_SPOT = SpotAnnualCostCalculator()
_HYBRID = HybridAnnualCostCalculator()
_ANNUAL = AnnualContractCostCalculator()


def fixed_annual_cost(offer: RetailOffer, load: pa.Table) -> ContractCost:
    """Estimates the annual cost of a fixed-price offer."""
    return _FIXED.calculate(offer, CostInputs.from_tables(load))


def spot_annual_cost(
    offer: RetailOffer,
    load: pa.Table,
    spot_prices: pa.Table,
) -> ContractCost:
    """Estimates the annual cost of a spot-price offer."""
    return _SPOT.calculate(
        offer,
        CostInputs.from_tables(load, spot_prices),
    )


def hybrid_annual_cost(
    offer: RetailOffer,
    load: pa.Table,
    spot_prices: pa.Table,
) -> ContractCost:
    """Estimates the annual cost of a hybrid offer with kulutusvaikutus."""
    return _HYBRID.calculate(
        offer,
        CostInputs.from_tables(load, spot_prices),
    )


def annual_contract_cost(
    offer: RetailOffer,
    load: pa.Table,
    spot_prices: pa.Table | None = None,
) -> ContractCost:
    """Estimates annual cost using the calculator for the offer's model."""
    return _ANNUAL.calculate(
        offer,
        CostInputs.from_tables(load, spot_prices),
    )
