"""Contract cost calculators and their shared interface."""

from fi_energy.contracts.costs.calculator.annual import (
    AnnualContractCostCalculator,
    annual_contract_cost,
)
from fi_energy.contracts.costs.calculator.base import (
    ContractCostCalculator,
    MonthlyCostCalculator,
)
from fi_energy.contracts.costs.calculator.fixed import (
    FixedAnnualCostCalculator,
)
from fi_energy.contracts.costs.calculator.hybrid import (
    HybridAnnualCostCalculator,
)
from fi_energy.contracts.costs.calculator.spot import SpotAnnualCostCalculator

__all__ = [
    "AnnualContractCostCalculator",
    "ContractCostCalculator",
    "FixedAnnualCostCalculator",
    "HybridAnnualCostCalculator",
    "MonthlyCostCalculator",
    "SpotAnnualCostCalculator",
    "annual_contract_cost",
]
