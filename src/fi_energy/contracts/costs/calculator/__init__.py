"""Contract cost calculators and their shared interface."""

from fi_energy.contracts.costs.calculator.annual import (
    AnnualContractCostCalculator,
)
from fi_energy.contracts.costs.calculator.api import (
    annual_contract_cost,
    fixed_annual_cost,
    hybrid_annual_cost,
    spot_annual_cost,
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
    "fixed_annual_cost",
    "hybrid_annual_cost",
    "spot_annual_cost",
]
