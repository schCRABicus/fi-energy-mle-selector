"""The calculator interface and the shared monthly-cost template."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import ClassVar

from fi_energy.contracts.costs.billing import (
    MonthBucket,
    aggregate_annual_cost,
    group_by_utc_month,
)
from fi_energy.contracts.costs.inputs import CostInputs
from fi_energy.contracts.costs.models import ContractCost, MonthlyContractCost
from fi_energy.contracts.offers import PricingModel, RetailOffer

__all__ = ["ContractCostCalculator", "MonthlyCostCalculator"]


class ContractCostCalculator(ABC):
    """
    Estimates the annual cost of one offer under a load profile.

    Implementations are stateless and must reject offers whose pricing model
    they do not support.
    """

    @abstractmethod
    def calculate(
        self,
        offer: RetailOffer,
        inputs: CostInputs,
    ) -> ContractCost:
        """Returns the expected annual cost and its standard deviation."""


class MonthlyCostCalculator(ContractCostCalculator):
    """
    Template for calculators that price one UTC calendar month at a time.

    Subclasses declare ``pricing_model`` and implement :meth:`_monthly_cost`;
    this class enforces the model, groups the load into billing months, and
    aggregates the monthly results.
    """

    pricing_model: ClassVar[PricingModel]

    def calculate(
        self,
        offer: RetailOffer,
        inputs: CostInputs,
    ) -> ContractCost:
        if offer.pricing_model is not self.pricing_model:
            raise ValueError(
                f"Offer {offer.id!r} uses pricing model "
                f"{offer.pricing_model.value!r}, expected "
                f"{self.pricing_model.value!r}."
            )
        monthly = tuple(
            self._monthly_cost(offer, bucket, inputs)
            for bucket in group_by_utc_month(inputs.load)
        )
        return aggregate_annual_cost(offer, inputs.load, monthly)

    @abstractmethod
    def _monthly_cost(
        self,
        offer: RetailOffer,
        bucket: MonthBucket,
        inputs: CostInputs,
    ) -> MonthlyContractCost:
        """Prices the load rows in one :class:`MonthBucket`."""
