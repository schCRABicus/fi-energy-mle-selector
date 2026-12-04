"""Domain models returned by the contract cost calculators."""

from __future__ import annotations

from dataclasses import dataclass

from fi_energy.contracts.offers import PricingModel

__all__ = ["ContractCost", "MonthlyContractCost"]


@dataclass(frozen=True, slots=True)
class MonthlyContractCost:
    """
    The expected cost of one UTC billing month.

    ``monthly_fee_eur`` is the contract fee charged for this month, while
    ``expected_energy_eur`` and ``std_energy_eur`` describe the energy charge.
    They are kept separate so a caller can inspect the fee and energy
    components independently; :attr:`expected_bill_eur` combines them.
    """

    month: str
    energy_kwh: float
    monthly_fee_eur: float
    expected_energy_eur: float
    std_energy_eur: float
    consumption_impact_c_kwh: float | None = None

    @property
    def expected_bill_eur(self) -> float:
        """Expected monthly bill: the fee plus the expected energy charge."""
        return self.monthly_fee_eur + self.expected_energy_eur


@dataclass(frozen=True, slots=True)
class ContractCost:
    """
    The expected annual cost and standard deviation for one offer.

    ``monthly_fees_eur`` is the sum of the per-month fees in :attr:`monthly`;
    it is an annual aggregate, not a duplicate of the monthly fee field.
    :attr:`expected_eur` adds that aggregate to ``expected_energy_eur``.
    ``std_energy_eur`` propagates hourly price uncertainty under the model's
    conditional-independence assumption and is zero for a fixed offer.
    """

    offer_id: str
    pricing_model: PricingModel
    energy_kwh: float
    monthly_fees_eur: float
    expected_energy_eur: float
    std_energy_eur: float
    monthly: tuple[MonthlyContractCost, ...]

    @property
    def expected_eur(self) -> float:
        """Expected annual bill: fees plus expected energy charges."""
        return self.monthly_fees_eur + self.expected_energy_eur

    @property
    def std_eur(self) -> float:
        """Standard deviation of the annual bill."""
        return self.std_energy_eur
