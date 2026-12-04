"""Billing-month grouping and annual aggregation of monthly costs."""

from __future__ import annotations

import math
from dataclasses import dataclass
from zoneinfo import ZoneInfo

from fi_energy.contracts.costs.inputs import LoadHour
from fi_energy.contracts.costs.models import ContractCost, MonthlyContractCost
from fi_energy.contracts.offers import RetailOffer

__all__ = [
    "CENTS_PER_EUR",
    "CONTRACT_TIMEZONE",
    "MonthBucket",
    "aggregate_annual_cost",
    "group_by_utc_month",
]

CONTRACT_TIMEZONE = "UTC"
CENTS_PER_EUR = 100.0

_BILLING_TIMEZONE = ZoneInfo(CONTRACT_TIMEZONE)


@dataclass(frozen=True, slots=True)
class MonthBucket:
    """Load rows belonging to one UTC calendar month."""

    month: str
    indices: tuple[int, ...]
    energy_kwh: float


def group_by_utc_month(
    load: tuple[LoadHour, ...],
) -> tuple[MonthBucket, ...]:
    """Groups load hours by UTC calendar month, preserving ascending order."""
    indices_by_month: dict[str, list[int]] = {}
    for index, hour in enumerate(load):
        month = hour.timestamp.astimezone(_BILLING_TIMEZONE).strftime("%Y-%m")
        indices_by_month.setdefault(month, []).append(index)

    buckets: list[MonthBucket] = []
    for month, indices in sorted(indices_by_month.items()):
        energy_kwh = math.fsum(load[index].kwh for index in indices)
        buckets.append(
            MonthBucket(month, tuple(indices), energy_kwh)
        )
    return tuple(buckets)


def aggregate_annual_cost(
    offer: RetailOffer,
    load: tuple[LoadHour, ...],
    monthly: tuple[MonthlyContractCost, ...],
    *,
    std_energy_eur: float | None = None,
) -> ContractCost:
    """
    Combines monthly costs into the annual cost summary.

    Without ``std_energy_eur`` the monthly standard deviations are combined
    as independent months.
    """
    monthly_fees = math.fsum(item.monthly_fee_eur for item in monthly)
    expected_energy = math.fsum(
        item.expected_energy_eur for item in monthly
    )
    if std_energy_eur is None:
        std_energy_eur = math.sqrt(
            math.fsum(item.std_energy_eur**2 for item in monthly)
        )
    return ContractCost(
        offer_id=offer.id,
        pricing_model=offer.pricing_model,
        energy_kwh=math.fsum(hour.kwh for hour in load),
        monthly_fees_eur=monthly_fees,
        expected_energy_eur=expected_energy,
        std_energy_eur=std_energy_eur,
        monthly=monthly,
    )
