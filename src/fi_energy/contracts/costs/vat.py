"""Finnish VAT on electricity, applied to VAT-exclusive spot-price tables."""

from __future__ import annotations

from datetime import date, datetime
from zoneinfo import ZoneInfo

import pyarrow as pa

from fi_energy.contracts.costs.inputs import (
    SPOT_PRICE_COLUMN,
    SPOT_PRICE_STD_COLUMN,
)
from fi_energy.contracts.costs.validation import (
    require_floating_column,
    require_table,
    require_timestamps,
)
from fi_energy.datasets.alignment import TIMESTAMP_COLUMN

__all__ = ["FI_ELECTRICITY_VAT_RATES", "add_fi_vat", "fi_electricity_vat_rate"]

FI_ELECTRICITY_VAT_RATES: tuple[tuple[date, float], ...] = (
    (date.min, 0.24),
    (date(2022, 12, 1), 0.10),
    (date(2023, 5, 1), 0.24),
    (date(2024, 9, 1), 0.255),
)
"""``(first local day, rate)`` pairs; temporary 10% rate Dec 2022–Apr 2023."""

_HELSINKI = ZoneInfo("Europe/Helsinki")


def fi_electricity_vat_rate(timestamp: datetime) -> float:
    """Returns the VAT rate for electricity delivered at ``timestamp``."""
    if timestamp.tzinfo is None or timestamp.utcoffset() is None:
        raise ValueError("timestamp must be timezone-aware.")
    day = timestamp.astimezone(_HELSINKI).date()
    rate = FI_ELECTRICITY_VAT_RATES[0][1]
    for first_day, value in FI_ELECTRICITY_VAT_RATES:
        if day >= first_day:
            rate = value
    return rate


def add_fi_vat(spot_prices: pa.Table) -> pa.Table:
    """
    Returns ``spot_prices`` with the mean and standard deviation including VAT.

    The model and the Energy-Charts series are VAT-exclusive while the offer
    catalog is VAT-inclusive. Each hour is multiplied by ``1 + rate`` for its
    local delivery day; the standard deviation scales by the same factor.
    """
    require_table(spot_prices, "spot_prices", {TIMESTAMP_COLUMN, SPOT_PRICE_COLUMN})
    factors = [
        1.0 + fi_electricity_vat_rate(timestamp)
        for timestamp in require_timestamps(spot_prices, "spot_prices")
    ]
    table = spot_prices
    for column in (SPOT_PRICE_COLUMN, SPOT_PRICE_STD_COLUMN):
        if column not in table.column_names:
            continue
        require_floating_column(table, column, "spot_prices")
        scaled = [
            None if value is None else value * factor
            for value, factor in zip(
                table[column].to_pylist(), factors, strict=True
            )
        ]
        table = table.set_column(
            table.schema.get_field_index(column),
            column,
            pa.array(scaled, type=table.schema.field(column).type),
        )
    return table
