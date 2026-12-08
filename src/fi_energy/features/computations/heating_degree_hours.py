"""Heating degree-hours from Helsinki temperature."""

from __future__ import annotations

import pyarrow as pa

from fi_energy.features.computations._support import (
    TEMPERATURE_COLUMN,
    heating_degree_hours,
    require_numeric,
)
from fi_energy.features.models import FeatureComputation

__all__ = ["HeatingDegreeHours"]


class HeatingDegreeHours(FeatureComputation):
    """Degrees Celsius the Helsinki temperature falls below 17 °C."""

    inputs = (TEMPERATURE_COLUMN,)

    def _compute(self, table: pa.Table) -> pa.Array:
        require_numeric(table, TEMPERATURE_COLUMN)
        return heating_degree_hours(table[TEMPERATURE_COLUMN])
