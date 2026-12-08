"""Trailing 24-hour mean of Helsinki temperature."""

from __future__ import annotations

import pyarrow as pa

from fi_energy.features.computations._support import (
    TEMPERATURE_COLUMN,
    require_numeric,
    trailing_mean,
)
from fi_energy.features.models import FeatureComputation

__all__ = ["TempRolling24h"]


class TempRolling24h(FeatureComputation):
    """Mean Helsinki temperature over the preceding 24 hours."""

    inputs = (TEMPERATURE_COLUMN,)

    def _compute(self, table: pa.Table) -> pa.Array:
        require_numeric(table, TEMPERATURE_COLUMN)
        return trailing_mean(table[TEMPERATURE_COLUMN], 24)
