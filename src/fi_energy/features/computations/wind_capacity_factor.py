"""Wind capacity factor: wind generation over installed capacity."""

from __future__ import annotations

import pyarrow as pa

from fi_energy.features.computations._support import (
    WIND_CAPACITY_COLUMN,
    WIND_COLUMN,
    clipped_wind,
    require_numeric,
    safe_ratio,
)
from fi_energy.features.models import FeatureComputation

__all__ = ["WindCapacityFactor"]


class WindCapacityFactor(FeatureComputation):
    """Wind generation as a fraction of capacity; negative wind is clipped."""

    inputs = (WIND_COLUMN, WIND_CAPACITY_COLUMN)

    def _compute(self, table: pa.Table) -> pa.Array | pa.ChunkedArray:
        require_numeric(table, WIND_COLUMN)
        require_numeric(table, WIND_CAPACITY_COLUMN)
        return safe_ratio(clipped_wind(table), table[WIND_CAPACITY_COLUMN])
