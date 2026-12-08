"""Wind penetration ratio: wind generation over consumption."""

from __future__ import annotations

import pyarrow as pa

from fi_energy.features.computations._support import (
    CONSUMPTION_COLUMN,
    WIND_COLUMN,
    clipped_wind,
    require_numeric,
    safe_ratio,
)
from fi_energy.features.models import FeatureComputation

__all__ = ["WindPenetrationRatio"]


class WindPenetrationRatio(FeatureComputation):
    """Share of consumption met by wind; negative wind is clipped to zero."""

    inputs = (WIND_COLUMN, CONSUMPTION_COLUMN)

    def _compute(self, table: pa.Table) -> pa.Array | pa.ChunkedArray:
        require_numeric(table, WIND_COLUMN)
        require_numeric(table, CONSUMPTION_COLUMN)
        return safe_ratio(clipped_wind(table), table[CONSUMPTION_COLUMN])
