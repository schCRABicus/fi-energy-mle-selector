"""Cosine encoding of the Finnish local hour of day."""

from __future__ import annotations

import pyarrow as pa
import pyarrow.compute as pc

from fi_energy.features.computations._support import (
    FLOAT32,
    TIMESTAMP_COLUMN,
    _HOURS_PER_DAY,
    cos,
    local_timestamps,
)
from fi_energy.features.models import FeatureComputation

__all__ = ["CosHour"]


class CosHour(FeatureComputation):
    """Cosine of the local hour on a 24-hour cycle; midnight is one."""

    inputs = (TIMESTAMP_COLUMN,)

    def _compute(self, table: pa.Table) -> pa.Array:
        local = local_timestamps(table)
        return pc.cast(cos(pc.hour(local), _HOURS_PER_DAY), FLOAT32)
