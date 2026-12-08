"""Sine encoding of the Finnish local hour of day."""

from __future__ import annotations

import pyarrow as pa
import pyarrow.compute as pc

from fi_energy.features.computations._support import (
    FLOAT32,
    TIMESTAMP_COLUMN,
    _HOURS_PER_DAY,
    local_timestamps,
    sin,
)
from fi_energy.features.models import FeatureComputation

__all__ = ["SinHour"]


class SinHour(FeatureComputation):
    """Sine of the local hour on a 24-hour cycle; midnight is zero."""

    inputs = (TIMESTAMP_COLUMN,)

    def _compute(self, table: pa.Table) -> pa.Array:
        local = local_timestamps(table)
        return pc.cast(sin(pc.hour(local), _HOURS_PER_DAY), FLOAT32)
