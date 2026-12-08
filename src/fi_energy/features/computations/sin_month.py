"""Sine encoding of the Finnish local month."""

from __future__ import annotations

import pyarrow as pa
import pyarrow.compute as pc

from fi_energy.features.computations._support import (
    FLOAT32,
    TIMESTAMP_COLUMN,
    _MONTHS_PER_YEAR,
    local_timestamps,
    sin,
)
from fi_energy.features.models import FeatureComputation

__all__ = ["SinMonth"]


class SinMonth(FeatureComputation):
    """Sine of the local month on a 12-month cycle; January is zero."""

    inputs = (TIMESTAMP_COLUMN,)

    def _compute(self, table: pa.Table) -> pa.Array:
        local = local_timestamps(table)
        months = pc.subtract(pc.month(local), 1)
        return pc.cast(sin(months, _MONTHS_PER_YEAR), FLOAT32)
