"""Weekend flag in Finnish local time."""

from __future__ import annotations

import pyarrow as pa
import pyarrow.compute as pc

from fi_energy.features.computations._support import (
    FLOAT32,
    TIMESTAMP_COLUMN,
    _WEEKEND_START,
    local_timestamps,
)
from fi_energy.features.models import FeatureComputation

__all__ = ["IsWeekend"]


class IsWeekend(FeatureComputation):
    """1.0 on Saturday or Sunday in Finnish local time, else 0.0."""

    inputs = (TIMESTAMP_COLUMN,)

    def _compute(self, table: pa.Table) -> pa.Array:
        local = local_timestamps(table)
        return pc.cast(
            pc.greater_equal(pc.day_of_week(local), _WEEKEND_START),
            FLOAT32,
        )
