"""Finnish public-holiday flag in local time."""

from __future__ import annotations

import pyarrow as pa

from fi_energy.features.computations._support import (
    TIMESTAMP_COLUMN,
    holiday_flags,
    local_timestamps,
)
from fi_energy.features.models import FeatureComputation

__all__ = ["IsFiPublicHoliday"]


class IsFiPublicHoliday(FeatureComputation):
    """1.0 on a Finnish public holiday in local time, else 0.0."""

    inputs = (TIMESTAMP_COLUMN,)

    def _compute(self, table: pa.Table) -> pa.Array:
        local = local_timestamps(table)
        return holiday_flags([value.date() for value in local.to_pylist()])
