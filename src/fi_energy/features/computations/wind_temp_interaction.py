"""Interaction of wind penetration and heating demand."""

from __future__ import annotations

import pyarrow as pa
import pyarrow.compute as pc

from fi_energy.features.computations._support import (
    FLOAT32,
    HEATING_DEGREE_HOURS,
    WIND_PENETRATION_RATIO,
    require_numeric,
)
from fi_energy.features.models import FeatureComputation

__all__ = ["WindTempInteraction"]


class WindTempInteraction(FeatureComputation):
    """Wind penetration ratio multiplied by heating degree-hours."""

    inputs = (WIND_PENETRATION_RATIO, HEATING_DEGREE_HOURS)

    def _compute(self, table: pa.Table) -> pa.Array:
        require_numeric(table, WIND_PENETRATION_RATIO)
        require_numeric(table, HEATING_DEGREE_HOURS)
        interaction = pc.multiply(
            pc.cast(table[WIND_PENETRATION_RATIO], FLOAT32),
            pc.cast(table[HEATING_DEGREE_HOURS], FLOAT32),
        )
        return pc.cast(interaction, FLOAT32)
