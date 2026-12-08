"""The six-feature basic tier: direct supply, demand, and calendar signals."""

from __future__ import annotations

from fi_energy.features.models import FeatureTier
from fi_energy.features.specs import (
    CONSUMPTION_MW_SPEC,
    COS_HOUR_SPEC,
    HELSINKI_TEMPERATURE_C_SPEC,
    IS_WEEKEND_SPEC,
    SIN_HOUR_SPEC,
    WIND_MW_SPEC,
)

__all__ = ["BASIC_FEATURE_COLUMNS", "BASIC_SPECS", "BASIC_TIER"]

BASIC_SPECS = (
    WIND_MW_SPEC,
    CONSUMPTION_MW_SPEC,
    HELSINKI_TEMPERATURE_C_SPEC,
    SIN_HOUR_SPEC,
    COS_HOUR_SPEC,
    IS_WEEKEND_SPEC,
)
"""The six specs used by the basic tier, in model input order."""

BASIC_FEATURE_COLUMNS = tuple(spec.name for spec in BASIC_SPECS)
"""The basic tier's model input column names."""

BASIC_TIER = FeatureTier(
    key="basic",
    label="6 basic features",
    description=(
        "Direct supply, demand, temperature, and calendar signals; "
        "no domain-engineered ratios, rolling means, or interactions."
    ),
    specs=BASIC_SPECS,
)
