"""The six-feature basic tier: direct supply, demand, and calendar signals."""

from __future__ import annotations

from fi_energy.features.schema import select_specs
from fi_energy.features.tier import FeatureTier

__all__ = ["BASIC_FEATURE_COLUMNS", "BASIC_SPECS", "BASIC_TIER"]

_BASIC_NAMES = (
    "wind_mw",
    "consumption_mw",
    "helsinki_temperature_c",
    "sin_hour",
    "cos_hour",
    "is_weekend",
)

BASIC_SPECS = select_specs(*_BASIC_NAMES)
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
