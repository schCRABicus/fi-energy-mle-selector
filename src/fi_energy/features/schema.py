"""Canonical source and feature schema, defined with ``FeatureSpec`` metadata.

``FeatureSpec`` is the single abstraction for a feature column: source columns
have no inputs, stored derived columns declare their inputs, and on-demand
tier columns are declared in ``features/tiers/``. This module owns the source
schema and assembles the 24-feature training schema from the registered groups.
"""

from __future__ import annotations

from fi_energy.features.groups import DEFAULT_GROUPS
from fi_energy.features.spec import FeatureSpec

__all__ = [
    "DERIVED_FEATURE_COLUMNS",
    "DERIVED_FEATURE_SPECS",
    "FEATURE_COLUMNS",
    "FEATURE_SPECS",
    "RAW_FEATURE_COLUMNS",
    "RAW_FEATURE_SPECS",
    "SOURCE_TARGET_COLUMN",
    "TARGET_COLUMN",
    "select_specs",
]

SOURCE_TARGET_COLUMN = "spot_price_c_kwh"
"""The observed spot price at the forecast issue hour."""

TARGET_COLUMN = "spot_price_next_hour_c_kwh"
"""The next-hour spot price the model learns to predict."""

RAW_FEATURE_SPECS: tuple[FeatureSpec, ...] = (
    FeatureSpec("wind_mw", (), "Hourly wind generation in Finland, MW."),
    FeatureSpec("wind_capacity_mw", (), "Installed wind capacity, MW."),
    FeatureSpec("consumption_mw", (), "Hourly electricity consumption, MW."),
    FeatureSpec("nuclear_mw", (), "Nuclear generation, MW."),
    FeatureSpec("hydro_mw", (), "Hydro generation, MW."),
    FeatureSpec("se1_flow_mw", (), "Net flow to or from SE1, MW."),
    FeatureSpec("se3_flow_mw", (), "Net flow to or from SE3, MW."),
    FeatureSpec("ee_flow_mw", (), "Net flow to or from Estonia, MW."),
    FeatureSpec(
        "helsinki_temperature_c", (), "Helsinki hourly temperature, °C."
    ),
    FeatureSpec("vaasa_temperature_c", (), "Vaasa hourly temperature, °C."),
    FeatureSpec("oulu_temperature_c", (), "Oulu hourly temperature, °C."),
    FeatureSpec(
        "helsinki_radiation_wm2", (), "Helsinki global radiation, W/m²."
    ),
)
"""The 12 raw Phase 1 fundamentals observed at the forecast issue hour."""

DERIVED_FEATURE_SPECS: tuple[FeatureSpec, ...] = tuple(
    spec for group in DEFAULT_GROUPS for spec in group.specs
)
"""The 12 Phase 2 features, in group and declaration order."""

FEATURE_SPECS: tuple[FeatureSpec, ...] = (
    RAW_FEATURE_SPECS + DERIVED_FEATURE_SPECS
)
"""The complete 24-feature training schema."""

RAW_FEATURE_COLUMNS: tuple[str, ...] = tuple(
    spec.name for spec in RAW_FEATURE_SPECS
)
DERIVED_FEATURE_COLUMNS: tuple[str, ...] = tuple(
    spec.name for spec in DERIVED_FEATURE_SPECS
)
FEATURE_COLUMNS: tuple[str, ...] = tuple(spec.name for spec in FEATURE_SPECS)

if len(FEATURE_COLUMNS) != 24:
    raise RuntimeError(
        f"The training dataset must have 24 features, got "
        f"{len(FEATURE_COLUMNS)}."
    )


def select_specs(*names: str) -> tuple[FeatureSpec, ...]:
    """Returns the named specs from the 24-feature schema, in the given order."""
    index = {spec.name: spec for spec in FEATURE_SPECS}
    missing = [name for name in names if name not in index]
    if missing:
        raise KeyError(f"Unknown feature spec(s): {', '.join(missing)}.")
    return tuple(index[name] for name in names)
