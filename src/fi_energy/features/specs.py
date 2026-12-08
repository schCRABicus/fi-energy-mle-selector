"""The complete feature vocabulary: one spec for every stored feature column.

Source specs describe raw Phase 1 columns and carry no computation. Derived
specs name the single :class:`FeatureComputation` that builds them. Tiers
reference these shared spec objects, so a feature is defined exactly once.

The spec order in :data:`STORED_SPECS` is the dependency order used by the
catalog: a computation may only consume a source column or a feature defined
before it.
"""

from __future__ import annotations

from fi_energy.features.computations._support import (
    CONSUMPTION_COLUMN,
    COS_HOUR,
    COS_MONTH,
    EE_FLOW_COLUMN,
    HEATING_DEGREE_HOURS,
    HELSINKI_RADIATION_COLUMN,
    HYDRO_COLUMN,
    IS_FI_PUBLIC_HOLIDAY,
    IS_WEEKEND,
    NUCLEAR_COLUMN,
    OULU_TEMPERATURE_COLUMN,
    SE1_FLOW_COLUMN,
    SE3_FLOW_COLUMN,
    SIN_HOUR,
    SIN_MONTH,
    TEMP_ROLLING_24H,
    TEMP_ROLLING_72H,
    TEMPERATURE_COLUMN,
    VAASA_TEMPERATURE_COLUMN,
    WIND_CAPACITY_COLUMN,
    WIND_CAPACITY_FACTOR,
    WIND_COLUMN,
    WIND_PENETRATION_RATIO,
    WIND_TEMP_INTERACTION,
)
from fi_energy.features.computations.cos_hour import CosHour
from fi_energy.features.computations.cos_month import CosMonth
from fi_energy.features.computations.heating_degree_hours import (
    HeatingDegreeHours,
)
from fi_energy.features.computations.is_fi_public_holiday import (
    IsFiPublicHoliday,
)
from fi_energy.features.computations.is_weekend import IsWeekend
from fi_energy.features.computations.sin_hour import SinHour
from fi_energy.features.computations.sin_month import SinMonth
from fi_energy.features.computations.temp_rolling_24h import TempRolling24h
from fi_energy.features.computations.temp_rolling_72h import TempRolling72h
from fi_energy.features.computations.wind_capacity_factor import (
    WindCapacityFactor,
)
from fi_energy.features.computations.wind_penetration_ratio import (
    WindPenetrationRatio,
)
from fi_energy.features.computations.wind_temp_interaction import (
    WindTempInteraction,
)
from fi_energy.features.models import FeatureSpec

__all__ = [
    "CALENDAR_SPECS",
    "CONSUMPTION_MW_SPEC",
    "COS_HOUR_SPEC",
    "COS_MONTH_SPEC",
    "DERIVED_COLUMNS",
    "DERIVED_SPECS",
    "EE_FLOW_MW_SPEC",
    "HEATING_DEGREE_HOURS_SPEC",
    "HELSINKI_RADIATION_WM2_SPEC",
    "HELSINKI_TEMPERATURE_C_SPEC",
    "HYDRO_MW_SPEC",
    "IS_FI_PUBLIC_HOLIDAY_SPEC",
    "IS_WEEKEND_SPEC",
    "NUCLEAR_MW_SPEC",
    "OULU_TEMPERATURE_C_SPEC",
    "SE1_FLOW_MW_SPEC",
    "SE3_FLOW_MW_SPEC",
    "SIN_HOUR_SPEC",
    "SIN_MONTH_SPEC",
    "SOURCE_COLUMNS",
    "SOURCE_SPECS",
    "SOURCE_TARGET_COLUMN",
    "STORED_COLUMNS",
    "STORED_SPECS",
    "TARGET_COLUMN",
    "TEMP_ROLLING_24H_SPEC",
    "TEMP_ROLLING_72H_SPEC",
    "VAASA_TEMPERATURE_C_SPEC",
    "WIND_CAPACITY_FACTOR_SPEC",
    "WIND_CAPACITY_MW_SPEC",
    "WIND_MW_SPEC",
    "WIND_PENETRATION_RATIO_SPEC",
    "WIND_TEMP_INTERACTION_SPEC",
]

SOURCE_TARGET_COLUMN = "spot_price_c_kwh"
"""The observed spot price at the forecast issue hour."""

TARGET_COLUMN = "spot_price_next_hour_c_kwh"
"""The next-hour spot price the model learns to predict."""

# Observed Phase 1 source columns.
WIND_MW_SPEC = FeatureSpec(
    WIND_COLUMN, "Hourly wind generation in Finland, MW."
)
WIND_CAPACITY_MW_SPEC = FeatureSpec(
    WIND_CAPACITY_COLUMN, "Installed wind capacity, MW."
)
CONSUMPTION_MW_SPEC = FeatureSpec(
    CONSUMPTION_COLUMN, "Hourly electricity consumption, MW."
)
NUCLEAR_MW_SPEC = FeatureSpec(NUCLEAR_COLUMN, "Nuclear generation, MW.")
HYDRO_MW_SPEC = FeatureSpec(HYDRO_COLUMN, "Hydro generation, MW.")
SE1_FLOW_MW_SPEC = FeatureSpec(
    SE1_FLOW_COLUMN, "Net flow to or from SE1, MW."
)
SE3_FLOW_MW_SPEC = FeatureSpec(
    SE3_FLOW_COLUMN, "Net flow to or from SE3, MW."
)
EE_FLOW_MW_SPEC = FeatureSpec(
    EE_FLOW_COLUMN, "Net flow to or from Estonia, MW."
)
HELSINKI_TEMPERATURE_C_SPEC = FeatureSpec(
    TEMPERATURE_COLUMN, "Helsinki hourly temperature, °C."
)
VAASA_TEMPERATURE_C_SPEC = FeatureSpec(
    VAASA_TEMPERATURE_COLUMN, "Vaasa hourly temperature, °C."
)
OULU_TEMPERATURE_C_SPEC = FeatureSpec(
    OULU_TEMPERATURE_COLUMN, "Oulu hourly temperature, °C."
)
HELSINKI_RADIATION_WM2_SPEC = FeatureSpec(
    HELSINKI_RADIATION_COLUMN, "Helsinki global radiation, W/m²."
)

SOURCE_SPECS: tuple[FeatureSpec, ...] = (
    WIND_MW_SPEC,
    WIND_CAPACITY_MW_SPEC,
    CONSUMPTION_MW_SPEC,
    NUCLEAR_MW_SPEC,
    HYDRO_MW_SPEC,
    SE1_FLOW_MW_SPEC,
    SE3_FLOW_MW_SPEC,
    EE_FLOW_MW_SPEC,
    HELSINKI_TEMPERATURE_C_SPEC,
    VAASA_TEMPERATURE_C_SPEC,
    OULU_TEMPERATURE_C_SPEC,
    HELSINKI_RADIATION_WM2_SPEC,
)
"""The 12 raw Phase 1 fundamentals observed at the forecast issue hour."""

SOURCE_COLUMNS: tuple[str, ...] = tuple(spec.name for spec in SOURCE_SPECS)

# Derived Phase 2 features.
WIND_PENETRATION_RATIO_SPEC = FeatureSpec(
    name=WIND_PENETRATION_RATIO,
    description=(
        "Instantaneous share of Finnish electricity consumption met by wind "
        "generation; can exceed 1 when surplus wind is exported."
    ),
    computation=WindPenetrationRatio(),
)
WIND_CAPACITY_FACTOR_SPEC = FeatureSpec(
    name=WIND_CAPACITY_FACTOR,
    description=(
        "Wind generation as a fraction of installed wind capacity, a physical "
        "utilisation rate between 0 and 1."
    ),
    computation=WindCapacityFactor(),
)
HEATING_DEGREE_HOURS_SPEC = FeatureSpec(
    name=HEATING_DEGREE_HOURS,
    description=(
        "Hourly heating demand in degree-hours: degrees Celsius the Helsinki "
        "temperature falls below the 17 °C base, max(0, 17 - T); zero on "
        "mild hours."
    ),
    computation=HeatingDegreeHours(),
)
TEMP_ROLLING_24H_SPEC = FeatureSpec(
    name=TEMP_ROLLING_24H,
    description=(
        "Trailing 24-hour mean Helsinki temperature in °C; nulls skipped; "
        "null until 24 hours of history exist."
    ),
    computation=TempRolling24h(),
)
TEMP_ROLLING_72H_SPEC = FeatureSpec(
    name=TEMP_ROLLING_72H,
    description=(
        "Trailing 72-hour mean Helsinki temperature in °C; nulls skipped; "
        "null until 72 hours of history exist."
    ),
    computation=TempRolling72h(),
)
WIND_TEMP_INTERACTION_SPEC = FeatureSpec(
    name=WIND_TEMP_INTERACTION,
    description=(
        "Wind penetration ratio multiplied by heating degree-hours; high "
        "values flag cold hours with a large wind share."
    ),
    computation=WindTempInteraction(),
)
SIN_HOUR_SPEC = FeatureSpec(
    name=SIN_HOUR,
    description=(
        "Sine of the local hour of day on a 24-hour cycle; zero at midnight, "
        "1 at 06:00, 0 at noon, -1 at 18:00."
    ),
    computation=SinHour(),
)
COS_HOUR_SPEC = FeatureSpec(
    name=COS_HOUR,
    description=(
        "Cosine of the local hour of day on a 24-hour cycle; 1 at midnight, "
        "0 at 06:00, -1 at noon, 0 at 18:00."
    ),
    computation=CosHour(),
)
SIN_MONTH_SPEC = FeatureSpec(
    name=SIN_MONTH,
    description=(
        "Sine of the local month on a 12-month cycle; January is at angle "
        "zero."
    ),
    computation=SinMonth(),
)
COS_MONTH_SPEC = FeatureSpec(
    name=COS_MONTH,
    description=(
        "Cosine of the local month on a 12-month cycle; 1 in January, -1 in "
        "July."
    ),
    computation=CosMonth(),
)
IS_WEEKEND_SPEC = FeatureSpec(
    name=IS_WEEKEND,
    description="1.0 on Saturday or Sunday in Finnish local time, else 0.0.",
    computation=IsWeekend(),
)
IS_FI_PUBLIC_HOLIDAY_SPEC = FeatureSpec(
    name=IS_FI_PUBLIC_HOLIDAY,
    description=(
        "1.0 on a Finnish public holiday (the holidays package for country "
        "FI) in local time, else 0.0."
    ),
    computation=IsFiPublicHoliday(),
)

DERIVED_SPECS: tuple[FeatureSpec, ...] = (
    WIND_PENETRATION_RATIO_SPEC,
    WIND_CAPACITY_FACTOR_SPEC,
    HEATING_DEGREE_HOURS_SPEC,
    TEMP_ROLLING_24H_SPEC,
    TEMP_ROLLING_72H_SPEC,
    WIND_TEMP_INTERACTION_SPEC,
    SIN_HOUR_SPEC,
    COS_HOUR_SPEC,
    SIN_MONTH_SPEC,
    COS_MONTH_SPEC,
    IS_WEEKEND_SPEC,
    IS_FI_PUBLIC_HOLIDAY_SPEC,
)
"""The 12 derived Phase 2 features, in dependency order."""

CALENDAR_SPECS: tuple[FeatureSpec, ...] = (
    SIN_HOUR_SPEC,
    COS_HOUR_SPEC,
    SIN_MONTH_SPEC,
    COS_MONTH_SPEC,
    IS_WEEKEND_SPEC,
    IS_FI_PUBLIC_HOLIDAY_SPEC,
)
"""The six calendar specs, in declaration order."""

DERIVED_COLUMNS: tuple[str, ...] = tuple(spec.name for spec in DERIVED_SPECS)

STORED_SPECS: tuple[FeatureSpec, ...] = SOURCE_SPECS + DERIVED_SPECS
"""The complete 24-feature training schema."""

STORED_COLUMNS: tuple[str, ...] = tuple(spec.name for spec in STORED_SPECS)


def _validate_specs(specs: tuple[FeatureSpec, ...]) -> None:
    names = [spec.name for spec in specs]
    if len(set(names)) != len(names):
        raise RuntimeError("Feature specs contain duplicate names.")

    known = set(names)
    available = {spec.name for spec in specs if spec.is_source}
    for spec in specs:
        for name in spec.inputs:
            if name in known and name not in available:
                raise RuntimeError(
                    f"Feature {spec.name!r} requires feature {name!r} before "
                    "it is defined."
                )
        available.add(spec.name)

    if len(specs) != 24:
        raise RuntimeError(
            f"The training dataset must have 24 features, got {len(specs)}."
        )


_validate_specs(STORED_SPECS)
