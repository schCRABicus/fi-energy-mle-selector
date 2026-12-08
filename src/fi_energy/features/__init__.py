"""Feature engineering: derived model inputs from the aligned hourly dataset."""

from fi_energy.features.build import build_feature_table, describe_features
from fi_energy.features.catalog import DEFAULT_CATALOG, FeatureCatalog
from fi_energy.features.dataset import (
    DatasetBuild,
    build_training_dataset,
    feature_statistics,
)
from fi_energy.features.group import FeatureGroup
from fi_energy.features.groups import (
    DEFAULT_GROUPS,
    CalendarFeatureGroup,
    InteractionFeatureGroup,
    ThermalDemandFeatureGroup,
    WindRatiosFeatureGroup,
)
from fi_energy.features.ratios import safe_ratio
from fi_energy.features.rolling import trailing_mean
from fi_energy.features.schema import (
    DERIVED_FEATURE_COLUMNS,
    DERIVED_FEATURE_SPECS,
    FEATURE_COLUMNS,
    FEATURE_SPECS,
    RAW_FEATURE_COLUMNS,
    RAW_FEATURE_SPECS,
    SOURCE_TARGET_COLUMN,
    TARGET_COLUMN,
    select_specs,
)
from fi_energy.features.spec import FeatureSpec
from fi_energy.features.tier import (
    FeatureTier,
    augment_for_tier,
    complete_cases,
)
from fi_energy.features.tiers import (
    BASIC_FEATURE_COLUMNS,
    BASIC_SPECS,
    BASIC_TIER,
    DOMAIN_SPECS,
    DOMAIN_TIER,
    EXPANDED_LAG_HOURS,
    EXPANDED_SPECS,
    EXPANDED_TIER,
    FEATURE_TIER_REGISTRY,
    FEATURE_TIERS,
    PRICE_HISTORY_LAG_HOURS,
    PRICE_HISTORY_ROLLING_HOURS,
    PRICE_HISTORY_SPECS,
    PRICE_HISTORY_TIER,
    augment_with_expanded_features,
    augment_with_price_history,
    expanded_feature_names,
    expanded_specs,
    price_history_feature_names,
    price_history_specs,
)

__all__ = [
    "BASIC_FEATURE_COLUMNS",
    "BASIC_SPECS",
    "BASIC_TIER",
    "DEFAULT_CATALOG",
    "DEFAULT_GROUPS",
    "DERIVED_FEATURE_COLUMNS",
    "DERIVED_FEATURE_SPECS",
    "DOMAIN_SPECS",
    "DOMAIN_TIER",
    "EXPANDED_LAG_HOURS",
    "EXPANDED_SPECS",
    "EXPANDED_TIER",
    "FEATURE_COLUMNS",
    "FEATURE_SPECS",
    "FEATURE_TIER_REGISTRY",
    "FEATURE_TIERS",
    "PRICE_HISTORY_LAG_HOURS",
    "PRICE_HISTORY_ROLLING_HOURS",
    "PRICE_HISTORY_SPECS",
    "PRICE_HISTORY_TIER",
    "RAW_FEATURE_COLUMNS",
    "RAW_FEATURE_SPECS",
    "SOURCE_TARGET_COLUMN",
    "TARGET_COLUMN",
    "CalendarFeatureGroup",
    "DatasetBuild",
    "FeatureCatalog",
    "FeatureGroup",
    "FeatureSpec",
    "FeatureTier",
    "InteractionFeatureGroup",
    "ThermalDemandFeatureGroup",
    "WindRatiosFeatureGroup",
    "augment_for_tier",
    "augment_with_expanded_features",
    "augment_with_price_history",
    "build_feature_table",
    "build_training_dataset",
    "complete_cases",
    "describe_features",
    "expanded_feature_names",
    "expanded_specs",
    "feature_statistics",
    "price_history_feature_names",
    "price_history_specs",
    "safe_ratio",
    "select_specs",
    "trailing_mean",
]
