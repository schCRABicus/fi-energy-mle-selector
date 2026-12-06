"""Feature engineering: derived model inputs from the aligned hourly dataset."""

from fi_energy.features.ablation import (
    BASIC_FEATURE_COLUMNS,
    EXPANDED_LAG_HOURS,
    FEATURE_TIER_REGISTRY,
    FEATURE_TIERS,
    PRICE_HISTORY_LAG_HOURS,
    PRICE_HISTORY_ROLLING_HOURS,
    PRICE_HISTORY_TIER,
    FeatureTier,
    augment_for_tier,
    augment_with_expanded_features,
    augment_with_price_history,
    complete_cases,
    expanded_feature_names,
    price_history_feature_names,
)
from fi_energy.features.build import build_feature_table, describe_features
from fi_energy.features.catalog import DEFAULT_CATALOG, FeatureCatalog
from fi_energy.features.dataset import (
    FEATURE_COLUMNS,
    RAW_FEATURE_COLUMNS,
    SOURCE_TARGET_COLUMN,
    TARGET_COLUMN,
    DatasetBuild,
    build_training_dataset,
    feature_statistics,
)
from fi_energy.features.group import FeatureGroup
from fi_energy.features.groups import (
    CalendarFeatureGroup,
    InteractionFeatureGroup,
    ThermalDemandFeatureGroup,
    WindRatiosFeatureGroup,
)
from fi_energy.features.ratios import safe_ratio
from fi_energy.features.rolling import trailing_mean
from fi_energy.features.spec import FeatureSpec

__all__ = [
    "BASIC_FEATURE_COLUMNS",
    "DEFAULT_CATALOG",
    "EXPANDED_LAG_HOURS",
    "FEATURE_COLUMNS",
    "FEATURE_TIER_REGISTRY",
    "FEATURE_TIERS",
    "PRICE_HISTORY_LAG_HOURS",
    "PRICE_HISTORY_ROLLING_HOURS",
    "PRICE_HISTORY_TIER",
    "RAW_FEATURE_COLUMNS",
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
    "price_history_feature_names",
    "feature_statistics",
    "safe_ratio",
    "trailing_mean",
]