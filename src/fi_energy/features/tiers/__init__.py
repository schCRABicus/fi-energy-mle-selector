"""Model-selection tiers, one module per tier."""

from fi_energy.features.tiers.basic import (
    BASIC_FEATURE_COLUMNS,
    BASIC_SPECS,
    BASIC_TIER,
)
from fi_energy.features.tiers.domain import DOMAIN_SPECS, DOMAIN_TIER
from fi_energy.features.tiers.expanded import (
    EXPANDED_LAG_HOURS,
    EXPANDED_SPECS,
    EXPANDED_TIER,
    augment_with_expanded_features,
    expanded_feature_names,
    expanded_specs,
)
from fi_energy.features.tiers.price_history import (
    PRICE_HISTORY_LAG_HOURS,
    PRICE_HISTORY_ROLLING_HOURS,
    PRICE_HISTORY_SPECS,
    PRICE_HISTORY_TIER,
    augment_with_price_history,
    price_history_feature_names,
    price_history_specs,
)
from fi_energy.features.tiers._support import augment_for_tier

__all__ = [
    "BASIC_FEATURE_COLUMNS",
    "BASIC_SPECS",
    "BASIC_TIER",
    "DOMAIN_SPECS",
    "DOMAIN_TIER",
    "EXPANDED_LAG_HOURS",
    "EXPANDED_SPECS",
    "EXPANDED_TIER",
    "FEATURE_TIER_REGISTRY",
    "FEATURE_TIERS",
    "PRICE_HISTORY_LAG_HOURS",
    "PRICE_HISTORY_ROLLING_HOURS",
    "PRICE_HISTORY_SPECS",
    "PRICE_HISTORY_TIER",
    "augment_for_tier",
    "augment_with_expanded_features",
    "augment_with_price_history",
    "expanded_feature_names",
    "expanded_specs",
    "price_history_feature_names",
    "price_history_specs",
]

FEATURE_TIERS = (BASIC_TIER, DOMAIN_TIER, EXPANDED_TIER)
"""The three ablation tiers, ordered from smallest to largest."""

FEATURE_TIER_REGISTRY = (*FEATURE_TIERS, PRICE_HISTORY_TIER)
"""Every named feature tier, including the Iteration 2 price-history tier."""
