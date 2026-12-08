"""The 24-feature domain tier: the complete Phase 2 feature set."""

from __future__ import annotations

from fi_energy.features.models import FeatureTier
from fi_energy.features.specs import STORED_SPECS

__all__ = ["DOMAIN_SPECS", "DOMAIN_TIER"]

DOMAIN_SPECS = STORED_SPECS
"""The 24 raw and derived specs stored in the training dataset."""

DOMAIN_TIER = FeatureTier(
    key="domain",
    label="24 domain-engineered features",
    description=(
        "The complete Phase 2 feature set: 12 raw fundamentals plus "
        "wind ratios, thermal demand, interaction, and calendar encodings."
    ),
    specs=DOMAIN_SPECS,
)
