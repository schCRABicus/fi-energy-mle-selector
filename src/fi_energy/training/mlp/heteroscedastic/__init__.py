"""The heteroscedastic PyTorch MLP.

The network domain lives in ``network``: ``HeteroscedasticPriceNet`` predicts
a conditional mean and variance, and ``gaussian_nll_loss`` scores them under a
Gaussian likelihood. ``model`` holds the fitted estimator
``HeteroscedasticModel``, whose ``fit`` classmethod trains a network from
tables and whose ``predict`` returns the mean and variance. The shared
hyperparameters and result records live one level up in
:mod:`fi_energy.training.mlp`.

See ``src/fi_energy/training/README.md`` for the architecture and loss walk
through.
"""

from fi_energy.training.mlp.config import (
    DEFAULT_HIDDEN_SIZES,
    MLPConfig,
)
from fi_energy.training.mlp.dto import (
    DistributionMetrics,
    RegressionMetrics,
    TrainingHistory,
)
from fi_energy.training.mlp.heteroscedastic.model import (
    DEFAULT_WEIGHT_DECAY,
    HeteroscedasticModel,
)
from fi_energy.training.mlp.heteroscedastic.network import (
    DEFAULT_DROPOUT,
    VARIANCE_FLOOR,
    HeteroscedasticPriceNet,
    gaussian_nll_loss,
)

__all__ = [
    "DEFAULT_DROPOUT",
    "DEFAULT_HIDDEN_SIZES",
    "DEFAULT_WEIGHT_DECAY",
    "VARIANCE_FLOOR",
    "DistributionMetrics",
    "HeteroscedasticModel",
    "HeteroscedasticPriceNet",
    "MLPConfig",
    "RegressionMetrics",
    "TrainingHistory",
    "gaussian_nll_loss",
]
