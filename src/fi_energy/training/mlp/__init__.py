"""The PyTorch MLP family.

Shared vocabulary lives here: ``config`` holds ``MLPConfig``, ``dto`` holds the
``TrainingHistory`` and ``RegressionMetrics`` records, ``_validation``
holds the argument validators, and ``estimator`` holds ``MLPEstimator`` (the
shared fitting recipe and checkpoints) and the optimisation loop
``train_network``. The concrete variants live in subpackages.
:mod:`fi_energy.training.mlp.baseline` holds the deterministic point forecast:
``network`` defines the network and ``model`` holds the fitted estimator
``BaselineModel``.
:mod:`fi_energy.training.mlp.heteroscedastic` holds
``HeteroscedasticPriceNet``, which predicts a mean and a variance, together
with ``gaussian_nll_loss`` and the fitted estimator
``HeteroscedasticModel``. This package re-exports everything so callers keep
importing from ``fi_energy.training``.
"""

from fi_energy.training.mlp.baseline import (
    DEFAULT_HIDDEN_SIZES,
    BaselineModel,
    BaselineNeuralNetwork,
    MLPConfig,
    RegressionMetrics,
    TrainingHistory,
)
from fi_energy.training.mlp.heteroscedastic import (
    DEFAULT_DROPOUT,
    DEFAULT_WEIGHT_DECAY,
    VARIANCE_FLOOR,
    DistributionMetrics,
    HeteroscedasticModel,
    HeteroscedasticPriceNet,
    gaussian_nll_loss,
)

__all__ = [
    "DEFAULT_DROPOUT",
    "DEFAULT_HIDDEN_SIZES",
    "DEFAULT_WEIGHT_DECAY",
    "VARIANCE_FLOOR",
    "BaselineModel",
    "BaselineNeuralNetwork",
    "DistributionMetrics",
    "HeteroscedasticModel",
    "HeteroscedasticPriceNet",
    "MLPConfig",
    "RegressionMetrics",
    "TrainingHistory",
    "gaussian_nll_loss",
]
