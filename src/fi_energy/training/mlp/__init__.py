"""The deterministic PyTorch MLP family.

Shared vocabulary lives here: ``config`` holds ``MLPConfig``, ``dto`` holds the
``TrainingHistory`` and ``RegressionMetrics`` records, and ``_validation``
holds the argument validators. The concrete baseline lives in the
:mod:`fi_energy.training.mlp.baseline` subpackage, whose ``network`` module
holds the network definition, tensor conversion, and optimisation loop, and
whose ``model`` module holds the fitted estimator ``BaselineModel`` (with the
``fit`` classmethod). This package re-exports everything so callers keep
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

__all__ = [
    "DEFAULT_HIDDEN_SIZES",
    "BaselineModel",
    "BaselineNeuralNetwork",
    "MLPConfig",
    "RegressionMetrics",
    "TrainingHistory",
]
