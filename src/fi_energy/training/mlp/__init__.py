"""The deterministic PyTorch MLP family.

Shared vocabulary lives here: ``config`` holds ``MLPConfig``, ``dto`` holds the
``TrainingHistory`` and ``RegressionMetrics`` records, and ``_validation``
holds the argument validators. The concrete baseline lives in the
:mod:`fi_energy.training.mlp.baseline` subpackage, whose ``network`` module
holds the network definition, tensor conversion, and training algorithm, and
whose ``model`` module holds the fitted ``BaselineModel``. This package
re-exports everything so callers keep importing from ``fi_energy.training``.
"""

from fi_energy.training.mlp.baseline import (
    DEFAULT_HIDDEN_SIZES,
    BaselineMLP,
    BaselineModel,
    MLPConfig,
    RegressionMetrics,
    TrainingHistory,
)

__all__ = [
    "DEFAULT_HIDDEN_SIZES",
    "BaselineMLP",
    "BaselineModel",
    "MLPConfig",
    "RegressionMetrics",
    "TrainingHistory",
]
