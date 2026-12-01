"""The deterministic PyTorch MLP baseline.

The package separates four concerns:

``config``
    Hyperparameters (``MLPConfig``).
``network``
    The network definition (``BaselineMLP``).
``dto``
    Result records (``TrainingHistory``, ``RegressionMetrics``) and the fitted
    ``BaselineModel``.
``trainer``
    Scaling, seeding, optimisation, and early stopping (``fit_baseline_mlp``).

See ``src/fi_energy/training/README.md`` for the glossary, the fold diagram,
and the implementation walkthrough.
"""

from fi_energy.training.mlp.config import DEFAULT_HIDDEN_SIZES, MLPConfig
from fi_energy.training.mlp.dto import (
    BaselineModel,
    RegressionMetrics,
    TrainingHistory,
)
from fi_energy.training.mlp.network import BaselineMLP
from fi_energy.training.mlp.trainer import fit_baseline_mlp

__all__ = [
    "DEFAULT_HIDDEN_SIZES",
    "BaselineMLP",
    "BaselineModel",
    "MLPConfig",
    "RegressionMetrics",
    "TrainingHistory",
    "fit_baseline_mlp",
]