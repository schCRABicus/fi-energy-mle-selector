"""The deterministic PyTorch MLP baseline.

The baseline is the concrete network domain in ``network`` (``BaselineNeuralNetwork``
and the pyarrow-to-tensor conversions) and the fitted estimator in ``model``
(``BaselineModel``, whose ``fit`` classmethod trains a network from tables).
The shared hyperparameters and result records live one level up in
:mod:`fi_energy.training.mlp`.

See ``src/fi_energy/training/README.md`` for the glossary, the fold diagram,
and the implementation walkthrough.
"""

from fi_energy.training.mlp.baseline.model import BaselineModel
from fi_energy.training.mlp.baseline.network import BaselineNeuralNetwork
from fi_energy.training.mlp.config import (
    DEFAULT_HIDDEN_SIZES,
    MLPConfig,
)
from fi_energy.training.mlp.dto import RegressionMetrics, TrainingHistory

__all__ = [
    "DEFAULT_HIDDEN_SIZES",
    "BaselineModel",
    "BaselineNeuralNetwork",
    "MLPConfig",
    "RegressionMetrics",
    "TrainingHistory",
]
