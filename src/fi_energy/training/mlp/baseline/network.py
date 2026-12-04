"""The baseline network definition.

``BaselineNeuralNetwork`` is a fully connected ReLU regressor over already-standardised
float tensors. The seeded optimisation loop lives in
:func:`~fi_energy.training.mlp.estimator.train_network`, and the table-level
fitting recipe — fitting the scaler, enforcing the leakage boundary, and
bundling the result — lives on
:class:`~fi_energy.training.mlp.baseline.model.BaselineModel`.
"""

from __future__ import annotations

import torch
from torch import nn

from fi_energy.training.mlp._validation import (
    dropout_probability,
    hidden_sizes as _hidden_sizes,
    positive_int,
)
from fi_energy.training.mlp.config import DEFAULT_HIDDEN_SIZES

__all__ = ["BaselineNeuralNetwork"]


class BaselineNeuralNetwork(nn.Module):
    """A fully connected ReLU network with a single scalar output."""

    def __init__(
        self,
        input_size: int,
        hidden_sizes: tuple[int, ...] = DEFAULT_HIDDEN_SIZES,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.input_size = positive_int(input_size, "input_size")
        self.hidden_sizes = _hidden_sizes(hidden_sizes)
        self.dropout = dropout_probability(dropout)
        layers: list[nn.Module] = []
        width = self.input_size
        for size in self.hidden_sizes:
            layers.append(nn.Linear(width, size))
            layers.append(nn.ReLU())
            layers.append(nn.Dropout(self.dropout))
            width = size
        layers.append(nn.Linear(width, 1))
        self.network = nn.Sequential(*layers)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        """Returns one price prediction per row of a ``(rows, features)``."""
        if features.ndim != 2 or features.shape[1] != self.input_size:
            raise ValueError(
                "BaselineNeuralNetwork expects a (rows, "
                f"{self.input_size}) tensor, got shape "
                f"{tuple(features.shape)}."
            )
        return self.network(features)
