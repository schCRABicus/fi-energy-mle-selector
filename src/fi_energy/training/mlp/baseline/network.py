"""The baseline network: definition and optimisation.

``BaselineNeuralNetwork`` is a fully connected ReLU regressor over already-standardised
float tensors. ``BaselineNeuralNetwork._train`` runs the seeded optimisation
loop with early stopping. The table-level fitting recipe — fitting the scaler,
enforcing the leakage boundary, and bundling the result — lives on
:class:`~fi_energy.training.mlp.baseline.model.BaselineModel`, and the pyarrow
conversions live in :mod:`fi_energy.training.mlp.tensors`.
"""

from __future__ import annotations

import copy
import math

import torch
from torch import nn

from fi_energy.training.mlp._validation import (
    dropout_probability,
    hidden_sizes as _hidden_sizes,
    positive_int,
)
from fi_energy.training.mlp.config import DEFAULT_HIDDEN_SIZES, MLPConfig
from fi_energy.training.mlp.dto import TrainingHistory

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

    def _train(
        self,
        train_features: torch.Tensor,
        train_targets: torch.Tensor,
        validation_features: torch.Tensor,
        validation_targets: torch.Tensor,
        config: MLPConfig,
    ) -> TrainingHistory:
        """Trains in place and returns the per-epoch loss history."""
        optimizer = torch.optim.Adam(
            self.parameters(),
            lr=config.learning_rate,
            weight_decay=config.weight_decay,
        )
        loss_fn = nn.MSELoss()
        generator = torch.Generator().manual_seed(config.seed)
        rows = train_features.shape[0]

        best_state = copy.deepcopy(self.state_dict())
        best_loss = math.inf
        best_epoch = 0
        stale_epochs = 0
        train_losses: list[float] = []
        validation_losses: list[float] = []

        for epoch in range(1, config.max_epochs + 1):
            self.train()
            order = torch.randperm(rows, generator=generator)
            epoch_total = 0.0
            for start in range(0, rows, config.batch_size):
                index = order[start : start + config.batch_size]
                optimizer.zero_grad(set_to_none=True)
                loss = loss_fn(
                    self(train_features[index]), train_targets[index]
                )
                loss.backward()
                optimizer.step()
                epoch_total += loss.item() * index.numel()
            train_loss = epoch_total / rows

            self.eval()
            with torch.no_grad():
                validation_loss = loss_fn(
                    self(validation_features), validation_targets
                ).item()

            if not math.isfinite(train_loss) or not math.isfinite(
                validation_loss
            ):
                raise RuntimeError(
                    f"Training diverged at epoch {epoch}: train loss "
                    f"{train_loss}, validation loss {validation_loss}."
                )
            train_losses.append(train_loss)
            validation_losses.append(validation_loss)

            if validation_loss < best_loss - config.min_delta:
                best_loss = validation_loss
                best_epoch = epoch
                best_state = copy.deepcopy(self.state_dict())
                stale_epochs = 0
            else:
                stale_epochs += 1
                if stale_epochs >= config.patience:
                    break

        self.load_state_dict(best_state)
        return TrainingHistory(
            train_losses=tuple(train_losses),
            validation_losses=tuple(validation_losses),
            best_epoch=best_epoch,
            best_validation_loss=best_loss,
        )
