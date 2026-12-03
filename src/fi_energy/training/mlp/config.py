"""Shared hyperparameters for the MLP models."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from fi_energy.training.mlp._validation import (
    dropout_probability,
    finite_float,
    hidden_sizes,
    positive_int,
)

__all__ = ["DEFAULT_HIDDEN_SIZES", "MLPConfig"]

DEFAULT_HIDDEN_SIZES = (64, 32)


@dataclass(frozen=True, slots=True)
class MLPConfig:
    """Optimisation and regularisation settings shared by the MLP models."""

    hidden_sizes: tuple[int, ...] = DEFAULT_HIDDEN_SIZES
    learning_rate: float = 1e-3
    batch_size: int = 256
    max_epochs: int = 200
    patience: int = 25
    min_delta: float = 1e-5
    weight_decay: float = 0.0
    dropout: float = 0.0
    seed: int = 42

    def __post_init__(self) -> None:
        object.__setattr__(
            self, "hidden_sizes", hidden_sizes(self.hidden_sizes)
        )
        positive_int(self.batch_size, "batch_size")
        positive_int(self.max_epochs, "max_epochs")
        positive_int(self.patience, "patience")
        learning_rate = finite_float(self.learning_rate, "learning_rate")
        if learning_rate <= 0.0:
            raise ValueError(
                f"learning_rate must be positive, got {learning_rate}."
            )
        object.__setattr__(self, "learning_rate", learning_rate)
        min_delta = finite_float(self.min_delta, "min_delta")
        if min_delta < 0.0:
            raise ValueError(
                f"min_delta must be non-negative, got {min_delta}."
            )
        object.__setattr__(self, "min_delta", min_delta)
        weight_decay = finite_float(self.weight_decay, "weight_decay")
        if weight_decay < 0.0:
            raise ValueError(
                f"weight_decay must be non-negative, got {weight_decay}."
            )
        object.__setattr__(self, "weight_decay", weight_decay)
        object.__setattr__(
            self, "dropout", dropout_probability(self.dropout)
        )
        if isinstance(self.seed, bool) or not isinstance(self.seed, int):
            raise TypeError(
                f"seed must be an integer, got {type(self.seed).__name__}."
            )
        if self.seed < 0:
            raise ValueError(f"seed must be non-negative, got {self.seed}.")

    def to_dict(self) -> dict[str, Any]:
        """Returns the configuration as JSON-serialisable values."""
        return {
            "hidden_sizes": list(self.hidden_sizes),
            "learning_rate": self.learning_rate,
            "batch_size": self.batch_size,
            "max_epochs": self.max_epochs,
            "patience": self.patience,
            "min_delta": self.min_delta,
            "weight_decay": self.weight_decay,
            "dropout": self.dropout,
            "seed": self.seed,
        }