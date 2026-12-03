"""Shared result records for MLP models.

``TrainingHistory``, ``RegressionMetrics``, and ``DistributionMetrics`` are
pure data-transfer objects: frozen records with no behaviour beyond validation
and serialisation. They are shared by the MLP variants, so they live above the
concrete networks.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

__all__ = ["DistributionMetrics", "RegressionMetrics", "TrainingHistory"]


@dataclass(frozen=True, slots=True)
class TrainingHistory:
    """Per-epoch losses and the epoch that produced the restored weights."""

    train_losses: tuple[float, ...]
    validation_losses: tuple[float, ...]
    best_epoch: int
    best_validation_loss: float

    def __post_init__(self) -> None:
        train_losses = tuple(float(value) for value in self.train_losses)
        validation_losses = tuple(
            float(value) for value in self.validation_losses
        )
        if not train_losses:
            raise ValueError("TrainingHistory must contain at least one epoch.")
        if len(train_losses) != len(validation_losses):
            raise ValueError(
                "TrainingHistory needs one validation loss per training loss."
            )
        if not all(math.isfinite(value) for value in train_losses):
            raise ValueError("TrainingHistory has a non-finite training loss.")
        if not all(
            math.isfinite(value) for value in validation_losses
        ):
            raise ValueError(
                "TrainingHistory has a non-finite validation loss."
            )
        if not 1 <= self.best_epoch <= len(train_losses):
            raise ValueError(
                f"best_epoch must be between 1 and {len(train_losses)}, "
                f"got {self.best_epoch}."
            )
        if not math.isfinite(self.best_validation_loss):
            raise ValueError(
                "TrainingHistory has a non-finite best validation loss."
            )
        object.__setattr__(self, "train_losses", train_losses)
        object.__setattr__(self, "validation_losses", validation_losses)

    @property
    def epochs_run(self) -> int:
        """Returns the number of epochs actually run."""
        return len(self.train_losses)

    def to_dict(self) -> dict[str, Any]:
        """Returns the history as JSON-serialisable values."""
        return {
            "train_losses": list(self.train_losses),
            "validation_losses": list(self.validation_losses),
            "epochs_run": self.epochs_run,
            "best_epoch": self.best_epoch,
            "best_validation_loss": self.best_validation_loss,
        }


@dataclass(frozen=True, slots=True)
class DistributionMetrics:
    """Gaussian NLL plus point errors in the target's units (c/kWh)."""

    rows: int
    nll: float
    rmse: float
    mae: float
    mean_target: float
    mean_prediction: float
    mean_variance: float

    def to_dict(self) -> dict[str, float | int]:
        """Returns the metrics as plain values."""
        return {
            "rows": self.rows,
            "nll": self.nll,
            "rmse": self.rmse,
            "mae": self.mae,
            "mean_target": self.mean_target,
            "mean_prediction": self.mean_prediction,
            "mean_variance": self.mean_variance,
        }


@dataclass(frozen=True, slots=True)
class RegressionMetrics:
    """Point-forecast errors in the target's units (c/kWh)."""

    rows: int
    rmse: float
    mae: float
    mean_target: float
    mean_prediction: float

    def to_dict(self) -> dict[str, float | int]:
        """Returns the metrics as plain values."""
        return {
            "rows": self.rows,
            "rmse": self.rmse,
            "mae": self.mae,
            "mean_target": self.mean_target,
            "mean_prediction": self.mean_prediction,
        }
