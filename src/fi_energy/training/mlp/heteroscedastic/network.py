"""The heteroscedastic network: dual outputs and Gaussian NLL.

``HeteroscedasticPriceNet`` predicts a conditional mean and a strictly positive
conditional variance for every row. The two outputs are the parameters of the
Gaussian likelihood described in the project README, and
``gaussian_nll_loss`` scores them against the target.

The network defines the architecture and the loss. The table-level fitting
recipe (scaler, target standardisation, leakage boundary, provenance) lives on
the ``HeteroscedasticModel`` estimator.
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

__all__ = [
    "DEFAULT_DROPOUT",
    "HeteroscedasticPriceNet",
    "VARIANCE_FLOOR",
    "gaussian_nll_loss",
]

DEFAULT_DROPOUT = 0.1
"""The dropout probability of the regularised trunk by default."""

VARIANCE_FLOOR = 1e-4
"""
The smallest variance the network can emit, added after Softplus.

``HeteroscedasticModel`` trains on a standardised target, so the floor is in
units of the training target's variance: ``1e-4 * stddev²`` in (c/kWh)².
"""


class HeteroscedasticPriceNet(nn.Module):
    """A ReLU network with a mean head and a positive variance head."""

    def __init__(
        self,
        input_size: int,
        hidden_sizes: tuple[int, ...] = DEFAULT_HIDDEN_SIZES,
        dropout: float = DEFAULT_DROPOUT,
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
        self.trunk = nn.Sequential(*layers)
        self.mean_head = nn.Linear(width, 1)
        self.variance_head = nn.Linear(width, 1)

    def forward(
        self, features: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Returns ``(mean, variance)``, one row each, for ``features``."""
        if features.ndim != 2 or features.shape[1] != self.input_size:
            raise ValueError(
                "HeteroscedasticPriceNet expects a (rows, "
                f"{self.input_size}) tensor, got shape "
                f"{tuple(features.shape)}."
            )
        hidden = self.trunk(features)
        mean = self.mean_head(hidden)
        variance = nn.functional.softplus(self.variance_head(hidden))
        return mean, variance + VARIANCE_FLOOR


def gaussian_nll_loss(
    mean: torch.Tensor,
    variance: torch.Tensor,
    target: torch.Tensor,
) -> torch.Tensor:
    """
    Returns the mean Gaussian negative log-likelihood.

    For predictions ``μ`` and positive variances ``σ²`` against targets ``y``,
    the per-row loss is ``0.5 * ((y − μ)² / σ² + ln σ²)``, which is the
    negative log-likelihood of ``y ~ N(μ, σ²)`` up to the constant
    ``0.5 * ln(2π)``.

    Args:
        mean: The predicted conditional mean, shape ``(rows, 1)``.
        variance: The predicted conditional variance, shape ``(rows, 1)``.
            Values must be strictly positive.
        target: The observed target, shape ``(rows, 1)``.

    Raises:
        TypeError: If an argument is not a tensor.
        ValueError: If the shapes differ or the variance is not positive.
    """
    for name, value in (
        ("mean", mean),
        ("variance", variance),
        ("target", target),
    ):
        if not isinstance(value, torch.Tensor):
            raise TypeError(
                f"{name} must be a torch.Tensor, got {type(value).__name__}."
            )
    if mean.shape != variance.shape or mean.shape != target.shape:
        raise ValueError(
            "mean, variance, and target must share one shape, got "
            f"{tuple(mean.shape)}, {tuple(variance.shape)}, and "
            f"{tuple(target.shape)}."
        )
    if not bool(torch.all(variance > 0.0)):
        raise ValueError("variance must be strictly positive.")

    residual = target - mean
    return torch.mean(
        0.5 * (residual.square() / variance + torch.log(variance))
    )
