"""The fitted heteroscedastic estimator.

``HeteroscedasticModel`` bundles a trained ``HeteroscedasticPriceNet`` with the
frozen scaler, target statistics, feature names, configuration, history, and
row counts. It is the probabilistic analogue of
:class:`~fi_energy.training.mlp.baseline.model.BaselineModel`: ``fit`` owns
the leakage boundary and trains against Gaussian NLL, ``predict`` returns the
predicted mean and variance, and ``evaluate`` reports both NLL and point
errors.

The network is trained on the target standardised with the training rows'
mean and population standard deviation, so ``VARIANCE_FLOOR`` scales with the
price spread instead of being a fixed 1e-4 (c/kWh)². ``predict`` maps both
moments back to c/kWh.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import pyarrow as pa
import torch
from torch import nn

from fi_energy.training.mlp.config import MLPConfig
from fi_energy.training.mlp.dto import DistributionMetrics
from fi_energy.training.mlp.estimator import MLPEstimator
from fi_energy.training.mlp.heteroscedastic.network import (
    DEFAULT_DROPOUT,
    HeteroscedasticPriceNet,
    gaussian_nll_loss,
)
from fi_energy.training.mlp.tensors import target_vector
from fi_energy.training.scaling import ColumnStatistics

__all__ = ["DEFAULT_WEIGHT_DECAY", "HeteroscedasticModel"]

DEFAULT_WEIGHT_DECAY = 1e-4
"""The Adam weight decay used when ``fit`` receives no configuration."""


@dataclass(frozen=True, slots=True)
class HeteroscedasticModel(MLPEstimator):
    """A fitted mean/variance model, its frozen scalers, and its provenance."""

    target_statistics: ColumnStatistics

    checkpoint_format = "fi_energy.heteroscedastic_price_net"
    checkpoint_version = 2
    network_type = HeteroscedasticPriceNet

    @staticmethod
    def loss(
        network: nn.Module,
        features: torch.Tensor,
        targets: torch.Tensor,
    ) -> torch.Tensor:
        mean, variance = network(features)
        return gaussian_nll_loss(mean, variance, targets)

    @classmethod
    def default_config(cls) -> MLPConfig:
        """Weight decay ``1e-4`` and dropout ``0.1``; a passed config wins."""
        return MLPConfig(
            weight_decay=DEFAULT_WEIGHT_DECAY,
            dropout=DEFAULT_DROPOUT,
        )

    @classmethod
    def target_fields(
        cls,
        train_targets: torch.Tensor,
        target_column: str,
    ) -> dict[str, Any]:
        values = train_targets.to(torch.float64)
        return {
            "target_statistics": ColumnStatistics(
                column=target_column,
                mean=float(values.mean()),
                stddev=float(values.std(correction=0)),
            )
        }

    @classmethod
    def encode_targets(
        cls,
        targets: torch.Tensor,
        fields: dict[str, Any],
    ) -> torch.Tensor:
        statistics: ColumnStatistics = fields["target_statistics"]
        return (targets - statistics.mean) / statistics.scale

    def extra_payload(self) -> dict[str, Any]:
        return {"target_statistics": self.target_statistics.to_dict()}

    @classmethod
    def fields_from_payload(
        cls,
        payload: dict[str, Any],
        target_column: str,
    ) -> dict[str, Any]:
        statistics = payload.get("target_statistics")
        if not isinstance(statistics, dict):
            raise ValueError("Checkpoint has no target statistics.")
        return {
            "target_statistics": ColumnStatistics(
                column=target_column,
                mean=float(statistics["mean"]),
                stddev=float(statistics["stddev"]),
            )
        }

    def predict(
        self, table: pa.Table
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Returns ``(mean, variance)`` for ``table``, one row each.

        The mean is in c/kWh and the variance in (c/kWh)². Both are the
        network's conditional Gaussian parameters, not sample estimates.
        """
        features = self.standardized_features(table)
        self.neural_network.eval()
        with torch.no_grad():
            mean, variance = self.neural_network(features)
        scale = self.target_statistics.scale
        return (
            mean.squeeze(1) * scale + self.target_statistics.mean,
            variance.squeeze(1) * scale**2,
        )

    def evaluate(self, table: pa.Table) -> DistributionMetrics:
        """Returns Gaussian NLL, RMSE, MAE, and the predicted moments."""
        mean, variance = self.predict(table)
        mean = mean.to(torch.float64)
        variance = variance.to(torch.float64)
        target = target_vector(table, self.target_column).squeeze(1)
        target = target.to(torch.float64)
        errors = mean - target
        return DistributionMetrics(
            rows=table.num_rows,
            nll=float(gaussian_nll_loss(mean, variance, target)),
            rmse=float(torch.sqrt(torch.mean(errors.square()))),
            mae=float(torch.mean(errors.abs())),
            mean_target=float(torch.mean(target)),
            mean_prediction=float(torch.mean(mean)),
            mean_variance=float(torch.mean(variance)),
        )
