"""The fitted baseline estimator.

``BaselineModel`` bundles a trained ``BaselineNeuralNetwork`` with the frozen scaler,
feature names, configuration, history, and row counts. It is the public entry
point: :meth:`BaselineModel.fit` owns the leakage boundary (scaler fitted on
training rows only), and ``predict`` / ``evaluate`` / ``save`` / ``load`` keep
preprocessing attached so callers cannot apply the wrong statistics. The
shared recipe lives on :class:`~fi_energy.training.mlp.estimator.MLPEstimator`.
"""

from __future__ import annotations

from dataclasses import dataclass

import pyarrow as pa
import torch
from torch import nn

from fi_energy.training.mlp.baseline.network import BaselineNeuralNetwork
from fi_energy.training.mlp.dto import RegressionMetrics
from fi_energy.training.mlp.estimator import MLPEstimator
from fi_energy.training.mlp.tensors import target_vector

__all__ = ["BaselineModel"]

_MSE = nn.MSELoss()


@dataclass(frozen=True, slots=True)
class BaselineModel(MLPEstimator):
    """A fitted baseline: frozen scaler, trained network, and its provenance."""

    checkpoint_format = "fi_energy.baseline_mlp"
    checkpoint_version = 1
    network_type = BaselineNeuralNetwork

    @staticmethod
    def loss(
        network: nn.Module,
        features: torch.Tensor,
        targets: torch.Tensor,
    ) -> torch.Tensor:
        return _MSE(network(features), targets)

    def predict(self, table: pa.Table) -> torch.Tensor:
        """Returns predictions for ``table`` in c/kWh, one per row."""
        features = self.standardized_features(table)
        self.neural_network.eval()
        with torch.no_grad():
            return self.neural_network(features).squeeze(1)

    def evaluate(self, table: pa.Table) -> RegressionMetrics:
        """Returns RMSE, MAE, and the means of predictions and targets."""
        prediction = self.predict(table).to(torch.float64)
        target = target_vector(table, self.target_column).squeeze(1)
        target = target.to(torch.float64)
        errors = prediction - target
        return RegressionMetrics(
            rows=table.num_rows,
            rmse=float(torch.sqrt(torch.mean(errors.square()))),
            mae=float(torch.mean(errors.abs())),
            mean_target=float(torch.mean(target)),
            mean_prediction=float(torch.mean(prediction)),
        )
