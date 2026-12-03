"""The fitted heteroscedastic estimator.

``HeteroscedasticModel`` bundles a trained ``HeteroscedasticPriceNet`` with the
frozen scaler, feature names, configuration, history, and row counts. It is
the probabilistic analogue of
:class:`~fi_energy.training.mlp.baseline.model.BaselineModel`: ``fit`` owns
the leakage boundary and trains against Gaussian NLL, ``predict`` returns the
predicted mean and variance, and ``evaluate`` reports both NLL and point
errors.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pyarrow as pa
import torch

from fi_energy.features.dataset import FEATURE_COLUMNS, TARGET_COLUMN
from fi_energy.training.mlp._determinism import deterministic_training
from fi_energy.training.mlp._validation import require_table
from fi_energy.training.mlp.config import MLPConfig
from fi_energy.training.mlp.dto import DistributionMetrics, TrainingHistory
from fi_energy.training.mlp.heteroscedastic.network import (
    DEFAULT_DROPOUT,
    HeteroscedasticPriceNet,
    gaussian_nll_loss,
)
from fi_energy.training.mlp.tensors import feature_matrix, target_vector
from fi_energy.training.scaling import ColumnStatistics, FeatureScaler

__all__ = ["DEFAULT_WEIGHT_DECAY", "HeteroscedasticModel"]

DEFAULT_WEIGHT_DECAY = 1e-4
"""The Adam weight decay used when ``fit`` receives no configuration."""

_CHECKPOINT_FORMAT = "fi_energy.heteroscedastic_price_net"
_CHECKPOINT_VERSION = 1


@dataclass(frozen=True, slots=True)
class HeteroscedasticModel:
    """A fitted mean/variance model, its frozen scaler, and its provenance."""

    neural_network: HeteroscedasticPriceNet
    scaler: FeatureScaler
    config: MLPConfig
    history: TrainingHistory
    feature_columns: tuple[str, ...]
    target_column: str
    train_rows: int
    validation_rows: int

    def __post_init__(self) -> None:
        scaler_columns = tuple(
            column.column for column in self.scaler.columns
        )
        if scaler_columns != self.feature_columns:
            raise ValueError(
                "The scaler columns must match the network's feature columns."
            )
        if self.neural_network.input_size != len(self.feature_columns):
            raise ValueError(
                "The network input size must match the feature columns."
            )

    @classmethod
    def fit(
        cls,
        training_table: pa.Table,
        validation_table: pa.Table,
        *,
        config: MLPConfig | None = None,
        feature_columns: tuple[str, ...] | list[str] = FEATURE_COLUMNS,
        target_column: str = TARGET_COLUMN,
    ) -> HeteroscedasticModel:
        """
        Fits the scaler on ``training_table`` and trains a new network on it.

        Validation rows only supply the early-stopping signal; they never
        enter the scaler's statistics or a gradient step. Early stopping uses
        validation Gaussian NLL. The training run is seeded from
        ``config.seed`` and uses deterministic PyTorch algorithms on CPU, so
        two calls with the same data and config produce identical weights and
        losses.

        When ``config`` is omitted the model uses ``MLPConfig`` with the
        regularisation this network needs: weight decay ``1e-4`` and dropout
        ``0.1``. Passing a config overrides both.

        Raises:
            TypeError: If a table or ``config`` has the wrong type.
            ValueError: If a table is empty, a column is missing, non-floating,
                null-containing, or non-finite.
            RuntimeError: If a loss becomes non-finite during training.
        """
        if config is None:
            config = MLPConfig(
                weight_decay=DEFAULT_WEIGHT_DECAY,
                dropout=DEFAULT_DROPOUT,
            )
        if not isinstance(config, MLPConfig):
            raise TypeError(
                f"config must be an MLPConfig, got {type(config).__name__}."
            )
        require_table(training_table, "training")
        require_table(validation_table, "validation")

        scaler = FeatureScaler.fit(training_table, feature_columns)
        names = tuple(column.column for column in scaler.columns)
        train_features = feature_matrix(
            scaler.standardize(training_table), names
        )
        validation_features = feature_matrix(
            scaler.standardize(validation_table), names
        )
        train_targets = target_vector(training_table, target_column)
        validation_targets = target_vector(validation_table, target_column)

        with deterministic_training():
            with torch.random.fork_rng(devices=[]):
                torch.manual_seed(config.seed)
                neural_network = HeteroscedasticPriceNet(
                    len(names), config.hidden_sizes, config.dropout
                )
                history = neural_network._train(
                    train_features,
                    train_targets,
                    validation_features,
                    validation_targets,
                    config,
                )
        return cls(
            neural_network=neural_network,
            scaler=scaler,
            config=config,
            history=history,
            feature_columns=names,
            target_column=target_column,
            train_rows=training_table.num_rows,
            validation_rows=validation_table.num_rows,
        )

    def predict(
        self, table: pa.Table
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Returns ``(mean, variance)`` for ``table``, one row each.

        The mean is in c/kWh and the variance in (c/kWh)². Both are the
        network's conditional Gaussian parameters, not sample estimates.
        """
        scaled = self.scaler.standardize(table)
        features = feature_matrix(scaled, self.feature_columns)
        self.neural_network.eval()
        with torch.no_grad():
            mean, variance = self.neural_network(features)
        return mean.squeeze(1), variance.squeeze(1)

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

    def to_dict(self) -> dict[str, Any]:
        """Returns the fitted provenance as JSON-serialisable values."""
        return {
            "config": self.config.to_dict(),
            "history": self.history.to_dict(),
            "scaler": self.scaler.to_dict(),
            "feature_columns": list(self.feature_columns),
            "target_column": self.target_column,
            "train_rows": self.train_rows,
            "validation_rows": self.validation_rows,
        }

    def save(self, path: str | Path) -> Path:
        """
        Writes a self-contained checkpoint and returns its path.

        The payload holds the network's ``state_dict`` plus everything needed
        to rebuild the model: configuration, scaler statistics, feature and
        target names, row counts, and the training history. Reloading requires
        no training data.

        The write is atomic: tensors go to a sibling ``.tmp`` file that
        replaces ``path`` only after ``torch.save`` succeeds.

        Checkpoints are trusted local artifacts. ``HeteroscedasticModel.load``
        uses ``torch.load(weights_only=True)``, which refuses arbitrary
        pickled objects, but a checkpoint produced by an untrusted party
        should still not be loaded.
        """
        destination = Path(path).expanduser()
        destination.parent.mkdir(parents=True, exist_ok=True)
        temporary = destination.with_name(f"{destination.name}.tmp")
        payload = {
            "format": _CHECKPOINT_FORMAT,
            "version": _CHECKPOINT_VERSION,
            "torch_version": str(torch.__version__),
            "state_dict": self.neural_network.state_dict(),
            "config": self.config.to_dict(),
            "scaler": self.scaler.to_dict(),
            "history": self.history.to_dict(),
            "feature_columns": list(self.feature_columns),
            "target_column": self.target_column,
            "train_rows": self.train_rows,
            "validation_rows": self.validation_rows,
        }
        try:
            torch.save(payload, temporary)
            temporary.replace(destination)
        except BaseException:
            temporary.unlink(missing_ok=True)
            raise
        return destination

    @classmethod
    def load(cls, path: str | Path) -> HeteroscedasticModel:
        """
        Rebuilds a fitted model from a checkpoint written by :meth:`save`.

        Raises:
            FileNotFoundError: If ``path`` does not exist.
            ValueError: If the payload has an unknown format or version, is
                missing required fields, or its tensors do not match the
                checkpointed configuration.
        """
        source = Path(path).expanduser()
        if not source.is_file():
            raise FileNotFoundError(f"Checkpoint not found: {source}")
        payload = torch.load(source, map_location="cpu", weights_only=True)
        if not isinstance(payload, dict):
            raise ValueError("Checkpoint is not a mapping.")
        if payload.get("format") != _CHECKPOINT_FORMAT:
            raise ValueError(
                "Checkpoint format is not "
                f"{_CHECKPOINT_FORMAT!r}: {payload.get('format')!r}."
            )
        if payload.get("version") != _CHECKPOINT_VERSION:
            raise ValueError(
                f"Unsupported checkpoint version {payload.get('version')!r}; "
                f"expected {_CHECKPOINT_VERSION}."
            )
        feature_columns = tuple(payload.get("feature_columns", ()))
        if not feature_columns or not all(
            isinstance(name, str) and name for name in feature_columns
        ):
            raise ValueError("Checkpoint has no usable feature_columns.")
        scaler_payload = payload.get("scaler")
        if not isinstance(scaler_payload, dict):
            raise ValueError("Checkpoint has no scaler statistics.")
        missing = [
            name for name in feature_columns if name not in scaler_payload
        ]
        if missing:
            raise ValueError(
                "Checkpoint scaler is missing column(s): " + ", ".join(missing)
            )
        scaler = FeatureScaler(
            tuple(
                ColumnStatistics(
                    column=name,
                    mean=float(scaler_payload[name]["mean"]),
                    stddev=float(scaler_payload[name]["stddev"]),
                )
                for name in feature_columns
            )
        )
        config_payload = payload.get("config")
        if not isinstance(config_payload, dict):
            raise ValueError("Checkpoint has no configuration.")
        config = MLPConfig(
            **{
                **config_payload,
                "hidden_sizes": tuple(config_payload["hidden_sizes"]),
            }
        )
        history_payload = payload.get("history")
        if not isinstance(history_payload, dict):
            raise ValueError("Checkpoint has no training history.")
        history = TrainingHistory(
            train_losses=tuple(history_payload["train_losses"]),
            validation_losses=tuple(history_payload["validation_losses"]),
            best_epoch=int(history_payload["best_epoch"]),
            best_validation_loss=float(
                history_payload["best_validation_loss"]
            ),
        )
        state_dict = payload.get("state_dict")
        if not isinstance(state_dict, dict):
            raise ValueError("Checkpoint has no state_dict.")
        neural_network = HeteroscedasticPriceNet(
            len(feature_columns), config.hidden_sizes, config.dropout
        )
        try:
            neural_network.load_state_dict(state_dict)
        except RuntimeError as exc:
            raise ValueError(
                "Checkpoint state_dict does not match the checkpointed "
                "configuration."
            ) from exc
        return cls(
            neural_network=neural_network,
            scaler=scaler,
            config=config,
            history=history,
            feature_columns=feature_columns,
            target_column=str(payload.get("target_column", "")),
            train_rows=int(payload.get("train_rows", 0)),
            validation_rows=int(payload.get("validation_rows", 0)),
        )
