"""The fitted baseline estimator.

``BaselineModel`` bundles a trained ``BaselineNeuralNetwork`` with the frozen scaler,
feature names, configuration, history, and row counts. It is the public entry
point: :meth:`BaselineModel.fit` owns the leakage boundary (scaler fitted on
training rows only), and ``predict`` / ``evaluate`` / ``save`` / ``load`` keep
preprocessing attached so callers cannot apply the wrong statistics.
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pyarrow as pa
import torch

from fi_energy.features.dataset import FEATURE_COLUMNS, TARGET_COLUMN
from fi_energy.training.mlp._validation import require_table
from fi_energy.training.mlp.baseline.network import (
    BaselineNeuralNetwork,
    feature_matrix,
    target_vector,
)
from fi_energy.training.mlp.config import MLPConfig
from fi_energy.training.mlp.dto import RegressionMetrics, TrainingHistory
from fi_energy.training.scaling import ColumnStatistics, FeatureScaler

__all__ = ["BaselineModel"]

_CHECKPOINT_FORMAT = "fi_energy.baseline_mlp"
_CHECKPOINT_VERSION = 1


@dataclass(frozen=True, slots=True)
class BaselineModel:
    """A fitted baseline: frozen scaler, trained network, and its provenance."""

    neural_network: BaselineNeuralNetwork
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
    ) -> BaselineModel:
        """
        Fits the scaler on ``training_table`` and trains a new network on it.

        Validation rows only supply the early-stopping signal; they never
        enter the scaler's statistics or a gradient step. The training run is
        seeded from ``config.seed`` and uses deterministic PyTorch algorithms
        on CPU, so two calls with the same data and config produce identical
        weights and losses.

        Raises:
            TypeError: If a table or ``config`` has the wrong type.
            ValueError: If a table is empty, a column is missing, non-floating,
                null-containing, or non-finite.
            RuntimeError: If a loss becomes non-finite during training.
        """
        if config is None:
            config = MLPConfig()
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

        with _deterministic_training():
            with torch.random.fork_rng(devices=[]):
                torch.manual_seed(config.seed)
                neural_network = BaselineNeuralNetwork(
                    len(names), config.hidden_sizes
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

    def predict(self, table: pa.Table) -> torch.Tensor:
        """Returns predictions for ``table`` in c/kWh, one per row."""
        scaled = self.scaler.standardize(table)
        features = feature_matrix(scaled, self.feature_columns)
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

        Checkpoints are trusted local artifacts. ``BaselineModel.load`` uses
        ``torch.load(weights_only=True)``, which refuses arbitrary pickled
        objects, but a checkpoint produced by an untrusted party should still
        not be loaded.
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
    def load(cls, path: str | Path) -> BaselineModel:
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
        neural_network = BaselineNeuralNetwork(
            len(feature_columns), config.hidden_sizes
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


@contextmanager
def _deterministic_training() -> Iterator[None]:
    """Enables deterministic kernels for the duration of a training run."""
    previous = torch.are_deterministic_algorithms_enabled()
    torch.use_deterministic_algorithms(True)
    try:
        yield
    finally:
        torch.use_deterministic_algorithms(previous)

