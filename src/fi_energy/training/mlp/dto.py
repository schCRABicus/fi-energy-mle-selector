"""Result objects produced by the baseline trainer.

``TrainingHistory`` and ``RegressionMetrics`` are pure data-transfer objects:
frozen records with no behaviour beyond serialisation. ``BaselineModel`` is the
fitted result: it bundles the trained network, the frozen scaler, the
configuration, and the history, and exposes prediction and evaluation methods
so callers cannot apply the wrong preprocessing.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pyarrow as pa
import torch

from fi_energy.training.mlp.config import MLPConfig
from fi_energy.training.mlp.network import BaselineMLP
from fi_energy.training.mlp.tensors import feature_matrix, target_vector
from fi_energy.training.scaling import ColumnStatistics, FeatureScaler

__all__ = ["BaselineModel", "RegressionMetrics", "TrainingHistory"]

_CHECKPOINT_FORMAT = "fi_energy.baseline_mlp"
_CHECKPOINT_VERSION = 1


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


@dataclass(frozen=True, slots=True)
class BaselineModel:
    """A fitted baseline: frozen scaler, trained network, and its provenance."""

    model: BaselineMLP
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
                "The scaler columns must match the model's feature columns."
            )
        if self.model.input_size != len(self.feature_columns):
            raise ValueError(
                "The model input size must match the feature columns."
            )

    def predict(self, table: pa.Table) -> torch.Tensor:
        """Returns predictions for ``table`` in c/kWh, one per row."""
        scaled = self.scaler.standardize(table)
        features = feature_matrix(scaled, self.feature_columns)
        self.model.eval()
        with torch.no_grad():
            return self.model(features).squeeze(1)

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
            "state_dict": self.model.state_dict(),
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
        model = BaselineMLP(len(feature_columns), config.hidden_sizes)
        try:
            model.load_state_dict(state_dict)
        except RuntimeError as exc:
            raise ValueError(
                "Checkpoint state_dict does not match the checkpointed "
                "configuration."
            ) from exc
        return cls(
            model=model,
            scaler=scaler,
            config=config,
            history=history,
            feature_columns=feature_columns,
            target_column=str(payload.get("target_column", "")),
            train_rows=int(payload.get("train_rows", 0)),
            validation_rows=int(payload.get("validation_rows", 0)),
        )