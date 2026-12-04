"""Shared fitting recipe, optimisation loop, and checkpoints for the MLPs.

``MLPEstimator`` owns everything the baseline and heteroscedastic estimators
have in common: the leakage boundary (scaler fitted on training rows only),
the seeded deterministic training run, JSON provenance, and the atomic
checkpoint format. A concrete estimator declares its network class, its loss,
and its checkpoint identity, and adds its own ``predict`` and ``evaluate``.
"""

from __future__ import annotations

import copy
import math
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, ClassVar, Self

import pyarrow as pa
import torch
from torch import nn

from fi_energy.features.dataset import FEATURE_COLUMNS, TARGET_COLUMN
from fi_energy.training.mlp._determinism import deterministic_training
from fi_energy.training.mlp._validation import require_table
from fi_energy.training.mlp.config import MLPConfig
from fi_energy.training.mlp.dto import TrainingHistory
from fi_energy.training.mlp.tensors import feature_matrix, target_vector
from fi_energy.training.scaling import ColumnStatistics, FeatureScaler

__all__ = ["Loss", "MLPEstimator", "train_network"]

Loss = Callable[[nn.Module, torch.Tensor, torch.Tensor], torch.Tensor]
"""``loss(network, features, targets)`` returns a scalar training loss."""


def train_network(
    network: nn.Module,
    loss: Loss,
    train_features: torch.Tensor,
    train_targets: torch.Tensor,
    validation_features: torch.Tensor,
    validation_targets: torch.Tensor,
    config: MLPConfig,
) -> TrainingHistory:
    """
    Trains ``network`` in place with Adam and early stopping.

    Every epoch shuffles the training rows with a generator seeded from
    ``config.seed``, takes one optimiser step per mini-batch, and scores the
    whole validation block. Training stops after ``config.patience`` epochs
    without an improvement of at least ``config.min_delta``, and the weights
    of the best validation epoch are restored.

    Raises:
        RuntimeError: If a training or validation loss becomes non-finite.
    """
    optimizer = torch.optim.Adam(
        network.parameters(),
        lr=config.learning_rate,
        weight_decay=config.weight_decay,
    )
    generator = torch.Generator().manual_seed(config.seed)
    rows = train_features.shape[0]

    best_state = copy.deepcopy(network.state_dict())
    best_loss = math.inf
    best_epoch = 0
    stale_epochs = 0
    train_losses: list[float] = []
    validation_losses: list[float] = []

    for epoch in range(1, config.max_epochs + 1):
        network.train()
        order = torch.randperm(rows, generator=generator)
        epoch_total = 0.0
        for start in range(0, rows, config.batch_size):
            index = order[start : start + config.batch_size]
            optimizer.zero_grad(set_to_none=True)
            batch_loss = loss(
                network, train_features[index], train_targets[index]
            )
            batch_loss.backward()
            optimizer.step()
            epoch_total += batch_loss.item() * index.numel()
        train_loss = epoch_total / rows

        network.eval()
        with torch.no_grad():
            validation_loss = loss(
                network, validation_features, validation_targets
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
            best_state = copy.deepcopy(network.state_dict())
            stale_epochs = 0
        else:
            stale_epochs += 1
            if stale_epochs >= config.patience:
                break

    network.load_state_dict(best_state)
    return TrainingHistory(
        train_losses=tuple(train_losses),
        validation_losses=tuple(validation_losses),
        best_epoch=best_epoch,
        best_validation_loss=best_loss,
    )


@dataclass(frozen=True, slots=True)
class MLPEstimator:
    """A fitted network, its frozen scaler, and its provenance."""

    neural_network: nn.Module
    scaler: FeatureScaler
    config: MLPConfig
    history: TrainingHistory
    feature_columns: tuple[str, ...]
    target_column: str
    train_rows: int
    validation_rows: int

    checkpoint_format: ClassVar[str]
    checkpoint_version: ClassVar[int]
    network_type: ClassVar[type[nn.Module]]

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

    @staticmethod
    def loss(
        network: nn.Module,
        features: torch.Tensor,
        targets: torch.Tensor,
    ) -> torch.Tensor:
        """Returns the training loss of ``network`` on one batch."""
        raise NotImplementedError

    @classmethod
    def default_config(cls) -> MLPConfig:
        """Returns the configuration ``fit`` uses when none is passed."""
        return MLPConfig()

    @classmethod
    def target_fields(
        cls,
        train_targets: torch.Tensor,
        target_column: str,
    ) -> dict[str, Any]:
        """Returns extra dataclass fields fitted on the training targets."""
        return {}

    @classmethod
    def encode_targets(
        cls,
        targets: torch.Tensor,
        fields: dict[str, Any],
    ) -> torch.Tensor:
        """Maps targets into the space the network is trained in."""
        return targets

    def extra_payload(self) -> dict[str, Any]:
        """Returns estimator-specific JSON-serialisable provenance."""
        return {}

    @classmethod
    def fields_from_payload(
        cls,
        payload: dict[str, Any],
        target_column: str,
    ) -> dict[str, Any]:
        """Rebuilds the extra dataclass fields from a checkpoint payload."""
        return {}

    @classmethod
    def fit(
        cls,
        training_table: pa.Table,
        validation_table: pa.Table,
        *,
        config: MLPConfig | None = None,
        feature_columns: tuple[str, ...] | list[str] = FEATURE_COLUMNS,
        target_column: str = TARGET_COLUMN,
    ) -> Self:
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
            config = cls.default_config()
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
        fields = cls.target_fields(train_targets, target_column)

        with deterministic_training():
            with torch.random.fork_rng(devices=[]):
                torch.manual_seed(config.seed)
                neural_network = cls.network_type(
                    len(names), config.hidden_sizes, config.dropout
                )
                history = train_network(
                    neural_network,
                    cls.loss,
                    train_features,
                    cls.encode_targets(train_targets, fields),
                    validation_features,
                    cls.encode_targets(validation_targets, fields),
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
            **fields,
        )

    def standardized_features(self, table: pa.Table) -> torch.Tensor:
        """Returns ``table``'s features standardised with the frozen scaler."""
        scaled = self.scaler.standardize(table)
        return feature_matrix(scaled, self.feature_columns)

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
            **self.extra_payload(),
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

        Checkpoints are trusted local artifacts. ``load`` uses
        ``torch.load(weights_only=True)``, which refuses arbitrary pickled
        objects, but a checkpoint produced by an untrusted party should still
        not be loaded.
        """
        destination = Path(path).expanduser()
        destination.parent.mkdir(parents=True, exist_ok=True)
        temporary = destination.with_name(f"{destination.name}.tmp")
        payload = {
            "format": self.checkpoint_format,
            "version": self.checkpoint_version,
            "torch_version": str(torch.__version__),
            "state_dict": self.neural_network.state_dict(),
            **self.to_dict(),
        }
        try:
            torch.save(payload, temporary)
            temporary.replace(destination)
        except BaseException:
            temporary.unlink(missing_ok=True)
            raise
        return destination

    @classmethod
    def load(cls, path: str | Path) -> Self:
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
        if payload.get("format") != cls.checkpoint_format:
            raise ValueError(
                "Checkpoint format is not "
                f"{cls.checkpoint_format!r}: {payload.get('format')!r}."
            )
        if payload.get("version") != cls.checkpoint_version:
            raise ValueError(
                f"Unsupported checkpoint version {payload.get('version')!r}; "
                f"expected {cls.checkpoint_version}."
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
        neural_network = cls.network_type(
            len(feature_columns), config.hidden_sizes, config.dropout
        )
        try:
            neural_network.load_state_dict(state_dict)
        except RuntimeError as exc:
            raise ValueError(
                "Checkpoint state_dict does not match the checkpointed "
                "configuration."
            ) from exc
        target_column = str(payload.get("target_column", ""))
        return cls(
            neural_network=neural_network,
            scaler=scaler,
            config=config,
            history=history,
            feature_columns=feature_columns,
            target_column=target_column,
            train_rows=int(payload.get("train_rows", 0)),
            validation_rows=int(payload.get("validation_rows", 0)),
            **cls.fields_from_payload(payload, target_column),
        )
