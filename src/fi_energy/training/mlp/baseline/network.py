"""The baseline network domain: definition, tensor conversion, and training.

The network itself is :class:`BaselineMLP`, a fully connected ReLU regressor.
The pyarrow-to-tensor helpers feed it, and :meth:`BaselineMLP.fit` owns the
leakage boundary: it fits the scaler on the training table, standardises both
tables with those frozen statistics, then runs the seeded optimisation loop and
early-stops on the validation table. Nothing in this module reads a holdout
table.
"""

from __future__ import annotations

import copy
import math
from collections.abc import Iterator
from contextlib import contextmanager
from typing import TYPE_CHECKING

import pyarrow as pa
import torch
from torch import nn

from fi_energy.features.dataset import FEATURE_COLUMNS, TARGET_COLUMN
from fi_energy.training.mlp._validation import (
    hidden_sizes as _hidden_sizes,
    positive_int,
    require_table,
)
from fi_energy.training.mlp.config import DEFAULT_HIDDEN_SIZES, MLPConfig
from fi_energy.training.mlp.dto import TrainingHistory
from fi_energy.training.scaling import FeatureScaler

if TYPE_CHECKING:
    from fi_energy.training.mlp.baseline.model import BaselineModel

__all__ = ["BaselineMLP", "feature_matrix", "target_vector"]


def feature_matrix(
    table: pa.Table,
    names: tuple[str, ...],
) -> torch.Tensor:
    """Returns a ``(rows, features)`` float32 tensor for ``names``."""
    nulls = [name for name in names if table[name].null_count]
    if nulls:
        raise ValueError(
            "Feature column(s) contain null values: " + ", ".join(nulls)
        )
    columns = [table[name].to_pylist() for name in names]
    matrix = torch.tensor(columns, dtype=torch.float32).t().contiguous()
    if not torch.isfinite(matrix).all():
        raise ValueError("Feature values must all be finite.")
    return matrix


def target_vector(table: pa.Table, column: str) -> torch.Tensor:
    """Returns a ``(rows, 1)`` float32 tensor for the target column."""
    if not isinstance(column, str) or not column.strip():
        raise ValueError("target_column must be a non-empty string.")
    if column not in table.column_names:
        raise ValueError(f"Target column {column!r} is missing.")
    values = table[column]
    if not pa.types.is_floating(values.type):
        raise ValueError(
            f"Target column {column!r} must be floating, got {values.type}."
        )
    if values.null_count:
        raise ValueError(f"Target column {column!r} contains null values.")
    target = torch.tensor(values.to_pylist(), dtype=torch.float32)
    if not torch.isfinite(target).all():
        raise ValueError(f"Target column {column!r} must be finite.")
    return target.unsqueeze(1)


class BaselineMLP(nn.Module):
    """A fully connected ReLU network with a single scalar output."""

    def __init__(
        self,
        input_size: int,
        hidden_sizes: tuple[int, ...] = DEFAULT_HIDDEN_SIZES,
    ) -> None:
        super().__init__()
        self.input_size = positive_int(input_size, "input_size")
        self.hidden_sizes = _hidden_sizes(hidden_sizes)
        layers: list[nn.Module] = []
        width = self.input_size
        for size in self.hidden_sizes:
            layers.append(nn.Linear(width, size))
            layers.append(nn.ReLU())
            width = size
        layers.append(nn.Linear(width, 1))
        self.network = nn.Sequential(*layers)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        """Returns one price prediction per row of a ``(rows, features)``."""
        if features.ndim != 2 or features.shape[1] != self.input_size:
            raise ValueError(
                "BaselineMLP expects a (rows, "
                f"{self.input_size}) tensor, got shape "
                f"{tuple(features.shape)}."
            )
        return self.network(features)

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

        Returns:
            A ``BaselineModel`` bundling the trained network with the scaler,
            configuration, and training history.

        Raises:
            TypeError: If a table or ``config`` has the wrong type.
            ValueError: If a table is empty, a column is missing, non-floating,
                null-containing, or non-finite.
            RuntimeError: If a loss becomes non-finite during training.
        """
        # Imported here because ``model`` wraps this network and its tensors,
        # so a module-level import would form an import cycle.
        from fi_energy.training.mlp.baseline.model import BaselineModel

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
                model = cls(len(names), config.hidden_sizes)
                history = model._train(
                    train_features,
                    train_targets,
                    validation_features,
                    validation_targets,
                    config,
                )
        return BaselineModel(
            model=model,
            scaler=scaler,
            config=config,
            history=history,
            feature_columns=names,
            target_column=target_column,
            train_rows=training_table.num_rows,
            validation_rows=validation_table.num_rows,
        )

    def _train(
        self,
        train_features: torch.Tensor,
        train_targets: torch.Tensor,
        validation_features: torch.Tensor,
        validation_targets: torch.Tensor,
        config: MLPConfig,
    ) -> TrainingHistory:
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


@contextmanager
def _deterministic_training() -> Iterator[None]:
    """Enables deterministic kernels for the duration of a training run."""
    previous = torch.are_deterministic_algorithms_enabled()
    torch.use_deterministic_algorithms(True)
    try:
        yield
    finally:
        torch.use_deterministic_algorithms(previous)
