from __future__ import annotations

import json
import math
import statistics

import pyarrow as pa
import pytest
import torch

from fi_energy.training import (
    BaselineModel,
    BaselineNeuralNetwork,
    MLPConfig,
)

TARGET = "target"


def regression_table(
    a_values: list[float],
    b_values: list[float],
    targets: list[float],
) -> pa.Table:
    return pa.table(
        {
            "a": pa.array(a_values, type=pa.float32()),
            "b": pa.array(b_values, type=pa.float32()),
            TARGET: pa.array(targets, type=pa.float32()),
        }
    )


def linear_data(rows: int) -> tuple[list[float], list[float], list[float]]:
    a_values = [index / 10 for index in range(rows)]
    b_values = [(index % 7) / 7 for index in range(rows)]
    targets = [
        3 * a - 2 * b + 1 for a, b in zip(a_values, b_values, strict=True)
    ]
    return a_values, b_values, targets


def small_config(**overrides: object) -> MLPConfig:
    values: dict[str, object] = {
        "hidden_sizes": (16,),
        "learning_rate": 0.01,
        "batch_size": 16,
        "max_epochs": 120,
        "patience": 40,
        "min_delta": 0.0,
        "seed": 7,
    }
    values.update(overrides)
    return MLPConfig(**values)  # type: ignore[arg-type]


def test_forward_returns_one_prediction_per_row():
    model = BaselineNeuralNetwork(3, (8, 4))

    assert model(torch.zeros(5, 3)).shape == (5, 1)
    with pytest.raises(ValueError, match="expects"):
        model(torch.zeros(5, 2))


def test_dropout_is_active_only_while_training():
    torch.manual_seed(0)
    network = BaselineNeuralNetwork(3, (8,), dropout=0.5)
    features = torch.ones(64, 3)

    network.train()
    assert not torch.equal(network(features), network(features))

    network.eval()
    with torch.no_grad():
        assert torch.equal(network(features), network(features))


def test_fit_uses_training_statistics_only():
    train = regression_table([0.0, 1.0, 2.0], [0.0, 1.0, 2.0], [0.0, 1.0, 2.0])
    validation = regression_table(
        [100.0, 200.0], [100.0, 200.0], [0.0, 1.0]
    )

    fitted = BaselineModel.fit(
        train,
        validation,
        config=small_config(max_epochs=5),
        feature_columns=("a", "b"),
        target_column=TARGET,
    )

    assert fitted.scaler.column("a").mean == pytest.approx(1.0)
    assert fitted.scaler.column("b").mean == pytest.approx(1.0)
    assert fitted.train_rows == 3
    assert fitted.validation_rows == 2


def test_training_beats_a_constant_baseline():
    a_values, b_values, targets = linear_data(120)
    train = regression_table(a_values[:90], b_values[:90], targets[:90])
    validation = regression_table(a_values[90:], b_values[90:], targets[90:])

    fitted = BaselineModel.fit(
        train,
        validation,
        config=small_config(
            hidden_sizes=(32, 16),
            max_epochs=500,
            patience=80,
            seed=3,
        ),
        feature_columns=("a", "b"),
        target_column=TARGET,
    )
    metrics = fitted.evaluate(validation)

    constant = statistics.fmean(targets[:90])
    constant_rmse = math.sqrt(
        statistics.fmean(
            (value - constant) ** 2 for value in targets[90:]
        )
    )
    assert metrics.rmse < constant_rmse * 0.5
    assert metrics.mae < constant_rmse


def test_training_is_deterministic_for_a_fixed_seed():
    a_values, b_values, targets = linear_data(60)
    train = regression_table(a_values[:40], b_values[:40], targets[:40])
    validation = regression_table(a_values[40:], b_values[40:], targets[40:])
    config = small_config(max_epochs=40, patience=40)

    first = BaselineModel.fit(
        train,
        validation,
        config=config,
        feature_columns=("a", "b"),
        target_column=TARGET,
    )
    second = BaselineModel.fit(
        train,
        validation,
        config=config,
        feature_columns=("a", "b"),
        target_column=TARGET,
    )

    assert torch.equal(first.predict(validation), second.predict(validation))
    assert first.history == second.history


def test_fit_leaves_the_input_tables_unchanged():
    a_values, b_values, targets = linear_data(40)
    train = regression_table(a_values[:30], b_values[:30], targets[:30])
    validation = regression_table(a_values[30:], b_values[30:], targets[30:])
    train_before = train.to_pydict()
    validation_before = validation.to_pydict()

    BaselineModel.fit(
        train,
        validation,
        config=small_config(max_epochs=5),
        feature_columns=("a", "b"),
        target_column=TARGET,
    )

    assert train.to_pydict() == train_before
    assert validation.to_pydict() == validation_before


def test_history_records_the_best_epoch_and_stops_early():
    a_values, b_values, targets = linear_data(80)
    train = regression_table(a_values[:60], b_values[:60], targets[:60])
    validation = regression_table(a_values[60:], b_values[60:], targets[60:])

    fitted = BaselineModel.fit(
        train,
        validation,
        config=small_config(max_epochs=60, patience=5),
        feature_columns=("a", "b"),
        target_column=TARGET,
    )
    history = fitted.history

    assert history.epochs_run == len(history.train_losses)
    assert history.epochs_run == len(history.validation_losses)
    assert history.epochs_run <= 60
    assert history.best_validation_loss == min(history.validation_losses)
    assert history.best_epoch == (
        history.validation_losses.index(history.best_validation_loss) + 1
    )


def test_zero_variance_feature_becomes_a_zero_column_and_still_trains():
    rows = 20
    train = regression_table(
        [5.0] * rows,
        [float(index) for index in range(rows)],
        [float(index % 3) for index in range(rows)],
    )
    validation = train.slice(0, 5)

    fitted = BaselineModel.fit(
        train,
        validation,
        config=small_config(max_epochs=10),
        feature_columns=("a", "b"),
        target_column=TARGET,
    )

    assert fitted.scaler.column("a").stddev == 0.0
    assert fitted.scaler.column("a").scale == 1.0
    assert torch.isfinite(fitted.predict(validation)).all()


def test_fitted_model_serialises_to_json():
    a_values, b_values, targets = linear_data(50)
    train = regression_table(a_values[:40], b_values[:40], targets[:40])
    validation = regression_table(a_values[40:], b_values[40:], targets[40:])
    fitted = BaselineModel.fit(
        train,
        validation,
        config=small_config(max_epochs=5),
        feature_columns=("a", "b"),
        target_column=TARGET,
    )

    payload = fitted.to_dict()
    json.dumps(payload)

    assert payload["scaler"]["a"]["mean"] == pytest.approx(
        statistics.fmean(a_values[:40]), abs=1e-6
    )
    assert payload["config"]["hidden_sizes"] == [16]
    assert payload["config"]["dropout"] == 0.0
    assert payload["target_column"] == TARGET


def test_fit_rejects_bad_tables_and_columns():
    empty = regression_table([], [], [])
    table = regression_table([0.0, 1.0], [0.0, 1.0], [0.0, 1.0])

    with pytest.raises(ValueError, match="no rows"):
        BaselineModel.fit(
            empty,
            table,
            feature_columns=("a", "b"),
            target_column=TARGET,
        )
    with pytest.raises(ValueError, match="missing"):
        BaselineModel.fit(
            table,
            table,
            feature_columns=("a", "missing"),
            target_column=TARGET,
        )
    with pytest.raises(ValueError, match="missing"):
        BaselineModel.fit(
            table,
            table,
            feature_columns=("a", "b"),
            target_column="missing",
        )
    with pytest.raises(TypeError, match="pyarrow Table"):
        BaselineModel.fit(  # type: ignore[arg-type]
            table.to_pydict(),
            table,
            feature_columns=("a", "b"),
            target_column=TARGET,
        )


def test_fit_rejects_non_finite_and_non_floating_targets():
    base = regression_table([0.0, 1.0], [0.0, 1.0], [0.0, 1.0])
    nan_target = regression_table([0.0, 1.0], [0.0, 1.0], [0.0, math.nan])
    integer_target = pa.table(
        {
            "a": pa.array([0.0, 1.0], type=pa.float32()),
            "b": pa.array([0.0, 1.0], type=pa.float32()),
            TARGET: pa.array([0, 1], type=pa.int64()),
        }
    )
    nan_feature = regression_table([0.0, math.nan], [0.0, 1.0], [0.0, 1.0])

    with pytest.raises(ValueError, match="finite"):
        BaselineModel.fit(
            base,
            nan_target,
            config=small_config(max_epochs=2),
            feature_columns=("a", "b"),
            target_column=TARGET,
        )
    with pytest.raises(ValueError, match="floating"):
        BaselineModel.fit(
            base,
            integer_target,
            config=small_config(max_epochs=2),
            feature_columns=("a", "b"),
            target_column=TARGET,
        )
    with pytest.raises(ValueError, match="finite"):
        BaselineModel.fit(
            base,
            nan_feature,
            config=small_config(max_epochs=2),
            feature_columns=("a", "b"),
            target_column=TARGET,
        )


def test_predict_rejects_tables_missing_a_fitted_column():
    a_values, b_values, targets = linear_data(30)
    train = regression_table(a_values[:20], b_values[:20], targets[:20])
    validation = regression_table(a_values[20:], b_values[20:], targets[20:])
    fitted = BaselineModel.fit(
        train,
        validation,
        config=small_config(max_epochs=2),
        feature_columns=("a", "b"),
        target_column=TARGET,
    )

    with pytest.raises(ValueError, match="missing"):
        fitted.predict(train.select(["a"]))
    with pytest.raises(ValueError, match="missing"):
        fitted.evaluate(train.select(["a", "b"]))


def test_checkpoint_round_trip_preserves_the_fitted_model(tmp_path):
    a_values, b_values, targets = linear_data(50)
    train = regression_table(a_values[:40], b_values[:40], targets[:40])
    validation = regression_table(a_values[40:], b_values[40:], targets[40:])
    fitted = BaselineModel.fit(
        train,
        validation,
        config=small_config(max_epochs=5),
        feature_columns=("a", "b"),
        target_column=TARGET,
    )

    path = fitted.save(tmp_path / "nested" / "fold_01.pt")

    assert path.is_file()
    restored = BaselineModel.load(path)
    assert restored.config == fitted.config
    assert restored.scaler == fitted.scaler
    assert restored.history == fitted.history
    assert restored.feature_columns == ("a", "b")
    assert restored.target_column == TARGET
    assert restored.train_rows == 40
    assert restored.validation_rows == 10
    assert torch.equal(
        fitted.predict(validation), restored.predict(validation)
    )
    assert restored.evaluate(validation) == fitted.evaluate(validation)


def test_load_rejects_missing_or_foreign_checkpoints(tmp_path):
    with pytest.raises(FileNotFoundError, match="Checkpoint not found"):
        BaselineModel.load(tmp_path / "missing.pt")

    foreign = tmp_path / "foreign.pt"
    torch.save({"format": "something-else", "version": 1}, foreign)
    with pytest.raises(ValueError, match="format"):
        BaselineModel.load(foreign)

    outdated = tmp_path / "outdated.pt"
    torch.save(
        {"format": "fi_energy.baseline_mlp", "version": 99}, outdated
    )
    with pytest.raises(ValueError, match="version"):
        BaselineModel.load(outdated)


def test_config_validation():
    with pytest.raises(ValueError, match="at least one"):
        MLPConfig(hidden_sizes=())
    with pytest.raises(TypeError, match="sequence"):
        MLPConfig(hidden_sizes=8)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="integer"):
        MLPConfig(hidden_sizes=(8.0,))  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="learning_rate"):
        MLPConfig(learning_rate=0.0)
    with pytest.raises(ValueError, match="batch_size"):
        MLPConfig(batch_size=0)
    with pytest.raises(ValueError, match="max_epochs"):
        MLPConfig(max_epochs=0)
    with pytest.raises(ValueError, match="patience"):
        MLPConfig(patience=0)
    with pytest.raises(ValueError, match="min_delta"):
        MLPConfig(min_delta=-1.0)
    with pytest.raises(ValueError, match="weight_decay"):
        MLPConfig(weight_decay=-1.0)
    with pytest.raises(ValueError, match="dropout"):
        MLPConfig(dropout=-0.1)
    with pytest.raises(ValueError, match="dropout"):
        MLPConfig(dropout=1.0)
    with pytest.raises(TypeError, match="dropout"):
        MLPConfig(dropout=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="seed"):
        MLPConfig(seed=-1)
    with pytest.raises(TypeError, match="seed"):
        MLPConfig(seed=True)  # type: ignore[arg-type]