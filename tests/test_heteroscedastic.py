from __future__ import annotations

import math

import pyarrow as pa
import pytest
import torch

from fi_energy.training import (
    DEFAULT_DROPOUT,
    DEFAULT_WEIGHT_DECAY,
    VARIANCE_FLOOR,
    HeteroscedasticModel,
    HeteroscedasticPriceNet,
    MLPConfig,
    gaussian_nll_loss,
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


def test_forward_returns_a_mean_and_positive_variance_per_row():
    network = HeteroscedasticPriceNet(3, (8, 4))
    network.eval()

    with torch.no_grad():
        mean, variance = network(torch.zeros(5, 3))

    assert mean.shape == (5, 1)
    assert variance.shape == (5, 1)
    assert bool(torch.all(variance > 0.0))
    assert bool(torch.all(variance >= VARIANCE_FLOOR))


def test_dropout_is_active_only_while_training():
    torch.manual_seed(0)
    network = HeteroscedasticPriceNet(4, (16,), dropout=0.5)
    features = torch.ones(64, 4)

    network.train()
    first_mean, _ = network(features)
    second_mean, _ = network(features)
    assert not torch.equal(first_mean, second_mean)

    network.eval()
    with torch.no_grad():
        eval_first, _ = network(features)
        eval_second, _ = network(features)
    assert torch.equal(eval_first, eval_second)


def test_dropout_defaults_to_the_regularised_probability():
    network = HeteroscedasticPriceNet(4, (8,))

    assert network.dropout == pytest.approx(DEFAULT_DROPOUT)


def test_forward_rejects_the_wrong_input_shape():
    network = HeteroscedasticPriceNet(3, (8, 4))

    with pytest.raises(ValueError, match="expects"):
        network(torch.zeros(5, 2))
    with pytest.raises(ValueError, match="expects"):
        network(torch.zeros(3))


def test_loss_matches_the_gaussian_nll_formula():
    mean = torch.tensor([[0.0], [0.0]])
    variance = torch.tensor([[1.0], [4.0]])
    target = torch.tensor([[1.0], [2.0]])

    expected = 0.5 * (
        (1.0**2 / 1.0 + math.log(1.0)) + (2.0**2 / 4.0 + math.log(4.0))
    ) / 2

    assert gaussian_nll_loss(mean, variance, target) == pytest.approx(
        expected
    )


def test_loss_is_lower_when_the_mean_matches_the_target():
    target = torch.tensor([[2.0]])
    variance = torch.tensor([[0.5]])

    matched = gaussian_nll_loss(target, variance, target)
    missed = gaussian_nll_loss(target + 1.0, variance, target)

    assert matched < missed


def test_loss_penalises_an_understated_variance():
    mean = torch.zeros(1, 1)
    target = torch.ones(1, 1)

    confident = gaussian_nll_loss(
        mean, torch.full((1, 1), VARIANCE_FLOOR), target
    )
    cautious = gaussian_nll_loss(mean, torch.ones(1, 1), target)

    assert confident > cautious


def test_loss_propagates_gradients_to_both_heads():
    generator = torch.Generator().manual_seed(0)
    features = torch.randn(8, 2, generator=generator)
    target = torch.randn(8, 1, generator=generator)
    network = HeteroscedasticPriceNet(2, (4,))

    mean, variance = network(features)
    loss = gaussian_nll_loss(mean, variance, target)
    loss.backward()

    for head in (network.mean_head, network.variance_head):
        gradient = head.weight.grad
        assert gradient is not None
        assert bool(torch.isfinite(gradient).all())
        assert bool(torch.any(gradient != 0.0))


def test_loss_rejects_bad_inputs():
    mean = torch.zeros(2, 1)
    variance = torch.ones(2, 1)
    target = torch.zeros(2, 1)

    with pytest.raises(TypeError, match="Tensor"):
        gaussian_nll_loss(  # type: ignore[arg-type]
            mean.tolist(), variance, target
        )
    with pytest.raises(ValueError, match="shape"):
        gaussian_nll_loss(mean, variance, torch.zeros(3, 1))
    with pytest.raises(ValueError, match="positive"):
        gaussian_nll_loss(mean, torch.zeros(2, 1), target)


def test_the_network_learns_a_heteroscedastic_target():
    generator = torch.Generator().manual_seed(11)
    features = torch.linspace(-1.0, 1.0, 128).unsqueeze(1)
    noise = torch.randn(128, 1, generator=generator) * (
        0.1 + 0.4 * features.abs()
    )
    targets = 2.0 * features + 1.0 + noise

    torch.manual_seed(5)
    network = HeteroscedasticPriceNet(1, (32, 16))
    optimizer = torch.optim.Adam(network.parameters(), lr=0.02)

    initial_loss = None
    for _ in range(300):
        optimizer.zero_grad(set_to_none=True)
        mean, variance = network(features)
        loss = gaussian_nll_loss(mean, variance, targets)
        if initial_loss is None:
            initial_loss = loss.item()
        loss.backward()
        optimizer.step()

    assert initial_loss is not None
    assert loss.item() < initial_loss

    with torch.no_grad():
        mean, variance = network(features)
    rmse = torch.sqrt(torch.mean((mean - targets).square())).item()
    assert rmse < 1.0
    assert bool(torch.all(variance > 0.0))


def test_fit_uses_training_statistics_only():
    train = regression_table([0.0, 1.0, 2.0], [0.0, 1.0, 2.0], [0.0, 1.0, 2.0])
    validation = regression_table(
        [100.0, 200.0], [100.0, 200.0], [0.0, 1.0]
    )

    fitted = HeteroscedasticModel.fit(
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


def test_fit_defaults_to_the_regularised_configuration():
    train = regression_table([0.0, 1.0, 2.0], [0.0, 1.0, 2.0], [0.0, 1.0, 2.0])
    validation = regression_table([0.5], [0.5], [0.5])

    fitted = HeteroscedasticModel.fit(
        train,
        validation,
        feature_columns=("a", "b"),
        target_column=TARGET,
    )

    assert fitted.config.weight_decay == pytest.approx(DEFAULT_WEIGHT_DECAY)
    assert fitted.config.dropout == pytest.approx(DEFAULT_DROPOUT)


def test_fit_predicts_a_mean_and_a_positive_variance():
    a_values, b_values, targets = linear_data(50)
    train = regression_table(a_values[:40], b_values[:40], targets[:40])
    validation = regression_table(a_values[40:], b_values[40:], targets[40:])

    fitted = HeteroscedasticModel.fit(
        train,
        validation,
        config=small_config(max_epochs=10),
        feature_columns=("a", "b"),
        target_column=TARGET,
    )
    mean, variance = fitted.predict(validation)
    metrics = fitted.evaluate(validation)

    assert mean.shape == (10,)
    assert variance.shape == (10,)
    assert bool(torch.all(variance > 0.0))
    assert metrics.rows == 10
    assert math.isfinite(metrics.nll)
    assert math.isfinite(metrics.rmse)
    assert math.isfinite(metrics.mae)
    assert metrics.mean_variance == pytest.approx(
        float(variance.mean()), rel=1e-6
    )


def test_fit_standardises_the_target_so_the_floor_scales_with_it():
    a_values, b_values, targets = linear_data(50)
    scaled = [value * 100.0 + 40.0 for value in targets]
    train = regression_table(a_values[:40], b_values[:40], scaled[:40])
    validation = regression_table(a_values[40:], b_values[40:], scaled[40:])

    fitted = HeteroscedasticModel.fit(
        train,
        validation,
        config=small_config(max_epochs=5),
        feature_columns=("a", "b"),
        target_column=TARGET,
    )
    statistics = fitted.target_statistics
    _, variance = fitted.predict(validation)

    assert statistics.mean == pytest.approx(
        sum(scaled[:40]) / 40, rel=1e-6
    )
    assert bool(
        torch.all(variance >= VARIANCE_FLOOR * statistics.scale**2 * 0.999)
    )
    assert fitted.to_dict()["target_statistics"] == statistics.to_dict()


def test_training_is_deterministic_for_a_fixed_seed():
    a_values, b_values, targets = linear_data(60)
    train = regression_table(a_values[:40], b_values[:40], targets[:40])
    validation = regression_table(a_values[40:], b_values[40:], targets[40:])
    config = small_config(max_epochs=20, patience=20, dropout=0.2)

    first = HeteroscedasticModel.fit(
        train,
        validation,
        config=config,
        feature_columns=("a", "b"),
        target_column=TARGET,
    )
    second = HeteroscedasticModel.fit(
        train,
        validation,
        config=config,
        feature_columns=("a", "b"),
        target_column=TARGET,
    )
    first_mean, first_variance = first.predict(validation)
    second_mean, second_variance = second.predict(validation)

    assert torch.equal(first_mean, second_mean)
    assert torch.equal(first_variance, second_variance)
    assert first.history == second.history


def test_checkpoint_round_trip_preserves_the_fitted_model(tmp_path):
    a_values, b_values, targets = linear_data(50)
    train = regression_table(a_values[:40], b_values[:40], targets[:40])
    validation = regression_table(a_values[40:], b_values[40:], targets[40:])
    fitted = HeteroscedasticModel.fit(
        train,
        validation,
        config=small_config(max_epochs=5),
        feature_columns=("a", "b"),
        target_column=TARGET,
    )

    path = fitted.save(tmp_path / "nested" / "fold_01.pt")

    assert path.is_file()
    restored = HeteroscedasticModel.load(path)
    assert restored.config == fitted.config
    assert restored.scaler == fitted.scaler
    assert restored.history == fitted.history
    assert restored.feature_columns == ("a", "b")
    assert restored.target_column == TARGET
    assert restored.train_rows == 40
    assert restored.validation_rows == 10
    assert restored.target_statistics == fitted.target_statistics
    fitted_mean, fitted_variance = fitted.predict(validation)
    restored_mean, restored_variance = restored.predict(validation)
    assert torch.equal(fitted_mean, restored_mean)
    assert torch.equal(fitted_variance, restored_variance)
    assert restored.evaluate(validation) == fitted.evaluate(validation)


def test_load_rejects_missing_or_foreign_checkpoints(tmp_path):
    with pytest.raises(FileNotFoundError, match="Checkpoint not found"):
        HeteroscedasticModel.load(tmp_path / "missing.pt")

    foreign = tmp_path / "foreign.pt"
    torch.save({"format": "something-else", "version": 1}, foreign)
    with pytest.raises(ValueError, match="format"):
        HeteroscedasticModel.load(foreign)

    outdated = tmp_path / "outdated.pt"
    torch.save(
        {
            "format": "fi_energy.heteroscedastic_price_net",
            "version": 99,
        },
        outdated,
    )
    with pytest.raises(ValueError, match="version"):
        HeteroscedasticModel.load(outdated)
