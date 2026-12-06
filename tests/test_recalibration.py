from __future__ import annotations

import math

import pytest

from fi_energy.evaluation import (
    conformal_quantile,
    constant_variance,
    variance_scale,
)


def test_variance_scale_is_mean_squared_standardized_residual():
    assert variance_scale([1.0, -1.0, 2.0]) == pytest.approx(2.0)
    assert variance_scale([0.5]) == pytest.approx(0.25)


def test_constant_variance_is_mean_squared_residual():
    assert constant_variance([3.0, -4.0]) == pytest.approx(12.5)


def test_conformal_quantile_uses_finite_sample_correction():
    values = [1.0, 2.0, 3.0, 4.0, 5.0]

    # ceil((5 + 1) * 0.5) - 1 = 2 -> the third smallest value.
    assert conformal_quantile(values, 0.5) == pytest.approx(3.0)
    # The finite-sample correction asks for the sixth value, clamped to the
    # largest observation.
    assert conformal_quantile(values, 0.9) == pytest.approx(5.0)
    assert conformal_quantile(values, 0.95) == pytest.approx(5.0)


def test_conformal_quantile_does_not_depend_on_input_order():
    values = [5.0, 1.0, 3.0, 2.0, 4.0]

    assert conformal_quantile(values, 0.5) == pytest.approx(3.0)


@pytest.mark.parametrize("level", [0.0, 1.0, -0.1, 1.1])
def test_conformal_quantile_rejects_levels_outside_open_unit_interval(level):
    with pytest.raises(ValueError, match="strictly between"):
        conformal_quantile([1.0], level)


@pytest.mark.parametrize("values", [[], [math.nan], [math.inf]])
def test_recalibration_helpers_reject_empty_or_non_finite_inputs(values):
    with pytest.raises((TypeError, ValueError)):
        variance_scale(values)
    with pytest.raises((TypeError, ValueError)):
        constant_variance(values)
    with pytest.raises((TypeError, ValueError)):
        conformal_quantile(values, 0.5)


def test_conformal_quantile_rejects_negative_absolute_residuals():
    with pytest.raises(ValueError, match="non-negative"):
        conformal_quantile([-1.0], 0.5)


def test_recalibration_helpers_reject_booleans_and_strings():
    with pytest.raises(TypeError):
        variance_scale([True])
    with pytest.raises(TypeError):
        constant_variance("1.0")
    with pytest.raises(TypeError):
        conformal_quantile([1.0], True)
