"""Validation-only uncertainty recalibration helpers.

The heteroscedastic network predicts a Gaussian mean and variance, but its
variance head can be systematically overconfident. These functions estimate
three post-hoc corrections from residuals that are already out of sample:

* a global variance multiplier, the mean squared standardised residual;
* a constant variance, the mean squared raw residual; and
* split-conformal quantiles of absolute standardised residuals.

Every statistic is a pure function of the supplied residuals, so the caller
controls which validation folds enter the fit. The evaluation script uses only
earlier validation folds for the current fold.
"""

from __future__ import annotations

import math
import statistics
from collections.abc import Sequence

__all__ = [
    "conformal_quantile",
    "constant_variance",
    "variance_scale",
]


def variance_scale(standardized_residuals: Sequence[float]) -> float:
    """
    Returns the Gaussian variance multiplier ``mean(z**2)``.

    A value above 1 means the raw predictive variance is too small and must be
    multiplied by that factor, which is the maximum-likelihood correction for
    a Gaussian with fixed mean and a shared variance scale.
    """
    values = _finite(standardized_residuals, "standardized_residuals")
    return statistics.fmean(value * value for value in values)


def constant_variance(residuals: Sequence[float]) -> float:
    """Returns the mean squared residual, a constant-variance baseline."""
    values = _finite(residuals, "residuals")
    return statistics.fmean(value * value for value in values)


def conformal_quantile(
    absolute_standardized_residuals: Sequence[float],
    level: float,
) -> float:
    """
    Returns the split-conformal quantile for a symmetric interval.

    ``level`` is the nominal coverage in ``(0, 1)``. The finite-sample
    correction uses the ``ceil((n + 1) * level)``-th smallest value, clamped
    to the largest observation. The result multiplies the raw predictive
    standard deviation, so ``mean ± q * std`` is the conformal interval.
    """
    values = _finite(
        absolute_standardized_residuals,
        "absolute_standardized_residuals",
    )
    if any(value < 0.0 for value in values):
        raise ValueError(
            "absolute_standardized_residuals must be non-negative."
        )
    if isinstance(level, bool) or not isinstance(level, (int, float)):
        raise TypeError("level must be a number.")
    coverage = float(level)
    if not 0.0 < coverage < 1.0:
        raise ValueError(
            f"level must lie strictly between 0 and 1, got {coverage}."
        )
    ordered = sorted(values)
    index = math.ceil((len(ordered) + 1) * coverage) - 1
    return ordered[min(max(index, 0), len(ordered) - 1)]


def _finite(values: Sequence[float], name: str) -> list[float]:
    if not isinstance(values, Sequence) or isinstance(values, (str, bytes)):
        raise TypeError(f"{name} must be a sequence of numbers.")
    result = []
    for value in values:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise TypeError(f"{name} must contain only numbers.")
        number = float(value)
        if not math.isfinite(number):
            raise ValueError(f"{name} must contain only finite values.")
        result.append(number)
    if not result:
        raise ValueError(f"{name} must contain at least one value.")
    return result
