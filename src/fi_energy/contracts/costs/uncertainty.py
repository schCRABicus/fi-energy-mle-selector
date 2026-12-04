"""Variance of summed hourly price errors that are correlated in time.

Hourly price errors are not independent: a cold, windless week is mispriced
in every hour of it. The calculators therefore model the standardised error
``z_t = (p_t - mu_t) / sigma_t`` as an AR(1) process whose correlation decays
as ``rho ** |t_i - t_j|`` in hours. ``rho = 0`` recovers the independent sum.
Estimate ``rho`` from validation-fold residuals with
:func:`estimate_error_autocorrelation`.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from datetime import datetime, timedelta

__all__ = [
    "correlated_variance",
    "estimate_error_autocorrelation",
    "require_autocorrelation",
]

_ONE_HOUR = timedelta(hours=1)
_MAX_AUTOCORRELATION = 0.999


def require_autocorrelation(value: float) -> float:
    """Returns ``value`` as a float in ``[0, 1)``."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError("error_autocorrelation must be a number.")
    rho = float(value)
    if not math.isfinite(rho) or not 0.0 <= rho < 1.0:
        raise ValueError(
            f"error_autocorrelation must be in [0, 1), got {value!r}."
        )
    return rho


def correlated_variance(
    weights: Sequence[float],
    timestamps: Sequence[datetime],
    autocorrelation: float,
) -> float:
    """
    Returns ``Var(sum(w_t * z_t))`` for unit-variance AR(1) errors ``z_t``.

    ``timestamps`` must be ascending; gaps between rows decay the correlation
    by the number of hours skipped. The sum runs in one pass using
    ``b_j = rho**(t_j - t_{j-1}) * (b_{j-1} + w_{j-1})``.
    """
    rho = require_autocorrelation(autocorrelation)
    total = math.fsum(weight * weight for weight in weights)
    if rho == 0.0 or len(weights) < 2:
        return total
    carry = 0.0
    cross: list[float] = []
    for index in range(1, len(weights)):
        lag = (timestamps[index] - timestamps[index - 1]) / _ONE_HOUR
        carry = rho**lag * (carry + weights[index - 1])
        cross.append(weights[index] * carry)
    return max(0.0, total + 2.0 * math.fsum(cross))


def estimate_error_autocorrelation(
    standardized_residuals: Sequence[float],
    timestamps: Sequence[datetime],
) -> float:
    """
    Returns the lag-one-hour correlation of standardised residuals.

    Pass ``(actual - mean) / std`` for validation rows, in timestamp order.
    Only pairs exactly one hour apart contribute. The result is clipped to
    ``[0, 0.999]`` so it can be passed straight to the cost calculators.

    Raises:
        ValueError: If the inputs differ in length or no adjacent pair exists.
    """
    if len(standardized_residuals) != len(timestamps):
        raise ValueError("residuals and timestamps must have the same length.")
    pairs = [
        (standardized_residuals[index - 1], standardized_residuals[index])
        for index in range(1, len(timestamps))
        if timestamps[index] - timestamps[index - 1] == _ONE_HOUR
    ]
    if not pairs:
        raise ValueError("At least one pair of adjacent hours is required.")
    lead_mean = math.fsum(first for first, _ in pairs) / len(pairs)
    lag_mean = math.fsum(second for _, second in pairs) / len(pairs)
    covariance = math.fsum(
        (first - lead_mean) * (second - lag_mean) for first, second in pairs
    )
    lead_var = math.fsum((first - lead_mean) ** 2 for first, _ in pairs)
    lag_var = math.fsum((second - lag_mean) ** 2 for _, second in pairs)
    if lead_var == 0.0 or lag_var == 0.0:
        return 0.0
    rho = covariance / math.sqrt(lead_var * lag_var)
    return min(max(rho, 0.0), _MAX_AUTOCORRELATION)
