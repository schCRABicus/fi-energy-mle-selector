"""Validated input models for a contract cost estimate."""

from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import datetime

import pyarrow as pa

from fi_energy.contracts.costs.uncertainty import require_autocorrelation
from fi_energy.contracts.costs.validation import (
    require_ascending,
    require_floating_column,
    require_table,
    require_timestamps,
    require_whole_utc_hours,
)
from fi_energy.datasets.alignment import TIMESTAMP_COLUMN

__all__ = [
    "LOAD_KWH_COLUMN",
    "SPOT_PRICE_COLUMN",
    "SPOT_PRICE_STD_COLUMN",
    "CostInputs",
    "LoadHour",
    "SpotPriceHour",
]

LOAD_KWH_COLUMN = "hourly_kwh"
SPOT_PRICE_COLUMN = "spot_price_c_kwh"
SPOT_PRICE_STD_COLUMN = "spot_price_std_c_kwh"


@dataclass(frozen=True, slots=True)
class LoadHour:
    """One hour of household consumption."""

    timestamp: datetime
    kwh: float

    def __post_init__(self) -> None:
        if self.kwh is None or isinstance(self.kwh, bool) or not isinstance(
            self.kwh, (int, float)
        ):
            raise TypeError(f"{LOAD_KWH_COLUMN} must be numeric.")
        kwh = float(self.kwh)
        if not math.isfinite(kwh):
            raise ValueError(
                f"{LOAD_KWH_COLUMN} must contain only finite values."
            )
        if kwh < 0.0:
            raise ValueError(
                f"{LOAD_KWH_COLUMN} must not contain negative values."
            )
        object.__setattr__(self, "kwh", kwh)


@dataclass(frozen=True, slots=True)
class SpotPriceHour:
    """One hour of spot-price mean and optional standard deviation."""

    timestamp: datetime
    mean_c_kwh: float
    std_c_kwh: float = 0.0

    def __post_init__(self) -> None:
        mean = self._finite(self.mean_c_kwh, SPOT_PRICE_COLUMN)
        std = self._finite(self.std_c_kwh, SPOT_PRICE_STD_COLUMN)
        if std < 0.0:
            raise ValueError(
                f"{SPOT_PRICE_STD_COLUMN} must contain finite "
                "non-negative values."
            )
        object.__setattr__(self, "mean_c_kwh", mean)
        object.__setattr__(self, "std_c_kwh", std)

    @staticmethod
    def _finite(value: float, column: str) -> float:
        if value is None or isinstance(value, bool) or not isinstance(
            value, (int, float)
        ):
            raise TypeError(f"{column} must be numeric.")
        number = float(value)
        if not math.isfinite(number):
            raise ValueError(
                f"{column} must contain only finite values."
            )
        return number


@dataclass(frozen=True, slots=True)
class CostInputs:
    """
    The aligned load and spot-price series for one cost estimate.

    ``spot_prices`` is optional because fixed offers do not depend on it. When
    supplied, it must contain exactly one row per load row with the same
    timestamps. Use :meth:`from_tables` to build validated inputs from the
    pyarrow tables produced by the data pipeline.

    ``error_autocorrelation`` is the hourly AR(1) coefficient of the
    standardised price errors (see :mod:`fi_energy.contracts.costs.uncertainty`).
    The default ``0`` treats every hour as independent, which understates the
    annual spread of a spot bill; estimate it from validation residuals.
    """

    load: tuple[LoadHour, ...]
    spot_prices: tuple[SpotPriceHour, ...] | None = None
    error_autocorrelation: float = 0.0

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "error_autocorrelation",
            require_autocorrelation(self.error_autocorrelation),
        )
        load = tuple(self.load)
        object.__setattr__(self, "load", load)
        if not load:
            raise ValueError("load must contain at least one row.")
        require_whole_utc_hours(
            [hour.timestamp for hour in load],
            "load",
        )
        require_ascending([hour.timestamp for hour in load], "load")

        if self.spot_prices is None:
            return
        spot_prices = tuple(self.spot_prices)
        object.__setattr__(self, "spot_prices", spot_prices)
        require_whole_utc_hours(
            [hour.timestamp for hour in spot_prices],
            "spot_prices",
        )
        require_ascending(
            [hour.timestamp for hour in spot_prices],
            "spot_prices",
        )
        if len(spot_prices) != len(load):
            raise ValueError(
                "spot_prices must have exactly one row per load row; "
                f"got {len(spot_prices):,} and {len(load):,}."
            )
        for index, (load_hour, price_hour) in enumerate(
            zip(load, spot_prices, strict=True)
        ):
            if load_hour.timestamp != price_hour.timestamp:
                raise ValueError(
                    "spot_prices timestamps must match load timestamps; "
                    f"row {index} is {price_hour.timestamp.isoformat()}, "
                    f"expected {load_hour.timestamp.isoformat()}."
                )

    @classmethod
    def from_tables(
        cls,
        load: pa.Table,
        spot_prices: pa.Table | None = None,
        *,
        error_autocorrelation: float = 0.0,
    ) -> CostInputs:
        """Builds inputs from the pipeline's pyarrow load/price tables."""
        return cls(
            load=_read_load(load),
            spot_prices=(
                None if spot_prices is None else _read_spot_prices(spot_prices)
            ),
            error_autocorrelation=error_autocorrelation,
        )

    def require_spot_prices(self) -> tuple[SpotPriceHour, ...]:
        """Returns the spot series or raises if the offer needs one."""
        if self.spot_prices is None:
            raise ValueError("This offer requires a spot_prices table.")
        return self.spot_prices


def _read_load(table: pa.Table) -> tuple[LoadHour, ...]:
    require_table(table, "load", {TIMESTAMP_COLUMN, LOAD_KWH_COLUMN})
    require_floating_column(table, LOAD_KWH_COLUMN, "load")
    timestamps = require_timestamps(table, "load")
    values = table[LOAD_KWH_COLUMN].to_pylist()
    if any(value is None for value in values):
        raise ValueError(f"{LOAD_KWH_COLUMN} must contain only finite values.")
    return tuple(
        LoadHour(timestamp, value)
        for timestamp, value in zip(timestamps, values, strict=True)
    )


def _read_spot_prices(table: pa.Table) -> tuple[SpotPriceHour, ...]:
    require_table(
        table,
        "spot_prices",
        {TIMESTAMP_COLUMN, SPOT_PRICE_COLUMN},
    )
    require_floating_column(table, SPOT_PRICE_COLUMN, "spot_prices")
    has_std = SPOT_PRICE_STD_COLUMN in table.column_names
    if has_std:
        require_floating_column(table, SPOT_PRICE_STD_COLUMN, "spot_prices")

    timestamps = require_timestamps(table, "spot_prices")
    means = table[SPOT_PRICE_COLUMN].to_pylist()
    stds = (
        table[SPOT_PRICE_STD_COLUMN].to_pylist()
        if has_std
        else [0.0] * len(means)
    )
    if any(mean is None for mean in means):
        raise ValueError(
            f"{SPOT_PRICE_COLUMN} must contain only finite values."
        )
    if any(std is None for std in stds):
        raise ValueError(
            f"{SPOT_PRICE_STD_COLUMN} must contain finite non-negative values."
        )
    return tuple(
        SpotPriceHour(timestamp, mean, std)
        for timestamp, mean, std in zip(
            timestamps, means, stds, strict=True
        )
    )
