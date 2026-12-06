"""
Forecast-vs-actual contract backtest on replayed development-year scenarios.

At contract start the household does not know the coming year's weather, wind,
load, or prices. Each development year is therefore replayed onto the holdout
calendar, the frozen price model predicts a delivery-hour path from that
scenario's fundamentals, and a household load profile is rebuilt from the same
scenario weather. Every offer is priced under every scenario, the scenario
bills are combined with the law of total variance, and the ranking at each
risk-aversion weight is scored against the bill the offer would really have
produced on the held-out year.

No realised holdout feature, wind value, temperature, or load enters a
forecast. Realised prices come from the holdout target column; realised loads
come from the published load-profile table. Both are used only for scoring.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime

import pyarrow as pa
import pyarrow.compute as pc

from fi_energy.contracts.costs.calculator.annual import annual_contract_cost
from fi_energy.contracts.costs.inputs import LOAD_KWH_COLUMN
from fi_energy.contracts.offers import RetailOffer
from fi_energy.datasets.alignment import TIMESTAMP_COLUMN
from fi_energy.evaluation.ranking import (
    CostForecast,
    RankingResult,
    ScenarioCost,
    combine_scenario_costs,
    ranking_across_lambdas,
)
from fi_energy.evaluation.scenarios import (
    ReplayScenario,
    common_timestamps,
)
from fi_energy.evaluation.selection import predicted_price_table
from fi_energy.profiles.load_profile import (
    LoadProfileSpec,
    build_load_profile_table,
)
from fi_energy.training.mlp.heteroscedastic.model import HeteroscedasticModel

__all__ = [
    "BacktestResult",
    "ProfileBacktest",
    "ScenarioSummary",
    "LIMITATIONS",
    "build_scenario_loads",
    "run_backtest",
    "select_hours",
]

LIMITATIONS: tuple[str, ...] = (
    (
        "The offer catalog is a single snapshot from its scrape date, not the "
        "set of offers actually available when the holdout year began. Prices, "
        "margins, and campaign terms may differ from what a household could "
        "have signed."
    ),
    (
        "The forecast replays whole development years onto the holdout "
        "calendar. Two scenarios cannot represent the full distribution of "
        "weather, wind, and load; the between-scenario spread is coarse, and "
        "the scenario paths are historical analogues rather than a "
        "probabilistic weather forecast."
    ),
    (
        "The price network forecasts the next hour only. A full-year path is "
        "assembled by driving it with replayed fundamentals, so it inherits "
        "the model's one-hour error process and its validation-estimated "
        "autocorrelation rather than a long-horizon price model."
    ),
    (
        "The predicted holdout price table written by final training consumes "
        "realised holdout fundamentals one hour ahead. It is an oracle path "
        "for diagnostics only and is not used to rank offers."
    ),
    (
        "Load profiles are synthetic shapes calibrated to annual kWh. A real "
        "household's hourly consumption, and therefore its spot or hybrid "
        "bill, will differ from every profile shown."
    ),
    (
        "The first and last hours of the holdout cannot be priced from both a "
        "scenario load and a delivery-hour price, so the backtest trims to the "
        "hours covered by every scenario and profile."
    ),
)


@dataclass(frozen=True, slots=True)
class ScenarioSummary:
    """One replayed development year and the hours it covered."""

    key: str
    label: str
    source_start_utc: datetime
    source_end_utc: datetime
    rows: int
    delivery_hours: int

    def to_dict(self) -> dict[str, object]:
        """Returns a JSON-serialisable record."""
        return {
            "key": self.key,
            "label": self.label,
            "source_start_utc": _iso(self.source_start_utc),
            "source_end_utc": _iso(self.source_end_utc),
            "rows": self.rows,
            "delivery_hours": self.delivery_hours,
        }


@dataclass(frozen=True, slots=True)
class ProfileBacktest:
    """Forecast and realised results for one household load profile."""

    profile_key: str
    profile_label: str
    annual_kwh: float
    hours: int
    forecasts: tuple[CostForecast, ...]
    realized: tuple[tuple[str, float], ...]
    rankings: tuple[RankingResult, ...]

    @property
    def realized_eur(self) -> dict[str, float]:
        """Returns the realised annual bill keyed by offer id."""
        return dict(self.realized)

    def to_dict(self) -> dict[str, object]:
        """Returns a JSON-serialisable record."""
        return {
            "profile": {
                "key": self.profile_key,
                "label": self.profile_label,
                "annual_kwh": self.annual_kwh,
            },
            "hours": self.hours,
            "forecasts": [forecast.to_dict() for forecast in self.forecasts],
            "realized_eur": dict(self.realized),
            "rankings": [ranking.to_dict() for ranking in self.rankings],
        }


@dataclass(frozen=True, slots=True)
class BacktestResult:
    """Every scenario, profile, and risk-aversion ranking in one result."""

    scenarios: tuple[ScenarioSummary, ...]
    profiles: tuple[ProfileBacktest, ...]
    hours: int
    first_delivery_utc: datetime
    last_delivery_utc: datetime
    error_autocorrelation: float

    def checks(self) -> dict[str, bool]:
        """Returns the invariants the backtest must satisfy."""
        return {
            "at_least_two_scenarios": len(self.scenarios) >= 2,
            "every_profile_ranked": all(
                profile.rankings for profile in self.profiles
            ),
            "every_offer_forecast": all(
                len(profile.forecasts)
                == len(profile.realized)
                for profile in self.profiles
            ),
            "hours_are_ascending": (
                self.first_delivery_utc < self.last_delivery_utc
            ),
            "costs_are_finite": all(
                math.isfinite(forecast.expected_eur)
                and math.isfinite(forecast.std_eur)
                for profile in self.profiles
                for forecast in profile.forecasts
            )
            and all(
                math.isfinite(value)
                for profile in self.profiles
                for _, value in profile.realized
            ),
            "autocorrelation_is_valid": (
                math.isfinite(self.error_autocorrelation)
                and 0.0 <= self.error_autocorrelation < 1.0
            ),
        }

    def to_dict(self) -> dict[str, object]:
        """Returns a JSON-serialisable record."""
        return {
            "scenarios": [
                scenario.to_dict() for scenario in self.scenarios
            ],
            "delivery": {
                "hours": self.hours,
                "first_utc": _iso(self.first_delivery_utc),
                "last_utc": _iso(self.last_delivery_utc),
            },
            "error_autocorrelation": self.error_autocorrelation,
            "profiles": [
                profile.to_dict() for profile in self.profiles
            ],
            "limitations": list(LIMITATIONS),
        }


def build_scenario_loads(
    scenario: ReplayScenario,
    profiles: Sequence[LoadProfileSpec],
    *,
    temperature_column: str = "helsinki_temperature_c",
) -> dict[str, pa.Table]:
    """
    Builds one load table per profile from the scenario's weather.

    The selected features always include temperature, so the replayed
    development weather drives space heating exactly as it would in a normal
    profile build. Heating is a six-hour trailing mean, so no future
    temperature is used.
    """
    if temperature_column not in scenario.table.column_names:
        raise ValueError(
            f"Scenario {scenario.key!r} has no {temperature_column!r} column; "
            "the replayed weather is required to build a load profile."
        )
    source = pa.table(
        {
            TIMESTAMP_COLUMN: scenario.table[TIMESTAMP_COLUMN],
            temperature_column: scenario.table[temperature_column],
        }
    )
    build = build_load_profile_table(
        source,
        tuple(profiles),
        temperature_column=temperature_column,
    )
    return {
        profile.key: pa.table(
            {
                TIMESTAMP_COLUMN: build.table[TIMESTAMP_COLUMN],
                LOAD_KWH_COLUMN: build.table[profile.column],
            }
        )
        for profile in profiles
    }


def select_hours(table: pa.Table, hours: Sequence[datetime]) -> pa.Table:
    """Returns the rows at ``hours``, sorted, and requires exact coverage."""
    ordered = tuple(sorted(hours))
    if not ordered:
        raise ValueError("At least one hour is required.")
    if len(set(ordered)) != len(ordered):
        raise ValueError("Hours must be unique.")
    values = pa.array(
        ordered, type=table.schema.field(TIMESTAMP_COLUMN).type
    )
    selected = table.filter(
        pc.is_in(table[TIMESTAMP_COLUMN], value_set=values)
    ).sort_by(TIMESTAMP_COLUMN)
    if selected.num_rows != len(ordered):
        raise ValueError(
            f"Expected {len(ordered):,} rows, found {selected.num_rows:,}."
        )
    if selected[TIMESTAMP_COLUMN].to_pylist() != list(ordered):
        raise ValueError("Selected timestamps do not match the target hours.")
    return selected


def run_backtest(
    model: HeteroscedasticModel,
    scenarios: Sequence[ReplayScenario],
    offers: Sequence[RetailOffer],
    profiles: Sequence[LoadProfileSpec],
    realized_prices: pa.Table,
    realized_loads: Mapping[str, pa.Table],
    risk_aversions: Sequence[float],
    *,
    error_autocorrelation: float,
) -> BacktestResult:
    """
    Prices every offer under every scenario and scores the rankings.

    ``realized_prices`` is a VAT-inclusive delivery-hour table with
    ``spot_price_c_kwh``; each value of ``realized_loads`` is a full
    ``timestamp_utc`` + ``hourly_kwh`` table keyed by profile key. All
    comparisons use the delivery hours covered by every scenario, every
    profile, and the realised paths.
    """
    if not scenarios:
        raise ValueError("At least one replay scenario is required.")
    if not offers:
        raise ValueError("At least one offer is required.")
    if not profiles:
        raise ValueError("At least one load profile is required.")
    missing = [profile.key for profile in profiles if profile.key not in realized_loads]
    if missing:
        raise ValueError(
            "Missing realised load profile(s): " + ", ".join(missing)
        )

    scenario_prices: list[pa.Table] = []
    scenario_loads: list[dict[str, pa.Table]] = []
    coverage: list[Sequence[pa.Table]] = []
    for scenario in scenarios:
        prices = predicted_price_table(model, scenario.table)
        loads = build_scenario_loads(scenario, profiles)
        scenario_prices.append(prices)
        scenario_loads.append(loads)
        coverage.append([prices, *loads.values()])

    hours = _intersection(
        [*coverage, [realized_prices, *realized_loads.values()]]
    )
    if not hours:
        raise ValueError("The scenario and realised paths share no hours.")

    scenarios_summary = [
        ScenarioSummary(
            key=scenario.key,
            label=scenario.label,
            source_start_utc=scenario.source_start_utc,
            source_end_utc=scenario.source_end_utc,
            rows=scenario.rows,
            delivery_hours=len(hours),
        )
        for scenario in scenarios
    ]

    profile_results = tuple(
        _profile_result(
            profile,
            offers,
            scenarios,
            scenario_loads,
            scenario_prices,
            hours,
            realized_prices,
            realized_loads[profile.key],
            risk_aversions,
            error_autocorrelation,
        )
        for profile in profiles
    )
    return BacktestResult(
        scenarios=tuple(scenarios_summary),
        profiles=profile_results,
        hours=len(hours),
        first_delivery_utc=hours[0],
        last_delivery_utc=hours[-1],
        error_autocorrelation=error_autocorrelation,
    )


def _profile_result(
    profile: LoadProfileSpec,
    offers: Sequence[RetailOffer],
    scenarios: Sequence[ReplayScenario],
    scenario_loads: Sequence[dict[str, pa.Table]],
    scenario_prices: Sequence[pa.Table],
    hours: Sequence[datetime],
    realized_prices: pa.Table,
    realized_load: pa.Table,
    risk_aversions: Sequence[float],
    error_autocorrelation: float,
) -> ProfileBacktest:
    costs_by_offer: dict[str, list[ScenarioCost]] = {
        offer.id: [] for offer in offers
    }
    for scenario, loads, prices in zip(
        scenarios, scenario_loads, scenario_prices, strict=True
    ):
        load = select_hours(loads[profile.key], hours)
        price = select_hours(prices, hours)
        for offer in offers:
            cost = annual_contract_cost(
                offer,
                load,
                price,
                error_autocorrelation=error_autocorrelation,
            )
            costs_by_offer[offer.id].append(
                ScenarioCost(
                    scenario=scenario.key,
                    expected_eur=cost.expected_eur,
                    std_eur=cost.std_eur,
                )
            )

    forecasts = tuple(
        combine_scenario_costs(offer.id, costs_by_offer[offer.id])
        for offer in offers
    )

    realized_price = select_hours(realized_prices, hours)
    realized_load_hours = select_hours(realized_load, hours)
    realized = tuple(
        (
            offer.id,
            annual_contract_cost(
                offer, realized_load_hours, realized_price
            ).expected_eur,
        )
        for offer in offers
    )
    rankings = ranking_across_lambdas(
        forecasts,
        dict(realized),
        risk_aversions,
    )
    return ProfileBacktest(
        profile_key=profile.key,
        profile_label=profile.label,
        annual_kwh=profile.annual_kwh,
        hours=len(hours),
        forecasts=forecasts,
        realized=realized,
        rankings=rankings,
    )


def _intersection(tables: Sequence[Sequence[pa.Table]]) -> tuple[datetime, ...]:
    groups: list[tuple[datetime, ...]] = []
    for group in tables:
        groups.append(common_timestamps(tuple(group)))
    if not groups:
        return ()
    common = set(groups[0])
    for group in groups[1:]:
        common &= set(group)
    return tuple(sorted(common))


def _iso(timestamp: datetime) -> str:
    return timestamp.isoformat().replace("+00:00", "Z")
