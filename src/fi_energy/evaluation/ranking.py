"""
Risk-aware ranking of retail offers and its comparison with realised cost.

A forecast of an annual bill is itself uncertain. Each offer's expected cost is
combined across scenarios with the law of total variance: the spread comes
partly from within-scenario price uncertainty and partly from the spread of
scenario means. A risk-averse household then ranks offers by
``E[cost] + risk_aversion * SD[cost]``, and the recommendation is compared with
the bill it would actually have produced on the held-out year.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

__all__ = [
    "CostForecast",
    "RankedOffer",
    "RankingResult",
    "ScenarioCost",
    "combine_scenario_costs",
    "evaluate_ranking",
    "rank_forecasts",
    "ranking_across_lambdas",
    "risk_score",
    "spearman_rank_correlation",
]


@dataclass(frozen=True, slots=True)
class ScenarioCost:
    """One offer's annual cost under one replayed scenario."""

    scenario: str
    expected_eur: float
    std_eur: float

    def __post_init__(self) -> None:
        if not self.scenario.strip():
            raise ValueError("A scenario cost needs a scenario key.")
        _require_finite(self.expected_eur, "expected_eur", self.scenario)
        _require_finite(self.std_eur, "std_eur", self.scenario)
        if self.std_eur < 0.0:
            raise ValueError(
                f"Scenario {self.scenario!r} has a negative standard deviation."
            )


@dataclass(frozen=True, slots=True)
class CostForecast:
    """An offer's annual cost combined across scenarios."""

    offer_id: str
    expected_eur: float
    std_eur: float
    scenarios: tuple[ScenarioCost, ...]

    def __post_init__(self) -> None:
        if not self.offer_id.strip():
            raise ValueError("A forecast needs an offer id.")
        _require_finite(self.expected_eur, "expected_eur", self.offer_id)
        _require_finite(self.std_eur, "std_eur", self.offer_id)
        if self.expected_eur < 0.0:
            raise ValueError(
                f"Offer {self.offer_id!r} has a negative expected cost."
            )
        if self.std_eur < 0.0:
            raise ValueError(
                f"Offer {self.offer_id!r} has a negative standard deviation."
            )
        if len({cost.scenario for cost in self.scenarios}) != len(self.scenarios):
            raise ValueError(
                f"Offer {self.offer_id!r} repeats a scenario key."
            )

    @property
    def scenario_count(self) -> int:
        """Returns how many scenarios were combined."""
        return len(self.scenarios)

    def to_dict(self) -> dict[str, object]:
        """Returns a JSON-serialisable record."""
        return {
            "offer_id": self.offer_id,
            "expected_eur": self.expected_eur,
            "std_eur": self.std_eur,
            "scenarios": [
                {
                    "scenario": cost.scenario,
                    "expected_eur": cost.expected_eur,
                    "std_eur": cost.std_eur,
                }
                for cost in self.scenarios
            ],
        }


@dataclass(frozen=True, slots=True)
class RankedOffer:
    """One offer's forecast, risk score, and realised outcome."""

    offer_id: str
    expected_eur: float
    std_eur: float
    risk_score: float
    realized_eur: float
    forecast_rank: int
    realized_rank: int

    def to_dict(self) -> dict[str, object]:
        """Returns a JSON-serialisable record."""
        return {
            "offer_id": self.offer_id,
            "expected_eur": self.expected_eur,
            "std_eur": self.std_eur,
            "risk_score": self.risk_score,
            "realized_eur": self.realized_eur,
            "forecast_rank": self.forecast_rank,
            "realized_rank": self.realized_rank,
        }


@dataclass(frozen=True, slots=True)
class RankingResult:
    """A full ranking at one risk-aversion weight."""

    risk_aversion: float
    ranked: tuple[RankedOffer, ...]
    spearman: float

    def __post_init__(self) -> None:
        if not math.isfinite(self.risk_aversion) or self.risk_aversion < 0.0:
            raise ValueError("risk_aversion must be finite and non-negative.")
        if not self.ranked:
            raise ValueError("A ranking needs at least one offer.")
        if not math.isfinite(self.spearman) or not -1.0 <= self.spearman <= 1.0:
            raise ValueError("spearman must be in [-1, 1].")

    @property
    def recommended(self) -> RankedOffer:
        """Returns the offer the risk score recommends."""
        return self.ranked[0]

    @property
    def best_realized(self) -> RankedOffer:
        """Returns the offer with the lowest realised bill."""
        return min(self.ranked, key=lambda offer: offer.realized_eur)

    @property
    def regret_eur(self) -> float:
        """Returns how much more the recommendation cost than the best offer."""
        return self.recommended.realized_eur - self.best_realized.realized_eur

    def to_dict(self) -> dict[str, object]:
        """Returns a JSON-serialisable record."""
        recommendation = self.recommended
        best = self.best_realized
        return {
            "risk_aversion": self.risk_aversion,
            "recommended_offer_id": recommendation.offer_id,
            "recommended_expected_eur": recommendation.expected_eur,
            "recommended_std_eur": recommendation.std_eur,
            "recommended_realized_eur": recommendation.realized_eur,
            "best_realized_offer_id": best.offer_id,
            "best_realized_eur": best.realized_eur,
            "regret_eur": self.regret_eur,
            "spearman_rank_correlation": self.spearman,
            "offers": [offer.to_dict() for offer in self.ranked],
        }


def combine_scenario_costs(
    offer_id: str,
    costs: Sequence[ScenarioCost],
) -> CostForecast:
    """
    Combines scenario bills with the law of total variance.

    ``E = mean(E_s)``, ``Var = mean(Var_s) + mean((E_s - E)^2)``, and
    ``SD = sqrt(Var)``. The second term widens the forecast when scenarios
    disagree about the expected bill, not only when each scenario is uncertain.
    """
    if not costs:
        raise ValueError("At least one scenario cost is required.")
    expected = math.fsum(cost.expected_eur for cost in costs) / len(costs)
    within = math.fsum(cost.std_eur**2 for cost in costs) / len(costs)
    between = (
        math.fsum((cost.expected_eur - expected) ** 2 for cost in costs)
        / len(costs)
    )
    return CostForecast(
        offer_id=offer_id,
        expected_eur=expected,
        std_eur=math.sqrt(within + between),
        scenarios=tuple(costs),
    )


def risk_score(forecast: CostForecast, risk_aversion: float) -> float:
    """Returns ``E[cost] + risk_aversion * SD[cost]`` for one offer."""
    if not math.isfinite(risk_aversion) or risk_aversion < 0.0:
        raise ValueError("risk_aversion must be finite and non-negative.")
    return forecast.expected_eur + risk_aversion * forecast.std_eur


def rank_forecasts(
    forecasts: Sequence[CostForecast],
    risk_aversion: float,
) -> tuple[str, ...]:
    """Returns offer ids ordered by increasing risk score."""
    if not forecasts:
        raise ValueError("At least one forecast is required.")
    ids = [forecast.offer_id for forecast in forecasts]
    if len(set(ids)) != len(ids):
        raise ValueError("Forecast offer ids must be unique.")
    ordered = sorted(
        forecasts,
        key=lambda forecast: (
            risk_score(forecast, risk_aversion),
            forecast.expected_eur,
            forecast.offer_id,
        ),
    )
    return tuple(forecast.offer_id for forecast in ordered)


def evaluate_ranking(
    forecasts: Sequence[CostForecast],
    realized_eur: Mapping[str, float],
    risk_aversion: float,
) -> RankingResult:
    """
    Ranks offers at ``risk_aversion`` and compares them with realised bills.

    ``realized_eur`` maps every forecast offer id to the bill it would have
    produced on the realised price path. The result includes the recommended
    offer, the best realised offer, the regret, and the Spearman correlation
    between forecast and realised orderings (ties averaged).
    """
    by_id = {forecast.offer_id: forecast for forecast in forecasts}
    if set(by_id) != set(realized_eur):
        missing = sorted(set(by_id) - set(realized_eur))
        extra = sorted(set(realized_eur) - set(by_id))
        raise ValueError(
            "Forecast and realised offers differ."
            + (f" Missing realised: {missing}." if missing else "")
            + (f" Unknown realised: {extra}." if extra else "")
        )
    for offer_id, value in realized_eur.items():
        _require_finite(value, "realized_eur", offer_id)
        if value < 0.0:
            raise ValueError(
                f"Offer {offer_id!r} has a negative realised cost."
            )

    forecast_order = rank_forecasts(forecasts, risk_aversion)
    forecast_rank = {
        offer_id: index + 1 for index, offer_id in enumerate(forecast_order)
    }
    realized_rank = _average_ranks(realized_eur)

    ranked = tuple(
        RankedOffer(
            offer_id=offer_id,
            expected_eur=by_id[offer_id].expected_eur,
            std_eur=by_id[offer_id].std_eur,
            risk_score=risk_score(by_id[offer_id], risk_aversion),
            realized_eur=realized_eur[offer_id],
            forecast_rank=forecast_rank[offer_id],
            realized_rank=realized_rank[offer_id],
        )
        for offer_id in forecast_order
    )
    return RankingResult(
        risk_aversion=risk_aversion,
        ranked=ranked,
        spearman=_rank_correlation(forecast_rank, realized_rank),
    )


def ranking_across_lambdas(
    forecasts: Sequence[CostForecast],
    realized_eur: Mapping[str, float],
    risk_aversions: Sequence[float],
) -> tuple[RankingResult, ...]:
    """Evaluates the same offers at each risk-aversion weight."""
    if not risk_aversions:
        raise ValueError("At least one risk-aversion weight is required.")
    return tuple(
        evaluate_ranking(forecasts, realized_eur, risk_aversion)
        for risk_aversion in risk_aversions
    )


def spearman_rank_correlation(
    forecast_order: Sequence[str],
    realized_order: Sequence[str],
) -> float:
    """
    Returns Spearman's rho between two complete orderings of the same ids.

    Each ordering contributes its positions as ranks. Use
    :func:`_average_ranks` first when the underlying values contain ties.
    """
    first = tuple(forecast_order)
    second = tuple(realized_order)
    if len(first) != len(second) or set(first) != set(second):
        raise ValueError("Both orderings must cover the same unique ids.")
    if len(first) < 2:
        return 1.0
    return _rank_correlation(
        {offer_id: index for index, offer_id in enumerate(first)},
        {offer_id: index for index, offer_id in enumerate(second)},
    )


def _rank_correlation(
    first_ranks: Mapping[str, float],
    second_ranks: Mapping[str, float],
) -> float:
    """Returns the Pearson correlation of two complete rank maps."""
    if set(first_ranks) != set(second_ranks):
        raise ValueError("Both rank maps must cover the same unique ids.")
    if len(first_ranks) < 2:
        return 1.0
    mean_first = math.fsum(first_ranks.values()) / len(first_ranks)
    mean_second = math.fsum(second_ranks.values()) / len(second_ranks)
    covariance = math.fsum(
        (first_ranks[offer_id] - mean_first)
        * (second_ranks[offer_id] - mean_second)
        for offer_id in first_ranks
    )
    variance_first = math.fsum(
        (rank - mean_first) ** 2 for rank in first_ranks.values()
    )
    variance_second = math.fsum(
        (rank - mean_second) ** 2 for rank in second_ranks.values()
    )
    if variance_first == 0.0 or variance_second == 0.0:
        return 0.0
    rho = covariance / math.sqrt(variance_first * variance_second)
    return min(max(rho, -1.0), 1.0)


def _average_ranks(values: Mapping[str, float]) -> dict[str, float]:
    """Returns ascending 1-based ranks, averaging ties."""
    ordered = sorted(values.items(), key=lambda row: (row[1], row[0]))
    ranks: dict[str, float] = {}
    index = 0
    while index < len(ordered):
        end = index + 1
        while (
            end < len(ordered)
            and ordered[end][1] == ordered[index][1]
        ):
            end += 1
        average = (index + 1 + end) / 2.0
        for position in range(index, end):
            ranks[ordered[position][0]] = average
        index = end
    return ranks


def _require_finite(value: float, name: str, owner: str) -> None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} for {owner!r} must be a number.")
    if not math.isfinite(float(value)):
        raise ValueError(f"{name} for {owner!r} must be finite.")
