from __future__ import annotations

import math

import pytest

from fi_energy.evaluation.ranking import (
    CostForecast,
    ScenarioCost,
    combine_scenario_costs,
    evaluate_ranking,
    rank_forecasts,
    ranking_across_lambdas,
    risk_score,
    spearman_rank_correlation,
)


def forecast(
    offer_id: str,
    *expected: float,
    std: float = 10.0,
) -> CostForecast:
    costs = tuple(
        ScenarioCost(scenario=f"scenario_{index}", expected_eur=value, std_eur=std)
        for index, value in enumerate(expected)
    )
    return combine_scenario_costs(offer_id, costs)


def test_combine_scenario_costs_adds_within_and_between_variance():
    combined = forecast("a", 100.0, 120.0, std=15.0)

    within = (15.0**2 + 15.0**2) / 2
    between = ((100.0 - 110.0) ** 2 + (120.0 - 110.0) ** 2) / 2
    assert combined.offer_id == "a"
    assert combined.expected_eur == pytest.approx(110.0)
    assert combined.std_eur == pytest.approx(math.sqrt(within + between))
    assert combined.scenario_count == 2


def test_combine_scenario_costs_requires_at_least_one_scenario():
    with pytest.raises(ValueError, match="At least one"):
        combine_scenario_costs("a", [])


def test_risk_score_interpolates_between_expectation_and_spread():
    option = forecast("a", 100.0, std=20.0)

    assert risk_score(option, 0.0) == pytest.approx(100.0)
    assert risk_score(option, 1.645) == pytest.approx(100.0 + 1.645 * 20.0)
    with pytest.raises(ValueError, match="non-negative"):
        risk_score(option, -1.0)


def test_rank_forecasts_orders_by_risk_score():
    cheap_volatile = forecast("volatile", 90.0, std=40.0)
    expensive_stable = forecast("stable", 120.0, std=0.0)

    assert rank_forecasts(
        [cheap_volatile, expensive_stable], 0.0
    ) == ("volatile", "stable")
    assert rank_forecasts(
        [cheap_volatile, expensive_stable], 1.645
    ) == ("stable", "volatile")


def test_evaluate_ranking_reports_regret_and_realized_ranks():
    stable = forecast("stable", 120.0, std=0.0)
    volatile = forecast("volatile", 90.0, std=40.0)
    realized = {"stable": 150.0, "volatile": 200.0}

    result = evaluate_ranking([stable, volatile], realized, 0.0)

    assert result.recommended.offer_id == "volatile"
    assert result.best_realized.offer_id == "stable"
    assert result.regret_eur == pytest.approx(50.0)
    assert result.recommended.forecast_rank == 1
    assert result.best_realized.realized_rank == 1
    assert result.spearman == pytest.approx(-1.0)


def test_evaluate_ranking_averages_ties_in_the_realized_ranking():
    first = forecast("first", 100.0, std=1.0)
    second = forecast("second", 110.0, std=1.0)
    realized = {"first": 100.0, "second": 100.0}

    result = evaluate_ranking([first, second], realized, 0.0)

    assert [offer.realized_rank for offer in result.ranked] == [1.5, 1.5]
    assert result.spearman == pytest.approx(0.0)


def test_spearman_is_one_for_identical_and_minus_one_for_reversed():
    assert spearman_rank_correlation(
        ("a", "b", "c"), ("a", "b", "c")
    ) == pytest.approx(1.0)
    assert spearman_rank_correlation(
        ("a", "b", "c"), ("c", "b", "a")
    ) == pytest.approx(-1.0)


def test_evaluate_ranking_rejects_mismatched_offer_sets():
    option = forecast("a", 100.0)

    with pytest.raises(ValueError, match="Missing realised"):
        evaluate_ranking([option], {}, 0.0)
    with pytest.raises(ValueError, match="Unknown realised"):
        evaluate_ranking([option], {"a": 1.0, "b": 2.0}, 0.0)


def test_ranking_across_lambdas_returns_one_ranking_per_weight():
    a = forecast("a", 90.0, std=40.0)
    b = forecast("b", 120.0, std=0.0)

    results = ranking_across_lambdas([a, b], {"a": 100.0, "b": 110.0}, (0.0, 1.0))

    assert [result.risk_aversion for result in results] == [0.0, 1.0]
    assert [result.recommended.offer_id for result in results] == ["a", "b"]
