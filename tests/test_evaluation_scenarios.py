from __future__ import annotations

from datetime import UTC, datetime

import pyarrow as pa
import pytest

from fi_energy.evaluation.backtest import select_hours
from fi_energy.evaluation.scenarios import (
    build_replay_scenarios,
    common_timestamps,
    recompute_calendar_features,
    replay_calendar_window,
    shift_to_delivery,
)

TIMESTAMP = pa.timestamp("us", tz="UTC")
FLOAT = pa.float64()


def moment(year: int, month: int, day: int, hour: int = 0) -> datetime:
    return datetime(year, month, day, hour, tzinfo=UTC)


def make_source(rows: list[tuple[datetime, float]]) -> pa.Table:
    return pa.table(
        {
            "timestamp_utc": pa.array([row[0] for row in rows], type=TIMESTAMP),
            "wind_mw": pa.array([row[1] for row in rows], type=FLOAT),
            "sin_month": pa.array([42.0] * len(rows), type=FLOAT),
        }
    )


def test_replay_maps_by_local_calendar_position_not_utc_hour():
    source = make_source(
        [
            (moment(2024, 1, 15, 10), 1.0),  # local 12:00 EET
            (moment(2024, 1, 15, 11), 2.0),  # local 13:00 EET
        ]
    )

    replayed = replay_calendar_window(
        source,
        [moment(2026, 1, 15, 10)],
        ("wind_mw", "sin_month"),
    )

    assert replayed["timestamp_utc"].to_pylist() == [moment(2026, 1, 15, 10)]
    assert replayed["wind_mw"].to_pylist() == [1.0]
    # Replay copies the source calendar; recompute is a separate step.
    assert replayed["sin_month"].to_pylist() == [42.0]


def test_replay_requires_the_same_utc_offset_for_a_match():
    source = make_source([(moment(2024, 7, 15, 9), 1.0)])  # local 12:00 EEST

    replayed = replay_calendar_window(
        source,
        [moment(2026, 7, 15, 10)],
        ("wind_mw",),
    )

    assert replayed.num_rows == 0


def test_recompute_replaces_calendar_features_with_the_target_month():
    source = make_source(
        [
            (moment(2024, 4, 1, 0), 3.0),  # local 03:00 EEST
            (moment(2024, 1, 1, 0), 4.0),  # local 02:00 EET
        ]
    )
    target = [moment(2026, 4, 1, 0)]

    replayed = replay_calendar_window(source, target, ("wind_mw", "sin_month"))
    recomputed = recompute_calendar_features(replayed, ("wind_mw", "sin_month"))

    assert recomputed["wind_mw"].to_pylist() == [3.0]
    # April is at sin(pi/2) = 1 on the month circle; the source sentinel is gone.
    assert recomputed["sin_month"].to_pylist() == pytest.approx([1.0])


def test_common_timestamps_keeps_only_shared_hours():
    first = pa.table(
        {
            "timestamp_utc": pa.array(
                [moment(2026, 1, 1, 0), moment(2026, 1, 1, 1)], type=TIMESTAMP
            )
        }
    )
    second = pa.table(
        {
            "timestamp_utc": pa.array(
                [moment(2026, 1, 1, 1), moment(2026, 1, 1, 2)], type=TIMESTAMP
            )
        }
    )

    assert common_timestamps([first, second]) == (moment(2026, 1, 1, 1),)
    with pytest.raises(ValueError, match="At least one table"):
        common_timestamps([])


def test_shift_to_delivery_moves_timestamps_forward_one_hour():
    table = pa.table(
        {
            "timestamp_utc": pa.array(
                [moment(2026, 1, 1, 0), moment(2026, 1, 1, 1)], type=TIMESTAMP
            ),
            "value": pa.array([1.0, 2.0], type=FLOAT),
        }
    )

    shifted = shift_to_delivery(table)

    assert shifted["timestamp_utc"].to_pylist() == [
        moment(2026, 1, 1, 1),
        moment(2026, 1, 1, 2),
    ]
    assert shifted["value"].to_pylist() == [1.0, 2.0]


def test_build_replay_scenarios_splits_the_development_window():
    development = make_source(
        [
            (moment(2024, 1, 1, 0), 1.0),
            (moment(2024, 4, 1, 0), 2.0),
            (moment(2025, 1, 1, 0), 3.0),
            (moment(2025, 4, 1, 0), 4.0),
        ]
    )

    scenarios = build_replay_scenarios(
        development,
        [moment(2026, 1, 1, 0), moment(2026, 4, 1, 0)],
        ("wind_mw", "sin_month"),
        development_start_utc=moment(2023, 12, 1),
        development_end_utc=moment(2025, 12, 1),
        block_months=12,
    )

    assert [scenario.key for scenario in scenarios] == [
        "development_year_1",
        "development_year_2",
    ]
    assert [scenario.rows for scenario in scenarios] == [2, 2]
    assert scenarios[0].table["wind_mw"].to_pylist() == [1.0, 2.0]
    assert scenarios[1].table["wind_mw"].to_pylist() == [3.0, 4.0]
    assert all(
        -1.0 <= value <= 1.0
        for scenario in scenarios
        for value in scenario.table["sin_month"].to_pylist()
    )
    assert scenarios[0].source_start_utc == moment(2023, 12, 1)
    assert scenarios[1].source_end_utc == moment(2025, 12, 1)


def test_select_hours_requires_exact_coverage():
    table = pa.table(
        {
            "timestamp_utc": pa.array(
                [moment(2026, 1, 1, hour) for hour in (0, 1, 2)],
                type=TIMESTAMP,
            ),
            "value": pa.array([0.0, 1.0, 2.0], type=FLOAT),
        }
    )

    selected = select_hours(table, [moment(2026, 1, 1, 2), moment(2026, 1, 1, 0)])

    assert selected["timestamp_utc"].to_pylist() == [
        moment(2026, 1, 1, 0),
        moment(2026, 1, 1, 2),
    ]
    with pytest.raises(ValueError, match="Expected 2"):
        select_hours(table, [moment(2026, 1, 1, 0), moment(2026, 1, 1, 5)])
