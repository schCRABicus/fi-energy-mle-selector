from __future__ import annotations

from datetime import UTC, date, datetime, time, timedelta
from zoneinfo import ZoneInfo

import pyarrow as pa
import pytest

from fi_energy.evaluation.diagnostics import (
    calibration_curve,
    select_contrast_weeks,
    week_rows,
)

TIMESTAMP = pa.timestamp("us", tz="UTC")
FLOAT = pa.float64()
LOCAL = ZoneInfo("Europe/Helsinki")


def test_calibration_curve_counts_gaussian_interval_coverage():
    points = calibration_curve(
        [0.0, 0.0, 0.0, 0.0],
        [1.0, 1.0, 1.0, 1.0],
        [-0.5, 0.5, 1.5, 3.0],
        levels=(0.5, 0.9),
    )

    assert [point.nominal for point in points] == [0.5, 0.9]
    assert [point.covered for point in points] == [2, 3]
    assert [point.empirical for point in points] == pytest.approx([0.5, 0.75])
    assert points[0].z == pytest.approx(0.6744897501960817)
    assert points[0].rows == 4
    assert points[0].to_dict()["rows"] == 4


def test_calibration_curve_rejects_bad_inputs():
    with pytest.raises(ValueError, match="equal length"):
        calibration_curve([0.0], [1.0, 1.0], [0.0])
    with pytest.raises(ValueError, match="strictly positive"):
        calibration_curve([0.0], [0.0], [0.0])
    with pytest.raises(ValueError, match="between 0 and 1"):
        calibration_curve([0.0], [1.0], [0.0], levels=(0.0,))
    with pytest.raises(ValueError, match="ascending"):
        calibration_curve([0.0], [1.0], [0.0], levels=(0.9, 0.5))


def _local_week_table(
    blocks: list[tuple[date, float, float]],
) -> pa.Table:
    rows: list[tuple[datetime, float, float]] = []
    for start, temperature, wind in blocks:
        for offset in range(7):
            day = start + timedelta(days=offset)
            for hour in range(24):
                timestamp = datetime.combine(
                    day, time(hour), tzinfo=LOCAL
                ).astimezone(UTC)
                rows.append((timestamp, temperature, wind))
    rows.sort()
    return pa.table(
        {
            "timestamp_utc": pa.array(
                [row[0] for row in rows], type=TIMESTAMP
            ),
            "helsinki_temperature_c": pa.array(
                [row[1] for row in rows], type=FLOAT
            ),
            "wind_mw": pa.array([row[2] for row in rows], type=FLOAT),
        }
    )


def test_select_contrast_weeks_picks_cold_calm_and_warm_windy_weeks():
    table = _local_week_table(
        [
            (date(2026, 1, 5), -5.0, 3000.0),
            (date(2026, 1, 12), -15.0, 1000.0),
            (date(2026, 1, 19), -10.0, 2000.0),
            (date(2026, 7, 6), 18.0, 500.0),
            (date(2026, 7, 13), 20.0, 3000.0),
            (date(2026, 7, 20), 17.0, 1000.0),
        ]
    )

    winter, summer = select_contrast_weeks(table)

    assert winter.start_date == date(2026, 1, 12)
    assert winter.end_date == date(2026, 1, 18)
    assert winter.rows == 168
    assert winter.mean_temperature_c == pytest.approx(-15.0)
    assert winter.start_utc == datetime(2026, 1, 11, 22, tzinfo=UTC)
    assert summer.start_date == date(2026, 7, 13)
    assert summer.end_date == date(2026, 7, 19)
    assert summer.mean_wind_mw == pytest.approx(3000.0)


def test_select_contrast_weeks_requires_both_seasons():
    table = _local_week_table([(date(2026, 1, 5), -5.0, 3000.0)])

    with pytest.raises(ValueError, match="summer"):
        select_contrast_weeks(table)
    with pytest.raises(ValueError, match="wind_mw"):
        select_contrast_weeks(
            table.select(["timestamp_utc", "helsinki_temperature_c"])
        )


def test_week_rows_filters_the_selected_week():
    table = _local_week_table(
        [
            (date(2026, 1, 12), -15.0, 1000.0),
            (date(2026, 1, 19), -10.0, 2000.0),
            (date(2026, 7, 13), 20.0, 3000.0),
        ]
    )
    winter, _ = select_contrast_weeks(table)

    selected = week_rows(table, winter)

    assert selected.num_rows == winter.rows
    assert selected["timestamp_utc"].to_pylist()[0] == winter.start_utc
    assert set(selected["wind_mw"].to_pylist()) == {1000.0}

    with pytest.raises(ValueError, match="Expected"):
        week_rows(table.slice(0, 100), winter)
