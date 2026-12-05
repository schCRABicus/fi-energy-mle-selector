#!/usr/bin/env python3
"""Plot predicted price uncertainty in two contrasting holdout weeks.

The selected weeks are the coldest low-wind winter week and the windiest warm
summer week in the holdout. The band is ``mean ± 1.96 σ`` from the final
heteroscedastic model. This is an oracle diagnostic: the next-hour model is
driven by realised holdout fundamentals, so the path is not an ex-ante
forecast and is not the path used to rank contracts.
"""

from __future__ import annotations

import argparse
import math
from datetime import UTC, datetime, timedelta
from pathlib import Path
from statistics import NormalDist
from typing import Any
from zoneinfo import ZoneInfo

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import pyarrow as pa
import pyarrow.parquet as pq
from matplotlib.axes import Axes

from fi_energy.datasets.alignment import TIMESTAMP_COLUMN
from fi_energy.evaluation.diagnostics import (
    WeekWindow,
    select_contrast_weeks,
    week_rows,
)
from fi_energy.evaluation.scenarios import LOCAL_TIMEZONE
from fi_energy.training import DEFAULT_SPLIT

from _cli import ROOT, display, iso, write_json
from _plotting import (
    BLUE,
    INK_SECONDARY,
    MUTED,
    ORANGE,
    apply_style,
    save_figure,
    style_axes,
)

_DEFAULT_INPUT = ROOT / "data" / "3y" / "dataset" / "hourly_dataset.parquet"
_DEFAULT_PREDICTED = ROOT / "data" / "3y" / "models" / "holdout_spot_prices.parquet"
_DEFAULT_REALIZED = ROOT / "data" / "3y" / "models" / "holdout_realized_prices.parquet"
_DEFAULT_OUTPUT = ROOT / "reports" / "figures" / "forecast_uncertainty_weeks.png"
_DEFAULT_JSON = ROOT / "reports" / "forecast_uncertainty_weeks.json"
_Z95 = NormalDist().inv_cdf(0.975)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Plot predicted price with 95% bands for a freezing, low-wind "
            "winter week and a windy summer week in the holdout."
        )
    )
    parser.add_argument("--input", type=Path, default=_DEFAULT_INPUT)
    parser.add_argument("--predicted", type=Path, default=_DEFAULT_PREDICTED)
    parser.add_argument("--realized", type=Path, default=_DEFAULT_REALIZED)
    parser.add_argument("--output", type=Path, default=_DEFAULT_OUTPUT)
    parser.add_argument("--json", type=Path, default=_DEFAULT_JSON)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    input_path = args.input.expanduser().resolve()
    predicted_path = args.predicted.expanduser().resolve()
    realized_path = args.realized.expanduser().resolve()
    output_path = args.output.expanduser().resolve()
    json_path = args.json.expanduser().resolve()
    for path in (input_path, predicted_path, realized_path):
        if not path.is_file():
            raise SystemExit(f"Input not found: {path}")

    try:
        features = pq.read_table(
            input_path,
            filters=[
                (
                    TIMESTAMP_COLUMN,
                    ">=",
                    DEFAULT_SPLIT.holdout_start_utc,
                ),
                (TIMESTAMP_COLUMN, "<", DEFAULT_SPLIT.holdout_end_utc),
            ],
            columns=[
                TIMESTAMP_COLUMN,
                "helsinki_temperature_c",
                "wind_mw",
            ],
        )
        predicted = pq.read_table(predicted_path)
        realized = pq.read_table(realized_path)
        winter, summer = select_contrast_weeks(features)
        weeks = (
            _week_payload("winter", "Freezing, low-wind winter week", winter, predicted, realized),
            _week_payload("summer", "Windy summer week", summer, predicted, realized),
        )
    except (OSError, pa.ArrowException, TypeError, ValueError) as exc:
        raise SystemExit(f"Uncertainty plot failed: {exc}") from exc

    apply_style()
    fig, axes = plt.subplots(
        2, 1, figsize=(10.5, 8.0), layout="constrained"
    )
    for ax, week in zip(axes, weeks, strict=True):
        _draw_week(ax, week)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.02),
        ncol=3,
        frameon=False,
    )
    fig.text(
        0.01,
        -0.015,
        (
            "Oracle diagnostic: the next-hour model is driven by realised "
            "holdout fundamentals. Contract rankings use replayed development "
            "years instead."
        ),
        ha="left",
        va="top",
        fontsize=8.5,
        color=MUTED,
    )
    output = save_figure(fig, output_path)

    checks = {
        "winter_has_full_week": weeks[0]["rows"] == 168,
        "summer_has_full_week": weeks[1]["rows"] == 168,
        "winter_is_colder": (
            weeks[0]["mean_temperature_c"] < weeks[1]["mean_temperature_c"]
        ),
        "summer_is_windier": (
            weeks[1]["mean_wind_mw"] > weeks[0]["mean_wind_mw"]
        ),
        "prices_are_finite": all(
            math.isfinite(value)
            for week in weeks
            for value in week["predicted_mean_c_kwh"]
        )
        and all(
            math.isfinite(value)
            for week in weeks
            for value in week["realized_c_kwh"]
        ),
    }
    if not all(checks.values()):
        raise SystemExit("Uncertainty plot check(s) failed.")
    write_json(
        json_path,
        {
            "generated_at_utc": iso(datetime.now(UTC)),
            "status": "ok",
            "source": {
                "input": str(input_path),
                "predicted": str(predicted_path),
                "realized": str(realized_path),
            },
            "figure": str(output),
            "interval": "mean +/- 1.96 * std (95%)",
            "weeks": [
                {
                    key: value
                    for key, value in week.items()
                    if key
                    not in (
                        "x",
                        "predicted_mean_c_kwh",
                        "predicted_std_c_kwh",
                        "realized_c_kwh",
                    )
                }
                for week in weeks
            ],
            "checks": checks,
        },
    )
    for week in weeks:
        print(
            f"{week['kind']:<7} {week['label']:<20} "
            f"{week['rows']:>3} hours  "
            f"T {week['mean_temperature_c']:>6.1f} C  "
            f"wind {week['mean_wind_mw']:>6.0f} MW  "
            f"MAE {week['mae_c_kwh']:>5.2f}  "
            f"95% covered {week['coverage_95']:>5.1%}"
        )
    print(f"wrote     {display(output)}")
    print(f"          {display(json_path)}", flush=True)
    return 0


def _week_payload(
    kind: str,
    heading: str,
    week: WeekWindow,
    predicted: pa.Table,
    realized: pa.Table,
) -> dict[str, Any]:
    predicted_rows = week_rows(predicted, week)
    realized_rows = week_rows(realized, week)
    if (
        predicted_rows[TIMESTAMP_COLUMN].to_pylist()
        != realized_rows[TIMESTAMP_COLUMN].to_pylist()
    ):
        raise ValueError(f"Predicted and realised timestamps differ for {kind}.")
    mean = predicted_rows["spot_price_c_kwh"].to_pylist()
    std = predicted_rows["spot_price_std_c_kwh"].to_pylist()
    actual = realized_rows["spot_price_c_kwh"].to_pylist()
    timestamps = predicted_rows[TIMESTAMP_COLUMN].to_pylist()
    local = [
        timestamp.astimezone(ZoneInfo(LOCAL_TIMEZONE)).replace(tzinfo=None)
        for timestamp in timestamps
    ]
    covered = sum(
        1
        for centre, spread, value in zip(mean, std, actual, strict=True)
        if abs(value - centre) <= _Z95 * spread
    )
    return {
        "kind": kind,
        "heading": heading,
        "label": week.label,
        "start_utc": week.start_utc.isoformat().replace("+00:00", "Z"),
        "end_utc": week.end_utc.isoformat().replace("+00:00", "Z"),
        "rows": week.rows,
        "mean_temperature_c": week.mean_temperature_c,
        "mean_wind_mw": week.mean_wind_mw,
        "mae_c_kwh": sum(
            abs(value - centre)
            for centre, value in zip(mean, actual, strict=True)
        )
        / len(mean),
        "bias_c_kwh": sum(
            value - centre for centre, value in zip(mean, actual, strict=True)
        )
        / len(mean),
        "coverage_95": covered / len(mean),
        "x": local,
        "predicted_mean_c_kwh": mean,
        "predicted_std_c_kwh": std,
        "realized_c_kwh": actual,
    }


def _draw_week(ax: Axes, week: dict[str, Any]) -> None:
    x = week["x"]
    mean = week["predicted_mean_c_kwh"]
    std = week["predicted_std_c_kwh"]
    actual = week["realized_c_kwh"]
    lower = [centre - _Z95 * spread for centre, spread in zip(mean, std, strict=True)]
    upper = [centre + _Z95 * spread for centre, spread in zip(mean, std, strict=True)]

    ax.fill_between(
        x,
        lower,
        upper,
        color=BLUE,
        alpha=0.14,
        linewidth=0,
        label="95% interval",
    )
    ax.plot(x, mean, color=BLUE, linewidth=1.8, label="Predicted mean")
    ax.plot(x, actual, color=ORANGE, linewidth=1.3, label="Realized price")
    ax.set_title(
        week["heading"],
        loc="left",
        fontsize=11.5,
        fontweight="bold",
        pad=22,
    )
    ax.text(
        0.0,
        1.015,
        (
            f"{week['label']}  ·  mean {week['mean_temperature_c']:+.1f} °C  ·  "
            f"mean wind {week['mean_wind_mw']:,.0f} MW"
        ),
        transform=ax.transAxes,
        ha="left",
        va="bottom",
        fontsize=9,
        color=INK_SECONDARY,
    )
    ax.text(
        0.995,
        0.035,
        f"95% band covered {week['coverage_95']:.0%} of hours",
        transform=ax.transAxes,
        ha="right",
        va="bottom",
        fontsize=8.5,
        color=INK_SECONDARY,
    )
    ax.set_ylabel("Spot price (c/kWh, VAT incl.)", fontsize=9)
    ax.set_xlim(
        week["x"][0].replace(hour=0, minute=0, second=0, microsecond=0),
        week["x"][-1].replace(hour=0, minute=0, second=0, microsecond=0)
        + timedelta(days=1),
    )
    ax.xaxis.set_major_locator(mdates.DayLocator(interval=1))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%a %d %b"))
    ax.margins(y=0.08)
    style_axes(ax, grid_axis="y")


if __name__ == "__main__":
    raise SystemExit(main())
