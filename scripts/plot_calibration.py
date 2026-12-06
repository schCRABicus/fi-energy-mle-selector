#!/usr/bin/env python3
"""Plot the holdout calibration curve of the Gaussian price forecast.

Nominal confidence is the Gaussian interval level implied by
``mean ± z σ``; empirical coverage is the share of realised prices that fell
inside it. A calibrated forecast lies on the diagonal. Points below it mean
the predicted intervals are too narrow.
"""

from __future__ import annotations

import argparse
import math
from datetime import UTC, datetime
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.ticker as mtick
import pyarrow as pa
import pyarrow.parquet as pq
from matplotlib.axes import Axes

from fi_energy.datasets.alignment import TIMESTAMP_COLUMN
from fi_energy.evaluation.diagnostics import calibration_curve

from _cli import ROOT, display, iso, write_json
from _plotting import (
    BLUE,
    INK,
    INK_SECONDARY,
    MUTED,
    apply_style,
    save_figure,
    style_axes,
)

_DEFAULT_PREDICTED = ROOT / "data" / "3y" / "models" / "holdout_spot_prices.parquet"
_DEFAULT_REALIZED = ROOT / "data" / "3y" / "models" / "holdout_realized_prices.parquet"
_DEFAULT_OUTPUT = ROOT / "reports" / "figures" / "calibration_holdout.png"
_DEFAULT_JSON = ROOT / "reports" / "calibration_holdout.json"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Plot nominal vs empirical coverage on the holdout."
    )
    parser.add_argument("--predicted", type=Path, default=_DEFAULT_PREDICTED)
    parser.add_argument("--realized", type=Path, default=_DEFAULT_REALIZED)
    parser.add_argument("--output", type=Path, default=_DEFAULT_OUTPUT)
    parser.add_argument("--json", type=Path, default=_DEFAULT_JSON)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    predicted_path = args.predicted.expanduser().resolve()
    realized_path = args.realized.expanduser().resolve()
    output_path = args.output.expanduser().resolve()
    json_path = args.json.expanduser().resolve()
    for path in (predicted_path, realized_path):
        if not path.is_file():
            raise SystemExit(f"Input not found: {path}")

    try:
        predicted = pq.read_table(predicted_path)
        realized = pq.read_table(realized_path)
        if (
            predicted[TIMESTAMP_COLUMN].to_pylist()
            != realized[TIMESTAMP_COLUMN].to_pylist()
        ):
            raise ValueError("Predicted and realised timestamps differ.")
        mean = predicted["spot_price_c_kwh"].to_pylist()
        std = predicted["spot_price_std_c_kwh"].to_pylist()
        actual = realized["spot_price_c_kwh"].to_pylist()
        points = calibration_curve(mean, std, actual)
        metrics = _metrics(mean, std, actual)
    except (OSError, pa.ArrowException, TypeError, ValueError) as exc:
        raise SystemExit(f"Calibration plot failed: {exc}") from exc

    apply_style()
    fig, ax = plt.subplots(figsize=(7.2, 6.4), layout="constrained")
    nominal = [point.nominal for point in points]
    empirical = [point.empirical for point in points]
    ax.plot(
        [0.0, 1.0],
        [0.0, 1.0],
        color=MUTED,
        linewidth=1.0,
        linestyle=(0, (4, 3)),
        label="Perfect calibration",
    )
    ax.plot(
        nominal,
        empirical,
        color=BLUE,
        linewidth=2.0,
        marker="o",
        markersize=5.5,
        markerfacecolor=BLUE,
        markeredgecolor=INK,
        markeredgewidth=0.0,
        label="Model",
    )
    ninety = next(point for point in points if point.nominal == 0.9)
    ax.annotate(
        f"90% nominal\n{ninety.empirical:.0%} observed",
        xy=(ninety.nominal, ninety.empirical),
        xytext=(-10, -34),
        textcoords="offset points",
        ha="right",
        va="top",
        fontsize=9,
        color=INK_SECONDARY,
        arrowprops={
            "arrowstyle": "-",
            "color": MUTED,
            "linewidth": 0.9,
        },
    )
    below = all(
        point.empirical <= point.nominal for point in points
    )
    above = all(
        point.empirical >= point.nominal for point in points
    )
    if below:
        title = "Holdout intervals are overconfident"
    elif above:
        title = "Holdout intervals are conservative"
    else:
        title = "Holdout calibration is close to nominal"
    ax.set_title(
        title,
        loc="left",
        fontsize=12,
        fontweight="bold",
        pad=22,
    )
    ax.text(
        0.0,
        1.015,
        (
            f"{metrics['rows']:,} holdout hours  ·  "
            "Gaussian intervals, VAT-inclusive prices"
        ),
        transform=ax.transAxes,
        ha="left",
        va="bottom",
        fontsize=9,
        color=INK_SECONDARY,
    )
    ax.set_xlabel("Nominal confidence level", fontsize=9)
    ax.set_ylabel("Empirical coverage", fontsize=9)
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.set_aspect("equal")
    ax.xaxis.set_major_formatter(mtick.PercentFormatter(xmax=1.0, decimals=0))
    ax.yaxis.set_major_formatter(mtick.PercentFormatter(xmax=1.0, decimals=0))
    style_axes(ax, grid_axis="both")
    ax.legend(loc="upper left", fontsize=9)
    ax.text(
        0.995,
        0.02,
        "Below the diagonal = intervals too narrow",
        transform=ax.transAxes,
        ha="right",
        va="bottom",
        fontsize=8.5,
        color=MUTED,
    )
    output = save_figure(fig, output_path)

    checks = {
        "coverage_is_in_unit_interval": all(
            0.0 <= point.empirical <= 1.0 for point in points
        ),
        "coverage_is_monotone": empirical == sorted(empirical),
        "metrics_are_finite": all(
            math.isfinite(value) for value in metrics.values()
        ),
    }
    if not all(checks.values()):
        raise SystemExit("Calibration plot check(s) failed.")
    write_json(
        json_path,
        {
            "generated_at_utc": iso(datetime.now(UTC)),
            "status": "ok",
            "source": {
                "predicted": str(predicted_path),
                "realized": str(realized_path),
            },
            "figure": str(output),
            "metrics": metrics,
            "points": [point.to_dict() for point in points],
            "checks": checks,
        },
    )
    for point in points:
        if point.nominal in (0.5, 0.8, 0.9, 0.95):
            print(
                f"nominal {point.nominal:>5.0%}  "
                f"empirical {point.empirical:>6.1%}  "
                f"covered {point.covered:,}/{point.rows:,}"
            )
    print(f"wrote     {display(output)}")
    print(f"          {display(json_path)}", flush=True)
    return 0


def _metrics(
    mean: list[float], std: list[float], actual: list[float]
) -> dict[str, float]:
    count = len(mean)
    nll = sum(
        0.5 * (
            ((value - centre) ** 2) / (spread**2)
            + math.log(spread**2)
        )
        for centre, spread, value in zip(mean, std, actual, strict=True)
    ) / count
    rmse = math.sqrt(
        sum(
            (value - centre) ** 2
            for centre, value in zip(mean, actual, strict=True)
        )
        / count
    )
    mae = sum(
        abs(value - centre) for centre, value in zip(mean, actual, strict=True)
    ) / count
    bias = sum(
        value - centre for centre, value in zip(mean, actual, strict=True)
    ) / count
    return {
        "rows": count,
        "nll": nll,
        "rmse": rmse,
        "mae": mae,
        "bias": bias,
        "mean_prediction": sum(mean) / count,
        "mean_target": sum(actual) / count,
    }


if __name__ == "__main__":
    raise SystemExit(main())
