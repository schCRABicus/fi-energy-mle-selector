#!/usr/bin/env python3
"""Plot expected and 95% worst-case annual cost for every offer.

Each row is one retail offer. The blue dot is the ex-ante expected annual bill
combined across the replayed development-year scenarios; the blue line runs to
``expected + 1.645 * std`` (the 95% worst case). The orange diamond is the bill
the same offer really produced on the holdout. The two panels use separate
euro scales because the household profiles differ by an order of magnitude.
"""

from __future__ import annotations

import argparse
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
from matplotlib.axes import Axes
from matplotlib.lines import Line2D

from _cli import ROOT, display, iso, write_json
from _plotting import (
    BLUE,
    MUTED,
    ORANGE,
    SURFACE,
    apply_style,
    save_figure,
    style_axes,
)

_DEFAULT_INPUT = ROOT / "data" / "3y" / "evaluation" / "contract_backtest.json"
_DEFAULT_OUTPUT = ROOT / "reports" / "figures" / "contract_cost_envelope.png"
_DEFAULT_JSON = ROOT / "reports" / "contract_cost_envelope.json"
_Z95 = 1.645


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Plot expected vs 95% worst-case annual cost for every offer and "
            "both household profiles, with the realized holdout bill."
        )
    )
    parser.add_argument("--input", type=Path, default=_DEFAULT_INPUT)
    parser.add_argument("--output", type=Path, default=_DEFAULT_OUTPUT)
    parser.add_argument("--json", type=Path, default=_DEFAULT_JSON)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    input_path = args.input.expanduser().resolve()
    output_path = args.output.expanduser().resolve()
    json_path = args.json.expanduser().resolve()
    if not input_path.is_file():
        raise SystemExit(f"Input not found: {input_path}")

    try:
        payload = json.loads(input_path.read_text(encoding="utf-8"))
        offers = {
            offer["id"]: offer for offer in payload["offers"]
        }
        profiles = [
            _profile_rows(profile, offers) for profile in payload["profiles"]
        ]
    except (OSError, KeyError, TypeError, ValueError) as exc:
        raise SystemExit(f"Contract cost plot failed: {exc}") from exc

    apply_style()
    fig, axes = plt.subplots(
        1, 2, figsize=(14.0, 6.4), layout="constrained"
    )
    for ax, profile in zip(axes, profiles, strict=True):
        _draw_profile(ax, profile)
    handles = [
        Line2D(
            [0],
            [0],
            color=BLUE,
            linewidth=1.8,
            marker="o",
            markersize=6,
            label="Expected (dot) → 95% worst case (tick)",
        ),
        Line2D(
            [0],
            [0],
            color=ORANGE,
            linewidth=0,
            marker="D",
            markersize=6,
            markerfacecolor=SURFACE,
            markeredgecolor=ORANGE,
            markeredgewidth=1.4,
            label="Realized holdout bill",
        ),
    ]
    fig.legend(
        handles=handles,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.04),
        ncol=2,
        frameon=False,
    )
    fig.text(
        0.01,
        -0.02,
        (
            "Forecast intervals combine two replayed development years by the "
            "law of total variance; realized bills use the holdout price path "
            "and published load profiles."
        ),
        ha="left",
        va="top",
        fontsize=8.5,
        color=MUTED,
    )
    output = save_figure(fig, output_path)

    checks = {
        "both_profiles_plotted": len(profiles) == 2,
        "every_offer_has_a_row": all(
            len(profile["rows"]) == len(offers) for profile in profiles
        ),
        "worst_case_covers_expectation": all(
            row["worst_case_95_eur"] >= row["expected_eur"]
            for profile in profiles
            for row in profile["rows"]
        ),
    }
    if not all(checks.values()):
        raise SystemExit("Contract cost plot check(s) failed.")
    json_path.parent.mkdir(parents=True, exist_ok=True)
    write_json(
        json_path,
        {
            "generated_at_utc": iso(datetime.now(UTC)),
            "status": "ok",
            "source": str(input_path),
            "figure": str(output),
            "risk_aversion": _Z95,
            "profiles": [
                {
                    "key": profile["key"],
                    "label": profile["label"],
                    "annual_kwh": profile["annual_kwh"],
                    "rows": [
                        {
                            key: value
                            for key, value in row.items()
                            if key != "label"
                        }
                        for row in profile["rows"]
                    ],
                }
                for profile in profiles
            ],
            "checks": checks,
        },
    )
    for profile in profiles:
        print(
            f"{profile['key']:<22} {profile['annual_kwh']:>7,.0f} kWh/yr"
        )
        for row in profile["rows"]:
            print(
                f"  {row['offer_id']:<50} "
                f"expected {row['expected_eur']:>7.0f}  "
                f"worst {row['worst_case_95_eur']:>7.0f}  "
                f"realized {row['realized_eur']:>7.0f}"
            )
    print(f"wrote     {display(output)}")
    print(f"          {display(json_path)}", flush=True)
    return 0


def _profile_rows(
    profile: dict[str, Any], offers: dict[str, dict[str, Any]]
) -> dict[str, Any]:
    forecasts = {item["offer_id"]: item for item in profile["forecasts"]}
    realized = profile["realized_eur"]
    rows = []
    for offer_id, forecast in forecasts.items():
        if offer_id not in offers:
            raise ValueError(f"Forecast references unknown offer {offer_id!r}.")
        if offer_id not in realized:
            raise ValueError(f"Offer {offer_id!r} has no realised cost.")
        offer = offers[offer_id]
        expected = float(forecast["expected_eur"])
        spread = float(forecast["std_eur"])
        if spread < 0.0:
            raise ValueError(f"Offer {offer_id!r} has a negative spread.")
        rows.append(
            {
                "offer_id": offer_id,
                "label": (
                    f"{_provider(offer['provider'])}\n"
                    f"{offer['product_name']}"
                ),
                "pricing_model": offer["pricing_model"],
                "expected_eur": expected,
                "std_eur": spread,
                "worst_case_95_eur": expected + _Z95 * spread,
                "realized_eur": float(realized[offer_id]),
            }
        )
    rows.sort(key=lambda row: (row["expected_eur"], row["offer_id"]))
    return {
        "key": profile["profile"]["key"],
        "label": profile["profile"]["label"],
        "annual_kwh": float(profile["profile"]["annual_kwh"]),
        "rows": rows,
    }


def _provider(name: str) -> str:
    return name.removesuffix(" Oy").strip()


def _draw_profile(ax: Axes, profile: dict[str, Any]) -> None:
    rows = profile["rows"]
    positions = list(range(len(rows)))
    for position, row in zip(positions, rows, strict=True):
        ax.hlines(
            position,
            row["expected_eur"],
            row["worst_case_95_eur"],
            color=BLUE,
            linewidth=1.8,
            alpha=0.9,
            zorder=2,
        )
        ax.plot(
            row["expected_eur"],
            position,
            marker="o",
            markersize=6,
            color=BLUE,
            zorder=3,
        )
        ax.plot(
            row["worst_case_95_eur"],
            position,
            marker="|",
            markersize=10,
            markeredgewidth=1.6,
            color=BLUE,
            zorder=3,
        )
        ax.plot(
            row["realized_eur"],
            position,
            marker="D",
            markersize=6,
            markerfacecolor=SURFACE,
            markeredgecolor=ORANGE,
            markeredgewidth=1.4,
            zorder=4,
        )
    ax.set_yticks(positions)
    ax.set_yticklabels([row["label"] for row in rows], fontsize=8)
    ax.set_ylim(len(rows) - 0.5, -0.5)
    ax.set_title(
        profile["label"],
        loc="left",
        fontsize=11.5,
        fontweight="bold",
        pad=12,
    )
    ax.set_xlabel("Annual cost (€, VAT incl.)", fontsize=9)
    ax.margins(x=0.12)
    style_axes(ax, grid_axis="x")


if __name__ == "__main__":
    raise SystemExit(main())
