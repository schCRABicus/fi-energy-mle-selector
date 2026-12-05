"""Shared visual style for the Phase 5 diagnostic figures.

The palette is the validated three-slot categorical set from the project's
data-visualisation reference: blue, orange, and aqua on a warm off-white
surface. Every figure is saved as both PNG (for quick viewing) and SVG (for the
report).
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.axes import Axes
from matplotlib.figure import Figure

__all__ = [
    "AQUA",
    "BASELINE",
    "BLUE",
    "CRITICAL",
    "GRID",
    "INK",
    "INK_SECONDARY",
    "MUTED",
    "ORANGE",
    "SURFACE",
    "apply_style",
    "save_figure",
    "style_axes",
]

SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK_SECONDARY = "#52514e"
MUTED = "#898781"
GRID = "#e1e0d9"
BASELINE = "#c3c2b7"
BLUE = "#2a78d6"
ORANGE = "#eb6834"
AQUA = "#1baf7a"
CRITICAL = "#d03b3b"


def apply_style() -> None:
    """Applies the shared light-mode chart style."""
    plt.rcParams.update(
        {
            "figure.facecolor": SURFACE,
            "axes.facecolor": SURFACE,
            "savefig.facecolor": SURFACE,
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans", "Helvetica", "Arial"],
            "font.size": 10,
            "axes.edgecolor": BASELINE,
            "axes.labelcolor": INK_SECONDARY,
            "axes.titlecolor": INK,
            "text.color": INK,
            "xtick.color": MUTED,
            "ytick.color": MUTED,
            "xtick.labelcolor": INK_SECONDARY,
            "ytick.labelcolor": INK_SECONDARY,
            "grid.color": GRID,
            "grid.linewidth": 0.8,
            "axes.grid": False,
            "legend.frameon": False,
            "legend.fontsize": 9,
            "figure.dpi": 120,
            "svg.fonttype": "path",
        }
    )


def style_axes(ax: Axes, *, grid_axis: str = "y") -> None:
    """Recedes the chrome and leaves a hairline grid on one axis."""
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(BASELINE)
    ax.spines["bottom"].set_color(BASELINE)
    ax.tick_params(axis="both", length=0, labelsize=9)
    ax.grid(True, axis=grid_axis, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def save_figure(fig: Figure, path: Path) -> Path:
    """Saves ``fig`` as PNG and SVG beside each other and closes it."""
    path = path.expanduser().resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=200, bbox_inches="tight", facecolor=SURFACE)
    fig.savefig(path.with_suffix(".svg"), bbox_inches="tight", facecolor=SURFACE)
    plt.close(fig)
    return path
