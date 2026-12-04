"""Helpers shared by the command-line scripts in this directory."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

__all__ = [
    "ROOT",
    "display",
    "fold_label",
    "hidden_label",
    "iso",
    "parse_folds",
    "parse_hidden",
    "write_json",
]

ROOT = Path(__file__).resolve().parents[1]


def iso(timestamp: datetime) -> str:
    """Returns ``timestamp`` as an ISO 8601 UTC string ending in ``Z``."""
    return timestamp.astimezone(UTC).isoformat().replace("+00:00", "Z")


def display(path: Path) -> str:
    """Returns ``path`` relative to the repository root when possible."""
    try:
        return str(path.resolve().relative_to(ROOT))
    except ValueError:
        return str(path)


def write_json(path: Path, payload: dict[str, Any]) -> None:
    """Writes ``payload`` as UTF-8 JSON, replacing ``path`` atomically."""
    temporary = path.with_name(f"{path.name}.tmp")
    temporary.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def parse_folds(text: str, fold_count: int) -> tuple[int, ...]:
    """Parses ``all``, ``1,2,3``, or ``2-4`` into sorted 1-based fold indices."""
    value = text.strip().lower()
    if value == "all":
        return tuple(range(1, fold_count + 1))
    selected: set[int] = set()
    try:
        for part in value.split(","):
            part = part.strip()
            if not part:
                raise ValueError("empty fold selection")
            if "-" in part:
                start_text, end_text = part.split("-", 1)
                start, end = int(start_text), int(end_text)
                if start > end:
                    raise ValueError(f"reversed fold range {part!r}")
                selected.update(range(start, end + 1))
            else:
                selected.add(int(part))
    except ValueError as exc:
        raise SystemExit(
            f"Invalid --folds value {text!r}; use 'all', '1,2,3', or '2-4'."
        ) from exc
    invalid = sorted(index for index in selected if not 1 <= index <= fold_count)
    if invalid:
        raise SystemExit(
            f"Fold(s) outside 1..{fold_count}: "
            + ", ".join(str(index) for index in invalid)
        )
    if not selected:
        raise SystemExit("Select at least one fold.")
    return tuple(sorted(selected))


def parse_hidden(text: str) -> tuple[int, ...]:
    """Parses comma-separated hidden-layer widths such as ``64,32``."""
    try:
        sizes = tuple(int(part) for part in text.split(",") if part.strip())
    except ValueError as exc:
        raise SystemExit(
            f"Invalid --hidden value {text!r}; use e.g. 64,32."
        ) from exc
    if not sizes:
        raise SystemExit("--hidden must list at least one layer width.")
    return sizes


def hidden_label(sizes: tuple[int, ...]) -> str:
    return ",".join(str(size) for size in sizes)


def fold_label(selected: tuple[int, ...]) -> str:
    if len(selected) == 1:
        return str(selected[0])
    if selected == tuple(range(selected[0], selected[0] + len(selected))):
        return f"{selected[0]}-{selected[-1]}"
    return ",".join(str(index) for index in selected)
