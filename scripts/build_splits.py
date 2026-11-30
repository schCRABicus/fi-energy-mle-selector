#!/usr/bin/env python3
"""Materialise the chronological walk-forward split plan and row assignments."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.csv as pcsv
import pyarrow.parquet as pq

from fi_energy.datasets.alignment import TIMESTAMP_COLUMN
from fi_energy.training import (
    DEFAULT_SPLIT,
    EXCLUDED,
    SPLIT_FOLD_COLUMN,
    SPLIT_ROLE_COLUMN,
    TEST,
    TRAIN_ONLY,
    VALIDATION,
    SplitFold,
    TimeSplitSpec,
    assign_splits,
    build_folds,
    select_window,
)

ROOT = Path(__file__).resolve().parents[1]

_METADATA_PREFIX = "fi_energy."
_DEFAULT_INPUT = ROOT / "data" / "3y" / "dataset" / "hourly_dataset.parquet"
_DEFAULT_OUTPUT = (
    ROOT / "data" / "3y" / "splits" / "hourly_split_assignments.parquet"
)
_SECONDS_PER_HOUR = 3600

_ROLE_ORDER = (TRAIN_ONLY, VALIDATION, TEST, EXCLUDED)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Write the month-aligned walk-forward split described by "
            "fi_energy.training.DEFAULT_SPLIT: per-row roles, fold windows, "
            "row counts, coverage, and verification checks."
        )
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=_DEFAULT_INPUT,
        help=(
            "Training dataset Parquet with timestamp_utc "
            f"(default: {_display(_DEFAULT_INPUT)})."
        ),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=_DEFAULT_OUTPUT,
        help=(
            "Assignment Parquet path "
            f"(default: {_display(_DEFAULT_OUTPUT)})."
        ),
    )
    parser.add_argument(
        "--csv",
        action="store_true",
        help="Also write a CSV copy beside the assignment Parquet file.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    input_path = args.input.expanduser().resolve()
    output_path = args.output.expanduser().resolve()
    if not input_path.is_file():
        raise SystemExit(f"Input table not found: {input_path}")
    if output_path == input_path:
        raise SystemExit("Output path must differ from the input path.")

    try:
        source = pq.read_table(input_path)
        spec = DEFAULT_SPLIT
        folds = build_folds(spec)
        assigned = assign_splits(source, spec)
        assignments = assigned.select([
            TIMESTAMP_COLUMN,
            SPLIT_ROLE_COLUMN,
            SPLIT_FOLD_COLUMN,
        ])
    except (OSError, pa.ArrowException, TypeError, ValueError, RuntimeError) as exc:
        raise SystemExit(f"Split plan failed: {exc}") from exc

    timestamps = assignments[TIMESTAMP_COLUMN].to_pylist()
    roles = assignments[SPLIT_ROLE_COLUMN].to_pylist()
    fold_numbers = assignments[SPLIT_FOLD_COLUMN].to_pylist()
    role_counts = Counter(roles)

    fold_rows = _fold_rows(source, spec)
    checks = _checks(
        source,
        spec,
        folds,
        fold_rows,
        timestamps,
        roles,
        fold_numbers,
        role_counts,
    )
    failed = [name for name, ok in checks.items() if not ok]
    if failed:
        raise SystemExit(
            "Split plan check(s) failed: " + ", ".join(failed)
        )

    generated_at = datetime.now(UTC)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    table = assignments.replace_schema_metadata(
        _schema_metadata(
            assignments.schema.metadata,
            source_path=input_path,
            generated_at=generated_at,
            spec=spec,
            checks=checks,
        )
    )
    _write_parquet(table, output_path)
    csv_path = output_path.with_suffix(".csv") if args.csv else None
    if csv_path is not None:
        _write_csv(table, csv_path)
    split_tables = _write_split_tables(
        assigned,
        spec,
        output_dir=output_path.parent,
        source_path=input_path,
        generated_at=generated_at,
        checks=checks,
    )

    development_rows = role_counts[TRAIN_ONLY] + role_counts[VALIDATION]
    plan = {
        "generated_at_utc": _iso(generated_at),
        "status": "ok",
        "source": {
            "path": str(input_path),
            "rows": source.num_rows,
            "first_utc": _iso(source[TIMESTAMP_COLUMN][0].as_py()),
            "last_utc": _iso(source[TIMESTAMP_COLUMN][-1].as_py()),
        },
        "split": spec.to_dict(),
        "windows": {
            "development": _window_summary(
                spec.development_start_utc,
                spec.development_end_utc,
                development_rows,
            ),
            "holdout": _window_summary(
                spec.holdout_start_utc,
                spec.holdout_end_utc,
                role_counts[TEST],
            ),
        },
        "folds": fold_rows,
        "role_counts": {
            role: role_counts.get(role, 0) for role in _ROLE_ORDER
        },
        "rules": {
            "fold_training": (
                "train_only rows plus validation rows whose split_fold is "
                "below the fold index"
            ),
            "final_training": (
                "every train_only and validation row, i.e. the development "
                "window"
            ),
            "validation": (
                "validation rows whose split_fold equals the fold index"
            ),
            "holdout": (
                "test rows only; never used for fitting, scaling, or early "
                "stopping"
            ),
            "excluded": "rows outside [development_start, holdout_end)",
        },
        "checks": checks,
        "output": {
            "path": str(output_path),
            "csv_path": None if csv_path is None else str(csv_path),
            "rows": table.num_rows,
            "columns": table.column_names,
            "compression": "zstd",
        },
        "tables": split_tables,
    }
    plan_path = output_path.parent / "split_plan.json"
    _write_json(plan_path, plan)

    _print_summary(
        spec, plan, output_path, csv_path, split_tables, plan_path
    )
    return 0


def _fold_rows(
    source: pa.Table,
    spec: TimeSplitSpec,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for fold in build_folds(spec):
        training = select_window(
            source, fold.training_start_utc, fold.training_end_utc
        )
        validation = select_window(
            source, fold.validation_start_utc, fold.validation_end_utc
        )
        last_training = (
            pc.max(training[TIMESTAMP_COLUMN]).as_py()
            if training.num_rows
            else None
        )
        expected = _expected_hours(
            fold.validation_start_utc, fold.validation_end_utc
        )
        rows.append({
            **fold.to_dict(),
            "training_rows": training.num_rows,
            "validation_rows": validation.num_rows,
            "last_training_utc": (
                None if last_training is None else _iso(last_training)
            ),
            "validation_expected_hours": expected,
            "validation_coverage": round(validation.num_rows / expected, 4),
        })
    return rows


def _write_split_tables(
    assigned: pa.Table,
    spec: TimeSplitSpec,
    *,
    output_dir: Path,
    source_path: Path,
    generated_at: datetime,
    checks: dict[str, bool],
) -> dict[str, dict[str, Any]]:
    """Writes train.parquet (development rows) and test.parquet (holdout)."""
    roles = assigned[SPLIT_ROLE_COLUMN]
    selections = {
        "train": (
            pc.is_in(
                roles,
                value_set=pa.array([TRAIN_ONLY, VALIDATION], type=pa.string()),
            ),
            (TRAIN_ONLY, VALIDATION),
        ),
        "test": (
            pc.equal(roles, pa.scalar(TEST, type=pa.string())),
            (TEST,),
        ),
    }

    plan: dict[str, dict[str, Any]] = {}
    for name, (mask, table_roles) in selections.items():
        table = assigned.filter(mask)
        path = output_dir / f"{name}.parquet"
        table = table.replace_schema_metadata(
            _schema_metadata(
                table.schema.metadata,
                source_path=source_path,
                generated_at=generated_at,
                spec=spec,
                checks=checks,
                extra={
                    "table_role": name,
                    "table_roles": json.dumps(list(table_roles)),
                    "table_rows": str(table.num_rows),
                },
            )
        )
        _write_parquet(table, path)
        first = pc.min(table[TIMESTAMP_COLUMN]).as_py()
        last = pc.max(table[TIMESTAMP_COLUMN]).as_py()
        plan[name] = {
            "path": str(path),
            "rows": table.num_rows,
            "columns": table.column_names,
            "roles": list(table_roles),
            "first_utc": None if first is None else _iso(first),
            "last_utc": None if last is None else _iso(last),
            "compression": "zstd",
        }
    return plan


def _checks(
    source: pa.Table,
    spec: TimeSplitSpec,
    folds: tuple[SplitFold, ...],
    fold_rows: list[dict[str, Any]],
    timestamps: list[datetime],
    roles: list[str],
    fold_numbers: list[int | None],
    role_counts: Counter[str],
) -> dict[str, bool]:
    first_validation = spec.first_validation_start_utc
    role_window_ok = True
    for moment, role in zip(timestamps, roles):
        if role == TRAIN_ONLY:
            ok = spec.development_start_utc <= moment < first_validation
        elif role == VALIDATION:
            ok = first_validation <= moment < spec.development_end_utc
        elif role == TEST:
            ok = spec.development_end_utc <= moment < spec.holdout_end_utc
        elif role == EXCLUDED:
            ok = (
                moment < spec.development_start_utc
                or moment >= spec.holdout_end_utc
            )
        else:
            ok = False
        role_window_ok = role_window_ok and ok

    development_months = {
        (moment.year, moment.month)
        for moment, role in zip(timestamps, roles)
        if role in (TRAIN_ONLY, VALIDATION)
    }
    holdout_months = {
        moment.month
        for moment, role in zip(timestamps, roles)
        if role == TEST
    }

    tiling_ok = (
        bool(folds)
        and folds[0].training_start_utc == spec.development_start_utc
        and folds[-1].validation_end_utc == spec.development_end_utc
        and all(
            previous.validation_end_utc == following.validation_start_utc
            for previous, following in zip(folds, folds[1:])
        )
    )

    train_times = [
        moment
        for moment, role in zip(timestamps, roles)
        if role in (TRAIN_ONLY, VALIDATION)
    ]
    test_times = [
        moment for moment, role in zip(timestamps, roles) if role == TEST
    ]
    development_rows = role_counts[TRAIN_ONLY] + role_counts[VALIDATION]
    planned_rows = source.num_rows - role_counts[EXCLUDED]

    return {
        "all_rows_assigned": sum(role_counts.values()) == source.num_rows
        and set(role_counts) <= set(_ROLE_ORDER),
        "role_matches_window": role_window_ok,
        "fold_assignment_consistent": all(
            (role == VALIDATION) == (fold is not None)
            and (fold is None or 1 <= fold <= len(folds))
            for role, fold in zip(roles, fold_numbers)
        ),
        "folds_tile_development": tiling_ok,
        "fold_training_is_causal": all(
            row["last_training_utc"] is None
            or row["last_training_utc"] < row["validation_start_utc"]
            for row in fold_rows
        ),
        "every_fold_has_validation_rows": all(
            row["validation_rows"] > 0 for row in fold_rows
        ),
        "development_covers_every_month": len(development_months)
        == spec.development_months,
        "holdout_covers_every_calendar_month": holdout_months
        == set(range(1, 13)),
        "holdout_is_twelve_months": spec.holdout_months == 12,
        "train_equals_development_rows": len(train_times) == development_rows,
        "test_equals_holdout_rows": len(test_times) == role_counts[TEST],
        "train_precedes_test": bool(train_times)
        and bool(test_times)
        and max(train_times) < min(test_times),
        "train_and_test_cover_planned_rows": len(train_times) + len(test_times)
        == planned_rows,
        "every_validation_fold_in_train": {
            fold
            for role, fold in zip(roles, fold_numbers)
            if role == VALIDATION
        }
        == set(range(1, len(folds) + 1)),
    }


def _window_summary(
    start: datetime,
    end: datetime,
    rows: int,
) -> dict[str, Any]:
    expected = _expected_hours(start, end)
    return {
        "start_utc": _iso(start),
        "end_utc": _iso(end),
        "months": (end.year * 12 + end.month) - (start.year * 12 + start.month),
        "rows": rows,
        "expected_hours": expected,
        "coverage": round(rows / expected, 4),
    }


def _expected_hours(start: datetime, end: datetime) -> int:
    return int((end - start).total_seconds() // _SECONDS_PER_HOUR)


def _schema_metadata(
    existing: dict[bytes, bytes] | None,
    *,
    source_path: Path,
    generated_at: datetime,
    spec: TimeSplitSpec,
    checks: dict[str, bool],
    extra: dict[str, str] | None = None,
) -> dict[bytes, bytes]:
    values = {
        "split_name": spec.name,
        "generated_at_utc": _iso(generated_at),
        "source_table": str(source_path),
        "development_start_utc": _iso(spec.development_start_utc),
        "development_end_utc": _iso(spec.development_end_utc),
        "holdout_start_utc": _iso(spec.holdout_start_utc),
        "holdout_end_utc": _iso(spec.holdout_end_utc),
        "fold_count": str(spec.fold_count),
        "roles": json.dumps(list(_ROLE_ORDER)),
        "checks": json.dumps(checks),
    }
    if extra:
        values.update(extra)
    metadata = dict(existing or {})
    metadata.update({
        f"{_METADATA_PREFIX}{key}".encode("ascii"): value.encode("utf-8")
        for key, value in values.items()
    })
    return metadata


def _write_parquet(table: pa.Table, path: Path) -> None:
    temporary = path.with_name(f"{path.name}.tmp")
    try:
        pq.write_table(table, temporary, compression="zstd")
        temporary.replace(path)
    except Exception:
        temporary.unlink(missing_ok=True)
        raise


def _write_csv(table: pa.Table, path: Path) -> None:
    temporary = path.with_name(f"{path.name}.tmp")
    try:
        pcsv.write_csv(table, temporary)
        temporary.replace(path)
    except Exception:
        temporary.unlink(missing_ok=True)
        raise


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    temporary = path.with_name(f"{path.name}.tmp")
    temporary.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def _print_summary(
    spec: TimeSplitSpec,
    plan: dict[str, Any],
    output_path: Path,
    csv_path: Path | None,
    split_tables: dict[str, dict[str, Any]],
    plan_path: Path,
) -> None:
    development = plan["windows"]["development"]
    holdout = plan["windows"]["holdout"]
    source = plan["source"]
    print(f"split     {spec.name}", flush=True)
    print(
        f"source    {source['rows']:,} rows  "
        f"{source['first_utc']} → {source['last_utc']}",
        flush=True,
    )
    print(
        f"develop   {development['start_utc']} → "
        f"{development['end_utc']}  {development['months']} months  "
        f"{development['rows']:,} rows  "
        f"({development['coverage']:.2%} of hours)",
        flush=True,
    )
    print(
        "  fold  train mo  validation     train rows  val rows",
        flush=True,
    )
    for row in plan["folds"]:
        print(
            f"  {row['index']:>4}  {row['training_months']:>8}  "
            f"{_month_label(row['validation_start_utc'], row['validation_end_utc']):<13}  "
            f"{row['training_rows']:>10,}  {row['validation_rows']:>8,}",
            flush=True,
        )
    print(
        f"holdout   {holdout['start_utc']} → {holdout['end_utc']}  "
        f"{holdout['months']} months  {holdout['rows']:,} rows  "
        f"({holdout['coverage']:.2%} of hours)",
        flush=True,
    )
    counts = plan["role_counts"]
    print(
        "roles     "
        + "  ".join(f"{role} {counts[role]:,}" for role in _ROLE_ORDER),
        flush=True,
    )
    print(
        f"checks    {sum(plan['checks'].values())}/{len(plan['checks'])} ok",
        flush=True,
    )
    print(
        f"wrote     {_display(output_path)}  "
        f"({plan['output']['rows']:,} x {len(plan['output']['columns'])})",
        flush=True,
    )
    for name in ("train", "test"):
        entry = split_tables[name]
        print(
            f"{name:<9} {_display(Path(entry['path']))}  "
            f"({entry['rows']:,} x {len(entry['columns'])})",
            flush=True,
        )
    print(f"plan      {_display(plan_path)}", flush=True)
    if csv_path is not None:
        print(f"csv       {_display(csv_path)}", flush=True)


def _month_label(start_iso: str, end_iso: str) -> str:
    start = datetime.fromisoformat(start_iso.replace("Z", "+00:00"))
    end = datetime.fromisoformat(end_iso.replace("Z", "+00:00"))
    last = (end - timedelta(days=1)).strftime("%Y-%m")
    first = start.strftime("%Y-%m")
    return first if first == last else f"{first}–{last}"


def _display(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(ROOT))
    except ValueError:
        return str(path)


def _iso(timestamp: datetime) -> str:
    return timestamp.astimezone(UTC).isoformat().replace("+00:00", "Z")


if __name__ == "__main__":
    raise SystemExit(main())