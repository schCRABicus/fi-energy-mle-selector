#!/usr/bin/env python3
"""Train the frozen Phase 4 model and predict the holdout year once.

The tier, hidden width, and configuration are read from
``model_selection.json``, produced without touching the holdout. The final
network is fitted on the full development window with the epoch budget of the
last walk-forward fold, then the holdout is read exactly once: its features
produce one predicted price path, and its targets produce the realised path
used later for scoring. The predicted path is a one-hour-ahead oracle, not a
forecast, because it consumes realised holdout fundamentals; the
backtest therefore ranks offers on scenario replays instead.
"""

from __future__ import annotations

import argparse
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq

from fi_energy.datasets.alignment import TIMESTAMP_COLUMN
from fi_energy.evaluation.selection import (
    fit_final_model,
    predicted_price_table,
    prepare_feature_table,
    price_table_summary,
    realized_price_table,
)
from fi_energy.features.ablation import FEATURE_TIER_REGISTRY
from fi_energy.training import DEFAULT_SPLIT, HeteroscedasticModel, MLPConfig

from _cli import ROOT, display, iso, write_json


_DEFAULT_INPUT = ROOT / "data" / "3y" / "dataset" / "hourly_dataset.parquet"
_DEFAULT_SOURCE = ROOT / "data" / "3y" / "combined" / "hourly_clean.parquet"
_DEFAULT_SELECTION = ROOT / "data" / "3y" / "models" / "model_selection.json"
_DEFAULT_DIRECTORY = ROOT / "data" / "3y" / "models"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Fit the frozen heteroscedastic model on the development window "
            "and write the VAT-inclusive holdout price path."
        )
    )
    parser.add_argument("--input", type=Path, default=_DEFAULT_INPUT)
    parser.add_argument("--source", type=Path, default=_DEFAULT_SOURCE)
    parser.add_argument("--selection", type=Path, default=_DEFAULT_SELECTION)
    parser.add_argument(
        "--directory",
        type=Path,
        default=_DEFAULT_DIRECTORY,
        help="Directory for the checkpoint, price tables, and metadata.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    input_path = args.input.expanduser().resolve()
    source_path = args.source.expanduser().resolve()
    selection_path = args.selection.expanduser().resolve()
    directory = args.directory.expanduser().resolve()
    for path in (input_path, source_path, selection_path):
        if not path.is_file():
            raise SystemExit(f"Input not found: {path}")

    try:
        selection = _load_selection(selection_path)
        tier_key = str(selection["selected"]["tier"])
        tier = next(
            (item for item in FEATURE_TIER_REGISTRY if item.key == tier_key),
            None,
        )
        if tier is None:
            raise ValueError(f"Selected tier {tier_key!r} is unknown.")
        config = _config_from(selection["selected"]["config"])
        if config.hidden_sizes != tuple(selection["selected"]["hidden_sizes"]):
            raise ValueError(
                "The selected configuration and hidden widths disagree."
            )
        rho = float(selection["error_autocorrelation"])
        development = _read_window(
            input_path,
            DEFAULT_SPLIT.development_start_utc,
            DEFAULT_SPLIT.development_end_utc,
        )
        source = pq.read_table(source_path)
        prepared = prepare_feature_table(development, source, tier)
    except (OSError, KeyError, pa.ArrowException, TypeError, ValueError) as exc:
        raise SystemExit(f"Final training setup failed: {exc}") from exc

    print(
        f"selected  {tier.key} {','.join(str(s) for s in config.hidden_sizes)}  "
        f"rho {rho:.4f}"
    )
    print(
        f"training  {prepared.num_rows:,} development rows  "
        f"{len(tier.columns)} features",
        flush=True,
    )
    model, epochs = fit_final_model(
        prepared, tier, config.hidden_sizes, config
    )
    print(
        f"final     {epochs} epochs (last fold's best epoch)  "
        f"train loss {model.history.train_losses[-1]:.4f}",
        flush=True,
    )

    try:
        holdout = _read_window(
            input_path,
            DEFAULT_SPLIT.holdout_start_utc,
            DEFAULT_SPLIT.holdout_end_utc,
        )
        holdout_prepared = prepare_feature_table(holdout, source, tier)
        if holdout_prepared.num_rows != holdout.num_rows:
            raise ValueError(
                "The holdout lost complete-case rows; predict on the same "
                "rows the model was evaluated on."
            )
        metrics = model.evaluate(holdout_prepared)
        predicted = predicted_price_table(model, holdout_prepared)
        realized = realized_price_table(holdout_prepared)
    except (pa.ArrowException, ValueError) as exc:
        raise SystemExit(f"Holdout prediction failed: {exc}") from exc

    checkpoint = directory / "heteroscedastic_final.pt"
    predicted_path = directory / "holdout_spot_prices.parquet"
    realized_path = directory / "holdout_realized_prices.parquet"
    metadata_path = directory / "final_model.json"
    model.save(checkpoint)
    _write_parquet(predicted_path, predicted)
    _write_parquet(realized_path, realized)

    generated_at = datetime.now(UTC)
    payload = {
        "generated_at_utc": iso(generated_at),
        "status": "ok",
        "checkpoint": str(checkpoint),
        "selection": {
            "path": str(selection_path),
            "tier": tier.key,
            "hidden_sizes": list(config.hidden_sizes),
            "mean_validation_nll": selection["selected"]["mean_nll"],
            "holdout_read_during_selection": selection["holdout_read"],
        },
        "tier": {
            "key": tier.key,
            "label": tier.label,
            "feature_columns": list(tier.columns),
            "feature_count": len(tier.columns),
        },
        "config": model.config.to_dict(),
        "epoch_budget": epochs,
        "epoch_policy": (
            "the last walk-forward fold's best epoch; the final fit uses the "
            "development window as both training and validation data"
        ),
        "history": model.history.to_dict(),
        "train_rows": model.train_rows,
        "validation_rows": model.validation_rows,
        "target_statistics": model.target_statistics.to_dict(),
        "error_autocorrelation": rho,
        "split": DEFAULT_SPLIT.to_dict(),
        "holdout": {
            "rows": holdout_prepared.num_rows,
            "metrics": metrics.to_dict(),
            "predicted_table": str(predicted_path),
            "realized_table": str(realized_path),
            "predicted_summary": price_table_summary(predicted),
            "realized_summary": price_table_summary(realized),
            "note": (
                "The predicted table consumes realised holdout fundamentals "
                "one hour ahead; it is an oracle path, not a forecast. "
                "Offer rankings use scenario replays instead."
            ),
        },
    }
    write_json(metadata_path, payload)

    print(
        f"holdout   NLL {metrics.nll:.4f}  RMSE {metrics.rmse:.4f}  "
        f"MAE {metrics.mae:.4f}  rows {holdout_prepared.num_rows:,}"
    )
    print(
        f"prices    {predicted.num_rows:,} predicted + realised delivery hours, "
        "VAT included"
    )
    print(f"wrote     {display(checkpoint)}")
    print(f"          {display(predicted_path)}")
    print(f"          {display(realized_path)}")
    print(f"          {display(metadata_path)}", flush=True)
    return 0


def _load_selection(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError("Selection JSON must be an object.")
    if payload.get("status") != "ok":
        raise ValueError("Selection run did not finish successfully.")
    if payload.get("holdout_read") is not False:
        raise ValueError(
            "Selection JSON must record that the holdout was not read."
        )
    for key in ("selected", "error_autocorrelation"):
        if key not in payload:
            raise ValueError(f"Selection JSON has no {key!r} field.")
    return payload


def _config_from(payload: dict[str, Any]) -> MLPConfig:
    return MLPConfig(
        **{
            **payload,
            "hidden_sizes": tuple(payload["hidden_sizes"]),
        }
    )


def _read_window(
    path: Path,
    start_utc: datetime,
    end_utc: datetime,
) -> pa.Table:
    return pq.read_table(
        path,
        filters=[
            (TIMESTAMP_COLUMN, ">=", start_utc),
            (TIMESTAMP_COLUMN, "<", end_utc),
        ],
    )


def _write_parquet(path: Path, table: pa.Table) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f"{path.name}.tmp")
    try:
        pq.write_table(table, temporary)
        temporary.replace(path)
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise


if __name__ == "__main__":
    raise SystemExit(main())
