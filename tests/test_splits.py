from __future__ import annotations

from datetime import UTC, datetime, timedelta

import pyarrow as pa
import pytest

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
    development_table,
    fold_tables,
    holdout_table,
    select_window,
)

TIMESTAMP_TYPE = pa.timestamp("us", tz="UTC")

DEV_START = datetime(2023, 12, 1, tzinfo=UTC)
DEV_END = datetime(2025, 12, 1, tzinfo=UTC)
HOLDOUT_END = datetime(2026, 12, 1, tzinfo=UTC)


def make_table(start: datetime, hours: int) -> pa.Table:
    timestamps = [start + timedelta(hours=index) for index in range(hours)]
    return pa.Table.from_arrays(
        [pa.array(timestamps, type=TIMESTAMP_TYPE)],
        names=["timestamp_utc"],
    )


def hourly_window(start: datetime, end: datetime) -> pa.Table:
    return make_table(start, int((end - start) / timedelta(hours=1)))


def make_spec(**overrides: object) -> TimeSplitSpec:
    values: dict[str, object] = {
        "name": "test_plan",
        "development_start_utc": DEV_START,
        "development_end_utc": DEV_END,
        "holdout_end_utc": HOLDOUT_END,
        "minimum_training_months": 12,
        "validation_months": 1,
    }
    values.update(overrides)
    return TimeSplitSpec(**values)  # type: ignore[arg-type]


def test_default_split_builds_twelve_monthly_folds():
    folds = build_folds(DEFAULT_SPLIT)

    assert len(folds) == 12
    assert [fold.index for fold in folds] == list(range(1, 13))
    assert folds[0].training_start_utc == DEV_START
    assert folds[0].validation_start_utc == datetime(2024, 12, 1, tzinfo=UTC)
    assert folds[0].validation_end_utc == datetime(2025, 1, 1, tzinfo=UTC)
    assert folds[0].training_months == 12
    assert folds[-1].validation_start_utc == datetime(2025, 11, 1, tzinfo=UTC)
    assert folds[-1].validation_end_utc == DEV_END
    assert folds[-1].training_months == 23


def test_folds_tile_the_development_window_without_gaps_or_overlap():
    folds = build_folds(DEFAULT_SPLIT)

    for previous, following in zip(folds, folds[1:]):
        assert previous.validation_end_utc == following.validation_start_utc
        assert following.training_start_utc == DEV_START
        assert (
            following.training_end_utc == following.validation_start_utc
        )
    assert folds[-1].validation_end_utc == DEFAULT_SPLIT.development_end_utc


def test_fold_building_is_deterministic():
    assert build_folds(DEFAULT_SPLIT) == build_folds(DEFAULT_SPLIT)


def test_two_month_horizon_builds_six_folds():
    spec = make_spec(validation_months=2)
    folds = build_folds(spec)

    assert len(folds) == 6
    assert folds[0].validation_start_utc == datetime(2024, 12, 1, tzinfo=UTC)
    assert folds[0].validation_end_utc == datetime(2025, 2, 1, tzinfo=UTC)
    assert folds[-1].validation_start_utc == datetime(2025, 10, 1, tzinfo=UTC)
    assert folds[-1].validation_end_utc == DEV_END


def test_spec_rejects_boundaries_that_are_not_month_aligned():
    with pytest.raises(ValueError, match="first day of a month"):
        make_spec(development_start_utc=datetime(2023, 12, 15, tzinfo=UTC))
    with pytest.raises(ValueError, match="00:00 UTC"):
        make_spec(development_start_utc=datetime(2023, 12, 1, 12, tzinfo=UTC))


def test_spec_rejects_naive_datetimes():
    with pytest.raises(ValueError, match="timezone-aware"):
        make_spec(development_start_utc=datetime(2023, 12, 1))


def test_spec_rejects_misordered_windows():
    with pytest.raises(ValueError, match="precede"):
        make_spec(development_end_utc=DEV_START)
    with pytest.raises(ValueError, match="precede"):
        make_spec(holdout_end_utc=DEV_END)


def test_spec_rejects_empty_name_and_zero_periods():
    with pytest.raises(ValueError, match="must not be empty"):
        make_spec(name="  ")
    with pytest.raises(ValueError, match="at least 1"):
        make_spec(minimum_training_months=0)
    with pytest.raises(ValueError, match="at least 1"):
        make_spec(validation_months=0)


def test_spec_rejects_non_integer_periods():
    with pytest.raises(TypeError, match="integer"):
        make_spec(minimum_training_months=True)
    with pytest.raises(TypeError, match="integer"):
        make_spec(minimum_training_months=12.0)


def test_spec_rejects_a_window_that_cannot_tile_into_folds():
    with pytest.raises(ValueError, match="tile"):
        make_spec(validation_months=5)
    with pytest.raises(ValueError, match="at least one validation fold"):
        make_spec(minimum_training_months=24)


def test_spec_exposes_derived_windows_and_serialises():
    payload = DEFAULT_SPLIT.to_dict()

    assert DEFAULT_SPLIT.development_months == 24
    assert DEFAULT_SPLIT.holdout_months == 12
    assert DEFAULT_SPLIT.first_validation_start_utc == datetime(
        2024, 12, 1, tzinfo=UTC
    )
    assert DEFAULT_SPLIT.fold_count == 12
    assert payload["holdout_start_utc"] == "2025-12-01T00:00:00Z"
    assert payload["holdout_end_utc"] == "2026-12-01T00:00:00Z"
    assert payload["fold_count"] == 12


def test_fold_validation_must_follow_training():
    with pytest.raises(ValueError, match="training_start_utc"):
        SplitFold(
            index=1,
            training_start_utc=datetime(2025, 1, 1, tzinfo=UTC),
            validation_start_utc=datetime(2025, 1, 1, tzinfo=UTC),
            validation_end_utc=datetime(2025, 2, 1, tzinfo=UTC),
        )
    with pytest.raises(ValueError, match="at least 1"):
        SplitFold(
            index=0,
            training_start_utc=DEV_START,
            validation_start_utc=datetime(2025, 1, 1, tzinfo=UTC),
            validation_end_utc=datetime(2025, 2, 1, tzinfo=UTC),
        )


def test_build_folds_rejects_non_spec_values():
    with pytest.raises(TypeError, match="TimeSplitSpec"):
        build_folds("not a spec")  # type: ignore[arg-type]


def test_select_window_is_half_open():
    table = make_table(datetime(2025, 1, 1, tzinfo=UTC), 72)
    window = select_window(
        table,
        datetime(2025, 1, 1, 1, tzinfo=UTC),
        datetime(2025, 1, 1, 3, tzinfo=UTC),
    )

    assert window.num_rows == 2
    assert window["timestamp_utc"][0].as_py() == datetime(
        2025, 1, 1, 1, tzinfo=UTC
    )
    assert window["timestamp_utc"][-1].as_py() == datetime(
        2025, 1, 1, 2, tzinfo=UTC
    )


def test_select_window_rejects_inverted_or_bad_input():
    table = make_table(datetime(2025, 1, 1, tzinfo=UTC), 24)
    with pytest.raises(ValueError, match="precede"):
        select_window(
            table,
            datetime(2025, 1, 2, tzinfo=UTC),
            datetime(2025, 1, 1, tzinfo=UTC),
        )
    with pytest.raises(ValueError, match="timestamp_utc"):
        select_window(
            pa.table({"other": [1]}),
            datetime(2025, 1, 1, tzinfo=UTC),
            datetime(2025, 1, 2, tzinfo=UTC),
        )


def test_assign_splits_labels_boundaries_exactly():
    moments = [
        datetime(2023, 11, 30, 23, tzinfo=UTC),
        datetime(2023, 12, 1, 0, tzinfo=UTC),
        datetime(2024, 11, 30, 23, tzinfo=UTC),
        datetime(2024, 12, 1, 0, tzinfo=UTC),
        datetime(2024, 12, 31, 23, tzinfo=UTC),
        datetime(2025, 1, 1, 0, tzinfo=UTC),
        datetime(2025, 10, 1, 0, tzinfo=UTC),
        datetime(2025, 11, 30, 23, tzinfo=UTC),
        datetime(2025, 12, 1, 0, tzinfo=UTC),
        datetime(2026, 11, 30, 23, tzinfo=UTC),
        datetime(2026, 12, 1, 0, tzinfo=UTC),
    ]
    table = pa.Table.from_arrays(
        [pa.array(moments, type=TIMESTAMP_TYPE)], names=["timestamp_utc"]
    )

    assigned = assign_splits(table, DEFAULT_SPLIT)

    assert assigned.column_names == [
        "timestamp_utc",
        SPLIT_ROLE_COLUMN,
        SPLIT_FOLD_COLUMN,
    ]
    assert assigned[SPLIT_ROLE_COLUMN].to_pylist() == [
        EXCLUDED,
        TRAIN_ONLY,
        TRAIN_ONLY,
        VALIDATION,
        VALIDATION,
        VALIDATION,
        VALIDATION,
        VALIDATION,
        TEST,
        TEST,
        EXCLUDED,
    ]
    assert assigned[SPLIT_FOLD_COLUMN].to_pylist() == [
        None,
        None,
        None,
        1,
        1,
        2,
        11,
        12,
        None,
        None,
        None,
    ]


def test_assign_splits_never_marks_a_non_validation_row_with_a_fold():
    table = make_table(DEV_START, 24 * 40)
    assigned = assign_splits(table, DEFAULT_SPLIT)

    roles = assigned[SPLIT_ROLE_COLUMN].to_pylist()
    folds = assigned[SPLIT_FOLD_COLUMN].to_pylist()
    for role, fold in zip(roles, folds):
        assert (role == VALIDATION) == (fold is not None)


def test_assign_splits_rejects_existing_output_or_wrong_timestamp_type():
    table = make_table(DEV_START, 24)
    with pytest.raises(ValueError, match="split_role"):
        assign_splits(table.append_column("split_role", pa.array(["x"] * 24)))
    naive = pa.Table.from_arrays(
        [pa.array([datetime(2023, 12, 1)], type=pa.timestamp("us"))],
        names=["timestamp_utc"],
    )
    with pytest.raises(ValueError, match="timestamp_utc"):
        assign_splits(naive)
    with pytest.raises(TypeError, match="pyarrow Table"):
        assign_splits([1, 2, 3])  # type: ignore[arg-type]


def test_assign_splits_rejects_null_timestamps():
    table = pa.Table.from_arrays(
        [pa.array([DEV_START, None], type=TIMESTAMP_TYPE)],
        names=["timestamp_utc"],
    )

    with pytest.raises(ValueError, match="null timestamps"):
        assign_splits(table)


def test_assign_splits_does_not_modify_its_input():
    table = make_table(DEV_START, 24 * 40)
    original = table.to_pydict()

    assign_splits(table, DEFAULT_SPLIT)

    assert table.to_pydict() == original


def test_fold_tables_are_strictly_causal_and_month_bounded():
    table = hourly_window(DEV_START, DEV_END)

    for fold in build_folds(DEFAULT_SPLIT):
        training, validation = fold_tables(table, fold.index)
        assert training.num_rows > 0
        assert validation.num_rows > 0
        assert training["timestamp_utc"][-1].as_py() < fold.validation_start_utc
        assert validation["timestamp_utc"][0].as_py() == fold.validation_start_utc
        assert validation["timestamp_utc"][-1].as_py() < fold.validation_end_utc


def test_first_fold_trains_on_twelve_months_and_validates_december():
    table = hourly_window(DEV_START, DEV_END)

    training, validation = fold_tables(table, 1)

    assert training.num_rows == 366 * 24
    assert validation.num_rows == 31 * 24
    assert training["timestamp_utc"][0].as_py() == DEV_START
    assert validation["timestamp_utc"][0].as_py() == datetime(
        2024, 12, 1, tzinfo=UTC
    )


def test_fold_tables_reject_invalid_indices():
    table = hourly_window(DEV_START, DEV_END)
    with pytest.raises(ValueError, match="between 1 and 12"):
        fold_tables(table, 0)
    with pytest.raises(ValueError, match="between 1 and 12"):
        fold_tables(table, 13)
    with pytest.raises(TypeError, match="integer"):
        fold_tables(table, True)


def test_development_and_holdout_tables_partition_the_plan():
    table = hourly_window(DEV_START, HOLDOUT_END)

    development = development_table(table, DEFAULT_SPLIT)
    holdout = holdout_table(table, DEFAULT_SPLIT)

    assert development.num_rows == 731 * 24
    assert holdout.num_rows == 365 * 24
    assert development["timestamp_utc"][0].as_py() == DEV_START
    assert development["timestamp_utc"][-1].as_py() < DEV_END
    assert holdout["timestamp_utc"][0].as_py() == DEV_END
    assert holdout["timestamp_utc"][-1].as_py() < HOLDOUT_END