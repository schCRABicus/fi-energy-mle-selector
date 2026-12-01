"""Phase 3 training utilities: chronological splits, scaling, and baselines."""

from fi_energy.training.mlp import (
    BaselineMLP,
    BaselineModel,
    MLPConfig,
    RegressionMetrics,
    TrainingHistory,
    fit_baseline_mlp,
)
from fi_energy.training.scaling import (
    ColumnStatistics,
    FeatureScaler,
)
from fi_energy.training.splits import (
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

__all__ = [
    "DEFAULT_SPLIT",
    "EXCLUDED",
    "SPLIT_FOLD_COLUMN",
    "SPLIT_ROLE_COLUMN",
    "TEST",
    "TRAIN_ONLY",
    "VALIDATION",
    "BaselineMLP",
    "BaselineModel",
    "ColumnStatistics",
    "FeatureScaler",
    "MLPConfig",
    "RegressionMetrics",
    "SplitFold",
    "TimeSplitSpec",
    "TrainingHistory",
    "assign_splits",
    "build_folds",
    "development_table",
    "fit_baseline_mlp",
    "fold_tables",
    "holdout_table",
    "select_window",
]