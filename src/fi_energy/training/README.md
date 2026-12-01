# Phase 3 — Training

This directory turns the Phase 2 feature table into a model-selection harness
and a deterministic PyTorch baseline. It has three responsibilities:

1. **Split** the three-year dataset into a season-balanced development window
   and an untouched 12-month holdout, then into monthly walk-forward folds.
2. **Standardise** features with statistics fitted on training rows only.
3. **Train and evaluate** the baseline MLP on every fold.

The split and scaler are described in the root [`README.md`](../../../README.md).
This document explains the vocabulary, the module layout, the training
algorithm, the metrics, and how to reproduce the results.

---

## Contents

| Path | Responsibility |
| --- | --- |
| `splits.py` | `TimeSplitSpec`, `SplitFold`, `DEFAULT_SPLIT`, `build_folds`, `fold_tables`, role assignment |
| `scaling.py` | `ColumnStatistics`, `FeatureScaler` — training-only standardisation |
| `mlp/config.py` | `MLPConfig` — hyperparameters and their validation |
| `mlp/network.py` | `BaselineMLP` — the network definition |
| `mlp/dto.py` | `TrainingHistory`, `RegressionMetrics`, `BaselineModel` — result objects |
| `mlp/tensors.py` | pyarrow Table → PyTorch tensor conversion and finiteness checks |
| `mlp/trainer.py` | `fit_baseline_mlp` — the training algorithm and early stopping |
| `mlp/__init__.py` | Public baseline exports |
| `mlp/_validation.py` | Shared argument validators (internal) |

The package is re-exported from `fi_energy.training`, so callers normally
import from the package root:

```python
from fi_energy.training import MLPConfig, fit_baseline_mlp, fold_tables
```

---

## Glossary

### Terminology hierarchy

Three time scales appear in this document and in the code. They nest:

```text
model-selection run
└── fold               12 per dataset; one training prefix + one validation month
    └── epoch          one full pass over that fold's training rows
        └── step       one mini-batch update: forward, loss, backward, optimiser
```

A **fold** is the outer evaluation unit. An **epoch** is one pass over the
training rows inside a fold. A **step** (also called an optimizer step or a
training iteration in other tooling) is one mini-batch update. One fold
contains many epochs, and one epoch contains `ceil(rows / batch_size)` steps.

This project keeps the word *fold* for the outer unit because it is the
standard term in k-fold and walk-forward validation. It deliberately does not
call a fold a *step* or an *iteration*: those words already mean a single
gradient update in PyTorch and much of the deep-learning literature, so reusing
them would make the hierarchy ambiguous.

### Data and splits

| Term | Meaning in this project |
| --- | --- |
| **Row / sample** | One UTC hour in the hourly dataset. |
| **Feature** | A model input column. The dataset has exactly 24. |
| **Target / label** | The value to predict. Here `spot_price_next_hour_c_kwh`. |
| **Next-hour target** | The spot price at `t + 1 hour`; features are observed at `t`. |
| **c/kWh** | Cents per kilowatt-hour, the target's unit. |
| **Development window** | 2023-12-01 → 2025-12-01 (24 months), used for folds and final fitting. |
| **Holdout / test set** | 2025-12-01 → 2026-12-01 (12 months), read once at the very end. |
| **Fold** | One `(training prefix, validation month)` pair. Fold *k* trains on all development months before its validation month and validates that one month. There are 12 folds. |
| **Walk-forward validation** | Repeatedly move the validation month forward, retraining on everything before it, so every validation month is scored by a model that never saw it. |
| **Training prefix** | The growing block of months used to fit fold *k*; it spans 12 months for fold 1 and 23 months for fold 12. |
| **Validation month** | The single month held out from a fold's training and used for early stopping. Dec 2024 through Nov 2025, once each. |
| **Model selection** | Choosing hyperparameters or stopping points using validation folds, never the holdout. |
| **Leakage** | Letting information from validation, the future, or the holdout influence training or scaling. |

### Training

| Term | Meaning in this project |
| --- | --- |
| **Fit** | Estimate a model's parameters from data. `fit_baseline_mlp` means "train the baseline MLP": learn its weights, and the scaler's statistics, from the training rows. |
| **Baseline** | A deliberately simple reference model. It gives later models a floor to beat; here, a small learned MLP trained with MSE. |
| **Naive baseline** | A non-learned predictor, such as "always predict the training mean". The script computes one per fold as a sanity floor; it is not the same object as the baseline MLP. |
| **MLP** | Multi-layer perceptron: stacked fully connected (`Linear`) layers with nonlinear activations. |
| **ReLU** | `max(0, x)`, the activation between hidden layers. |
| **Epoch** | One complete pass over the training rows. |
| **Mini-batch** | A subset of rows used for one gradient step (default 256). |
| **Step** | One forward pass, loss computation, backward pass, and optimizer update. |
| **Loss** | The scalar minimised during training. The baseline uses mean squared error. |
| **Adam** | The gradient-descent optimizer used here. |
| **Learning rate** | Adam's step size (default `1e-3`). |
| **Weight decay** | L2 regularisation strength; `0` in the baseline. |
| **Hyperparameter** | A setting chosen before training (layer widths, learning rate, patience), not learned from data. |
| **Seed** | The integer that fixes random weight initialisation and shuffle order. |
| **Deterministic** | Same data, configuration, and seed produce the same weights and losses. |
| **Early stopping** | Stop training when the validation loss has not improved for `patience` epochs. |
| **Patience** | How many consecutive non-improving epochs are tolerated (default 25). |
| **`min_delta`** | The smallest validation-loss decrease counted as an improvement (default `1e-5`). |
| **Best epoch** | The epoch with the lowest validation loss; its weights are restored before the model is returned. |
| **Overfitting** | Fitting training noise so closely that validation error rises. |

### Preprocessing

| Term | Meaning in this project |
| --- | --- |
| **Standardization (z-score)** | `(x − mean) / stddev` per column. It centres a feature at 0 and gives it unit population standard deviation. |
| **Scaler** | The frozen record of each feature's mean and standard deviation. |
| **`FeatureScaler.fit`** | Estimate those statistics from a table. Called on training rows only. |
| **`FeatureScaler.standardize`** | Replay `(x − mean) / scale` on a table using stored statistics. |
| **Normalization** | Ambiguous umbrella term (min–max, L1/L2, probability). This project says *standardization* to mean z-scoring. |

### Evaluation

| Term | Meaning in this project |
| --- | --- |
| **MSE** | Mean squared error: `mean((ŷ − y)²)`. Units are (c/kWh)², so it is not directly readable. |
| **RMSE** | Root mean squared error: `sqrt(MSE)`. Same units as the target (c/kWh); lower is better; squares penalise large misses. |
| **MAE** | Mean absolute error: `mean(|ŷ − y|)`. Same units (c/kWh); lower is better; less sensitive to outliers than RMSE. |
| **Constant baseline** | Predict the training target mean for every validation row. A sanity floor for the learned model. |
| **Weighted RMSE** | Pool all folds first (weight each fold's MSE by its row count), then take the square root, so larger validation months count more. |

---

## The fold plan

The development window is cut into 12 one-month validation blocks. The
training prefix expands by one month per fold:

| Fold | Training prefix (half-open UTC) | Training months | Validation month |
| ---: | --- | ---: | --- |
| 1 | 2023-12-01 → 2024-12-01 | 12 | 2024-12 |
| 2 | 2023-12-01 → 2025-01-01 | 13 | 2025-01 |
| 3 | 2023-12-01 → 2025-02-01 | 14 | 2025-02 |
| … | … | … | … |
| 12 | 2023-12-01 → 2025-11-01 | 23 | 2025-11 |

```text
development window (model selection)                       holdout (never read)
2023-12 ────────────────────────────────────────► 2025-12 ─────────────────► 2026-11

fold  1: [ train 12 months ][val 2024-12]
fold  2: [ train 13 months   ][val 2025-01]
fold  3: [ train 14 months    ][val 2025-02]
  ...
fold 12: [ train 23 months                     ][val 2025-11]
```

Every fold's training prefix ends one hour before its validation month starts.
Because the target is the next hour's price, adjacent rows are near duplicates;
a random split would leak. The time blocks are the reason the reported errors
are credible.

Validation months are also part of later folds' training data — that is what
makes the procedure walk-forward. The holdout is never used for fitting,
scaling, or early stopping.

---

## Data flow

```mermaid
flowchart TD
    A["hourly_dataset.parquet"] --> B["fold_tables(dataset, k)"]
    B --> C["training rows<br/>12–23 month prefix"]
    B --> D["validation rows<br/>one month"]
    C --> E["FeatureScaler.fit<br/>training rows only"]
    E --> F["standardize(training)"]
    E --> G["standardize(validation)"]
    F --> H["BaselineMLP<br/>24 → 64 → 32 → 1"]
    G --> I["early stopping<br/>validation MSE"]
    H -->|"mini-batch MSE + Adam"| I
    I --> J["restore best-epoch weights"]
    J --> K["BaselineModel<br/>network + scaler + history"]
    K --> L["evaluate<br/>RMSE / MAE in c/kWh"]
```

The scaler is fitted once per fold, on that fold's training prefix. The same
frozen statistics standardise the training rows and the validation month. The
holdout never appears in this diagram.

Module dependencies:

```mermaid
flowchart LR
    trainer["trainer.py"] --> config["config.py"]
    trainer --> network["network.py"]
    trainer --> dto["dto.py"]
    trainer --> tensors["tensors.py"]
    trainer --> scaling["../scaling.py"]
    dto --> network
    dto --> tensors
    network --> config
    network --> validation["_validation.py"]
    config --> validation
```

---

## Training algorithm

`fit_baseline_mlp(training_table, validation_table, config=...)`:

1. **Validate** both tables: non-empty pyarrow Tables, floating columns, no
   nulls, no NaN/inf.
2. **Fit the scaler** on `training_table` only.
3. **Standardise** the training and validation feature columns with that
   scaler. Leave the timestamp and target untouched.
4. **Convert** the selected features and target to float32 tensors.
5. **Seed** PyTorch (`config.seed`), build `BaselineMLP`, and create Adam.
6. **Train** for up to `config.max_epochs` epochs:
   - Shuffle the training row order with a seeded generator.
   - For each mini-batch, compute `nn.MSELoss()`, backpropagate, and take an
     Adam step.
   - Compute the validation MSE after every epoch.
   - If validation MSE improved by more than `min_delta`, save a copy of the
     weights and reset the patience counter; otherwise increment it and stop
     after `patience` stale epochs.
7. **Restore** the best-epoch weights and return a `BaselineModel` containing
   the network, scaler, config, history, column names, and row counts.

Pseudocode:

```text
scaler           ← FeatureScaler.fit(train_features)
X_train, y_train ← tensors(scaler.standardize(train))
X_val,   y_val   ← tensors(scaler.standardize(validation))

seed(seed)
model     ← BaselineMLP(input=24, hidden=(64, 32))
optimizer ← Adam(model.parameters(), lr, weight_decay)
best      ← ∞

for epoch in 1..max_epochs:
    for batch in seeded_shuffle(X_train):
        loss ← MSE(model(batch.x), batch.y)
        loss.backward()
        optimizer.step()
    val_loss ← MSE(model(X_val), y_val)
    if val_loss < best − min_delta:
        best ← val_loss; save weights; stale ← 0
    else:
        stale ← stale + 1
        if stale ≥ patience: break

restore saved weights
```

Notes:

- The target is **not** standardised, so validation RMSE is reported directly
  in c/kWh.
- The epoch training loss is the sample-weighted mean of mini-batch losses.
- Validation MSE is the early-stopping signal. It is stored in
  `TrainingHistory.best_validation_loss`; the reported RMSE is its square root
  computed on the restored model.
- The best weights are deep-copied, not recomputed, so the returned model is
  exactly the one that achieved the best validation loss.

### Determinism

Four choices make a run reproducible:

1. **CPU only** — no device or non-deterministic kernel selection.
2. **Seeded initialisation** — `torch.manual_seed(config.seed)` before the
   network is constructed.
3. **Seeded shuffle** — one `torch.Generator` drives every epoch's
   `randperm`.
4. **Deterministic kernels** — `torch.use_deterministic_algorithms(True)` is
   enabled for the training run and restored afterwards.

The RNG state is forked (`torch.random.fork_rng`) so training does not perturb
the caller's global random state. Two calls with the same tables and
`MLPConfig` produce identical weights, losses, and predictions on the same
PyTorch build. The script additionally seeds fold *k* with `--seed + k`.

---

## Configuration

`MLPConfig` defaults:

| Field | Default | Meaning |
| --- | --- | --- |
| `hidden_sizes` | `(64, 32)` | Hidden layer widths; the network is 24 → 64 → 32 → 1. |
| `learning_rate` | `1e-3` | Adam step size. |
| `batch_size` | `256` | Rows per gradient step. |
| `max_epochs` | `200` | Upper bound on epochs. |
| `patience` | `25` | Stale epochs tolerated before early stopping. |
| `min_delta` | `1e-5` | Minimum validation improvement that counts. |
| `weight_decay` | `0.0` | L2 regularisation; the baseline disables it. |
| `seed` | `42` | Initialisation and shuffle seed. |

All fields are validated at construction: widths must be positive integers,
rates finite and non-negative, and the seed a non-negative integer.

---

## Metrics

For predictions `ŷ` and targets `y` over `n` rows:

```text
MSE  = (1/n) Σ (ŷᵢ − yᵢ)²          units: (c/kWh)²
RMSE = sqrt(MSE)                    units: c/kWh
MAE  = (1/n) Σ |ŷᵢ − yᵢ|            units: c/kWh
```

`RegressionMetrics` also returns `mean_target` and `mean_prediction`, which
show whether the model is systematically high or low.

The training script adds a **constant baseline** per fold: predict the training
target mean for every validation row. It is not a learned model; it is a sanity
floor. On the current dataset the MLP beats it in all 12 folds.

The summary's **weighted RMSE** pools folds rather than averaging their RMSEs:

```text
weighted RMSE = sqrt( Σk nk · MSEk / Σk nk )
```

`TrainingHistory` exposes `train_losses`, `validation_losses`, `epochs_run`,
`best_epoch`, and `best_validation_loss`. Losses are MSE, not RMSE.

### Reading the numbers

- Validation RMSE ≈ 2.97 c/kWh means the typical error magnitude is about
  3 cents per kWh, with large misses penalised more heavily than in MAE
  (≈ 1.96 c/kWh).
- RMSE > MAE is expected when a few hours have large errors.
- Compare RMSE against the constant baseline (roughly 3.0–6.9 c/kWh per fold),
  not against zero.
- A lower training loss with a rising validation loss signals overfitting; the
  early-stopping restore handles it.

---

## Usage

Train every fold and write `data/3y/models/baseline_mlp_metrics.json`:

```bash
uv run python scripts/train_baseline.py
```

Subset folds or change the network:

```bash
uv run python scripts/train_baseline.py --folds 1-3 --hidden 32 --epochs 100
uv run python scripts/train_baseline.py --folds 1,6,12 --seed 7
```

Programmatic use:

```python
import pyarrow.parquet as pq

from fi_energy.training import MLPConfig, fit_baseline_mlp, fold_tables

dataset = pq.read_table("data/3y/dataset/hourly_dataset.parquet")
training, validation = fold_tables(dataset, 1)
fitted = fit_baseline_mlp(training, validation, config=MLPConfig())
metrics = fitted.evaluate(validation)

print(metrics.rmse, metrics.mae)
print(fitted.history.best_epoch, fitted.history.epochs_run)
```

The metrics JSON records:

- the source path, rows, and UTC range;
- the split specification and baseline configuration;
- per fold: seed, training/validation windows, epochs run, best epoch,
  validation MSE, RMSE, MAE, the fitted scaler statistics, the constant
  baseline RMSE, and per-fold checks;
- a summary with mean ± standard deviation and weighted RMSE;
- six plan checks confirming the folds trained, metrics are finite, validation
  follows training, validation stays inside the development window, training
  starts at the development start, and every fold's checks passed.

---

## Model weights and persistence

`fit_baseline_mlp` returns a `BaselineModel` that holds the trained network in
memory. Weights and biases are ordinary PyTorch parameters:

```python
fitted.model.state_dict()        # every parameter, keyed by name
fitted.model.network[0].weight   # first Linear layer's weight
fitted.model.network[0].bias     # first Linear layer's bias
fitted.model.network[-1].weight  # output layer (… → 1)
```

The script writes only `baseline_mlp_metrics.json` — configuration, history,
scaler statistics, and metrics. It does **not** persist tensors, so the fold
models are discarded when the process exits. A checkpoint would need to store
the `state_dict` together with the scaler and feature list; `*.pt` is already
gitignored for that purpose, but no checkpoint writer or loader exists yet.

The target model for this project — the heteroscedastic network with a mean
head, a variance head, and Gaussian NLL — is **not implemented yet**. Only the
deterministic point-forecast baseline exists.

---

## Design decisions and limitations

- **MSE is the objective, not the report.** Squared error is convenient to
  optimise; RMSE converts it back to c/kWh.
- **The target stays unscaled.** This keeps RMSE interpretable. Standardising
  the target would change the optimisation scale, not the metric definition.
- **The scaler is per fold.** Reusing statistics from later months would leak
  distributional information into the fold.
- **Validation selects the stopping epoch.** This is model selection, and it
  is why the holdout exists. The holdout is not touched by this package.
- **The baseline is intentionally plain.** No dropout, no weight decay, no
  uncertainty head. Those belong to the heteroscedastic model and the ablation
  study in the next Phase 3 steps.
- **Determinism is CPU-scoped.** Bit-for-bit equality is expected on the same
  machine and PyTorch build; a different BLAS/oneDNN build can change the last
  bits even with deterministic algorithms enabled.
- **MSE weights price spikes heavily.** That is appropriate for a point
  forecast benchmark but motivates the Gaussian NLL model, which learns
  per-hour variance instead of treating every miss equally.

### Why PyTorch?

The dataset is small (about 26k hourly rows, 24 features), and a
gradient-boosted tree would often match or beat an MLP on tabular point
prediction. PyTorch is chosen for what comes next: the target model is a
heteroscedastic network with two outputs and a custom Gaussian negative
log-likelihood, which needs a framework that exposes the loss and the head
directly.

| Option | Fit for this project |
| --- | --- |
| scikit-learn `MLPRegressor` | Simplest point MLP, but no custom loss or dual-output head, so it cannot express the planned Gaussian NLL model. |
| LightGBM / XGBoost / CatBoost | Industry-standard for tabular point prediction and a strong additional baseline; no native Gaussian NLL head (NGBoost covers probabilistic boosting). |
| statsmodels / ARIMAX / Prophet | Classical time-series framing; not the feature-based next-hour regression used here. |
| PyTorch | Full control of architecture and loss, deterministic CPU training, and the uncertainty head is a few lines. |

A gradient-boosting benchmark would still be a useful industry check later; it
is not required for the custom probabilistic model this project is built
around.