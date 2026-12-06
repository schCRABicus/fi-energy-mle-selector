# Phase 3 — Training

This directory turns the Phase 2 feature table into a model-selection harness,
a deterministic PyTorch baseline, and a probabilistic heteroscedastic network.
It has three responsibilities:

1. **Split** the three-year dataset into a season-balanced development window
   and a held-out 12-month test split, then into monthly walk-forward folds.
2. **Standardise** features with statistics fitted on training rows only.
3. **Train and evaluate** the baseline MLP on every fold, and define, fit, and
   evaluate the heteroscedastic network with Gaussian NLL. The feature
   ablation compares three nested feature sets with that network.

The split and scaler are described in the [features guide](../../../docs/features.md).
This document explains the vocabulary, the module layout, the training
algorithm, the metrics, and how to reproduce the results.

---

## Contents

| Path | Responsibility |
| --- | --- |
| `splits.py` | `TimeSplitSpec`, `SplitFold`, `DEFAULT_SPLIT`, `build_folds`, `fold_tables`, role assignment |
| `scaling.py` | `ColumnStatistics`, `FeatureScaler` — training-only standardisation |
| `mlp/config.py` | `MLPConfig` — shared hyperparameters and their validation |
| `mlp/dto.py` | `TrainingHistory`, `RegressionMetrics` — shared result records |
| `mlp/_validation.py` | Shared argument validators (internal) |
| `mlp/_determinism.py` | Deterministic-kernel context manager shared by the estimators (internal) |
| `mlp/tensors.py` | pyarrow → tensor conversion shared by the estimators |
| `mlp/estimator.py` | `MLPEstimator` (shared `fit`, `to_dict`, `save`, `load`) and `train_network`, the seeded optimisation loop with early stopping |
| `mlp/baseline/network.py` | The baseline network: `BaselineNeuralNetwork` |
| `mlp/baseline/model.py` | `BaselineModel` — `MLPEstimator` with MSE loss, `predict`, and `evaluate` |
| `mlp/baseline/__init__.py` | Public baseline exports |
| `mlp/heteroscedastic/network.py` | `HeteroscedasticPriceNet` with mean and variance heads, and `gaussian_nll_loss` |
| `mlp/heteroscedastic/model.py` | `HeteroscedasticModel` — `MLPEstimator` with Gaussian NLL on a standardised target, `predict`, and `evaluate` |
| `mlp/heteroscedastic/__init__.py` | Public heteroscedastic exports |
| `mlp/__init__.py` | Re-exports the MLP family so `fi_energy.training` stays stable |

The package is re-exported from `fi_energy.training`, so callers normally
import from the package root:

```python
from fi_energy.training import BaselineModel, MLPConfig, fold_tables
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
| **Fit** | Estimate a model's parameters from data. `BaselineModel.fit` / `HeteroscedasticModel.fit` mean "train the model": learn its weights, and the scaler's statistics, from the training rows. |
| **Checkpoint** | A `.pt` file holding a fitted model's weights plus the scaler, feature list, configuration, and history — enough to reload and predict without training again. |
| **Baseline** | A deliberately simple reference model. It gives later models a floor to beat; here, a small learned MLP trained with MSE. |
| **Naive baseline** | A non-learned predictor, such as "always predict the training mean". The script computes one per fold as a sanity floor; it is not the same object as the baseline MLP. |
| **MLP** | Multi-layer perceptron: stacked fully connected (`Linear`) layers with nonlinear activations. |
| **ReLU** | `max(0, x)`, the activation between hidden layers. |
| **Epoch** | One complete pass over the training rows. |
| **Mini-batch** | A subset of rows used for one gradient step (default 256). |
| **Step** | One forward pass, loss computation, backward pass, and optimizer update. |
| **Iteration** | Deliberately avoided as a count unit: PyTorch usually means one optimizer update, while scikit-learn's `MLPRegressor(max_iter=...)` counts full passes. This project says *step* for the update and *epoch* for the pass. |
| **Loss** | The scalar minimised during training. The baseline uses mean squared error. |
| **Adam** | The gradient-descent optimizer used here. |
| **Learning rate** | Adam's step size (default `1e-3`). |
| **Weight decay** | L2 regularisation strength; `0` in the baseline, `1e-4` by default for the heteroscedastic model. |
| **Dropout** | Randomly zeroes a fraction of hidden activations during training; `0` in the baseline, `0.1` by default for the heteroscedastic model. |
| **Hyperparameter** | A setting chosen before training (layer widths, learning rate, patience), not learned from data. |
| **Hyperparameter tuning (sweep)** | Fitting every combination in a grid and ranking the configurations by validation score. `scripts/tune_baseline_hyperparameters.py` does this; it orchestrates many training runs rather than training one model. |
| **Seed** | The integer that fixes random weight initialisation and shuffle order. |
| **Deterministic** | Same data, configuration, and seed produce the same weights and losses. |
| **Early stopping** | Stop training when the validation loss has not improved for `patience` epochs. |
| **Patience** | How many consecutive non-improving epochs are tolerated (default 25). |
| **`min_delta`** | The smallest validation-loss decrease counted as an improvement (default `1e-5`). |
| **Best epoch** | The epoch with the lowest validation loss; its weights are restored before the model is returned. |
| **Overfitting** | Fitting training noise so closely that validation error rises. |

### Uncertainty

| Term | Meaning in this project |
| --- | --- |
| **Heteroscedastic** | Having a variance that changes with the input. The model predicts one variance per hour instead of assuming a constant noise level. |
| **Mean head** | The linear output that predicts μ(x), the conditional mean in c/kWh. |
| **Variance head** | The linear output transformed by Softplus plus the floor to predict σ²(x) > 0. |
| **Softplus** | `ln(1 + eˣ)`, a smooth non-negative function; keeps the variance positive. |
| **Variance floor** | `1e-4`, the smallest variance the network can emit in standardised target units (`1e-4·σ_target²` in (c/kWh)²); prevents division by zero and an unbounded loss. |
| **Gaussian NLL** | Negative log-likelihood of `y ~ N(μ, σ²)`: `0.5 * ((y − μ)² / σ² + ln σ²)` per row, averaged. |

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
    F --> H["BaselineNeuralNetwork<br/>24 → 64 → 32 → 1"]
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
    config["config.py"] --> validation["_validation.py"]
    tensors["tensors.py"]
    determinism["_determinism.py"]
    estimator["estimator.py"] --> config
    estimator --> validation
    estimator --> dto["dto.py"]
    estimator --> scaling["../scaling.py"]
    estimator --> tensors
    estimator --> determinism
    network["baseline/network.py"] --> config
    network --> validation
    model["baseline/model.py"] --> network
    model --> estimator
    hetero["heteroscedastic/network.py"] --> config
    hetero --> validation
    hetero_model["heteroscedastic/model.py"] --> hetero
    hetero_model --> estimator
```

---

## Training algorithm

`BaselineModel.fit(training_table, validation_table, config=...)`:

1. **Validate** both tables: non-empty pyarrow Tables, floating columns, no
   nulls, no NaN/inf.
2. **Fit the scaler** on `training_table` only.
3. **Standardise** the training and validation feature columns with that
   scaler. Leave the timestamp and target untouched.
4. **Convert** the selected features and target to float32 tensors.
5. **Seed** PyTorch (`config.seed`), build `BaselineNeuralNetwork`, and create Adam.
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
network   ← BaselineNeuralNetwork(input=24, hidden=(64, 32))
optimizer ← Adam(network.parameters(), lr, weight_decay)
best      ← ∞

for epoch in 1..max_epochs:
    for batch in seeded_shuffle(X_train):
        loss ← MSE(network(batch.x), batch.y)
        loss.backward()
        optimizer.step()
    val_loss ← MSE(network(X_val), y_val)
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

`MLPConfig` is shared by every MLP model. Its defaults:

| Field | Default | Meaning |
| --- | --- | --- |
| `hidden_sizes` | `(64, 32)` | Hidden layer widths; the network is 24 → 64 → 32 → 1. |
| `learning_rate` | `1e-3` | Adam step size. |
| `batch_size` | `256` | Rows per gradient step. |
| `max_epochs` | `200` | Upper bound on epochs. |
| `patience` | `25` | Stale epochs tolerated before early stopping. |
| `min_delta` | `1e-5` | Minimum validation improvement that counts. |
| `weight_decay` | `0.0` | Adam L2 regularisation. The baseline keeps it at 0; `HeteroscedasticModel.fit` defaults to `1e-4`. |
| `dropout` | `0.0` | Dropout probability after each hidden ReLU. The baseline keeps it at 0; `HeteroscedasticModel.fit` defaults to `0.1`. |
| `seed` | `42` | Initialisation and shuffle seed. |

All fields are validated at construction: widths must be positive integers,
rates finite and non-negative, `dropout` in `[0, 1)`, and the seed a
non-negative integer.

---

## Heteroscedastic price network

`mlp/heteroscedastic/network.py` defines the project's target model. It passes
the input features through a shared ReLU trunk and then splits into two linear
heads:

```text
x (24) → Linear → ReLU → Dropout → … → trunk
                                          ├── mean_head     → μ(x)
                                          └── variance_head → σ²(x) = Softplus(·) + 1e-4
```

`HeteroscedasticPriceNet(input_size, hidden_sizes, dropout=0.1)` returns
`(mean, variance)`, each of shape `(rows, 1)`. Softplus keeps the variance
non-negative, and the `1e-4` floor keeps it strictly positive, so the loss can
always divide by it. The estimator trains on a standardised target, so the
floor is `1e-4` of the training target's variance in (c/kWh)² rather than a
fixed 0.01 c/kWh standard deviation that would let one missed price spike
dominate the NLL. Both heads read the same trunk, so the variance estimate
conditions on exactly the features that produce the mean.

The trunk applies dropout after every hidden ReLU (default probability `0.1`).
Dropout is active only in training mode, so `predict` and `evaluate` use the
full network. `HeteroscedasticModel.fit` also defaults Adam to
`weight_decay=1e-4`. Together these keep the variance head from memorising
noise across the 24 features; passing an explicit `MLPConfig` overrides both
defaults. The deterministic baseline keeps `dropout=0` and
`weight_decay=0`, so its reported numbers are unchanged.

`gaussian_nll_loss(mean, variance, target)` implements the Gaussian negative
log-likelihood from the [modeling guide](../../../docs/modeling.md):

```text
L = mean( 0.5 * ((y − μ)² / σ² + ln σ²) )
```

It is the maximum-likelihood objective for `y ~ N(μ(x), σ²(x))`: the
`(y − μ)² / σ²` term makes a miss cheap where the model is already uncertain,
and the `ln σ²` term stops the model from inflating every variance to reduce
that ratio. The function validates that the three tensors share one shape and
that the variance is strictly positive.

### The fitted estimator

`HeteroscedasticModel.fit(training_table, validation_table, config=...)` is
the probabilistic analogue of `BaselineModel.fit`. It follows the same leakage
boundary and determinism rules:

1. Fit a `FeatureScaler` on the training rows only.
2. Standardise the training and validation feature columns with it.
3. Record the training target's mean and population standard deviation as
   `target_statistics` and standardise both targets with them.
4. Seed PyTorch, build `HeteroscedasticPriceNet`, and train with Adam against
   `gaussian_nll_loss` in standardised units.
5. Early-stop on the validation NLL, restore the best epoch's weights, and
   return the fitted estimator with the scalers, config, history, column names,
   and row counts.

`predict(table)` returns `(mean, variance)`, two one-dimensional tensors: the
conditional mean in c/kWh and the conditional variance in (c/kWh)², mapped
back from standardised units with `target_statistics`. `evaluate` scores NLL
in c/kWh, so its values stay comparable across folds.
`evaluate(table)` returns a `DistributionMetrics` record with the mean NLL,
RMSE, MAE, `mean_target`, `mean_prediction`, and `mean_variance`; the last
three are diagnostic, not part of the objective. NLL is the early-stopping
signal and the primary probabilistic score; RMSE keeps the point-forecast
comparison with the baseline.

Checkpoints use `HeteroscedasticModel.save` / `load` with format
`fi_energy.heteroscedastic_price_net`, version 2, and otherwise mirror the
baseline payload: `state_dict`, config, scaler, history, feature and target
names, and row counts, plus `target_statistics`. Version 1 checkpoints were
trained on the raw target and are rejected.

Weight decay and dropout are implemented. `scripts/ablate_features.py` runs
the 3-tier feature ablation with this estimator; a dedicated fold-level
heteroscedastic training and checkpoint script remains.

---

## Metrics

For predictions `ŷ` and targets `y` over `n` rows:

```text
MSE  = (1/n) Σ (ŷᵢ − yᵢ)²          units: (c/kWh)²
RMSE = sqrt(MSE)                    units: c/kWh
MAE  = (1/n) Σ |ŷᵢ − yᵢ|            units: c/kWh
```

`RegressionMetrics` also returns `mean_target` and `mean_prediction`, which
show whether the model is systematically high or low. The heteroscedastic
estimator returns `DistributionMetrics` instead: the same RMSE, MAE, and means,
plus the Gaussian NLL and `mean_variance`.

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

Save the best-epoch weights of every fold:

```bash
uv run python scripts/train_baseline.py \
    --checkpoint-dir data/3y/models/checkpoints
```

Rank configurations by mean validation RMSE:

```bash
uv run python scripts/tune_baseline_hyperparameters.py --folds 1-3
uv run python scripts/tune_baseline_hyperparameters.py \
    --hidden-grid "16,8;32,16;64,32;128,64" \
    --learning-rate-grid "0.001;0.0005" \
    --batch-size-grid "128;256"
```

Programmatic use:

```python
import pyarrow.parquet as pq

from fi_energy.training import BaselineModel, MLPConfig, fold_tables

dataset = pq.read_table("data/3y/dataset/hourly_dataset.parquet")
training, validation = fold_tables(dataset, 1)
fitted = BaselineModel.fit(training, validation, config=MLPConfig())
metrics = fitted.evaluate(validation)

print(metrics.rmse, metrics.mae)
print(fitted.history.best_epoch, fitted.history.epochs_run)
```

The heteroscedastic analogue shares the call shape but returns two conditional
parameters and a distribution metric:

```python
from fi_energy.training import HeteroscedasticModel

fitted = HeteroscedasticModel.fit(training, validation)
mean, variance = fitted.predict(validation)
metrics = fitted.evaluate(validation)

print(metrics.nll, metrics.rmse, metrics.mean_variance)
fitted.save("data/3y/models/checkpoints/heteroscedastic_fold_01.pt")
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

`BaselineModel.fit` returns a `BaselineModel` that holds the trained network in
memory. Weights and biases are ordinary PyTorch parameters:

```python
fitted.neural_network.state_dict()        # every parameter, keyed by name
fitted.neural_network.network[0].weight   # first Linear layer's weight
fitted.neural_network.network[0].bias     # first Linear layer's bias
fitted.neural_network.network[-1].weight  # output layer (… → 1)
```

The metrics JSON holds configuration, history, scaler statistics, and metrics.
To persist the tensors themselves, save a checkpoint:

```python
from fi_energy.training import BaselineModel

path = fitted.save("data/3y/models/checkpoints/fold_01.pt")
restored = BaselineModel.load(path)
assert torch.equal(fitted.predict(table), restored.predict(table))
```

`save` writes a `.pt` payload containing the `state_dict`, `MLPConfig`, scaler
statistics, feature and target names, row counts, and `TrainingHistory`; the
write is atomic. `load` rebuilds the network from that metadata and calls
`load_state_dict` — no training table is needed. `torch.load` runs with
`weights_only=True`, but checkpoints are still trusted artifacts: do not load
one from an untrusted party. `*.pt` is gitignored.

`scripts/train_baseline.py --checkpoint-dir DIR` writes one best-epoch
checkpoint per selected fold as `DIR/fold_XX.pt` and records its path under
`checkpoint` in the fold's JSON. Without the flag, the metrics JSON is the
only output and the weights are discarded on exit.

The target model for this project — the heteroscedastic network with a mean
head, a variance head, and Gaussian NLL — is fitted by
`HeteroscedasticModel` in `mlp/heteroscedastic/model.py` (see above). It shares
the save/load contract with `BaselineModel` but uses the format string
`fi_energy.heteroscedastic_price_net`, so the two checkpoint kinds cannot be
confused. `scripts/ablate_features.py` fits it across the basic, domain, and
expanded feature tiers and writes `data/3y/models/feature_ablation.json`; the
[modeling guide](../../../docs/modeling.md) carries the aggregate result
tables, and the JSON artifact carries the per-fold and per-month detail. A
standalone fold-level heteroscedastic training script with checkpoints is
still to come.

---

## Hyperparameter tuning

`scripts/tune_baseline_hyperparameters.py` fits the Cartesian product of a
small grid over
the selected folds, aggregates validation RMSE and MAE, and ranks the
configurations by **mean validation RMSE** (lower is better; weighted RMSE
breaks ties). The default grid is `16,8;32,16;64,32;128,64` for hidden widths
with one learning rate (`0.001`), batch size (`256`), and weight decay (`0`),
so a default run compares capacity only. Each grid accepts semicolon-separated
values; hidden widths use commas inside one candidate:

```bash
uv run python scripts/tune_baseline_hyperparameters.py
uv run python scripts/tune_baseline_hyperparameters.py --folds 1-3 \
    --hidden-grid "2,2;16,8;32,16;64,32;128,64" \
    --learning-rate-grid "0.001;0.0005" \
    --batch-size-grid "128;256" \
    --weight-decay-grid "0;0.0001"
```

The output `data/3y/models/baseline_tuning.json` records the source, split,
search space, fixed settings, every candidate's per-fold results, and the
ranked summaries with `best` repeated at the top level. Seed policy matches
the training script: fold *k* uses base seed + *k*. The sweep reads only the
development folds through `fold_tables`, never the holdout.

Selecting widths on the validation folds and then refitting is sound; tuning
them on the holdout would not be. On the current dataset the default 12-fold
tuning run ranks `128,64` first at **2.84 ± 0.75 c/kWh**, ahead of the shipped
`64,32` default at 2.97 ± 0.90 and far ahead of a `2,2` bottleneck (about 5.1
c/kWh on fold 1), which underfits by collapsing 24 features into two units.
These are selection numbers measured on the validation folds, not holdout
estimates: the chosen width must still be confirmed once on the holdout.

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
  uncertainty head. Those belong to the heteroscedastic model, which
  `scripts/ablate_features.py` uses for the feature-comparison study.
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