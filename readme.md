# 🏈 NFL Draft Prediction — Combine Data

Machine learning pipeline that predicts the probability of a college player
being selected in the NFL Draft, based on their physical test results from
the NFL Combine (2009–2019).

Developed for the **GCI (Matsuo Lab)** course competition.

**Result: ~0.840 AUC on the leaderboard**, with leakage-free cross-validation
and a fully reproducible pipeline.

---

## 📋 Problem Overview

| | |
|---|---|
| **Task** | Binary classification (`Drafted`: 1/0) |
| **Metric** | ROC AUC over predicted probabilities |
| **Data** | ~2,800 training players: Combine physical tests (40-yard sprint, vertical jump, bench press, etc.), position, school, and age |
| **Main challenges** | Informative missing-value patterns + high-cardinality categorical feature (`School`, 236 values) |

---

## 🧠 Key Design Decisions

1. **Out-of-fold target encoding for `School`.** Each school's draft rate is
   estimated using only the training rows of each CV fold, with Bayesian
   smoothing, so no row's encoding ever depends on its own label. This keeps
   the cross-validation estimate aligned with leaderboard performance.

2. **Domain-knowledge features.** Physical composites that trees struggle to
   discover on their own with limited data: **Speed Score**
   (`weight × 200 / sprint⁴`), explosiveness (sum of jumps), agility vs.
   straight-line speed, BMI, and relative strength. The position-normalized
   Speed Score ended up as the most frequently used feature in the model.

3. **Position-relative z-scores.** Every physical metric is normalized
   against the mean and standard deviation of the player's position: a 4.9s
   sprint is elite for a lineman and disqualifying for a receiver.

4. **Missing values treated as signal.** Each skipped test generates a binary
   flag; `Age_missing` turned out to be the highest-gain feature in the model
   (1.8% draft rate when age is unrecorded vs. 76.5% when present). No
   imputation is performed: LightGBM and XGBoost handle `NaN` natively,
   learning the optimal branch for missing values at every split.

5. **Ensemble with seed averaging.** The final prediction is the rank average
   of LightGBM (hyperparameters tuned with Optuna) and XGBoost, each trained
   across 5 seeds × 5 folds = 25 models. Averaging ranks instead of raw
   probabilities is valid because AUC only depends on the ordering.

6. **Full reproducibility.** Fixed seeds for the Optuna sampler and all CV
   splits, plus a declarative Nix environment: two runs produce byte-identical
   submissions.

---

## ⚙️ Requirements

### Option A — Nix (recommended, reproducible)

Only [Nix](https://nixos.org/download) with flakes enabled is required.
The complete environment (Python 3.12, LightGBM, XGBoost, Optuna,
scikit-learn) is declared in `flake.nix`.

### Option B — pip

```bash
pip install pandas numpy scikit-learn lightgbm xgboost optuna
```

---

## 🚀 How to Run

**1. Place the data files** in the project root (not included in this
repository per competition rules):

```
.
├── competicion.py
├── flake.nix
├── train.csv   <- provided by the competition
└── test.csv    <- provided by the competition
```

**2. Enter the environment** (Nix option only):

```bash
nix develop
```

**3. Run the full pipeline:**

```bash
python competicion.py
```

The script executes three stages in order:

| Stage | Description | Approx. duration |
|---|---|---|
| `load_clean_data` | Loading, missing-value flags, domain features, z-scores | seconds |
| `tune_gradient_boosting` | Hyperparameter search with Optuna (50 trials, 5-fold CV) | ~5–10 min |
| `generar_predicciones` | 50-model ensemble (2 algorithms × 5 seeds × 5 folds) | ~10–20 min |

**4. Output:** `submission.csv` with columns `Id` and `Drafted` (percentile
ranks, AUC-equivalent to probabilities).

During execution, the script prints the out-of-fold AUC for each seed and for
the blend — an unbiased estimate of leaderboard performance:

```
seed 42: lgb=0.8351 | xgb=0.8322 | blend=0.8377
...
OOF averages -> lgb: 0.8349 | xgb: 0.8318 | blend: 0.8375
```

---

## 📈 Methodology Summary

The pipeline was built incrementally, validating each change against
out-of-fold AUC before adoption:

| Iteration | Change | Effect |
|---|---|---|
| Baseline | LightGBM with native categoricals + global target encoding | Starting point |
| Validation | Per-fold target encoding for `School` | CV aligned with leaderboard (~0.830) |
| Features | Domain composites, position z-scores, missing-value flags | Speed Score became the top feature |
| Final | Seed averaging + native NaN handling + XGBoost ensemble | **0.840 leaderboard** |

---

## 📁 Project Structure

```
.
├── competicion.py   # full pipeline: data -> tuning -> ensemble -> CSV
├── flake.nix        # reproducible environment (Nix)
├── .gitignore       # excludes data files and submissions
└── README.md
```

## 📝 License

Educational project. The dataset belongs to the GCI course competition and is
not redistributed in this repository.