# Supervised Learning Challenge — 3rd place (0.9453)

My final solution to the CS 5361/6361 (UTEP, Fall 2026) Supervised Learning Challenge on CodaBench:
three anonymized tabular prediction tasks, scored together. **Final test score 0.9453, 3rd place.**

> **Core idea:** understand the data first, then let cross-validation — not the leaderboard — make every decision.

## The problem

Three independent datasets with every column renamed (`feature_01`, `feature_02`, …) and random
noise columns mixed in. Predict the target for unseen rows.

| Task | Type | Rows (train) | What it turned out to be | Metric |
|---|---|---|---|---|
| T1 | Regression | 721 | Concrete compressive strength from mix recipe and age | R² |
| T2 | Binary classification | 7,000 | Stability of a simulated 4-node power grid | Balanced accuracy |
| T3 | 7-class classification | 9,527 | Dry bean variety from shape measurements | Balanced accuracy |

Each metric is normalized so chance = 0 and perfect = 1; the final score is their average.

## Approach

**1. Removing irrelevant features.** Every column was ranked by mutual information and by
permutation importance (random forest). Columns near zero on both were dropped — 3 in T1, 7 in T2,
3 in T3 — and a drop was kept only if cross-validation improved. In T2 this alone raised balanced
accuracy from 0.950 to 0.972.

**2. Using the structure of the data.**
- **T2 symmetry.** The value ranges and an exact identity (`f07 = −(f08 + f09 + f10)`, a power
  balance) identified T2 as a power grid with one producer and three consumers. Relabelling the
  consumers can't change stability, so the model trains on all 6 consumer orderings and averages its
  prediction over them: 0.977 → 0.986.
- **T2 physics feature.** Reaction time × price elasticity (τ·g) per node — won on 10 of 10 CV folds.
- **T1 domain features.** Concrete mix ratios (water/cement, water/binder, aggregate/binder,
  log(age), …) and a log-transformed target.

**3. Avoiding overfitting.**
- 5-fold cross-validation chose every model, feature and hyperparameter; the leaderboard was only
  used to confirm.
- Small gains were compared fold by fold and re-checked on fresh folds that played no part in
  choosing them; several apparent improvements failed this check and were dropped.
- Augmentation and scaling happen inside the training folds only (no leakage).
- Final models were retrained on train + released validation labels.

## Final models (`solution.py`)

| Task | Model | Details |
|---|---|---|
| T1 | Gradient-boosting ensemble | Average of two ensembles (GradientBoosting ×2 + HistGradientBoosting; GradientBoosting + CatBoost), 3 seeds each |
| T2 | Symmetric RBF SVM | Features τ, g, τ·g per node; trained and predicted over 6 consumer orderings; average of two SVMs (C=300, γ=0.03 and C=1000, γ=0.02) |
| T3 | RBF SVM | StandardScaler + SVC (C=100, γ=0.03), balanced class weights, chosen by grid search |

## Results

| | CV estimate | Final test |
|---|---|---|
| T1 R² | 0.941 | 0.937 |
| T2 balanced accuracy | 0.991 | 0.987 |
| T3 balanced accuracy | 0.944 | 0.936 |
| **Aggregate** | **0.952** | **0.9453** |

Every task landed within 0.008 of its cross-validation estimate.

**How the score developed:** baseline 0.921 → noise removal 0.945 → T2 symmetry 0.952 →
averaged T1 ensembles 0.953 (validation leaderboard) → final test 0.9453. More than 50 further
variants (XGBoost, LightGBM, neural networks including a permutation-invariant DeepSets model,
extra features, blends) were tested; none beat this model on fresh folds.

## Running the code

The competition data is **not included** (the competition terms do not allow redistribution).
With access to it, place the files next to `solution.py`:

```
public_data/task{1,2,3}_train.csv, task{1,2,3}_val.csv
test-input-data/task{1,2,3}_test.csv
test-input-data/validationlabels/task{1,2,3}_labels.csv
```

Then:

```bash
pip install -r requirements.txt
python solution.py     # prints CV scores, writes task*_predictions.csv and submission.zip
```

## Lessons

1. Look at the data before choosing a model — it revealed both the noise and the grid's symmetry.
2. Cleaning the data gave a bigger jump than any change of model.
3. Domain knowledge (physics, concrete engineering) beat generic tuning.
4. Trust cross-validation over the leaderboard; small "gains" are often noise.
