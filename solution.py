"""Final solution (3rd place, test score 0.9453) for the CS 5361/6361 Supervised Learning Challenge.

All models are trained on train + released validation labels and predict the test set.

T1 (concrete strength, regression): concrete mix-ratio features; average of two gradient-boosting
    ensembles (GradientBoosting x2 + HistGradientBoosting; GradientBoosting + CatBoost), several
    members on a log target, every member averaged over 3 seeds.
T2 (grid stability, binary): the data is a simulated 4-node power grid (one producer, three
    consumers): producer (tau, g) = (f02, f11); consumers (f03, f13), (f04, f14), (f05, f15).
    f07 == -(f08 + f09 + f10) exactly (power balance) confirms the mapping. The consumers are
    interchangeable, so SymmetricSVC trains on all 6 consumer orderings and averages its decision
    over them; per-node features tau, g, tau*g; average of two RBF SVMs.
T3 (bean variety, 7 classes): StandardScaler + RBF SVM, balanced class weights, grid-searched.

Noise columns (near-zero mutual information and permutation importance) are dropped per task.

Run:  python solution.py
Data (not included): public_data/ and test-input-data/ next to this file, see README.md.
Output (in this directory): task{1,2,3}_predictions.csv, submission.zip
"""
import zipfile
from itertools import permutations
from pathlib import Path

import numpy as np
import pandas as pd
from catboost import CatBoostRegressor
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.compose import TransformedTargetRegressor
from sklearn.ensemble import GradientBoostingRegressor, HistGradientBoostingRegressor, VotingRegressor
from sklearn.model_selection import GridSearchCV, RepeatedKFold, StratifiedKFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

HERE = Path(__file__).resolve().parent
DATA = HERE / "public_data"
FINAL = HERE / "test-input-data"  # test features + released validation labels
SEED = 0

# Noise columns: ~0 mutual information and ~0 permutation importance.
DROP = {
    1: ["feature_05", "feature_07", "feature_10"],
    2: ["feature_01", "feature_06", "feature_07", "feature_08", "feature_09", "feature_10", "feature_12"],
    3: ["feature_03", "feature_08", "feature_18"],
}


def load(t):
    """Training data = train + labelled val; prediction target = test features."""
    train = pd.read_csv(DATA / f"task{t}_train.csv")
    val = pd.read_csv(DATA / f"task{t}_val.csv")
    val["target"] = pd.read_csv(FINAL / "validationlabels" / f"task{t}_labels.csv")["target"]
    full = pd.concat([train, val], ignore_index=True)
    test = pd.read_csv(FINAL / f"task{t}_test.csv")
    X = full.drop(columns=["target"] + DROP[t])
    y = full["target"]
    V = test.drop(columns=DROP[t])
    return X, y, V


def t1_features(d):
    """Concrete mix ratios (f01 cement, f02 slag, f03 fly ash, f04 water, f06 superplasticizer,
    f08 coarse agg, f09 fine agg, f11 age)."""
    d = d.copy()
    binder = d["feature_01"] + d["feature_02"] + d["feature_03"]
    d["binder"] = binder
    d["water_cement"] = d["feature_04"] / d["feature_01"]
    d["water_binder"] = d["feature_04"] / binder
    d["sp_binder"] = d["feature_06"] / binder
    d["fine_coarse"] = d["feature_09"] / d["feature_08"]
    d["agg_binder"] = (d["feature_09"] + d["feature_08"]) / binder
    d["log_age"] = np.log1p(d["feature_11"])
    return d


T1_SEEDS = (SEED, SEED + 10, SEED + 20)


def t1_model(seeds=T1_SEEDS):
    """Average of two T1 ensembles (A and B below); every member is repeated once per seed."""

    def log_target(model):
        return TransformedTargetRegressor(model, func=np.log1p, inverse_func=np.expm1)

    def gbr(depth, seed):
        return GradientBoostingRegressor(
            n_estimators=2000, learning_rate=0.02, max_depth=depth, subsample=0.8, random_state=seed,
        )

    # Ensemble A: GradientBoosting (log target) + GradientBoosting + HistGradientBoosting
    v02 = VotingRegressor([m for s in seeds for m in (
        (f"gbr_log{s}", log_target(gbr(4, s))),
        (f"gbr{s}", gbr(4, s + 1)),
        (f"hgb{s}", HistGradientBoostingRegressor(
            max_iter=2000, learning_rate=0.02, max_leaf_nodes=15, min_samples_leaf=5,
            l2_regularization=1.0, random_state=s,
        )),
    )])
    # Ensemble B: GradientBoosting (log target) + CatBoost (log target)
    v03 = VotingRegressor([m for s in seeds for m in (
        (f"gbr{s}", log_target(gbr(3, s))),
        (f"cat{s}", log_target(CatBoostRegressor(
            iterations=3000, learning_rate=0.03, depth=6, l2_leaf_reg=3,
            verbose=0, thread_count=1, random_seed=s,
        ))),
    )])
    # The two are tied in CV, so average them rather than bet on either one.
    return VotingRegressor([("v02", v02), ("v03", v03)])


def task1():
    X, y, V = load(1)
    X, V = t1_features(X), t1_features(V)
    model = t1_model()
    cv = RepeatedKFold(n_splits=5, n_repeats=3, random_state=SEED)
    scores = cross_val_score(model, X, y, cv=cv, scoring="r2", n_jobs=-1)
    print(f"T1 ensemble R2: {scores.mean():.4f} +/- {scores.std():.4f}")
    return model.fit(X, y).predict(V), max(0.0, scores.mean())


def svc(**params):
    return make_pipeline(StandardScaler(), SVC(class_weight="balanced", **params))


T2_PRODUCER = ["feature_02", "feature_11"]
T2_CONSUMERS = [["feature_03", "feature_13"], ["feature_04", "feature_14"], ["feature_05", "feature_15"]]


class SymmetricSVC(BaseEstimator, ClassifierMixin):
    """SVC made invariant to relabelling the three consumer nodes.

    fit: train on all 6 consumer orderings (6x data), one SVC per (C, gamma) pair in
    `params`. decision_function: average over the 6 orderings and over those SVCs.
    Augmentation happens inside fit, so CV never leaks scored rows.
    """

    def __init__(self, params=((300, 0.03), (1000, 0.02))):
        self.params = params

    @staticmethod
    def _orderings(X):
        for perm in permutations(range(3)):
            nodes = [T2_PRODUCER] + [T2_CONSUMERS[i] for i in perm]
            # per node: tau, g, tau*g
            yield np.hstack([
                np.column_stack([X[tau], X[g], X[tau] * X[g]]) for tau, g in nodes
            ])

    def fit(self, X, y):
        y = np.asarray(y)
        self.classes_ = np.unique(y)
        Xa, ya = np.vstack(list(self._orderings(X))), np.tile(y, 6)
        self.models_ = [svc(C=C, gamma=gamma).fit(Xa, ya) for C, gamma in self.params]
        return self

    def decision_function(self, X):
        views = list(self._orderings(X))
        return np.mean([m.decision_function(a) for m in self.models_ for a in views], axis=0)

    def predict(self, X):
        return self.classes_[(self.decision_function(X) > 0).astype(int)]


def task2():
    X, y, V = load(2)
    model = SymmetricSVC()
    cv = StratifiedKFold(5, shuffle=True, random_state=SEED)
    scores = cross_val_score(model, X, y, cv=cv, scoring="balanced_accuracy", n_jobs=-1)
    print(f"T2 symmetric SVC BA: {scores.mean():.4f} +/- {scores.std():.4f}")
    return model.fit(X, y).predict(V).astype(int), max(0.0, (scores.mean() - 0.5) / 0.5)


def task3():
    X, y, V = load(3)
    cv = StratifiedKFold(5, shuffle=True, random_state=SEED)
    grid = GridSearchCV(
        svc(),
        {"svc__C": [3, 10, 30, 100], "svc__gamma": ["scale", 0.03, 0.1]},
        cv=cv, scoring="balanced_accuracy", n_jobs=-1,
    ).fit(X, y)
    ba = grid.best_score_
    print(f"T3 SVC BA: {ba:.4f} {grid.best_params_}")
    return grid.predict(V).astype(int), max(0.0, (ba - 1 / 7) / (1 - 1 / 7))


def main():
    p1, n1 = task1()
    p2, n2 = task2()
    p3, n3 = task3()

    print(f"\nCV normalized: T1={n1:.4f}  T2={n2:.4f}  T3={n3:.4f}")
    print(f"CV aggregate estimate: {(n1 + n2 + n3) / 3:.4f}")

    files = []
    for t, pred in ((1, p1), (2, p2), (3, p3)):
        path = HERE / f"task{t}_predictions.csv"
        pd.DataFrame({"target": pred}).to_csv(path, index=False)
        files.append(path)

    with zipfile.ZipFile(HERE / "submission.zip", "w") as z:
        for path in files:
            z.write(path, arcname=path.name)  # CSVs at zip root
    print(f"Wrote {HERE / 'submission.zip'}")


if __name__ == "__main__":
    main()
