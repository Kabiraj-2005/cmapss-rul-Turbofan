"""
Stage 6: health-stage classifiers - Logistic Regression, Random Forest, SVM, KNN,
each BEFORE (default settings) and AFTER tuning with GridSearchCV.

Why: Stage 4 picked a classifier from a small fixed list. This stage compares
the four course classifiers fairly: same features (the ones Stage 3 chose),
same split, every model scaled inside a Pipeline, tuned with GroupKFold over
training ENGINES, and scored on macro-F1 because the classes are imbalanced.

Steps
  1. Before: default model fit on the 80 training engines, scored on the 20 val engines.
  2. After: GridSearchCV(GroupKFold(5), scoring="f1_macro"), best model scored on val.
  3. Test: refit each tuned model on all 100 training engines, score once on the
     100 test engines at their last cycle.

SVC timing: one SVC fit on the ~16.8k training rows took 1-9 s here, so the
full grid ran without subsampling.

Run from cmapss-rul/:  python src/Stage6_classifiers.py
"""
import json

import joblib
import matplotlib
matplotlib.use("Agg")
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, GroupKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

import Stage1
from Stage3 import add_rolling_features
from Stage4 import rul_to_stage, clf_report, plot_cm
from metrics import last_cycle_rows, save_results

SEED = Stage1.SEED


def pipe(model):
    # Scaling is inside the pipeline so GridSearchCV refits the scaler on each
    # training fold only. RF doesn't need scaling, but keeping every model in
    # the same shape makes the comparison fair and the code uniform.
    return Pipeline([("scale", StandardScaler()), ("model", model)])


# (default model, grid). KNN has no class_weight option: it just votes among
# neighbours, and with ~61% healthy rows the neighbourhoods near class
# boundaries are dominated by the majority classes. Watch its critical recall.
MODELS = {
    "LogReg": (LogisticRegression(max_iter=2000, class_weight="balanced"),
               {"model__C": [0.01, 0.1, 1, 10]}),
    # n_jobs=1 (not -1) for the forest: GridSearchCV already runs folds on every core,
    # and a parallel forest inside a parallel search is nested parallelism (slower,
    # and floods the log with sklearn warnings). RF results don't depend on n_jobs.
    "RandomForest": (RandomForestClassifier(n_estimators=100, class_weight="balanced",
                                            random_state=SEED, n_jobs=1),
                     {"model__n_estimators": [100, 300], "model__max_depth": [None, 10, 20],
                      "model__min_samples_leaf": [1, 5]}),
    "SVM": (SVC(class_weight="balanced", random_state=SEED),
            {"model__C": [0.1, 1, 10], "model__kernel": ["rbf", "linear"]}),
    "KNN": (KNeighborsClassifier(),
            {"model__n_neighbors": [3, 5, 11, 21, 41], "model__weights": ["uniform", "distance"]}),
}


def main():
    bundle = joblib.load("outputs/models/rul_regressor.joblib")
    cols, sensors, w = bundle["features"], bundle["sensors"], bundle["window"]

    full_df, train_df, val_df, _ = Stage1.prepare()
    test_df = Stage1.load_test_fd001()
    tr, _ = add_rolling_features(train_df, sensors, w)
    va, _ = add_rolling_features(val_df, sensors, w)
    full, _ = add_rolling_features(full_df, sensors, w)
    te, _ = add_rolling_features(test_df, sensors, w)
    te_last = last_cycle_rows(te)
    y_test = rul_to_stage(te_last["RUL"])

    # Leakage guards: no engine in both train and val; test = one row per engine.
    assert set(tr["unit"]).isdisjoint(set(va["unit"]))
    assert len(te_last) == 100

    tuning_rows, test_rows = [], []
    for name, (model, grid) in MODELS.items():
        # 1. before
        before = clf_report(va["stage"], pipe(clone(model)).fit(tr[cols], tr["stage"]).predict(va[cols]))

        # 2. after: groups=unit, so CV folds never split an engine
        gs = GridSearchCV(pipe(clone(model)), grid, cv=GroupKFold(n_splits=5),
                          scoring="f1_macro", n_jobs=-1)
        gs.fit(tr[cols], tr["stage"], groups=tr["unit"])
        after = clf_report(va["stage"], gs.best_estimator_.predict(va[cols]))
        print(f"{name}: before val macro-F1={before['macro_F1']:.3f} -> after {after['macro_F1']:.3f}"
              f"  best={gs.best_params_}")
        tuning_rows.append({
            "model": name, "best_params": json.dumps(gs.best_params_), "cv_macro_F1": gs.best_score_,
            "before_val_macro_F1": before["macro_F1"], "after_val_macro_F1": after["macro_F1"],
            "before_val_recall_critical": before["recall_critical"],
            "after_val_recall_critical": after["recall_critical"],
            "before_val_accuracy": before["accuracy"], "after_val_accuracy": after["accuracy"]})

        # 3. test: same best params, refit on all 100 training engines
        final = clone(gs.best_estimator_).fit(full[cols], full["stage"])
        pred = final.predict(te_last[cols])
        test_rows.append({"model": name, "best_params": json.dumps(gs.best_params_),
                          **clf_report(y_test, pred)})
        plot_cm(y_test, pred, f"Stage 6 {name} (tuned): test FD001",
                f"outputs/plots/stage6_cm_test_{name}.png")

    save_results(tuning_rows, "outputs/stage6_tuning_before_after.csv")
    res = save_results(test_rows, "outputs/stage6_test_results.csv")

    def winners(col):
        top = res[col].max()
        return " and ".join(res.loc[res[col] == top, "model"]) + f" ({top:.3f})"
    print(f"\nInterpretation: best test macro-F1 = {winners('macro_F1')}; "
          f"best critical recall = {winners('recall_critical')}.")
    tun = pd.DataFrame(tuning_rows)
    delta = (tun["after_val_macro_F1"] - tun["before_val_macro_F1"]).abs().max()
    print(f"  Tuning moved val macro-F1 by at most {delta:.3f}: the defaults were already sensible,")
    print("  and CV picks the best params for the 80 training engines, not for these 20 val engines.")
    print("  Macro-F1 averages all three classes, so a model can win it by being good on healthy/warning")
    print("  while another model catches more critical engines at the cost of more false alarms.")
    print("  With only 25 critical test engines, one engine = 0.04 recall, so small gaps are noise.")


if __name__ == "__main__":
    main()
