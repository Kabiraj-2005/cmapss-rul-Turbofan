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
    return Pipeline([("scale", StandardScaler()), ("model", model)])


MODELS = {
    "LogReg": (LogisticRegression(max_iter=2000, class_weight="balanced"),
               {"model__C": [0.01, 0.1, 1, 10]}),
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

    assert set(tr["unit"]).isdisjoint(set(va["unit"]))
    assert len(te_last) == 100

    tuning_rows, test_rows = [], []
    for name, (model, grid) in MODELS.items():
        before = clf_report(va["stage"], pipe(clone(model)).fit(tr[cols], tr["stage"]).predict(va[cols]))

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
