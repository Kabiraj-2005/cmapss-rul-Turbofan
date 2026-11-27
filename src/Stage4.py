"""
Stage 4: health-stage CLASSIFICATION (0 = healthy, 1 = warning, 2 = critical).

Stage 1 showed the classes are imbalanced (~61% / 24% / 15%), so:
  * accuracy alone is misleading; report macro-F1 and per-class recall
  * compare class_weight=None vs class_weight="balanced"
The recall of class 2 (critical) is the number that matters operationally:
missing a critical engine is much worse than a false alarm.

Also compares a second approach: take the Stage 3 RUL regressor and threshold
its prediction (RUL <= 30 -> critical, <= 80 -> warning).

Features: the same ones Stage 3 chose (read from outputs/models/rul_regressor.joblib),
so run Stage3.py first.

Run from cmapss-rul/:  python src/Stage4.py
"""
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix,
                             ConfusionMatrixDisplay, f1_score, recall_score)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import Stage1
from Stage3 import add_rolling_features
from metrics import last_cycle_rows, save_results

LABELS = [0, 1, 2]
NAMES = ["healthy", "warning", "critical"]
SEED = Stage1.SEED


def rul_to_stage(rul, warn_at=80, crit_at=30):
    rul = np.asarray(rul)
    return np.where(rul <= crit_at, 2, np.where(rul <= warn_at, 1, 0))


def clf_report(y, p):
    rec = recall_score(y, p, labels=LABELS, average=None, zero_division=0)
    return {"accuracy": accuracy_score(y, p),
            "macro_F1": f1_score(y, p, labels=LABELS, average="macro", zero_division=0),
            "recall_healthy": rec[0], "recall_warning": rec[1], "recall_critical": rec[2]}


def get_models():
    return {
        "LogReg": make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)),
        "LogReg(balanced)": make_pipeline(StandardScaler(), LogisticRegression(
            max_iter=2000, class_weight="balanced")),
        "RandomForest": RandomForestClassifier(n_estimators=300, min_samples_leaf=5,
                                               max_features=0.33, n_jobs=-1, random_state=SEED),
        "RandomForest(balanced)": RandomForestClassifier(n_estimators=300, min_samples_leaf=5,
                                                         max_features=0.33, class_weight="balanced",
                                                         n_jobs=-1, random_state=SEED),
    }


def plot_cm(y, p, title, out):
    cm = confusion_matrix(y, p, labels=LABELS)
    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    ConfusionMatrixDisplay(cm, display_labels=NAMES).plot(ax=ax, cmap="Blues", colorbar=False)
    ax.set_title(title)
    plt.tight_layout()
    plt.savefig(out, dpi=150)
    plt.close()
    print("Saved", out)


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
    print("Test (last cycle) stage counts:", dict(zip(*np.unique(y_test, return_counts=True))))

    rows, best = [], None
    for name, model in get_models().items():
        model.fit(tr[cols], tr["stage"])
        v = clf_report(va["stage"], model.predict(va[cols]))
        rows.append({"model": name, **{f"val_{k}": x for k, x in v.items()}})
        if best is None or v["macro_F1"] > best[1]:
            best = (name, v["macro_F1"])
    save_results(rows, "outputs/stage4_val_results.csv")

    best_name = best[0]
    print(f"\nBest on validation (macro-F1): {best_name}")
    model = get_models()[best_name]
    model.fit(tr[cols], tr["stage"])
    plot_cm(va["stage"], model.predict(va[cols]), f"{best_name}: validation",
            "outputs/plots/stage4_cm_val.png")

    # Refit on all 100 engines, score on test (one row per engine, last cycle)
    model.fit(full[cols], full["stage"])
    p_clf = model.predict(te_last[cols])
    # Alternative: threshold the Stage 3 regressor (already fit on all 100 engines)
    p_reg = rul_to_stage(np.clip(bundle["model"].predict(te_last[cols]), 0, None))

    test_rows = [{"approach": f"classifier: {best_name}", **clf_report(y_test, p_clf)},
                 {"approach": "Stage 3 regressor + thresholds", **clf_report(y_test, p_reg)}]
    save_results(test_rows, "outputs/stage4_test_results.csv")
    print("\nClassifier on test:\n" + classification_report(
        y_test, p_clf, labels=LABELS, target_names=NAMES, zero_division=0))
    plot_cm(y_test, p_clf, f"{best_name}: test FD001", "outputs/plots/stage4_cm_test.png")
    plot_cm(y_test, p_reg, "Regressor + thresholds: test FD001",
            "outputs/plots/stage4_cm_test_regressor.png")

    joblib.dump({"model": model, "features": cols, "sensors": sensors, "window": w},
                "outputs/models/stage_classifier.joblib")
    print("Saved outputs/models/stage_classifier.joblib")


if __name__ == "__main__":
    main()
