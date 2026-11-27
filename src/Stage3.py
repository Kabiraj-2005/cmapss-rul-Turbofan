"""
Stage 3: feature engineering + tuning for RUL regression.

Idea: one cycle is noisy. Degradation is a TREND, so give the model each
sensor's recent history: a rolling mean and rolling std over the last W cycles
of the SAME engine (groupby("unit"), so windows never mix engines and only use
past cycles, which is also all you would have in real life).

Steps
  1. Feature-set ablation with a fixed model (GradientBoosting) on the val split:
       raw  |  raw + rolling(W)  for W in {5, 10, 20, 30}  |  best + cycle
  2. Hyper-parameter tuning with GroupKFold on the 80 training engines
     (groups = unit, the cross-validation version of split_by_unit).
  3. Pick the best model on validation, refit on ALL 100 training engines,
     score once on the official test set, save model + plots.

Run from cmapss-rul/:  python src/Stage3.py
"""
import json
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor, HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold, GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

import Stage1
from metrics import regression_report, last_cycle_rows, save_results
from Stage2 import plot_test_predictions

TARGET = "RUL_capped"
SEED = Stage1.SEED
SENSOR_COLS_FOR_ROLLING = None  # filled from Stage 1's kept list (sensors only)


def add_rolling_features(df, sensors, window):
    """Per-engine rolling mean/std over the last `window` cycles (causal)."""
    df = df.sort_values(["unit", "cycle"]).copy()
    g = df.groupby("unit")[sensors]
    means = g.rolling(window, min_periods=1).mean().reset_index(level=0, drop=True)
    stds = g.rolling(window, min_periods=1).std().reset_index(level=0, drop=True).fillna(0.0)
    df[[f"{s}_mean{window}" for s in sensors]] = means[sensors].values
    df[[f"{s}_std{window}" for s in sensors]] = stds[sensors].values
    return df, [f"{s}_mean{window}" for s in sensors] + [f"{s}_std{window}" for s in sensors]


def hgb(seed=SEED, **kw):
    params = dict(max_iter=300, learning_rate=0.05, random_state=seed)
    params.update(kw)
    return Pipeline([("scale", StandardScaler()), ("model", HistGradientBoostingRegressor(**params))])


def fit_eval(model, tr, va, cols):
    model.fit(tr[cols], tr[TARGET])
    pred = np.clip(model.predict(va[cols]), 0, None)
    return regression_report(va[TARGET], pred)


def plot_engine_trajectories(model, df, cols, units, out, title):
    fig, axes = plt.subplots(1, len(units), figsize=(4.5 * len(units), 4), sharey=True)
    for ax, u in zip(np.atleast_1d(axes), units):
        e = df[df["unit"] == u]
        ax.plot(e["cycle"], e[TARGET], "k-", label="true (capped)")
        ax.plot(e["cycle"], np.clip(model.predict(e[cols]), 0, None), "-", alpha=0.8, label="predicted")
        ax.set_title(f"engine {u}")
        ax.set_xlabel("cycle")
    np.atleast_1d(axes)[0].set_ylabel("RUL")
    np.atleast_1d(axes)[0].legend()
    fig.suptitle(title)
    plt.tight_layout()
    plt.savefig(out, dpi=150)
    plt.close()
    print("Saved", out)


def main():
    full_df, train_df, val_df, feature_cols = Stage1.prepare()
    test_df = Stage1.load_test_fd001()
    sensors = [c for c in feature_cols if c.startswith("s")]

    # ---------- 1. feature-set ablation ----------
    ablation = [{"features": "raw", "n_features": len(feature_cols),
                 **{f"val_{k}": v for k, v in fit_eval(hgb(), train_df, val_df, feature_cols).items()}}]
    best_w, best_rmse = None, np.inf
    for w in (5, 10, 20, 30):
        tr, cols_w = add_rolling_features(train_df, sensors, w)
        va, _ = add_rolling_features(val_df, sensors, w)
        cols = feature_cols + cols_w
        r = fit_eval(hgb(), tr, va, cols)
        ablation.append({"features": f"raw+rolling{w}", "n_features": len(cols),
                         **{f"val_{k}": v for k, v in r.items()}})
        if r["RMSE"] < best_rmse:
            best_w, best_rmse = w, r["RMSE"]

    tr, cols_w = add_rolling_features(train_df, sensors, best_w)
    va, _ = add_rolling_features(val_df, sensors, best_w)
    base_cols = feature_cols + cols_w
    r = fit_eval(hgb(), tr, va, base_cols + ["cycle"])
    ablation.append({"features": f"raw+rolling{best_w}+cycle", "n_features": len(base_cols) + 1,
                     **{f"val_{k}": v for k, v in r.items()}})
    use_cycle = r["RMSE"] < best_rmse
    final_cols = base_cols + (["cycle"] if use_cycle else [])
    save_results(ablation, "outputs/stage3_feature_ablation.csv")
    print(f"\nChosen features: raw + rolling window {best_w}" + (" + cycle" if use_cycle else ""))

    # ---------- 2. tuning with GroupKFold on training engines ----------
    cv = GroupKFold(n_splits=5)
    searches = {
        "Ridge": (Pipeline([("scale", StandardScaler()), ("model", Ridge())]),
                  {"model__alpha": [0.1, 1, 10, 100]}),
        "RandomForest": (Pipeline([("scale", StandardScaler()), ("model", RandomForestRegressor(
                            n_estimators=200, n_jobs=-1, random_state=SEED))]),
                         {"model__min_samples_leaf": [5, 20], "model__max_features": [0.33, 1.0]}),
        "GradientBoosting": (hgb(),
                             {"model__learning_rate": [0.03, 0.1],
                              "model__max_leaf_nodes": [15, 31],
                              "model__min_samples_leaf": [20, 100]}),
    }
    rows, fitted = [], {}
    for name, (pipe, grid) in searches.items():
        gs = GridSearchCV(pipe, grid, cv=cv, scoring="neg_root_mean_squared_error", n_jobs=1)
        gs.fit(tr[final_cols], tr[TARGET], groups=tr["unit"])
        pred = np.clip(gs.best_estimator_.predict(va[final_cols]), 0, None)
        v = regression_report(va[TARGET], pred)
        rows.append({"model": name, "best_params": json.dumps(gs.best_params_),
                     "cv_RMSE": -gs.best_score_, **{f"val_{k}": x for k, x in v.items()}})
        fitted[name] = (gs.best_estimator_, v["RMSE"])
        print(f"{name}: cv RMSE={-gs.best_score_:.2f}, val RMSE={v['RMSE']:.2f}, params={gs.best_params_}")
    save_results(rows, "outputs/stage3_tuning_results.csv")

    # ---------- 3. refit best on all 100 engines, score on test ----------
    best_name = min(fitted, key=lambda k: fitted[k][1])
    best_model = fitted[best_name][0]
    plot_engine_trajectories(best_model, va, final_cols, sorted(va["unit"].unique())[:4],
                             "outputs/plots/stage3_val_trajectories.png",
                             f"Stage 3 {best_name}: predicted RUL along validation engines")

    full_feat, _ = add_rolling_features(full_df, sensors, best_w)
    test_feat, _ = add_rolling_features(test_df, sensors, best_w)
    best_model.fit(full_feat[final_cols], full_feat[TARGET])
    test_last = last_cycle_rows(test_feat)
    test_pred = np.clip(best_model.predict(test_last[final_cols]), 0, None)
    t = regression_report(test_last[TARGET], test_pred)
    print(f"\nFINAL ({best_name}, refit on all 100 train engines) on test FD001: "
          + ", ".join(f"{k}={v:.3f}" for k, v in t.items()))

    pd.DataFrame({"unit": test_last["unit"].values, "true_RUL": test_last["RUL"].values,
                  "true_RUL_capped": test_last[TARGET].values, "pred_RUL": test_pred}
                 ).to_csv("outputs/stage3_test_predictions.csv", index=False)
    pd.DataFrame([{"model": best_name, "window": best_w, "use_cycle": use_cycle,
                   **{f"test_{k}": v for k, v in t.items()}}]
                 ).to_csv("outputs/stage3_final_test.csv", index=False)
    plot_test_predictions(test_last[TARGET].values, test_pred,
                          f"Stage 3 final ({best_name}) on test FD001",
                          "outputs/plots/stage3_test_predictions.png")

    Path("outputs/models").mkdir(parents=True, exist_ok=True)
    joblib.dump({"model": best_model, "features": final_cols, "sensors": sensors,
                 "window": best_w}, "outputs/models/rul_regressor.joblib")
    print("Saved outputs/models/rul_regressor.joblib")


if __name__ == "__main__":
    main()
