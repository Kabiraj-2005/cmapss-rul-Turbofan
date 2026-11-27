"""
Stage 2: baseline RUL regression on raw (per-cycle) features.

Target: RUL_capped (see Stage1.add_rul for why).
Models: Linear Regression, Ridge, Random Forest, Gradient Boosting.
Each model is a Pipeline(StandardScaler -> model), so the scaler is always
fit on the training data only (same rule as Stage1.scale / DJFWQ03).

Evaluation:
  * validation engines (20 held-out units), all cycles
  * official test set: one prediction per engine at its LAST cycle,
    compared with RUL_FD001.txt (true RUL capped at 125, the usual convention)

Run from cmapss-rul/:  python src/Stage2.py
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.ensemble import RandomForestRegressor, HistGradientBoostingRegressor
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import Stage1
from metrics import regression_report, last_cycle_rows, save_results

TARGET = "RUL_capped"


def val_metrics(report):
    """Prefix validation metrics with val_. NASA is renamed because on validation
    it is summed over EVERY row (~3,850), while on test it is summed over 100
    last-cycle rows, so the two numbers are not comparable."""
    return {("val_NASA_sum_all_rows" if k == "NASA" else f"val_{k}"): x
            for k, x in report.items()}


def get_models(seed=Stage1.SEED):
    return {
        "LinearRegression": make_pipeline(StandardScaler(), LinearRegression()),
        "Ridge(alpha=1)": make_pipeline(StandardScaler(), Ridge(alpha=1.0)),
        "RandomForest": make_pipeline(StandardScaler(), RandomForestRegressor(
            n_estimators=200, min_samples_leaf=5, n_jobs=-1, random_state=seed)),
        "GradientBoosting": make_pipeline(StandardScaler(), HistGradientBoostingRegressor(
            max_iter=300, learning_rate=0.05, random_state=seed)),
    }


def plot_test_predictions(y_true, y_pred, title, out):
    order = np.argsort(y_true)
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    axes[0].plot(np.asarray(y_true)[order], "o-", ms=3, label="true RUL")
    axes[0].plot(np.asarray(y_pred)[order], "o", ms=3, alpha=0.7, label="predicted")
    axes[0].set_xlabel("test engine (sorted by true RUL)")
    axes[0].set_ylabel("RUL (cycles)")
    axes[0].legend()
    axes[0].set_title(title)
    axes[1].scatter(y_true, y_pred, s=12)
    lim = [0, max(np.max(y_true), np.max(y_pred)) + 5]
    axes[1].plot(lim, lim, "k--", lw=1)
    axes[1].set_xlabel("true RUL")
    axes[1].set_ylabel("predicted RUL")
    axes[1].set_title("predicted vs true (dashed = perfect)")
    plt.tight_layout()
    plt.savefig(out, dpi=150)
    plt.close()
    print("Saved", out)


def main():
    _, train_df, val_df, feature_cols = Stage1.prepare()
    test_df = Stage1.load_test_fd001()
    test_last = last_cycle_rows(test_df)

    rows, best = [], None
    for name, model in get_models().items():
        model.fit(train_df[feature_cols], train_df[TARGET])
        val_pred = np.clip(model.predict(val_df[feature_cols]), 0, None)
        test_pred = np.clip(model.predict(test_last[feature_cols]), 0, None)
        v = regression_report(val_df[TARGET], val_pred)
        t = regression_report(test_last[TARGET], test_pred)
        rows.append({"model": name,
                     **val_metrics(v),
                     **{f"test_{k}": x for k, x in t.items()}})
        if best is None or v["RMSE"] < best[1]:
            best = (name, v["RMSE"], test_pred)

    save_results(rows, "outputs/stage2_baseline_results.csv")
    name, _, test_pred = best
    print(f"\nBest on validation: {name}")
    plot_test_predictions(test_last[TARGET].values, test_pred,
                          f"Stage 2 best baseline ({name}) on test FD001",
                          "outputs/plots/stage2_test_predictions.png")


if __name__ == "__main__":
    main()
