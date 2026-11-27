"""
Stage 5: PCA - which sensors carry the degradation signal?

What it does
  1. Fits StandardScaler -> PCA on the 80 TRAINING engines (sensor columns only).
  2. Explained variance (scree plot) and k_cut = smallest k reaching 90% variance.
  3. PC1-PC2 (and PC1-PC2-PC3) scatter coloured by health stage.
  4. Loadings: which sensors build PC1, and does PC1 track RUL?
  5. Experiment: Ridge / Lasso on raw sensors vs on k principal components.
  6. Saves the fitted scaler+PCA so Stage 8 (K-Means) can reuse it.

Why sensors only (no op1): op1 is an operating SETTING, not a degradation
signal, and in FD001 it is just noise around a single operating condition.
The question here is "which SENSORS carry the degradation signal".

Leakage: scaler and PCA are fit on training engines only, inside a Pipeline.

Run from cmapss-rul/:  python src/Stage5_pca.py
"""
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.decomposition import PCA
from sklearn.linear_model import Lasso, Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

import Stage1
from Stage2 import val_metrics
from Stage4 import NAMES
from metrics import regression_report, last_cycle_rows, save_results

SEED = Stage1.SEED
TARGET = "RUL_capped"
STAGE_COLORS = {0: "tab:green", 1: "tab:orange", 2: "tab:red"}


def sample_rows(df, n=5000, seed=SEED):
    # Plotting 16k points just makes one blob; a seeded sample keeps plots readable.
    return df.sample(n=min(n, len(df)), random_state=seed)


def plot_scree(var_df, out):
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.bar(var_df["component"], var_df["explained_variance_ratio"], label="per component")
    ax.plot(var_df["component"], var_df["cumulative"], "o-", color="black", label="cumulative")
    ax.axhline(0.90, ls="--", color="tab:red", lw=1, label="90%")
    ax.axhline(0.95, ls="--", color="tab:purple", lw=1, label="95%")
    ax.set_xticks(var_df["component"])
    ax.set_xlabel("principal component")
    ax.set_ylabel("explained variance ratio")
    ax.set_title("Stage 5: PCA scree plot (15 sensors, training engines)")
    ax.legend()
    plt.tight_layout()
    plt.savefig(out, dpi=150)
    plt.close()
    print("Saved", out)


def plot_pcs_by_stage(scores, stages, out_2d, out_3d):
    fig, ax = plt.subplots(figsize=(8, 6))
    for s in (0, 1, 2):
        m = stages == s
        ax.scatter(scores[m, 0], scores[m, 1], s=5, alpha=0.5, c=STAGE_COLORS[s], label=NAMES[s])
    ax.set_xlabel("PC1")
    ax.set_ylabel("PC2")
    ax.set_title("Stage 5: training rows in PC1-PC2 space, coloured by health stage")
    ax.legend(markerscale=3)
    plt.tight_layout()
    plt.savefig(out_2d, dpi=150)
    plt.close()
    print("Saved", out_2d)

    fig = plt.figure(figsize=(8, 7))
    ax = fig.add_subplot(projection="3d")
    for s in (0, 1, 2):
        m = stages == s
        ax.scatter(scores[m, 0], scores[m, 1], scores[m, 2], s=4, alpha=0.5,
                   c=STAGE_COLORS[s], label=NAMES[s])
    ax.set_xlabel("PC1")
    ax.set_ylabel("PC2")
    ax.set_zlabel("PC3")
    ax.set_title("Stage 5: PC1-PC2-PC3 by health stage")
    ax.legend(markerscale=3)
    plt.tight_layout()
    plt.savefig(out_3d, dpi=150)
    plt.close()
    print("Saved", out_3d)


def plot_loadings(load_df, out):
    fig, ax = plt.subplots(figsize=(6, 8))
    sns.heatmap(load_df[["PC1", "PC2", "PC3"]], cmap="coolwarm", center=0, annot=True,
                fmt=".2f", ax=ax, cbar_kws={"label": "loading"})
    ax.set_xlabel("principal component")
    ax.set_ylabel("sensor")
    ax.set_title("Stage 5: PCA loadings (sensor weight in each PC)")
    plt.tight_layout()
    plt.savefig(out, dpi=150)
    plt.close()
    print("Saved", out)


def main():
    _, train_df, val_df, feature_cols = Stage1.prepare()
    test_last = last_cycle_rows(Stage1.load_test_fd001())
    assert len(test_last) == 100
    sensors = [c for c in feature_cols if c.startswith("s")]
    print(f"\nPCA on {len(sensors)} sensors: {sensors}")

    # ---------- 1. fit on training engines only ----------
    pca_pipe = Pipeline([("scale", StandardScaler()), ("pca", PCA(random_state=SEED))])
    scores = pca_pipe.fit_transform(train_df[sensors])
    pca = pca_pipe.named_steps["pca"]

    # ---------- 2. explained variance ----------
    ratio = pca.explained_variance_ratio_
    var_df = pd.DataFrame({"component": np.arange(1, len(ratio) + 1),
                           "explained_variance_ratio": ratio, "cumulative": np.cumsum(ratio)})
    save_results(var_df.to_dict("records"), "outputs/stage5_pca_variance.csv")
    k_cut = int(np.argmax(var_df["cumulative"].values >= 0.90) + 1)
    print(f"\nk_cut (smallest k with cumulative variance >= 0.90): {k_cut} "
          f"-> keeps {var_df['cumulative'].iloc[k_cut - 1]:.3f} of the variance")
    plot_scree(var_df, "outputs/plots/stage5_scree.png")

    # ---------- 3. projections coloured by stage ----------
    idx = sample_rows(train_df).index
    pos = train_df.index.get_indexer(idx)
    plot_pcs_by_stage(scores[pos], train_df.loc[idx, "stage"].values,
                      "outputs/plots/stage5_pc1_pc2_by_stage.png",
                      "outputs/plots/stage5_pc123_by_stage.png")

    # ---------- 4. loadings: the key result ----------
    # components_[i, j] = weight of sensor j in PC i (on z-scored sensors).
    # Large |loading| = that sensor moves a lot along the PC. If PC1 also tracks
    # RUL, then the sensors with the largest |loading| on PC1 are the ones that
    # carry the degradation signal. The SIGN of a PC is arbitrary (PCA could flip
    # it), so only compare signs WITHIN a component, never across runs.
    n_show = min(5, len(sensors))
    load_df = pd.DataFrame(pca.components_[:n_show].T, index=sensors,
                           columns=[f"PC{i}" for i in range(1, n_show + 1)])
    load_df.index.name = "sensor"
    load_df.to_csv("outputs/stage5_loadings.csv")
    print("Saved outputs/stage5_loadings.csv")
    plot_loadings(load_df, "outputs/plots/stage5_loadings_heatmap.png")

    top = load_df["PC1"].abs().sort_values(ascending=False).head(5).index
    corr = train_df[sensors].corrwith(train_df[TARGET])
    print("\nTop 5 sensors by |loading| on PC1 (training rows):")
    for s in top:
        print(f"  {s:>4}: loading={load_df.loc[s, 'PC1']:+.3f}   corr with RUL_capped={corr[s]:+.3f}")
    pc1_corr = np.corrcoef(scores[:, 0], train_df[TARGET])[0, 1]
    print(f"Correlation of PC1 score with RUL_capped (training rows): {pc1_corr:+.3f}")
    # Saved so the README/viva numbers come from a file, not from console output.
    summary = [{"item": s, "PC1_loading": load_df.loc[s, "PC1"], "corr_with_RUL_capped": corr[s]}
               for s in top]
    summary.append({"item": "PC1 score", "PC1_loading": np.nan, "corr_with_RUL_capped": pc1_corr})
    pd.DataFrame(summary).to_csv("outputs/stage5_pc1_summary.csv", index=False)
    print("Saved outputs/stage5_pc1_summary.csv")
    print(f"PC1 alone explains {ratio[0]:.1%} of sensor variance.")

    # ---------- 5. raw sensors vs principal components for regression ----------
    feature_sets = [("raw sensors", None)] + [(f"PCA k={k}", k) for k in dict.fromkeys([2, 5, k_cut])]
    models = {"Ridge(alpha=1)": lambda: Ridge(alpha=1.0),
              "Lasso(alpha=0.1)": lambda: Lasso(alpha=0.1, max_iter=10000)}
    rows = []
    for mname, make in models.items():
        for fname, k in feature_sets:
            steps = [("scale", StandardScaler())]
            if k is not None:
                steps.append(("pca", PCA(n_components=k, random_state=SEED)))
            steps.append(("model", make()))
            pipe = Pipeline(steps).fit(train_df[sensors], train_df[TARGET])
            v = regression_report(val_df[TARGET], np.clip(pipe.predict(val_df[sensors]), 0, None))
            t = regression_report(test_last[TARGET], np.clip(pipe.predict(test_last[sensors]), 0, None))
            rows.append({"model": mname, "features": fname, "n_features": k or len(sensors),
                         **val_metrics(v), **{f"test_{m}": x for m, x in t.items()}})
    res = save_results(rows, "outputs/stage5_pca_regression.csv")

    print("\nInterpretation:")
    for mname in models:
        r = res[res["model"] == mname].set_index("features")
        raw = r.loc["raw sensors", "val_RMSE"]
        for fname in r.index.drop("raw sensors"):
            d = r.loc[fname, "val_RMSE"] - raw
            print(f"  {mname} {fname}: val RMSE {r.loc[fname, 'val_RMSE']:.2f} "
                  f"({'+' if d >= 0 else ''}{d:.2f} vs raw {raw:.2f})")
    r = res[res["model"] == "Ridge(alpha=1)"].set_index("features")
    d2 = r.loc["PCA k=2", "val_RMSE"] - r.loc["raw sensors", "val_RMSE"]
    print(f"  Going from {len(sensors)} raw sensors to just 2 components changes Ridge val RMSE by "
          f"{d2:+.2f}, so for a linear model almost all of the degradation signal lives in the")
    print(f"  first components (PC1 alone: {ratio[0]:.0%} of variance, corr with RUL {pc1_corr:+.2f}).")
    print("  PCA does not IMPROVE accuracy here (it is unsupervised: it keeps high-VARIANCE")
    print("  directions, not RUL-relevant ones); its value is interpretation and compression.")

    # ---------- 6. save for Stage 8 ----------
    Path("outputs/models").mkdir(parents=True, exist_ok=True)
    joblib.dump({"pipeline": pca_pipe, "sensors": sensors, "k_cut": k_cut},
                "outputs/models/pca.joblib")
    print("Saved outputs/models/pca.joblib")


if __name__ == "__main__":
    main()
