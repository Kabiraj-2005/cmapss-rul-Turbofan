"""
Stage 8: K-Means as an unsupervised cross-check of the health stages.

Question: if we hide the labels, do the sensor readings fall into natural groups
that look like healthy / warning / critical?

What it does
  1. Projects the 80 TRAINING engines with the scaler+PCA fitted in Stage 5
     (first k_cut components), so run Stage5_pca.py first.
  2. Elbow (inertia) and silhouette for k = 2..8.
  3. Main model k = 3 (one cluster per health stage); compare clusters with the
     true stages: crosstab, adjusted Rand index, majority-mapped accuracy, purity.
  4. Applies the SAME fitted PCA + K-Means to the 20 validation engines.

Run from cmapss-rul/:  python src/Stage8_kmeans.py
"""
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score, silhouette_score

import Stage1
from Stage4 import NAMES
from Stage5_pca import STAGE_COLORS, sample_rows
from metrics import save_results

SEED = Stage1.SEED
K_RANGE = range(2, 9)
CLUSTER_COLORS = ["tab:blue", "tab:purple", "tab:brown"]


def mapped_accuracy(cluster, stage, mapping):
    """Accuracy after renaming each cluster to the stage it was mapped to."""
    return float(np.mean(pd.Series(cluster).map(mapping).values == np.asarray(stage)))


def plot_elbow(df, out):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    axes[0].plot(df["k"], df["inertia"], "o-", label="inertia")
    axes[0].set_xlabel("number of clusters k")
    axes[0].set_ylabel("inertia (within-cluster sum of squares)")
    axes[0].set_title("Elbow method")
    axes[0].legend()
    axes[1].plot(df["k"], df["silhouette"], "o-", color="tab:green", label="silhouette (5,000-row sample)")
    axes[1].axvline(3, ls="--", color="gray", label="k = 3 (health stages)")
    axes[1].set_xlabel("number of clusters k")
    axes[1].set_ylabel("silhouette score")
    axes[1].set_title("Silhouette score")
    axes[1].legend()
    fig.suptitle("Stage 8: choosing k for K-Means (training engines, PCA space)")
    plt.tight_layout()
    plt.savefig(out, dpi=150)
    plt.close()
    print("Saved", out)


def plot_side_by_side(Z, cluster, stage, mapping, out):
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5), sharex=True, sharey=True)
    for c in sorted(np.unique(cluster)):
        m = cluster == c
        axes[0].scatter(Z[m, 0], Z[m, 1], s=5, alpha=0.5, c=CLUSTER_COLORS[c],
                        label=f"cluster {c} (mostly {NAMES[mapping[c]]})")
    for s in (0, 1, 2):
        m = stage == s
        axes[1].scatter(Z[m, 0], Z[m, 1], s=5, alpha=0.5, c=STAGE_COLORS[s], label=NAMES[s])
    axes[0].set_title("K-Means clusters (k = 3)")
    axes[1].set_title("True health stages")
    for ax in axes:
        ax.set_xlabel("PC1")
        ax.legend(markerscale=3)
    axes[0].set_ylabel("PC2")
    fig.suptitle("Stage 8: K-Means clusters vs true health stages (same 5,000 training rows)")
    plt.tight_layout()
    plt.savefig(out, dpi=150)
    plt.close()
    print("Saved", out)


def main():
    bundle = joblib.load("outputs/models/pca.joblib")
    pca_pipe, sensors, k_cut = bundle["pipeline"], bundle["sensors"], bundle["k_cut"]

    _, train_df, val_df, _ = Stage1.prepare()
    assert set(train_df["unit"]).isdisjoint(set(val_df["unit"]))

    # Only transform: the scaler + PCA were already fit on the training engines in Stage 5.
    Z_tr = pca_pipe.transform(train_df[sensors])[:, :k_cut]
    Z_va = pca_pipe.transform(val_df[sensors])[:, :k_cut]
    y_tr, y_va = train_df["stage"].values, val_df["stage"].values
    print(f"\nK-Means on the first {k_cut} principal components")

    # ---------- 1. elbow + silhouette ----------
    rows = []
    for k in K_RANGE:
        km = KMeans(n_clusters=k, n_init=10, random_state=SEED).fit(Z_tr)
        sil = silhouette_score(Z_tr, km.labels_, sample_size=5000, random_state=SEED)
        rows.append({"k": k, "inertia": km.inertia_, "silhouette": sil})
    elbow = save_results(rows, "outputs/stage8_elbow.csv")
    plot_elbow(elbow, "outputs/plots/stage8_elbow_silhouette.png")

    # ---------- 2. main model, k = 3 ----------
    km = KMeans(n_clusters=3, n_init=10, random_state=SEED).fit(Z_tr)
    cl_tr, cl_va = km.labels_, km.predict(Z_va)

    # ---------- 3. compare with the true stages ----------
    ct = pd.crosstab(pd.Series(cl_tr, name="cluster"), pd.Series(y_tr, name="stage"))
    ct.columns = [NAMES[c] for c in ct.columns]
    ct.to_csv("outputs/stage8_crosstab.csv")
    print("\nCrosstab (rows = cluster, columns = true stage), training engines:")
    print(ct.to_string())

    # Cluster numbers are arbitrary: K-Means could call the healthy group 0, 1 or 2.
    # So map each cluster to the stage most of its rows belong to BEFORE computing
    # any accuracy. (ARI needs no mapping: it is invariant to renaming clusters.)
    mapping = {c: int(np.argmax(ct.loc[c].values)) for c in ct.index}
    print("Cluster -> majority stage:", {c: NAMES[s] for c, s in mapping.items()})
    if len(set(mapping.values())) < 3:
        print("  Note: two clusters map to the same stage, so one stage is never predicted.")

    purity = {f"purity_cluster{c}_{NAMES[mapping[c]]}": float(ct.loc[c].max() / ct.loc[c].sum())
              for c in ct.index}
    ari_tr = adjusted_rand_score(y_tr, cl_tr)
    ari_va = adjusted_rand_score(y_va, cl_va)
    acc_tr = mapped_accuracy(cl_tr, y_tr, mapping)
    acc_va = mapped_accuracy(cl_va, y_va, mapping)  # mapping learned on train only
    sil3 = float(elbow.loc[elbow["k"] == 3, "silhouette"].iloc[0])
    save_results([{"split": "train (80 engines)", "ARI": ari_tr, "mapped_accuracy": acc_tr,
                   "silhouette_k3": sil3, **purity},
                  {"split": "val (20 engines)", "ARI": ari_va, "mapped_accuracy": acc_va,
                   "silhouette_k3": np.nan}],
                 "outputs/stage8_kmeans_results.csv")

    # ---------- 4. picture ----------
    idx = sample_rows(train_df).index
    pos = train_df.index.get_indexer(idx)
    plot_side_by_side(Z_tr[pos], cl_tr[pos], y_tr[pos], mapping,
                      "outputs/plots/stage8_clusters_vs_stages.png")

    best_k = int(elbow.loc[elbow["silhouette"].idxmax(), "k"])
    recall = {NAMES[s]: float(np.mean(pd.Series(cl_tr[y_tr == s]).map(mapping).values == s))
              for s in (0, 1, 2)}
    print(f"\nInterpretation: ARI {ari_tr:.3f} (train) / {ari_va:.3f} (val), majority-mapped accuracy "
          f"{acc_tr:.3f} / {acc_va:.3f}. Best silhouette is at k = {best_k}.")
    print("  Share of each true stage landing in 'its' cluster: "
          + ", ".join(f"{n} {r:.2f}" for n, r in recall.items()))
    print("  Clusters follow PC1 (overall degradation), but the 30/80-cycle stage boundaries are a")
    print("  human choice on a continuous decline, not natural gaps in the data, so they only partly match.")


if __name__ == "__main__":
    main()
