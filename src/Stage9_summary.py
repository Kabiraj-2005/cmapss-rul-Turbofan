"""
Stage 9: one final comparison of every model on the official test set.

Nothing is retrained here: every number is READ from the CSVs written by
Stages 2-8, so the summary can never disagree with the stage that produced it.
All regression and classification rows are on the 100 test engines, scored at
their last recorded cycle. K-Means rows are on train / val engines (it has no
test step: it is a cross-check, not a predictor).

Outputs: outputs/final_comparison.csv, outputs/final_comparison.md,
         outputs/plots/final_classification_comparison.png

Run from cmapss-rul/ after Stages 1-8:  python src/Stage9_summary.py
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

OUT = "outputs"
REG_COLS = ["RMSE", "MAE", "R2", "NASA"]
CLF_COLS = ["accuracy", "macro_F1", "recall_healthy", "recall_warning", "recall_critical"]


def regression_rows():
    s2 = pd.read_csv(f"{OUT}/stage2_baseline_results.csv").set_index("model")
    s5 = pd.read_csv(f"{OUT}/stage5_pca_regression.csv")
    s3 = pd.read_csv(f"{OUT}/stage3_final_test.csv").iloc[0]
    var = pd.read_csv(f"{OUT}/stage5_pca_variance.csv")
    k_cut = int(var.loc[var["cumulative"] >= 0.90, "component"].iloc[0])

    def test_metrics(row):
        return {m: float(row[f"test_{m}"]) for m in REG_COLS}

    rows = [
        {"model": "Linear Regression", "features": "raw (16)", **test_metrics(s2.loc["LinearRegression"])},
        {"model": "Ridge (alpha=1)", "features": "raw (16)", **test_metrics(s2.loc["Ridge(alpha=1)"])},
    ]
    for name in ("Ridge(alpha=1)", "Lasso(alpha=0.1)"):
        r = s5[(s5["model"] == name) & (s5["features"] == f"PCA k={k_cut}")].iloc[0]
        rows.append({"model": name.replace("(", " ("),
                     "features": f"PCA k={k_cut} of 15 sensors", **test_metrics(r)})
    rows.append({"model": "Random Forest", "features": "raw (16)", **test_metrics(s2.loc["RandomForest"])})
    feats = f"raw + rolling{int(s3['window'])}" + (" + cycle" if bool(s3["use_cycle"]) else "")
    rows.append({"model": f"{s3['model']} tuned (final model)", "features": feats, **test_metrics(s3)})
    return rows


def classification_rows():
    s6 = pd.read_csv(f"{OUT}/stage6_test_results.csv")
    s7 = pd.read_csv(f"{OUT}/stage7_test_results.csv").iloc[0]
    s4 = pd.read_csv(f"{OUT}/stage4_test_results.csv")
    names = {"LogReg": "Logistic Regression", "RandomForest": "Random Forest", "SVM": "SVM", "KNN": "KNN"}
    rows = [{"model": f"{names[r['model']]} (tuned)", **{c: float(r[c]) for c in CLF_COLS}}
            for _, r in s6.iterrows()]
    rows.append({"model": s7["model"], **{c: float(s7[c]) for c in CLF_COLS}})
    thr = s4[s4["approach"].str.contains("regressor")].iloc[0]
    rows.append({"model": "Stage 3 regressor + thresholds", **{c: float(thr[c]) for c in CLF_COLS}})
    return rows


def kmeans_rows():
    s8 = pd.read_csv(f"{OUT}/stage8_kmeans_results.csv")
    return [{"model": f"K-Means k=3, {r['split']}", "ARI": float(r["ARI"]),
             "mapped_accuracy": float(r["mapped_accuracy"])} for _, r in s8.iterrows()]


def md_table(rows, cols):
    head = "| model | " + " | ".join(cols) + " |"
    sep = "|---|" + "---|" * len(cols)
    body = []
    for r in rows:
        cells = []
        for c in cols:
            v = r[c]
            cells.append(f"{v:.0f}" if c == "NASA" else (f"{v:.3f}" if isinstance(v, float) else str(v)))
        body.append(f"| {r['model']} | " + " | ".join(cells) + " |")
    return "\n".join([head, sep] + body)


def plot_classifiers(rows, out):
    names = [r["model"] for r in rows]
    x = np.arange(len(names))
    fig, ax = plt.subplots(figsize=(11, 5))
    ax.bar(x - 0.2, [r["macro_F1"] for r in rows], 0.4, label="macro-F1")
    ax.bar(x + 0.2, [r["recall_critical"] for r in rows], 0.4, label="recall (critical)")
    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=20, ha="right")
    ax.set_ylim(0, 1.2)  # headroom so the legend sits above the bars
    ax.set_ylabel("score on test FD001 (100 engines)")
    ax.set_xlabel("classifier")
    ax.set_title("Final comparison: health-stage classifiers on the test set")
    ax.legend(loc="upper center", ncol=2)
    plt.tight_layout()
    plt.savefig(out, dpi=150)
    plt.close()
    print("Saved", out)


def main():
    reg, clf, km = regression_rows(), classification_rows(), kmeans_rows()

    all_rows = ([{"section": "regression (test)", **r} for r in reg]
                + [{"section": "classification (test)", **r} for r in clf]
                + [{"section": "k-means (unsupervised)", **r} for r in km])
    pd.DataFrame(all_rows).to_csv(f"{OUT}/final_comparison.csv", index=False)
    print(f"Saved {OUT}/final_comparison.csv")

    md = "\n\n".join([
        "### RUL regression (test FD001, 100 engines, last cycle; true RUL capped at 125)",
        md_table(reg, ["features"] + REG_COLS),
        "### Health-stage classification (test FD001, 100 engines, last cycle)",
        md_table(clf, CLF_COLS),
        "### K-Means cross-check (k = 3, unsupervised; compared with true stages)",
        md_table(km, ["ARI", "mapped_accuracy"]),
    ]) + "\n"
    with open(f"{OUT}/final_comparison.md", "w") as f:
        f.write(md)
    print(f"Saved {OUT}/final_comparison.md\n")
    print(md)
    plot_classifiers(clf, "outputs/plots/final_classification_comparison.png")


if __name__ == "__main__":
    main()
