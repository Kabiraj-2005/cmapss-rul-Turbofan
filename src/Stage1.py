"""
Stage 1: load C-MAPSS FD001, build labels, clean, split, scale.

Course problems this borrows from:
  HLDPROB137  z-score formula (x - mean) / std
  HLDPROB126  correlation heatmap
  DJFWQ03     scale_features(): fit the scaler on TRAIN only, then transform val
  ERUIOQ      split_temporal_data(): split on unique group values, not on rows

Run from the cmapss-rul/ folder:  python src/Stage1.py
"""
from pathlib import Path

import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler

COLS = ["unit", "cycle", "op1", "op2", "op3"] + [f"s{i}" for i in range(1, 22)]
RUL_CAP = 125
SEED = 42


def load_fd001(path="data/raw/train_FD001.txt"):
    # The file has no header, values are separated by spaces, and every line
    # ends in extra spaces -> sep=r"\s+" swallows all of that.
    df = pd.read_csv(path, sep=r"\s+", header=None, names=COLS)
    assert df.shape[1] == 26, f"expected 26 columns, got {df.shape[1]}"
    print(f"Loaded {path}: shape={df.shape}, engines={df['unit'].nunique()}")
    return df


def load_test_fd001(test_path="data/raw/test_FD001.txt",
                    rul_path="data/raw/RUL_FD001.txt"):
    """Test engines are cut off BEFORE failure. RUL_FD001 line i = true RUL at the
    LAST recorded cycle of test engine i. So for any test row:
        RUL = rul_at_last_cycle + (last_cycle - cycle)
    """
    df = load_fd001(test_path)
    rul_last = pd.read_csv(rul_path, sep=r"\s+", header=None, names=["rul_last"])
    rul_last["unit"] = np.arange(1, len(rul_last) + 1)
    df = df.merge(rul_last, on="unit")
    last_cycle = df.groupby("unit")["cycle"].transform("max")
    df["RUL"] = df["rul_last"] + (last_cycle - df["cycle"])
    df["RUL_capped"] = df["RUL"].clip(upper=RUL_CAP)
    return df.drop(columns="rul_last")


def add_rul(df):
    # Every training engine runs until it fails, so its LAST cycle is its failure.
    # RUL at any row = (that engine's last cycle) - (this row's cycle).
    df = df.copy()
    max_cycle = df.groupby("unit")["cycle"].transform("max")  # one value PER ROW
    df["RUL"] = max_cycle - df["cycle"]
    df["RUL_capped"] = df["RUL"].clip(upper=RUL_CAP)
    # Why cap? Early in life an engine is healthy and the sensors sit at their
    # baseline noise level: a row at RUL 190 and one at RUL 160 look the same.
    # Asking a model to tell them apart forces it to learn noise. Capping at 125
    # says "anything this far from failure is just 'healthy'", a piecewise-linear
    # target that matches what the sensors can actually show.
    return df


def add_health_stage(df, warn_at=80, crit_at=30):
    # 0 = healthy, 1 = warning, 2 = critical.
    # RUL vs RUL_capped makes NO difference here: both thresholds (80, 30) are
    # below the cap of 125, and capping only changes values above 125.
    df = df.copy()
    df["stage"] = pd.cut(df["RUL"], bins=[-1, crit_at, warn_at, np.inf],
                         labels=[2, 1, 0]).astype(int)
    print("Health-stage distribution:")
    print(df["stage"].value_counts(normalize=True).sort_index().round(3))
    # Not balanced: roughly 61% healthy / 24% warning / 15% critical.
    # Stage 4 has to deal with that (class weights, macro-F1 rather than accuracy).
    return df


def find_flat_columns(df, tol=1e-3):
    # A column that never changes can't predict anything and breaks z-scores
    # (divide by std ~ 0) and PCA.
    cand = COLS[2:]
    stds = df[cand].std().sort_values()
    print("Std of op/sensor columns (ascending):")
    print(stds.to_string())
    flat = stds[stds < tol].index.tolist()
    print("Flat columns (std <", tol, "):", flat)
    return flat


def correlation_heatmap(df, feature_cols, out="outputs/plots/corr_heatmap.png"):
    cols = list(feature_cols) + ["RUL_capped"]
    corr = df[cols].corr()
    plt.figure(figsize=(12, 10))
    sns.heatmap(corr, cmap="coolwarm", center=0, vmin=-1, vmax=1,
                annot=True, fmt=".2f", annot_kws={"size": 7}, square=True)
    plt.title("FD001: correlation of features with each other and with RUL (capped)")
    plt.tight_layout()
    plt.savefig(out, dpi=150)
    plt.close()
    print("Saved", out)
    print("Correlation with RUL_capped:")
    print(corr["RUL_capped"].drop("RUL_capped").sort_values().round(3).to_string())


def split_by_unit(df, val_frac=0.2, seed=SEED):
    # Split on unique UNITS, never on rows: otherwise cycle 50 of engine 7 is in
    # train and cycle 51 in validation, and the validation score is a lie.
    rng = np.random.default_rng(seed)
    units = df["unit"].unique()
    rng.shuffle(units)
    n_val = int(round(len(units) * val_frac))
    val_units = set(units[:n_val])
    val_mask = df["unit"].isin(val_units)
    return df[~val_mask].copy(), df[val_mask].copy()


def scale(train_df, val_df, feature_cols):
    # Fit on train ONLY, transform both. Copies so the originals stay unscaled.
    train_scaled, val_scaled = train_df.copy(), val_df.copy()
    scaler = StandardScaler()
    train_scaled[feature_cols] = scaler.fit_transform(train_df[feature_cols])
    val_scaled[feature_cols] = scaler.transform(val_df[feature_cols])
    return train_scaled, val_scaled, scaler


def prepare(verbose_plots=False):
    """Run the whole Stage 1 pipeline and return everything later stages need
    (UNSCALED splits + feature list; each stage fits its own scaler on train)."""
    df = load_fd001()
    df = add_rul(df)
    df = add_health_stage(df)
    flat = find_flat_columns(df)
    feature_cols = [c for c in COLS[2:] if c not in flat]
    if verbose_plots:
        correlation_heatmap(df, feature_cols)
    train_df, val_df = split_by_unit(df)
    return df, train_df, val_df, feature_cols


if __name__ == "__main__":
    for d in ("data/processed", "outputs/plots"):
        Path(d).mkdir(parents=True, exist_ok=True)
    df, train_df, val_df, feature_cols = prepare(verbose_plots=True)
    print("Features kept:", feature_cols)

    train_df, val_df, scaler = scale(train_df, val_df, feature_cols)

    train_df.to_csv("data/processed/fd001_train_processed.csv", index=False)
    val_df.to_csv("data/processed/fd001_val_processed.csv", index=False)
    print("Train units:", train_df["unit"].nunique(), "Val units:", val_df["unit"].nunique())
    print("Train rows:", len(train_df), "Val rows:", len(val_df))
