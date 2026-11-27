"""
Stage 7: feedforward neural network (Keras Sequential + Dense) for health-stage
classification.

What it does
  1. Trains 4 architectures on the 80 training engines, with early stopping on the
     20 validation engines: [32] (baseline / "before"), [64, 32], [128, 64, 32],
     and [64, 32] with Dropout(0.2).
  2. Picks the best by validation macro-F1 (same rule as Stage 6) and plots its loss curve.
  3. Retrains that architecture on all 100 training engines for exactly best_epoch
     epochs (no validation set is left for early stopping), then scores the test set.

Why this way
  * validation_data = the 20 held-out ENGINES. Never validation_split=, which takes
    the last rows of the array and would put cycles of the same engine on both sides.
  * StandardScaler fit on training rows only (asserted below).
  * class_weight="balanced"-style weights, because ~61% of rows are healthy.
  * Same features as Stages 4 and 6 (the ones Stage 3 chose).

Run from cmapss-rul/:  python src/Stage7_ann.py
"""
import os
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")  # hide TensorFlow's C++ info logs

import joblib
import keras
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.preprocessing import StandardScaler
from sklearn.utils.class_weight import compute_class_weight

import Stage1
from Stage3 import add_rolling_features
from Stage4 import rul_to_stage, clf_report, plot_cm, LABELS
from metrics import last_cycle_rows, save_results

SEED = Stage1.SEED
MAX_EPOCHS = 200
BATCH = 256
ARCHITECTURES = {
    "[32]": ([32], 0.0),
    "[64, 32]": ([64, 32], 0.0),
    "[128, 64, 32]": ([128, 64, 32], 0.0),
    "[64, 32] + Dropout(0.2)": ([64, 32], 0.2),
}

# Same seed + deterministic ops -> the same numbers on every run.
tf.config.experimental.enable_op_determinism()


def build(n_features, hidden, dropout):
    keras.utils.set_random_seed(SEED)
    model = keras.Sequential([keras.Input(shape=(n_features,))])
    for h in hidden:
        model.add(keras.layers.Dense(h, activation="relu"))
        if dropout > 0:
            model.add(keras.layers.Dropout(dropout))
    model.add(keras.layers.Dense(3, activation="softmax"))
    model.compile(loss="sparse_categorical_crossentropy",
                  optimizer=keras.optimizers.Adam(1e-3), metrics=["accuracy"])
    return model


def class_weights(y):
    # "balanced": weight = n_rows / (3 * n_rows_in_class), so rare classes count more.
    w = compute_class_weight("balanced", classes=np.array(LABELS), y=y)
    return {c: float(x) for c, x in zip(LABELS, w)}


def plot_loss(history, best_epoch, name, out):
    fig, ax = plt.subplots(figsize=(8, 5))
    epochs = np.arange(1, len(history["loss"]) + 1)
    ax.plot(epochs, history["loss"], label="train loss (80 engines)")
    ax.plot(epochs, history["val_loss"], label="val loss (20 engines)")
    ax.axvline(best_epoch, ls="--", color="gray", label=f"best epoch = {best_epoch}")
    ax.set_xlabel("epoch")
    ax.set_ylabel("sparse categorical cross-entropy (class-weighted for train)")
    ax.set_title(f"Stage 7 ANN {name}: loss per epoch")
    ax.legend()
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

    assert set(tr["unit"]).isdisjoint(set(va["unit"]))
    assert len(te_last) == 100

    # Scaler fit on the 80 training engines only.
    scaler = StandardScaler().fit(tr[cols])
    scaler_units = set(tr["unit"])
    assert scaler_units == set(train_df["unit"]) and scaler.n_samples_seen_ == len(tr)
    assert scaler_units.isdisjoint(set(va["unit"]))
    X_tr, X_va = scaler.transform(tr[cols]), scaler.transform(va[cols])
    y_tr, y_va = tr["stage"].values, va["stage"].values
    cw = class_weights(y_tr)
    print("Class weights:", {k: round(v, 3) for k, v in cw.items()})

    rows, histories = [], {}
    for name, (hidden, dropout) in ARCHITECTURES.items():
        model = build(len(cols), hidden, dropout)
        stop = keras.callbacks.EarlyStopping(monitor="val_loss", patience=10,
                                             restore_best_weights=True)
        hist = model.fit(X_tr, y_tr, validation_data=(X_va, y_va), epochs=MAX_EPOCHS,
                         batch_size=BATCH, class_weight=cw, callbacks=[stop], verbose=0)
        best_epoch = int(np.argmin(hist.history["val_loss"]) + 1)
        pred = model.predict(X_va, verbose=0).argmax(axis=1)
        r = clf_report(y_va, pred)
        rows.append({"architecture": name, "best_epoch": best_epoch,
                     "val_accuracy": r["accuracy"], "val_macro_F1": r["macro_F1"],
                     "val_recall_critical": r["recall_critical"], "n_params": model.count_params()})
        histories[name] = (hist.history, best_epoch)
        print(f"{name}: best epoch {best_epoch}, val macro-F1 {r['macro_F1']:.3f}")
    res = save_results(rows, "outputs/stage7_ann_architectures.csv")

    best = res.loc[res["val_macro_F1"].idxmax()]
    name, best_epoch = best["architecture"], int(best["best_epoch"])
    print(f"\nBest architecture on validation: {name} (best epoch {best_epoch})")
    plot_loss(histories[name][0], best_epoch, name, "outputs/plots/stage7_loss_curve.png")

    # Final model: scaler and weights refit on all 100 engines, fixed number of epochs.
    hidden, dropout = ARCHITECTURES[name]
    scaler_full = StandardScaler().fit(full[cols])
    model = build(len(cols), hidden, dropout)
    model.fit(scaler_full.transform(full[cols]), full["stage"].values, epochs=best_epoch,
              batch_size=BATCH, class_weight=class_weights(full["stage"].values), verbose=0)
    pred = model.predict(scaler_full.transform(te_last[cols]), verbose=0).argmax(axis=1)
    t = clf_report(y_test, pred)
    save_results([{"model": f"ANN {name}", "epochs": best_epoch, **t}], "outputs/stage7_test_results.csv")
    plot_cm(y_test, pred, f"Stage 7 ANN {name}: test FD001", "outputs/plots/stage7_cm_test.png")

    s6 = pd.read_csv("outputs/stage6_test_results.csv").set_index("model")
    rf = s6.loc["RandomForest", "macro_F1"] if "RandomForest" in s6.index else np.nan
    print(f"\nInterpretation: ANN test macro-F1 {t['macro_F1']:.3f} vs tuned Random Forest {rf:.3f} (Stage 6).")
    if t["macro_F1"] <= rf:
        print("  The ANN does not beat Random Forest. With ~20k rows of 47 tabular features, trees")
        print("  already capture the thresholds well; a small ANN has no structure (images, sequences)")
        print("  to exploit, and its extra flexibility mostly adds variance.")
    else:
        print("  The ANN edges out Random Forest here, but with 100 test engines a gap this size")
        print("  is a handful of engines, so treat the two as roughly equal.")


if __name__ == "__main__":
    main()
