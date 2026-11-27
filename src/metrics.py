"""Evaluation helpers shared by Stages 2-4."""
import numpy as np
import pandas as pd
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score


def rmse(y_true, y_pred):
    return float(np.sqrt(mean_squared_error(y_true, y_pred)))


def nasa_score(y_true, y_pred):
    """PHM08 scoring function (Saxena et al., 2008). d = pred - true.
    Late predictions (d > 0, predicting more life than is left) are punished
    harder than early ones, because a late prediction means a failure in service.
    Lower is better."""
    d = np.asarray(y_pred, dtype=float) - np.asarray(y_true, dtype=float)
    return float(np.sum(np.where(d < 0, np.exp(-d / 13.0) - 1, np.exp(d / 10.0) - 1)))


def regression_report(y_true, y_pred):
    return {
        "RMSE": rmse(y_true, y_pred),
        "MAE": float(mean_absolute_error(y_true, y_pred)),
        "R2": float(r2_score(y_true, y_pred)),
        "NASA": nasa_score(y_true, y_pred),
    }


def last_cycle_rows(df):
    """One row per engine: its last recorded cycle. This is how the official
    test set is scored (one RUL prediction per test engine)."""
    return df.loc[df.groupby("unit")["cycle"].idxmax()].sort_values("unit")


def save_results(rows, path):
    out = pd.DataFrame(rows)
    out.to_csv(path, index=False)
    print(f"\nSaved {path}")
    with pd.option_context("display.float_format", "{:.3f}".format, "display.width", 140):
        print(out.to_string(index=False))
    return out
