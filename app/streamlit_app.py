"""
Streamlit UI for the C-MAPSS FD001 project.

Tabs
  1. Test engines   - pick any of the 100 official test engines: predicted vs true RUL,
                      predicted health stage, RUL along the engine's life, sensor trends.
  2. Upload data    - upload a file in C-MAPSS format, get RUL + stage for every engine.
  3. Results        - the final comparison tables and key plots from Stages 1-9.

The models are re-trained once when the app starts (then cached), using exactly the
project's own code (Stage1.prepare, Stage3.add_rolling_features), so no 40 MB model
file has to be stored in the repo and there are no library-version pickle problems.

Run locally from the repo root:  streamlit run app/streamlit_app.py
"""
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
os.chdir(ROOT)  # the Stage scripts use paths relative to the repo root

import numpy as np
import pandas as pd
import streamlit as st
from sklearn.ensemble import RandomForestRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

import Stage1
from Stage3 import add_rolling_features
from Stage4 import NAMES, rul_to_stage
from metrics import last_cycle_rows, rmse

# Final settings chosen by the pipeline (see outputs/stage3_final_test.csv and
# outputs/stage6_test_results.csv): rolling window 30 + cycle, tuned RF regressor,
# tuned SVM classifier (best non-ANN classifier that caught every critical test engine).
WINDOW = 30
SEED = Stage1.SEED
STAGE_ICON = {0: "🟢", 1: "🟠", 2: "🔴"}
TOP_SENSORS = ["s11", "s12", "s4", "s7", "s15"]  # top PC1 loadings (outputs/stage5_pc1_summary.csv)

st.set_page_config(page_title="Turbofan RUL", page_icon="✈️", layout="wide")


@st.cache_resource(show_spinner="Training the models on all 100 training engines (first load only, about a minute)...")
def load_models():
    full_df, _, _, feature_cols = Stage1.prepare()
    sensors = [c for c in feature_cols if c.startswith("s")]
    full, roll_cols = add_rolling_features(full_df, sensors, WINDOW)
    cols = feature_cols + roll_cols + ["cycle"]
    reg = make_pipeline(StandardScaler(), RandomForestRegressor(
        n_estimators=200, min_samples_leaf=5, max_features=0.33, random_state=SEED, n_jobs=-1))
    reg.fit(full[cols], full["RUL_capped"])
    clf = make_pipeline(StandardScaler(), SVC(C=0.1, kernel="rbf", class_weight="balanced",
                                              random_state=SEED))
    clf.fit(full[cols], full["stage"])
    sensor_mean, sensor_std = full_df[sensors].mean(), full_df[sensors].std()
    return {"reg": reg, "clf": clf, "cols": cols, "sensors": sensors,
            "mean": sensor_mean, "std": sensor_std}


def predict(df, m):
    """Add rolling features, then predicted RUL and stage, for every row of df."""
    out, _ = add_rolling_features(df, m["sensors"], WINDOW)
    out["pred_RUL"] = np.clip(m["reg"].predict(out[m["cols"]]), 0, None)
    out["pred_stage"] = m["clf"].predict(out[m["cols"]])
    return out


@st.cache_data(show_spinner=False)
def test_predictions():
    return predict(Stage1.load_test_fd001(), load_models())


def stage_label(s):
    return f"{STAGE_ICON[int(s)]} {NAMES[int(s)]}"


m = load_models()

st.title("✈️ Turbofan engine Remaining Useful Life")
st.caption("NASA C-MAPSS FD001 · UML501 Machine Learning project · Random Forest regressor (RUL) + SVM classifier (health stage)")

tab_test, tab_upload, tab_results = st.tabs(["🔍 Test engines", "📤 Upload data", "📊 Results"])

# ---------------------------------------------------------------- test engines
with tab_test:
    te = test_predictions()
    last = last_cycle_rows(te).set_index("unit")
    last["true_stage"] = rul_to_stage(last["RUL"])

    c1, c2, c3 = st.columns(3)
    c1.metric("Test RMSE (100 engines)", f"{rmse(last['RUL_capped'], last['pred_RUL']):.2f} cycles")
    c2.metric("Health stage correct", f"{(last['pred_stage'] == last['true_stage']).mean():.0%}")
    crit = last["true_stage"] == 2
    c3.metric("Critical engines caught", f"{(last.loc[crit, 'pred_stage'] == 2).sum()} / {crit.sum()}")

    st.divider()
    unit = st.selectbox("Choose a test engine", last.index, format_func=lambda u: f"Engine {u}")
    row, eng = last.loc[unit], te[te["unit"] == unit]

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Predicted RUL", f"{row['pred_RUL']:.0f} cycles",
              delta=f"{row['pred_RUL'] - row['RUL_capped']:+.0f} vs true", delta_color="off")
    c2.metric("True RUL", f"{row['RUL']:.0f} cycles",
              help="From RUL_FD001.txt. The model is trained on RUL capped at 125, so it never predicts more than about 125.")
    c3.metric("Predicted stage", stage_label(row["pred_stage"]))
    c4.metric("True stage", stage_label(row["true_stage"]))
    st.caption(f"Engine {unit} has {int(row['cycle'])} recorded cycles. Stages: critical = RUL ≤ 30, warning = RUL ≤ 80, otherwise healthy.")

    left, right = st.columns(2)
    with left:
        st.subheader("RUL along the engine's recorded life")
        chart = eng.set_index("cycle")[["RUL_capped", "pred_RUL"]].rename(
            columns={"RUL_capped": "true RUL (capped at 125)", "pred_RUL": "predicted RUL"})
        st.line_chart(chart, x_label="cycle", y_label="RUL (cycles)")
    with right:
        st.subheader("Sensor trends")
        chosen = st.multiselect("Sensors (default: top PCA degradation sensors)", m["sensors"],
                                default=TOP_SENSORS)
        if chosen:
            z = (eng.set_index("cycle")[chosen] - m["mean"][chosen]) / m["std"][chosen]
            st.line_chart(z, x_label="cycle", y_label="z-score vs training engines")
            st.caption("Values are z-scored with the training mean and std so different sensors share one axis.")

    with st.expander("All 100 test engines"):
        table = last[["cycle", "RUL", "pred_RUL", "true_stage", "pred_stage"]].copy()
        table["pred_RUL"] = table["pred_RUL"].round(1)
        table["true_stage"] = table["true_stage"].map(stage_label)
        table["pred_stage"] = table["pred_stage"].map(stage_label)
        st.dataframe(table.rename(columns={"cycle": "last cycle", "RUL": "true RUL",
                                           "pred_RUL": "predicted RUL", "true_stage": "true stage",
                                           "pred_stage": "predicted stage"}),
                     width="stretch")

# ---------------------------------------------------------------- upload
with tab_upload:
    st.markdown(
        "Upload a file in the **C-MAPSS format**: plain text, space-separated, no header, "
        "26 columns (engine id, cycle, 3 operating settings, 21 sensors), one row per cycle. "
        "Any `test_FD001.txt`-style file works. The app predicts RUL and health stage for each "
        "engine at its **last** recorded cycle.")
    up = st.file_uploader("C-MAPSS file (.txt)", type=["txt", "csv"])
    if up is not None:
        try:
            raw = pd.read_csv(up, sep=r"\s+", header=None)
        except Exception as e:
            st.error(f"Could not read the file: {e}")
            raw = None
        if raw is not None and raw.shape[1] != 26:
            st.error(f"Expected 26 columns, found {raw.shape[1]}.")
        elif raw is not None:
            raw.columns = Stage1.COLS
            res = last_cycle_rows(predict(raw, m))
            out = pd.DataFrame({"engine": res["unit"].values, "last cycle": res["cycle"].values,
                                "predicted RUL": res["pred_RUL"].round(1).values,
                                "predicted stage": [stage_label(s) for s in res["pred_stage"]]})
            st.success(f"{len(out)} engines, {len(raw)} rows.")
            st.dataframe(out, width="stretch", hide_index=True)
            st.download_button("Download predictions (CSV)",
                               out.assign(**{"predicted stage": [NAMES[int(s)] for s in res["pred_stage"]]})
                               .to_csv(index=False), "rul_predictions.csv", "text/csv")
            if len(out) < 10:
                st.caption("Tip: the RUL model works best on engines with at least ~30 recorded cycles (rolling window).")
    with st.expander("No file handy? Download the official test file"):
        st.download_button("test_FD001.txt", Path("data/raw/test_FD001.txt").read_bytes(), "test_FD001.txt")

# ---------------------------------------------------------------- results
with tab_results:
    md = Path("outputs/final_comparison.md")
    if md.exists():
        st.markdown(md.read_text())
    else:
        st.info("Run `python src/run_all.py` to generate the results.")
    plots = [
        ("final_classification_comparison.png", "Classifiers on the test set: macro-F1 and critical recall"),
        ("stage3_test_predictions.png", "Final RUL model on the 100 test engines"),
        ("stage5_loadings_heatmap.png", "PCA loadings: which sensors build each component"),
        ("stage5_pc1_pc2_by_stage.png", "Training rows in PC1-PC2 space, coloured by health stage"),
        ("stage8_clusters_vs_stages.png", "K-Means clusters vs true health stages"),
        ("stage7_loss_curve.png", "ANN training: early stopping on the validation engines"),
    ]
    for i in range(0, len(plots), 2):
        cols = st.columns(2)
        for col, (f, cap) in zip(cols, plots[i:i + 2]):
            p = Path("outputs/plots") / f
            if p.exists():
                col.image(str(p), caption=cap, width="stretch")
