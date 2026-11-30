# How to test this project

Remaining Useful Life (RUL) prediction and health-stage classification for turbofan engines,
using the NASA C-MAPSS **FD001** dataset (UML501 Machine Learning project).

There are two ways to test it. Option A takes about 2 minutes and needs no setup.

---

## Option A: the Streamlit web app (no setup)

Open the Streamlit link you were given. **The first load takes about a minute** because the app
trains the final models when it starts. After that it is fast.

The app has three tabs:

1. **🔍 Test engines.** At the top are the scores on all 100 official test engines: test RMSE,
   health-stage accuracy, and how many critical engines were caught. Choose any engine from the
   dropdown to compare predicted and true RUL and health stage, and to see the RUL curve and
   sensor trends over that engine's life. Open "All 100 test engines" to see every prediction.
2. **📤 Upload data.** Upload any file in C-MAPSS format and get a predicted RUL and health stage
   for each engine in it. If you don't have a file, open "No file handy?" to download
   `test_FD001.txt`, then upload it again.
3. **📊 Results.** The final comparison tables for every model and the main plots.

---

## Option B: run the code locally

Requires **Python 3.11 to 3.13**. TensorFlow, which the Stage 7 ANN uses, has no stable release
for newer versions.

```bash
git clone <github repo link>
cd <repo folder>
python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

**Run the full pipeline** (about 6 minutes) from the repo root:

```bash
python src/run_all.py
```

This runs Stages 1 to 9 in order and writes every result table to `outputs/` and every plot to
`outputs/plots/`. These files are already committed, so you can also look at them without running
anything.

**Run the web app locally:**

```bash
pip install -r app/requirements.txt
streamlit run app/streamlit_app.py
```

---

## What is in the repo

| Path | Contents |
|---|---|
| `data/raw/` | `train_FD001.txt` (training engines), `test_FD001.txt` (test engines), `RUL_FD001.txt` (true RUL for the test engines) |
| `src/Stage1.py` | Loads the data, builds RUL labels (capped at 125) and health stages, splits by engine into 80 train / 20 validation engines, scales the features. It also writes the processed train and validation sets to `data/processed/`. |
| `src/Stage2.py` | Baseline RUL regressors: Linear Regression, Ridge, Random Forest |
| `src/Stage3.py` | Rolling-window features, GroupKFold tuning, final Random Forest regressor |
| `src/Stage4.py` | First health-stage classifiers |
| `src/Stage5_pca.py` | PCA on the 15 sensors, and regression on raw sensors vs PCA components |
| `src/Stage6_classifiers.py` | Logistic Regression, Random Forest, SVM, KNN, before and after GridSearchCV tuning |
| `src/Stage7_ann.py` | Feedforward ANN (Keras), 4 architectures |
| `src/Stage8_kmeans.py` | K-Means as an unsupervised check of the health stages |
| `src/Stage9_summary.py` | Final comparison table across all models |
| `src/metrics.py` | RMSE, the NASA (PHM08) score and shared helpers |
| `src/run_all.py` | Runs every stage in order |
| `app/streamlit_app.py` | The web app |
| `notebooks/01_eda.ipynb` | Exploratory data analysis |
| `outputs/` | Result CSVs and plots from the last full run |

**Health stages:** critical = RUL ≤ 30 cycles, warning = RUL ≤ 80, otherwise healthy.

**Test scoring:** each of the 100 test engines is scored once, at its last recorded cycle, against
`RUL_FD001.txt`. Validation engines were used for all model and tuning choices; the test set was
only used for the final scores.

---

## Expected results (test set, 100 engines)

These come from `outputs/final_comparison.md`.

**RUL regression:** the final model (tuned Random Forest, raw + rolling-30 + cycle features) gets
**RMSE 15.85**, MAE 12.00, R² 0.844. The Linear Regression baseline gets RMSE 20.85.

**Health-stage classification:**

| model | accuracy | macro-F1 | recall (critical) |
|---|---|---|---|
| Logistic Regression (tuned) | 0.760 | 0.761 | 1.000 |
| Random Forest (tuned) | 0.800 | 0.787 | 0.840 |
| SVM (tuned) | 0.770 | 0.776 | 1.000 |
| KNN (tuned) | 0.810 | 0.753 | 0.840 |
| ANN [128, 64, 32] | 0.820 | 0.812 | 1.000 |

Re-running `src/run_all.py` reproduces these numbers. The ANN numbers may differ slightly
depending on the TensorFlow version.
