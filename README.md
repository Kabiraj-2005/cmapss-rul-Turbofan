Remaining Useful Life prediction on NASA C-MAPSS (FD001), built while learning UML501 Machine Learning.

## Setup
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```
Put the C-MAPSS files (`train_FD00x.txt`, `test_FD00x.txt`, `RUL_FD00x.txt`) in `data/raw/`
(source: NASA Prognostics Data Repository, "Turbofan Engine Degradation Simulation").

Note: this environment runs Python 3.14, for which pip only offers a TensorFlow pre-release
(`tensorflow 2.22.0rc1` with `keras-nightly`). Stage 7 works with it; on Python 3.11-3.13 a
stable `tensorflow` release installs normally.

## Run
From this folder: `python src/run_all.py` (about 6 minutes on a laptop), or one stage at a time,
in order (later stages read files written by earlier ones):

| Script | What it does | Main outputs |
|---|---|---|
| `src/Stage1.py` | load, RUL labels (capped at 125), health stages, drop flat columns, split by engine, scale | `data/processed/*.csv`, `plots/corr_heatmap.png` |
| `src/Stage2.py` | baseline RUL regressors on raw per-cycle features | `stage2_baseline_results.csv`, `plots/stage2_test_predictions.png` |
| `src/Stage3.py` | rolling-window features, GroupKFold tuning, final regressor refit on all 100 engines | `stage3_*.csv`, `plots/stage3_*.png`, `models/rul_regressor.joblib` |
| `src/Stage4.py` | first health-stage classifier (LogReg / RF, with and without class weights) | `stage4_*.csv`, `plots/stage4_cm_*.png`, `models/stage_classifier.joblib` |
| `src/Stage5_pca.py` | PCA on the 15 sensors: variance, loadings, PC plots, raw vs PCA regression | `stage5_*.csv`, `plots/stage5_*.png`, `models/pca.joblib` |
| `src/Stage6_classifiers.py` | LogReg, Random Forest, SVM, KNN before/after GridSearchCV tuning | `stage6_tuning_before_after.csv`, `stage6_test_results.csv`, `plots/stage6_cm_test_*.png` |
| `src/Stage7_ann.py` | feedforward ANN (Keras), 4 architectures, early stopping on val engines | `stage7_*.csv`, `plots/stage7_loss_curve.png`, `plots/stage7_cm_test.png` |
| `src/Stage8_kmeans.py` | K-Means on PCA space as an unsupervised check of the health stages | `stage8_*.csv`, `plots/stage8_*.png` |
| `src/Stage9_summary.py` | final comparison table, read from the CSVs above (no retraining) | `final_comparison.csv`, `final_comparison.md`, `plots/final_classification_comparison.png` |

All output paths are under `outputs/`.

## Web app
`app/streamlit_app.py` is a small Streamlit UI: explore any of the 100 test engines (predicted vs
true RUL, health stage, sensor trends), upload your own C-MAPSS-format file for predictions, and
browse the final results. Run it locally with `streamlit run app/streamlit_app.py`. The app
retrains the final Random Forest regressor and tuned SVM classifier on startup (cached; about a
minute on first load) using the project's own Stage 1/3 code, so no model file is stored in the repo.
It has its own `app/requirements.txt` (no TensorFlow). `src/metrics.py` holds RMSE, the PHM08 (NASA) asymmetric score and helpers.

## Method notes
- **Target:** RUL = last cycle − current cycle, capped at 125 (early-life sensors can't distinguish RUL 190 from 160).
- **Health stages:** critical = RUL ≤ 30, warning = RUL ≤ 80, otherwise healthy. Training rows are 60.7% / 24.2% / 15.0% healthy / warning / critical, so classifiers use class weights and are compared on macro-F1.
- **Flat columns dropped:** op2, op3, s1, s5, s10, s16, s18, s19 (std < 1e-3).
- **Split by engine**, never by row: 80 training engines (16,779 rows), 20 validation engines (3,852 rows). Tuning uses GroupKFold over training engines.
- **No leakage:** every scaler, PCA and model is fit on training engines only, inside a `Pipeline`. The ANN uses the 20 validation engines as `validation_data` (never `validation_split`).
- **Test scoring:** one prediction per test engine at its last recorded cycle (100 engines: 55 healthy, 20 warning, 25 critical) vs `RUL_FD001.txt`, with true RUL capped at 125 for regression.
- Validation numbers were used for model and feature selection, so the **test** numbers are the honest ones.
- `val_NASA_sum_all_rows` (Stages 2, 3, 5) is summed over every validation row and cannot be compared with `test_NASA` (100 rows).

## Results (test FD001, 100 engines, last cycle)

### RUL regression

| model | features | RMSE | MAE | R² | NASA |
|---|---|---|---|---|---|
| Linear Regression | raw (16) | 20.847 | 16.587 | 0.729 | 1255 |
| Ridge (alpha=1) | raw (16) | 20.847 | 16.587 | 0.729 | 1255 |
| Ridge (alpha=1) | PCA k=7 of 15 sensors | 20.694 | 16.540 | 0.733 | 1207 |
| Lasso (alpha=0.1) | PCA k=7 of 15 sensors | 20.687 | 16.515 | 0.734 | 1197 |
| Random Forest | raw (16) | 17.239 | 12.178 | 0.815 | 1089 |
| **Random Forest tuned (final model)** | raw + rolling30 + cycle | **15.850** | **12.004** | **0.844** | **391** |

### Health-stage classification

| model | accuracy | macro-F1 | recall healthy | recall warning | recall critical |
|---|---|---|---|---|---|
| Logistic Regression (tuned) | 0.760 | 0.761 | 0.673 | 0.700 | 1.000 |
| Random Forest (tuned) | 0.800 | 0.787 | 0.782 | 0.800 | 0.840 |
| SVM (tuned) | 0.770 | 0.776 | 0.673 | 0.750 | 1.000 |
| KNN (tuned) | 0.810 | 0.753 | 0.927 | 0.450 | 0.840 |
| ANN [128, 64, 32] | 0.820 | 0.812 | 0.764 | 0.750 | 1.000 |
| Stage 3 regressor + thresholds | 0.780 | 0.738 | 0.873 | 0.650 | 0.680 |

### K-Means cross-check (k = 3, unsupervised)

| data | ARI | majority-mapped accuracy |
|---|---|---|
| train (80 engines) | 0.297 | 0.752 |
| val (20 engines) | 0.283 | 0.726 |

### Tuning: before vs after (validation, 20 engines)

| model | best params | val macro-F1 before → after | val critical recall before → after |
|---|---|---|---|
| Logistic Regression | C=0.01 | 0.872 → 0.873 | 0.958 → 0.950 |
| Random Forest | max_depth=20, min_samples_leaf=5, n_estimators=300 | 0.863 → 0.862 | 0.903 → 0.906 |
| SVM | C=0.1, rbf | 0.881 → 0.875 | 0.965 → 0.955 |
| KNN | k=41, distance weights | 0.825 → 0.831 | 0.861 → 0.861 |

ANN architectures (validation): [32] 0.853, [64, 32] 0.852, [128, 64, 32] 0.867, [64, 32] + Dropout(0.2) 0.854 macro-F1.

**Reading the results.** Regression: rolling-window features plus the cycle count take the Random
Forest from RMSE 17.24 to 15.85 and cut the NASA score from 1089 to 391. Classification: the ANN has
the best test macro-F1 (0.812), with Random Forest next (0.787); Logistic Regression, SVM and the ANN
catch all 25 critical engines. The gaps are small: on 100 test engines one engine is 0.01 accuracy,
and on validation the ANN (0.867) was slightly *behind* SVM (0.875) and Logistic Regression (0.873).
Tuning changed validation macro-F1 by at most 0.007 for any classifier: the defaults were already reasonable.
KNN has no class weights and shows it: highest healthy recall (0.927) but the lowest warning recall (0.450).

## PCA findings
On the 15 sensors (training engines, z-scored), **PC1 alone explains 60.3%** of the variance and
**k_cut = 7 components** reach 90.2%. The top PC1 sensors by |loading| are **s11 (+0.309), s12 (−0.304),
s4 (+0.300), s7 (−0.298) and s15 (+0.286)**, each strongly correlated with RUL (s11 −0.779, s12 +0.754,
s4 −0.761, s7 +0.737, s15 −0.722). The PC1 score itself correlates **−0.832** with capped RUL, so PC1 is
essentially a "degradation axis": the sensors that build it are the ones that carry the degradation
signal. PC2 is mostly s14 (0.670) and s9 (0.645), the core-speed sensors, and PC3 is almost only s6
(0.996), a nearly constant sensor with a few rare jumps. With a linear model, 2 components give a val RMSE
of 21.47 against 21.30 for all 15 raw sensors: PCA compresses the data almost for free but does not
improve accuracy, because it keeps high-*variance* directions, not RUL-relevant ones.

## K-Means cross-check
K-Means with k = 3 on the first 7 principal components gives **ARI 0.297** (train) and **0.283** (val),
and majority-mapped accuracy **0.752 / 0.726**. Two clusters map to "healthy" (purity 0.929 and 0.610),
one maps to "critical" (purity 0.738), and **no cluster maps to "warning"**. The silhouette is highest at
k = 2 (0.399, vs 0.316 at k = 3). Degradation is a continuous slide along PC1, and the 30/80-cycle stage
boundaries are a human choice, not natural gaps in the data, so unsupervised clusters only partly
recover them: they find the two ends (healthy vs critical) and split the middle arbitrarily.

## Techniques used beyond the UML501 syllabus
- **Rolling-window features:** for each engine, the mean and standard deviation of each sensor over its last 30 cycles. This smooths out single-cycle noise and shows the trend.
- **GroupKFold:** cross-validation where every fold keeps whole engines together, so no engine is in both the training and the validation fold.
- **HistGradientBoosting:** a fast gradient-boosted tree model from scikit-learn, used only as a Stage 2/3 baseline and for the Stage 3 feature ablation.
- **NASA / PHM08 score:** an asymmetric error score that punishes late predictions (more life predicted than is left) harder than early ones, because a late prediction means a failure in service.
- **class_weight="balanced":** gives each class a weight inversely proportional to its frequency, so the rare warning and critical rows count as much as the common healthy rows.
- **EarlyStopping:** stops ANN training when the validation loss (on the 20 held-out engines) stops improving for 10 epochs, and restores the best weights.
