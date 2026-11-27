Remaining Useful Life prediction on NASA C-MAPSS (FD001), built while learning UML501 Machine Learning.

## Setup
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```
Put the C-MAPSS files (`train_FD00x.txt`, `test_FD00x.txt`, `RUL_FD00x.txt`) in `data/raw/`
(source: NASA Prognostics Data Repository, "Turbofan Engine Degradation Simulation").

## Run
From this folder: `python src/run_all.py` (about 3 minutes), or one stage at a time:

| Script | What it does | Outputs |
|---|---|---|
| `src/Stage1.py` | load, RUL labels (capped at 125), health stages, drop flat columns, split by engine, scale | `data/processed/*.csv`, `outputs/plots/corr_heatmap.png` |
| `src/Stage2.py` | baseline regressors on raw per-cycle features | `outputs/stage2_baseline_results.csv`, `outputs/plots/stage2_test_predictions.png` |
| `src/Stage3.py` | rolling-window features, GroupKFold tuning, final model refit on all 100 engines | `outputs/stage3_*.csv`, `outputs/plots/stage3_*.png`, `outputs/models/rul_regressor.joblib` |
| `src/Stage4.py` | health-stage classification (healthy / warning / critical), class imbalance | `outputs/stage4_*.csv`, `outputs/plots/stage4_cm_*.png`, `outputs/models/stage_classifier.joblib` |

`src/metrics.py` holds RMSE, the PHM08 (NASA) asymmetric score, and helpers.

## Method notes
- **Target:** RUL = last cycle − current cycle, capped at 125 (early-life sensors can't distinguish RUL 190 from 160).
- **Flat columns dropped:** op2, op3, s1, s5, s10, s16, s18, s19 (std < 1e-3).
- **Split by engine**, never by row (20 of 100 engines held out for validation; GroupKFold over engines for tuning).
- **Test scoring:** one prediction per test engine at its last recorded cycle vs `RUL_FD001.txt` (true RUL capped at 125).
- Validation numbers were used for model/feature selection, so the **test** numbers are the honest ones.

## Results (test FD001, 100 engines)

**RUL regression**

| Model | Features | RMSE | MAE | R² | NASA score |
|---|---|---|---|---|---|
| Linear Regression | raw (16) | 20.85 | 16.59 | 0.729 | 1255 |
| Random Forest | raw (16) | 17.24 | 12.18 | 0.815 | 1089 |
| **Random Forest (tuned)** | raw + rolling mean/std (w=30) + cycle (47) | **15.85** | **12.00** | **0.844** | **391** |

**Health-stage classification** (critical ≤ 30, warning ≤ 80 cycles)

| Approach | Accuracy | Macro-F1 | Recall: critical |
|---|---|---|---|
| Logistic Regression (balanced) | 0.76 | 0.76 | 0.96 |
| Stage 3 regressor + thresholds | 0.78 | 0.74 | 0.68 |

Takeaways: rolling-window features and the cycle count help most; the dedicated balanced classifier
catches 24/25 critical engines, while thresholding the regressor misses about a third of them.
The "warning" class is the hardest (its boundaries are where the model is least sure).
