### RUL regression (test FD001, 100 engines, last cycle; true RUL capped at 125)

| model | features | RMSE | MAE | R2 | NASA |
|---|---|---|---|---|---|
| Linear Regression | raw (16) | 20.847 | 16.587 | 0.729 | 1255 |
| Ridge (alpha=1) | raw (16) | 20.847 | 16.587 | 0.729 | 1255 |
| Ridge (alpha=1) | PCA k=7 of 15 sensors | 20.694 | 16.540 | 0.733 | 1207 |
| Lasso (alpha=0.1) | PCA k=7 of 15 sensors | 20.687 | 16.515 | 0.734 | 1197 |
| Random Forest | raw (16) | 17.239 | 12.178 | 0.815 | 1089 |
| RandomForest tuned (final model) | raw + rolling30 + cycle | 15.850 | 12.004 | 0.844 | 391 |

### Health-stage classification (test FD001, 100 engines, last cycle)

| model | accuracy | macro_F1 | recall_healthy | recall_warning | recall_critical |
|---|---|---|---|---|---|
| Logistic Regression (tuned) | 0.760 | 0.761 | 0.673 | 0.700 | 1.000 |
| Random Forest (tuned) | 0.800 | 0.787 | 0.782 | 0.800 | 0.840 |
| SVM (tuned) | 0.770 | 0.776 | 0.673 | 0.750 | 1.000 |
| KNN (tuned) | 0.810 | 0.753 | 0.927 | 0.450 | 0.840 |
| ANN [128, 64, 32] | 0.820 | 0.812 | 0.764 | 0.750 | 1.000 |
| Stage 3 regressor + thresholds | 0.780 | 0.738 | 0.873 | 0.650 | 0.680 |

### K-Means cross-check (k = 3, unsupervised; compared with true stages)

| model | ARI | mapped_accuracy |
|---|---|---|
| K-Means k=3, train (80 engines) | 0.297 | 0.752 |
| K-Means k=3, val (20 engines) | 0.283 | 0.726 |
