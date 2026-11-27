# Viva notes: C-MAPSS FD001 RUL project

All numbers below come from the CSV files in outputs/ produced by the final run of src/run_all.py.


## The big picture

The data is 100 simulated jet engines (FD001). Each engine runs from healthy until it fails, and 21 sensors plus 3 operating settings are recorded once per cycle (one cycle is roughly one flight). The goal is to predict how many cycles each engine has left (Remaining Useful Life, RUL), and also to put each engine in a health stage: healthy, warning or critical. The test set has 100 different engines that are cut off some time before failure; NASA gives the true RUL at the last recorded cycle of each.

The three rules the whole project is built on:
1. Split by engine, never by row.
2. Fit every scaler, PCA and model on training data only.
3. Choose models using validation or cross-validation only; look at the test set once, at the end.


## Stage 1: preprocessing (Stage1.py)

What it does. Loads the training file, computes RUL for every row as (that engine's last cycle minus this cycle), caps it at 125, and turns RUL into a health stage (critical if RUL is 30 or less, warning if 80 or less, otherwise healthy). It drops columns that never change, splits the 100 engines into 80 for training and 20 for validation, and scales features with a StandardScaler fitted on the training engines.

Why this way. If rows were split randomly, cycle 50 of engine 7 could be in training and cycle 51 in validation. Those two rows are almost identical, so the model would look much better than it really is. Splitting by engine means validation engines are completely unseen, like the real test engines.

Results. 20,631 training rows from 100 engines. 80 training engines (16,779 rows) and 20 validation engines (3,852 rows). Eight columns are flat and dropped: op2, op3, s1, s5, s10, s16, s18, s19. The health stages are imbalanced: 60.7% healthy, 24.2% warning, 15.0% critical.

Likely questions.

Q: Why split by engine?
A: Rows from the same engine are strongly related (cycle 50 and 51 look almost the same). A random row split leaks the same engine into both sides, so the validation score is falsely good. Splitting by engine tests the model on engines it has never seen, which is the real task.

Q: Why cap RUL at 125?
A: Early in life an engine is healthy and its sensors just show noise, so a row at RUL 190 looks the same as a row at RUL 160. Asking the model to tell them apart makes it learn noise. Capping says "anything far from failure is simply healthy", which matches what the sensors can actually show.

Q: Why drop the flat columns?
A: A column that never changes carries no information, and its standard deviation is zero, so z-scoring would divide by zero and PCA would be distorted.

Q: Why fit the scaler on training data only?
A: The scaler learns a mean and standard deviation. If it sees validation or test data, information about those engines leaks into training. Fitting on training only keeps the evaluation honest.


## Stage 2: baseline regression (Stage2.py)

What it does. Trains four regressors (Linear Regression, Ridge, Random Forest, Gradient Boosting) on the raw per-cycle features to predict capped RUL, and scores them on validation and on the test set.

Why this way. A baseline shows how good a simple approach is, so later improvements can be measured against it. Each model is a Pipeline (scaler then model), so the scaler is always fitted on training rows.

Results (test). Linear Regression RMSE 20.85, NASA score 1255. Random Forest RMSE 17.24, NASA 1089. Gradient Boosting RMSE 17.39, NASA 1093. Trees beat the linear models because degradation is not a straight line in the sensors.

Likely questions.

Q: What is RMSE?
A: Root mean squared error: the typical size of the prediction error, in cycles. An RMSE of 17 means predictions are typically about 17 cycles off.

Q: Why is the NASA score asymmetric?
A: Predicting that an engine has more life than it really has (a late prediction) is dangerous: the engine could fail in service. Predicting too little life (early) only wastes some maintenance. So the score grows faster for late errors (divide by 10) than for early errors (divide by 13). Lower is better.

Q: Why is the validation NASA score so much larger than the test one?
A: The validation NASA score is summed over every validation row (3,852 rows), while the test score is summed over one row per engine (100 rows). That is why the column is named val_NASA_sum_all_rows: the two cannot be compared.


## Stage 3: feature engineering and tuning (Stage3.py)

What it does. Adds rolling features: for each engine and each sensor, the mean and standard deviation over the last W cycles. It tries W = 5, 10, 20, 30, then also tries adding the cycle number. It then tunes Ridge, Random Forest and Gradient Boosting with GroupKFold cross-validation, picks the best on validation, refits it on all 100 training engines and scores the test set once.

Why this way. A single cycle is noisy, but degradation is a trend. The rolling mean shows where the sensor is heading, and the rolling standard deviation shows how unstable it is. Windows are computed per engine and only use past cycles, which is all you would have in real life.

Results. Validation RMSE with Gradient Boosting: raw 18.30, rolling window 30 17.58, rolling 30 plus cycle 14.58. After tuning, Random Forest had the best validation RMSE (14.02; CV RMSE 16.25). Final test result: RMSE 15.85, MAE 12.00, R² 0.844, NASA score 391 (against 1089 for the Stage 2 Random Forest).

Likely questions.

Q: Isn't using cycle as a feature cheating?
A: No. In real life you always know how many cycles an engine has already flown; it is in the logbook. It is information available at prediction time, not information from the future. It mainly tells the model "an engine this old is statistically closer to failure".

Q: What is GroupKFold and why use it?
A: It is cross-validation where each fold holds out whole groups, here whole engines. Normal KFold would split rows of the same engine across folds and leak, exactly like a random row split.

Q: Why refit on all 100 engines at the end?
A: Once the settings are chosen on validation, the 20 validation engines are just extra training data. Using them makes the final model a little better. The test set is still untouched.

Q: Are the validation numbers trustworthy?
A: They are a bit optimistic, because I used them to choose the window and the model. The test numbers are the honest ones.


## Stage 4: first health-stage classifier (Stage4.py)

What it does. Classifies each row into healthy, warning or critical with Logistic Regression and Random Forest, each with and without class_weight="balanced". It picks the best by validation macro-F1 and compares it with a second approach: taking the Stage 3 regressor's RUL prediction and applying the 30/80 thresholds.

Results. Best on validation: balanced Logistic Regression (macro-F1 0.872). On test: macro-F1 0.758, critical recall 0.96 (24 of 25 critical engines). The regressor-plus-thresholds approach: macro-F1 0.738, critical recall only 0.68.

Likely questions.

Q: Why macro-F1 and not accuracy?
A: The classes are imbalanced (about 61% healthy). A model that always says "healthy" gets about 61% accuracy and is useless. Macro-F1 computes F1 for each class separately and averages them, so the small critical and warning classes count as much as the big healthy one.

Q: Why does a dedicated classifier beat thresholding the regressor on critical recall?
A: The regressor is trained to minimise error over all RUL values, mostly the many healthy rows. The classifier, with balanced class weights, is trained directly to separate the classes and is pushed to care about critical rows.


## Stage 5: PCA (Stage5_pca.py)

What it does. Runs PCA on the 15 remaining sensors (z-scored, training engines only). It reports explained variance, finds how many components keep 90% of the variance, plots the data in PC space coloured by health stage, shows the loadings, and tests Ridge and Lasso on raw sensors against principal components.

Why this way. op1 is left out because it is an operating setting, not a sensor, and in FD001 it is just noise around one operating condition. The question is which sensors carry the degradation signal. The scaler and PCA are fitted on training engines only.

Results. PC1 explains 60.3% of the variance; 7 components are needed for 90% (90.2%). The top PC1 sensors are s11, s12, s4, s7 and s15 (loadings +0.309, −0.304, +0.300, −0.298, +0.286), and each is strongly correlated with RUL (between 0.72 and 0.78 in size). The PC1 score correlates −0.832 with RUL, so PC1 is a degradation axis. PC2 is mainly s14 and s9; PC3 is almost only s6. For regression, Ridge with 2 components gets a validation RMSE of 21.47 against 21.30 with all 15 sensors: almost the same with far fewer features, but not better.

Likely questions.

Q: What does a PCA loading mean?
A: A loading is the weight of one original sensor in a principal component. A large loading (positive or negative) means that sensor moves a lot along that component. Since PC1 tracks RUL, the sensors with large PC1 loadings are the ones that change as the engine degrades. The sign only says which direction the sensor moves relative to the others in the same component.

Q: Why do some PC1 loadings have opposite signs?
A: Some sensors rise as the engine wears (s11, s4, s15) and others fall (s12, s7). The opposite signs match their correlations with RUL, which also have opposite signs.

Q: Why does PCA not improve the regression?
A: PCA is unsupervised. It keeps directions of high variance, not directions that predict RUL. Here the main variance direction happens to be degradation, so little is lost, but nothing is gained in accuracy. Its value is compression and interpretation.

Q: Why scale before PCA?
A: PCA looks for directions of largest variance. Without scaling, sensors with large units (s9 and s14 have standard deviations around 20) would dominate just because of their units.


## Stage 6: SVM, KNN, Random Forest, Logistic Regression with tuning (Stage6_classifiers.py)

What it does. Trains the four classifiers with default settings ("before"), then tunes each with GridSearchCV over GroupKFold folds, optimising macro-F1 ("after"). Each tuned model is refitted on all 100 training engines and scored once on the test set.

Results, validation macro-F1 before to after: Logistic Regression 0.872 to 0.873, Random Forest 0.863 to 0.862, SVM 0.881 to 0.875, KNN 0.825 to 0.831. Test macro-F1: Random Forest 0.787, SVM 0.776, Logistic Regression 0.761, KNN 0.753. Critical recall on test: Logistic Regression and SVM 1.000, Random Forest and KNN 0.840.

Likely questions.

Q: Why did tuning hardly change anything, and even make SVM slightly worse on validation?
A: The default settings were already reasonable. GridSearchCV picks the settings that are best averaged over folds of the 80 training engines, which is not guaranteed to be best on these particular 20 validation engines. A change of 0.007 is within noise.

Q: Why is KNN the weakest on warning (recall 0.45)?
A: KNN has no class_weight option; it just takes a vote of the nearest neighbours. Warning rows sit between healthy and critical, and the more numerous healthy rows dominate the vote, so many warning engines are called healthy.

Q: Why can the best model on macro-F1 differ from the best on critical recall?
A: Macro-F1 averages all three classes. Random Forest is better balanced across healthy and warning, while Logistic Regression and SVM catch every critical engine but produce more false warnings on healthy engines. Which is "better" depends on whether false alarms or missed failures cost more.

Q: Why is the scaler inside the pipeline even for Random Forest?
A: Trees do not need scaling, but putting every model in the same pipeline shape keeps the comparison fair and makes sure scaling is always fitted on the training fold only.


## Stage 7: feedforward ANN (Stage7_ann.py)

What it does. Builds Keras Sequential networks with Dense layers and a 3-way softmax output, and compares four architectures: [32], [64, 32], [128, 64, 32], and [64, 32] with Dropout 0.2. Each is trained with class weights (0.543 healthy, 1.398 warning, 2.255 critical), Adam with learning rate 0.001, and early stopping on the 20 validation engines. The best architecture is retrained on all 100 engines for the same number of epochs and tested.

Why this way. The validation engines are passed explicitly as validation_data. validation_split is never used because it takes the last rows of the array, which splits engines by row and leaks. The scaler is fitted only on the training engines, and the code asserts this.

Results. Validation macro-F1: [32] 0.853, [64, 32] 0.852, [128, 64, 32] 0.867, [64, 32] with dropout 0.854. Best is [128, 64, 32] (16,579 parameters), with the best validation loss at epoch 6. On test: accuracy 0.820, macro-F1 0.812, critical recall 1.000.

Likely questions.

Q: Why does the ANN not win?
A: In this run it actually has the best test macro-F1 (0.812 against 0.787 for Random Forest), but I would not claim it is better. On validation it was slightly behind SVM and Logistic Regression, and on 100 test engines a gap of 0.025 is two or three engines. With small tabular data like this, tree models and well-regularised linear models are usually as good as a neural network, because there is no image or sequence structure for the network to exploit.

Q: Why does the validation loss start rising after epoch 6?
A: The network starts to overfit: it keeps getting better on the training engines while getting worse on unseen engines. Early stopping keeps the weights from the best epoch.

Q: How do you train the final model without a validation set for early stopping?
A: I retrain for exactly the best number of epochs found with the validation engines (6), on all 100 engines.

Q: Why class weights?
A: Without them the network mostly sees healthy rows and is rewarded for predicting healthy. The weights make a mistake on a critical row cost about four times as much as one on a healthy row.


## Stage 8: K-Means cross-check (Stage8_kmeans.py)

What it does. Takes the training rows in the 7-component PCA space from Stage 5 and runs K-Means without labels. It checks k from 2 to 8 with the elbow method and the silhouette score, uses k = 3 (one per health stage), and compares the clusters with the true stages. The same fitted model is applied to the validation engines.

Results. Silhouette is best at k = 2 (0.399); at k = 3 it is 0.316. With k = 3, ARI is 0.297 on training engines and 0.283 on validation engines. After mapping each cluster to its majority stage, accuracy is 0.752 (train) and 0.726 (val). Two clusters map to healthy (purity 0.929 and 0.610), one maps to critical (purity 0.738), and no cluster maps to warning.

Likely questions.

Q: Why don't K-Means clusters match the stages exactly?
A: The stages come from thresholds I chose (30 and 80 cycles) on a continuous decline. The data has no natural gap at those points. K-Means finds the two ends (clearly healthy, clearly worn), but the middle is a smooth slide, so it splits it somewhere that does not match the warning band.

Q: Why map clusters to stages before computing accuracy?
A: Cluster numbers are arbitrary: cluster 0 is not "healthy" just because healthy is stage 0. So each cluster is first renamed to the stage most of its rows belong to. ARI does not need this mapping because it ignores the names of the groups.

Q: What is the adjusted Rand index?
A: It measures how often two rows that share a true stage also share a cluster, corrected for chance. 0 means no better than random, 1 means a perfect match. 0.297 means a real but partial match.

Q: Why is the silhouette best at k = 2?
A: The clearest natural split in the data is roughly "fine" versus "worn". That itself supports the idea that three stages are a human labelling, not natural clusters.


## Stage 9: final comparison (Stage9_summary.py)

What it does. Reads the result CSVs of Stages 2 to 8 and builds one comparison table and one bar chart. It does not retrain anything, so the summary cannot disagree with the stages.

Results. Best regressor: tuned Random Forest with rolling features and cycle, test RMSE 15.85 and NASA score 391. Best classifier on test macro-F1: the ANN (0.812), then Random Forest (0.787), SVM (0.776), Logistic Regression (0.761), KNN (0.753), and the regressor with thresholds (0.738). K-Means: ARI 0.297, majority-mapped accuracy 0.752.

Likely questions.

Q: Which model would you deploy?
A: For RUL, the tuned Random Forest. For health stages, if missing a failing engine is the main risk, a model with critical recall 1.000 (Logistic Regression, SVM or the ANN). Logistic Regression is the simplest and easiest to explain, while the ANN has the best overall macro-F1.

Q: How confident are you in the ranking of the classifiers?
A: Not very, for the close ones. The test set has 100 engines and only 25 critical ones, so one engine changes critical recall by 0.04. The differences between the top classifiers are a few engines.

Q: What would you improve with more time?
A: Use the other subsets (FD002 to FD004, with several operating conditions), try sequence models that use the full engine history, and repeat the split with several random seeds to get error bars.
