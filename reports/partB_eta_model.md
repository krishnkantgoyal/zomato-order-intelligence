# Part B Stage 1 — Delivery-time (ETA) regression

All numbers are printed by `PYTHONPATH=. python scripts/partB_eta.py`.

## 1. Problem framing

- Target: `delivery_time_min` (minutes). Problem type: supervised regression.
- Success metric: RMSE on the test set (in minutes).
- Baseline: predict the training mean (53.9166 min) for every order → **baseline test RMSE 14.7496** (reporting figure, not used for any choice).
- Success criterion: final test RMSE at least 30% lower than the baseline, i.e. **≤ 10.3247**.

**ML Problem:** We need to show customers an ETA they can trust. It's a regression problem. We need to predict delivery time in mins as accurately as possible. A dumb model can predict avg of all training data and always reply that ETA is 54 mins. Our model has to beat this baseline by atleast 30%.

## 2. Features and leakage register

`src/features.py::build_features(df, freq_counts)` (first step of every pipeline, via `FunctionTransformer(build_features, kw_args={"freq_counts": freq_counts})`):
(a) joins restaurants.csv (cuisine, rating, avg_prep_min, price_tier); (b) hour and peak flag (19–21 inclusive); (c) hour_sin, hour_cos; (d) rest_freq = number of training orders of the restaurant (unseen id → 0); (e) dist_x_rain = distance_km × rain indicator (interaction) and distance_band = short ≤ 3 km / medium 3–6 km / long > 6 km / missing (binned).

The frequency counts use no target, so computing them once on the whole training set is acceptable; they are stored inside the pickled pipeline and never recomputed from new data.

Preprocessing (fitted on training data only): median imputation + StandardScaler for numeric columns; most-frequent imputation + OneHotEncoder(handle_unknown="ignore") for categorical columns, with `drop="first"` for the linear family.

**Rank check (linear design matrix with intercept): 30 columns + 1 = 31, rank = 31 (full column rank).**

### Leakage register

| column | decision | reason |
|---|---|---|
| order_id | excluded | identifier, carries no information about the delivery |
| customer_id | excluded | identifier; would only memorise customers |
| delivery_time_min | excluded | the target itself |
| cancelled | excluded | outcome known only after the order |
| refund_issued | excluded | recorded after the order outcome |
| order_ts | used only through hour, peak, hour_sin, hour_cos | raw timestamp is not a feature |
| restaurant_id | used only through rest_freq and the restaurant join | raw id is not a feature |
| is_value_outlier | excluded | audit flag from Part A, not an order attribute |
| prep_time_min | **excluded** | the actual kitchen time is measured only after cooking, so it is unknown when the estimate is shown; avg_prep_min from restaurants.csv is used instead |
| rider_load | **kept** | the rider's current queue is known when the order is placed |

**prep_time / rider_load:** 'prep_time_min' shall be excluded because it's the real cooking time which is known only once the cooking is done. So, we don't have it at the time of taking order. If we show it ETA, that would result in leakage. Thus, 'avg_prep_min' shall be considered. 'rider_load' on the other hand is known at the order time and hence it should be kept while calculating ETA.

## 3. Linear regression and kNN

### Top-3 linear coefficients (by absolute value)

| feature | coef_minutes |
|---|---|
| cat__weather_heavy_rain | 13.8965 |
| num__distance_km | 11.0081 |
| cat__weather_rain | 5.8288 |

Baseline (dropped) categories: city Bengaluru, weather clear, payment_mode card, cuisine Biryani, distance_band long. Numeric features are standardised; 1 standard deviation of distance_km = 2.711 km.

**Coefficients Explainations:** 
1. Heavy rain adds about 13.9 min compared to clear weather;
2. 11.0 min are added per 1 SD (~2.71 km), which is about 4.06 min per extra km;
3. Rain adds about 5.8 min compared to clear weather;

### kNN: 5-fold CV RMSE per k (shuffle, seed 42)

| k | cv_rmse_mean | cv_rmse_std |
|---|---|---|
| 3 | 7.9754 | 0.1757 |
| 5 | 7.5487 | 0.2295 |
| 7 | 7.3942 | 0.2449 |
| 9 | 7.3162 | 0.2461 |
| 11 | 7.2601 | 0.2564 |
| 13 | 7.2413 | 0.2596 |
| 15 | 7.2315 | 0.2431 |
| 17 | 7.2316 | 0.2491 |
| 19 | 7.2533 | 0.2506 |
| 21 | 7.2855 | 0.2383 |
| 23 | 7.2940 | 0.2426 |
| 25 | 7.2970 | 0.2410 |
| 27 | 7.3032 | 0.2411 |
| 29 | 7.3151 | 0.2453 |
| 31 | 7.3318 | 0.2425 |

Best k = 15.

## 4. Regularisation (alpha grid: 10 log-spaced values from 0.001 to 100)

### Ridge

| alpha | cv_rmse_mean |
|---|---|
| 0.0010 | 5.4067 |
| 0.0036 | 5.4067 |
| 0.0129 | 5.4067 |
| 0.0464 | 5.4067 |
| 0.1668 | 5.4067 |
| 0.5995 | 5.4066 |
| 2.1544 | 5.4066 |
| 7.7426 | 5.4071 |
| 27.8256 | 5.4138 |
| 100.0000 | 5.4676 |

### Lasso

| alpha | cv_rmse_mean |
|---|---|
| 0.0010 | 5.4062 |
| 0.0036 | 5.4051 |
| 0.0129 | 5.4041 |
| 0.0464 | 5.4173 |
| 0.1668 | 5.5446 |
| 0.5995 | 6.1736 |
| 2.1544 | 7.6319 |
| 7.7426 | 11.9280 |
| 27.8256 | 14.5551 |
| 100.0000 | 14.5551 |

### ElasticNet (l1_ratio 0.2 / 0.5 / 0.8)

| alpha | l1_ratio | cv_rmse_mean |
|---|---|---|
| 0.0010 | 0.2000 | 5.4068 |
| 0.0010 | 0.5000 | 5.4065 |
| 0.0010 | 0.8000 | 5.4063 |
| 0.0036 | 0.2000 | 5.4111 |
| 0.0036 | 0.5000 | 5.4079 |
| 0.0036 | 0.8000 | 5.4058 |
| 0.0129 | 0.2000 | 5.4505 |
| 0.0129 | 0.5000 | 5.4279 |
| 0.0129 | 0.8000 | 5.4102 |
| 0.0464 | 0.2000 | 5.6249 |
| 0.0464 | 0.5000 | 5.5523 |
| 0.0464 | 0.8000 | 5.4676 |
| 0.1668 | 0.2000 | 6.0250 |
| 0.1668 | 0.5000 | 5.8997 |
| 0.1668 | 0.8000 | 5.7478 |
| 0.5995 | 0.2000 | 7.1808 |
| 0.5995 | 0.5000 | 6.7857 |
| 0.5995 | 0.8000 | 6.3846 |
| 2.1544 | 0.2000 | 10.0286 |
| 2.1544 | 0.5000 | 9.4732 |
| 2.1544 | 0.8000 | 8.5433 |
| 7.7426 | 0.2000 | 12.9743 |
| 7.7426 | 0.5000 | 13.1275 |
| 7.7426 | 0.8000 | 13.0256 |
| 27.8256 | 0.2000 | 14.3403 |
| 27.8256 | 0.5000 | 14.5551 |
| 27.8256 | 0.8000 | 14.5551 |
| 100.0000 | 0.2000 | 14.5551 |
| 100.0000 | 0.5000 | 14.5551 |
| 100.0000 | 0.8000 | 14.5551 |

Chosen: Ridge alpha = 2.1544 (CV RMSE 5.4066); Lasso alpha = 0.0129 (5.4041); ElasticNet alpha = 0.0036, l1_ratio = 0.8 (5.4058).

Lasso (alpha=0.0129) zeroed 11 of 30 coefficients: ['num__items', 'num__rating', 'num__hour_sin', 'num__rest_freq', 'cat__city_Delhi', 'cat__city_Mumbai', 'cat__city_Pune', 'cat__payment_mode_cod', 'cat__payment_mode_wallet', 'cat__cuisine_North Indian', 'cat__cuisine_Pizza']
Ridge coefficients exactly zero: 0.

**Lasso vs Ridge:** the L1 penalty is sum of absolute values of coeficients. It has sharp corner at 0 and so the optimiser can be exactly = 0. On the other hand, The L2 penalty is sum of coeficient squares which only shrinks coefficients towards 0 and never touches 0. Here Lasso zeroed 11 and Ridge zeroed 0. A zeroed dummy, for example city_Delhi, means that category is no different from the baseline (Bengaluru).

## 5. Tree ensembles (ETA validation split: `train_test_split(train, test_size=0.2, random_state=42)`)

| model | OOB R² | validation R² | test R² (reporting only) |
|---|---|---|---|
| RandomForest (200 trees, min_samples_leaf=5) | 0.8372 | 0.8358 | 0.8326 |

XGBoost early stopping: best iteration 139 (val RMSE 5.5506) — early stopping is used only for this validation-split fit, never inside cross-validation.

### Random forest top-5: impurity vs permutation importance (permutation on the validation split)

| rank | impurity_feature | impurity | permutation_feature | permutation_rmse_increase |
|---|---|---|---|---|
| 1 | num__distance_km | 0.6668 | num__distance_km | 1.0304 |
| 2 | num__avg_prep_min | 0.1290 | num__avg_prep_min | 0.2044 |
| 3 | num__dist_x_rain | 0.0566 | num__dist_x_rain | 0.0868 |
| 4 | num__rider_load | 0.0304 | num__rider_load | 0.0441 |
| 5 | num__peak | 0.0238 | num__peak | 0.0429 |

**Impurity vs permutation:** impurity importance is measured using training data at the time trees are being built, and it favours features with many split points. Permutation importance measures how much the validation error rises when a feature is shuffled. So they can disagree, but here they give the same order.

## 6. Tuning and experiment log

- Exhaustive GridSearchCV on the random forest (8 configurations): best: {'max_depth': 16, 'min_samples_leaf': 5, 'n_estimators': 200} CV RMSE 5.8482
- RandomizedSearchCV on XGBoost (20 sampled configurations): best: {'subsample': 0.85, 'n_estimators': 600, 'min_child_weight': 1, 'max_depth': 3, 'learning_rate': 0.02, 'colsample_bytree': 0.85} CV RMSE 5.5170
- data_version = SHA-256 of data/train.csv = `243f86b5baad4ccab41afab96bfb682413cedcd3d7280077672829f4a610c0c6`
- Selection rule: the lowest mean 5-fold CV RMSE on the training set. Test metrics appear only in the FINAL row.

| run_id | model | cv_rmse_mean | cv_rmse_std | val_rmse | test_rmse | test_mae | test_r2 | notes |
|---|---|---|---|---|---|---|---|---|
| R01 | LinearRegression | 5.4067 | 0.1654 | 5.4175 |  |  |  | drop=first |
| R02 | KNN k=5 | 7.5487 | 0.2295 | 7.3472 |  |  |  |  |
| R03 | KNN k=15 | 7.2315 | 0.2431 | 7.1046 |  |  |  | k chosen by 5-fold CV |
| R04 | Ridge | 5.4066 | 0.1655 | 5.4164 |  |  |  | alpha chosen by CV |
| R05 | Lasso | 5.4041 | 0.1654 | 5.4069 |  |  |  | alpha chosen by CV |
| R06 | ElasticNet | 5.4058 | 0.1653 | 5.4122 |  |  |  | alpha chosen by CV |
| R07 | Ridge alpha=100 | 5.4676 | 0.1700 | 5.4407 |  |  |  | strong penalty for comparison |
| R08 | RandomForest | 5.8483 | 0.1662 | 5.7976 |  |  |  | OOB run settings |
| R09 | XGBoost (best iteration) | 5.5678 | 0.1667 | 5.5506 |  |  |  | n_estimators from early stopping on val split |
| R10 | RandomForest GridSearch | 5.8482 | 0.1665 | 5.7986 |  |  |  | best of 8-config grid |
| R11 | XGBoost RandomizedSearch | 5.5170 | 0.1784 | 5.5016 |  |  |  | best of 20 sampled configs |
| R12 | XGBoost shallow | 5.5257 | 0.1848 | 5.4936 |  |  |  | depth-2 comparison |
| FINAL | Lasso | 5.4041 | 0.1654 | 5.4069 | 5.5724 | 4.1538 | 0.8573 | refit of R05 on full train; val_rmse from the 80% fit |

**Final model: Lasso (alpha 0.0129). Test RMSE 5.5724, MAE 4.1538, R² 0.8573. Reduction vs baseline 62.2% → the 30% target is met.**

**Why Linear beats trees:** ETA is mostly additive that is (distance × minutes per km + weather + prep). A linear model captures that  more easily and accurately. However, trees are trying to make a straight line with steps by adding errors.

## 7. Residuals and segments (test set)

Residuals (actual - predicted): mean 0.0116, std 5.5736

### RMSE by city

| city | n | rmse | resid_std |
|---|---|---|---|
| Bengaluru | 518 | 5.3250 | 5.3301 |
| Delhi | 450 | 5.4220 | 5.4248 |
| Hyderabad | 426 | 5.4238 | 5.4300 |
| Mumbai | 525 | 5.4154 | 5.4169 |
| Pune | 473 | 6.2422 | 6.2415 |

### RMSE by distance band (cut points 3 km and 6 km)

| band | n | rmse | resid_std |
|---|---|---|---|
| short (<=3 km) | 950 | 4.3511 | 4.3520 |
| medium (3-6 km) | 866 | 4.9463 | 4.9484 |
| long (>6 km) | 485 | 5.9341 | 5.9400 |
| distance missing | 91 | 14.0737 | 14.1493 |

**Residuals:** 
1. Does the error spread grow with distance? - Yes;
2. What does it mean for how the ETA is shown? - If ETA is shown as a range like 55 to 65 mins, instead of just a fixed number like 60 mins then that would increase accuracy/reliability. Also, range +- mins shall be higher for longer distances.
3. For business: An ETA prediction may be off by 4-5 mins.
4. Limitations: Orders where distance is missing have RMSE 14.1, which is barely better than the baseline. Also, Pune is worse than the other cities.

## 8. Artefact

- File: models/eta_pipeline.joblib, 0.003 MB (limit 25 MB), saved with `joblib.dump(..., compress=3)`.
- SHA-256: `24746733a2aabad19f64b4264f97ec396f75c7cc8582ca3680f075c4558e4bcc` 
- First pipeline step: `build_features`. Reloaded and used to predict 5 test rows:
  Predictions for 5 test rows: [49.92, 58.96, 57.4, 37.52, 58.16]
  Actual values: [44.0, 60.5, 57.0, 38.6, 58.0]

A model file must never be loaded from an untrusted source: unpickling can run arbitrary code.
