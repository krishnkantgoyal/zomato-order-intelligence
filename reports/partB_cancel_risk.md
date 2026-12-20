# Part B Stage 2 — Cancellation-risk classifier

All numbers are printed by `PYTHONPATH=. python scripts/partB_cancel.py`.

Business costs: false negative (missed cancellation) INR 120; false positive (unneeded confirmation call) INR 15.

## 1. Framing and imbalance

Positive class: `cancelled = 1`.

| set | not_cancelled (0) | cancelled (1) | positive_rate |
|---|---|---|---|
| train | 8942 | 626 | 0.0654 |
| test | 2235 | 157 | 0.0656 |

- "Never cancelled" dummy accuracy on test: **0.9344**
- No-skill PR-AUC (= test positive rate): **0.0656**

**Metrics:** A dumb model which always says "not cancelled" already gets 93.4% accuracy while catching zero cancellations. ROC-AUC looks good because there are so many true negatives. The data is highly imbalanced. PR-AUC focuses on the rare positive class.

## 2. Leakage audit

Plain logistic regression with `refund_issued` and `delivery_time_min` added as features: **test ROC-AUC = 0.9977** (reporting figure). Both columns are then removed.

### Leakage register additions (Stage 2, order time)

| column | decision | reason |
|---|---|---|
| refund_issued | excluded | set to 1 for every cancelled order, recorded after the outcome |
| delivery_time_min | excluded | only known after delivery, which a cancelled order never reaches |
| order_id, customer_id, cancelled (target), is_value_outlier | excluded | same reasons as Stage 1 |
| prep_time_min | excluded | same decision as Stage 1: actual kitchen time is not known at order time |
| rider_load | kept | same decision as Stage 1: known when the order is placed |

**0.998 AUC:** refund_issued and delivery_time_min are only known after the outcome, so the model should never have them otherwise we have data leakage. We must always prevent data leakage because it artificially shows better results in testing phase which would not be true in production/real life.

## 3. Logistic regression

### Default settings, threshold 0.5

|  | pred 0 | pred 1 |
|---|---|---|
| actual 0 | 2229 | 6 |
| actual 1 | 144 | 13 |

precision 0.6842, recall 0.0828, F1 0.1477
Hand-computed from cells (TP=13, FP=6, FN=144): precision 0.6842, recall 0.0828, F1 0.1477 -> equal to sklearn (asserted)

| order_id | probability | predicted_class | actual |
|---|---|---|---|
| 100376 | 0.0214 | 0 | 0 |
| 105045 | 0.2206 | 0 | 0 |
| 105272 | 0.0097 | 0 | 0 |
| 104708 | 0.0074 | 0 | 0 |
| 101619 | 0.5300 | 1 | 1 |

**Probability vs class:** Probability is model's risk score (0–1) while the class is either 'yes' or 'no' we get after applying a threshold on the risk score.

### class_weight="balanced", threshold 0.5

|  | pred 0 | pred 1 |
|---|---|---|
| actual 0 | 1653 | 582 |
| actual 1 | 44 | 113 |

precision 0.1626, recall 0.7197, F1 0.2653

## 4. Five approaches (StratifiedKFold(5, shuffle=True, random_state=42), same folds for all)

scale_pos_weight = negatives / positives = 14.2843. SMOTE runs inside an `imblearn.pipeline.Pipeline` with steps  ['features', 'prep', 'sampler', 'model'], so it is applied only while fitting each training fold; validation folds and the test set are never oversampled.

| approach | precision | recall | f1 | pr_auc | pr_auc_std | roc_auc |
|---|---|---|---|---|---|---|
| (a) LogReg default | 0.5100 | 0.0527 | 0.0950 | 0.2615 | 0.0351 | 0.7783 |
| (b) LogReg class weights | 0.1503 | 0.6790 | 0.2461 | 0.2515 | 0.0303 | 0.7755 |
| (c) LogReg + SMOTE (imblearn) | 0.1517 | 0.6790 | 0.2480 | 0.2507 | 0.0313 | 0.7734 |
| (d) RandomForest class weights | 0.2439 | 0.4202 | 0.3080 | 0.2546 | 0.0438 | 0.7704 |
| (e) XGBoost scale_pos_weight | 0.1709 | 0.6134 | 0.2671 | 0.2610 | 0.0319 | 0.7741 |

Best by mean CV PR-AUC: (a) LogReg default (0.2615); runner-up (e) XGBoost scale_pos_weight (0.2610); gap 0.0005 vs fold std 0.0351 -> near-tie: True

**Chosen by the stated criterion: (a) logistic regression (default).** The top two differ by much less than one fold standard deviation, so this is a near-tie (as the brief expects: about 0.26 ± 0.03).

**Near-tie:** The gap between logistic regression and XGBoost is just 0.0005 which is far smaller than the fold std of 0.035. This means that neither one is better than the other. In this case we should prefer the simpler and more explainable approach.

## 5. Decision tree and pruning

| tree | train_pr_auc | test_pr_auc | gap | depth |
|---|---|---|---|---|
| unpruned | 1.0000 | 0.0810 | 0.9190 | 21 |
| pruned | 0.2033 | 0.2041 | -0.0008 | 4 |

Root Gini by hand 1 - sum(p^2) = 0.1222916096; library = 0.1222916096 (asserted within 1e-9)

### Pruned tree rules (weights = [not cancelled, cancelled] training orders in each leaf)

```
|--- num__distance_km <= 1.517
|   |--- cat__payment_mode_cod <= 0.500
|   |   |--- num__order_value_inr <= 0.021
|   |   |   |--- num__rider_load <= 0.361
|   |   |   |   |--- weights: [3617.000, 61.000] class: 0
|   |   |   |--- num__rider_load >  0.361
|   |   |   |   |--- weights: [1564.000, 82.000] class: 0
|   |   |--- num__order_value_inr >  0.021
|   |   |   |--- num__rider_load <= 1.073
|   |   |   |   |--- weights: [1423.000, 92.000] class: 0
|   |   |   |--- num__rider_load >  1.073
|   |   |   |   |--- weights: [220.000, 44.000] class: 0
|   |--- cat__payment_mode_cod >  0.500
|   |   |--- num__rider_load <= 1.784
|   |   |   |--- num__order_value_inr <= 0.049
|   |   |   |   |--- weights: [1181.000, 102.000] class: 0
|   |   |   |--- num__order_value_inr >  0.049
|   |   |   |   |--- weights: [232.000, 64.000] class: 0
|   |   |--- num__rider_load >  1.784
|   |   |   |--- weights: [55.000, 37.000] class: 0
|--- num__distance_km >  1.517
|   |--- num__rider_load <= 0.361
|   |   |--- cat__payment_mode_cod <= 0.500
|   |   |   |--- num__order_value_inr <= -0.001
|   |   |   |   |--- weights: [285.000, 22.000] class: 0
|   |   |   |--- num__order_value_inr >  -0.001
|   |   |   |   |--- weights: [104.000, 23.000] class: 0
|   |   |--- cat__payment_mode_cod >  0.500
|   |   |   |--- weights: [75.000, 24.000] class: 0
|   |--- num__rider_load >  0.361
|   |   |--- num__order_value_inr <= -0.161
|   |   |   |--- num__avg_prep_min <= 0.052
|   |   |   |   |--- weights: [39.000, 11.000] class: 0
|   |   |   |--- num__avg_prep_min >  0.052
|   |   |   |   |--- weights: [44.000, 6.000] class: 0
|   |   |--- num__order_value_inr >  -0.161
|   |   |   |--- num__hour_cos <= -1.082
|   |   |   |   |--- weights: [40.000, 13.000] class: 0
|   |   |   |--- num__hour_cos >  -1.082
|   |   |   |   |--- weights: [63.000, 45.000] class: 0
```

**Pruning:** 
1. For unpruned, we have: train 1.00, test 0.08, gap 0.92. This means that the model learnt the data (overfitting) instead of making predictions.
2. For depth 4 pruned, we have: train 0.20, test 0.20, gap about 0. Which means that while the overfitting is gone and the model is better, every leaf still has more 0s than 1s. So at 0.5 and pruning of depth 4 we almost don't predict anything properly, we need even lower threshold due to imbalanced data.

## 6. Threshold tuning by business cost (training out-of-fold probabilities only)

Sweep 0.05 to 0.95 in steps of 0.01; cost = (120 × FN + 15 × FP) / n × 1000.

| threshold | cost_per_1000 |
|---|---|
| 0.0500 | 6904.2642 |
| 0.1000 | 5701.8186 |
| 0.1500 | 5949.5192 |
| 0.2000 | 6230.1421 |
| 0.2500 | 6401.0242 |
| 0.3000 | 6703.5953 |
| 0.3500 | 6985.7860 |
| 0.4000 | 7198.9967 |
| 0.4500 | 7336.9565 |
| 0.5000 | 7490.5936 |
| 0.5500 | 7639.5276 |
| 0.6000 | 7733.5911 |
| 0.6500 | 7761.8102 |
| 0.7000 | 7794.7324 |
| 0.7500 | 7805.7065 |
| 0.8000 | 7815.1129 |
| 0.8500 | 7813.5452 |
| 0.9000 | 7851.1706 |
| 0.9500 | 7851.1706 |

Lowest OOF cost at threshold 0.10: 5701.82 INR per 1,000 orders. Cost if no order is ever flagged (train): 7851.17.
Saved in models/cancel_threshold.json.

Chosen model test PR-AUC 0.3303, ROC-AUC 0.8058

Test confusion matrix at 0.10:

|  | pred 0 | pred 1 |
|---|---|---|
| actual 0 | 1896 | 339 |
| actual 1 | 68 | 89 |

Test confusion matrix at 0.50:

|  | pred 0 | pred 1 |
|---|---|---|
| actual 0 | 2229 | 6 |
| actual 1 | 144 | 13 |

| threshold | cost_per_1000 | recall | precision | flagged |
|---|---|---|---|---|
| 0.1000 | 5537.2074 | 0.5669 | 0.2079 | 428 |
| 0.5000 | 7261.7057 | 0.0828 | 0.6842 | 19 |

**Threshold:**
1. A missed cancellation costs ₹120 while a call costs ₹15.
2. Calling is worth it if p × 120 > 15, so p > 15/135 ≈ 0.11, and the best is 0.10.
3. Test cost falls from 7,262 (at 0.5) to 5,537 per 1,000 orders, which saves about ₹1,700 per 1,000 orders. Model calls about 428 of 2,392 orders and catches 57% of cancellations.

## 7. SHAP (XGBoost, tree explainer)

| feature | mean_abs_shap |
|---|---|
| num__rider_load | 0.4859 |
| num__distance_km | 0.4620 |
| num__order_value_inr | 0.4417 |
| cat__payment_mode_cod | 0.4233 |
| num__promo_used | 0.2572 |

SHAP base value (log-odds): -0.0003

| order | order_id | probability | raw margin | base + ΣSHAP | top-3 contributions (log-odds) |
|---|---|---|---|---|---|
| highest risk | 107570 | 0.9507 | 2.9591 | 2.9591 | num__distance_km +0.839, cat__weather_heavy_rain +0.837, cat__payment_mode_cod +0.563 |
| median risk | 102409 | 0.2772 | -0.9583 | -0.9583 | num__rider_load -0.511, cat__payment_mode_cod -0.333, num__promo_used +0.158 |
| lowest risk | 104266 | 0.0017 | -6.3611 | -6.3611 | num__avg_prep_min -1.645, num__rider_load -1.275, num__promo_used -1.085 |

Additivity (base value + sum of SHAP values = `predict(X, output_margin=True)`) is asserted within 1e-4 for all three orders.

Raw inputs of the three orders:
- raw inputs: distance 10.66, rider_load 3.0, weather heavy_rain, payment cod, value 1353.0, promo 0
- raw inputs: distance 5.71, rider_load 1.0, weather rain, payment upi, value 895.0, promo 0
- raw inputs: distance nan, rider_load 0.0, weather clear, payment wallet, value 919.0, promo 1

**SHAP:**
1. Highest risk (95%): a long distance delivery in heavy rain which is to be paid by COD.
2. Median (28%): low rider load and non-COD payment pull the risk down.
3. Lowest (0.2%): a fast kitchen, a free rider, and a promo used.

## 8. Saved pipeline

Saved models/cancel_pipeline.joblib ((a) LogReg default): 0.004 MB, sha256 b2ab3e672440b960bddde0690b5a614383a11c4148f86d51f1b44fb0402ea4e3. First step: build_features.
