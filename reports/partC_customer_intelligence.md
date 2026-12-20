# Part C — Customer segmentation, anomaly detection and recommendation

All numbers are printed by `PYTHONPATH=. python scripts/partC_customer_intelligence.py`.


## 1. Segmentation (K-Means, 10 initialisations, seed 42, on the 4 standardised behaviour columns)

| K | WCSS | dunn_index |
|---|---|---|
| 2 | 3587.0425 | 0.1740 |
| 3 | 900.6426 | 0.3342 |
| 4 | 811.7905 | 0.0108 |
| 5 | 741.7513 | 0.0138 |
| 6 | 702.1487 | 0.0282 |
| 7 | 667.2131 | 0.0282 |

Dunn index = minimum distance between points of different clusters ÷ maximum distance between two points of the same cluster (computed from the definition in `src/customer_intel.py::dunn_index`).

**Chosen K = 3.**
**Justification:** WCSS falls sharply from 3,587 (K=2) to 901 (K=3), then only slowly after that (812, 742…), so K=3 is the elbow. The Dunn index peaks at K=3 (0.334), which means well-separated, compact clusters, and it collapses to about 0.01 at K=4. Since both measures agree, K = 3 is chosen.

## 2. Segment profiles and PCA

| segment | size | monthly_orders | avg_order_value_inr | promo_share | late_night_share |
|---|---|---|---|---|---|
| 0 | 338 | 5.0760 | 647.2679 | 0.1501 | 0.4016 |
| 1 | 842 | 3.0630 | 280.6185 | 0.1008 | 0.0545 |
| 2 | 620 | 9.0079 | 421.3138 | 0.4508 | 0.0974 |

**Segment names and actions:**
1. Segment 0 (338): high value (₹647), a lot of late-night ordering (40%). For example "Late-night premium", served with late-night restaurant slots and extra riders after 11 PM.
2. Seg 1 (842): few orders (3/month), low value (₹281), few promos. For example "Occasional/low-value", targeted with win-back offers.
3. Seg 2 (620): most frequent (9/month), heavy promo use (45%). For example "Frequent deal-seekers", given a loyalty plan instead of repeated discounts.

| component | explained_ratio | cumulative |
|---|---|---|
| PC1 | 0.5341 | 0.5341 |
| PC2 | 0.4046 | 0.9387 |
| PC3 | 0.0337 | 0.9724 |
| PC4 | 0.0276 | 1.0000 |

Sum of ratios: 1.000000; components needed for 95%: 3

| segment | PC1 | PC2 |
|---|---|---|
| 0 | 1.4340 | 2.2305 |
| 1 | -1.5106 | 0.0398 |
| 2 | 1.2697 | -1.2700 |

**PCA limitation:** PCs are mixtures of all 4 features, so they're hard to name. PCA is also linear only. PC1+PC2 keep 93.9%, so a 2-D plot hides about 6%.

## 3. Anomaly detection (cleaned orders, train + test, numeric gaps filled with the median)

Cleaned orders (train + test): 11960; injected anomalies present: 120 of 120
order_value_inr: mean 1019.2, std 2721.5, skew 10.4566; IQR fences -583.5 .. 2052.5

| method | flagged | true_positives | precision | recall | f1 |
|---|---|---|---|---|---|
| z-score |z| > 3 | 120 | 120 | 1.0000 | 1.0000 | 1.0000 |
| IQR fences | 156 | 120 | 0.7692 | 1.0000 | 0.8696 |
| IsolationForest (0.01) | 120 | 117 | 0.9750 | 0.9750 | 0.9750 |

IsolationForest uses items, order_value_inr, distance_km, prep_time_min, rider_load (contamination 0.01, seed 42).

## 4. Sensitivity and limits

| contamination | flagged | true_positives | precision | recall | f1 |
|---|---|---|---|---|---|
| 0.0050 | 60 | 60 | 1.0000 | 0.5000 | 0.6667 |
| 0.0100 | 120 | 117 | 0.9750 | 0.9750 | 0.9750 |
| 0.0200 | 240 | 120 | 0.5000 | 1.0000 | 0.6667 |

**Anomaly method:** 
1. Our table has z-score F1 1.00, IsolationForest 0.975, and IQR 0.87 (it over-flags: 156 flagged in total of which 120 were true).
2. When z-score fails: with strong skew, extreme values inflate the mean and SD, so they hide each other ("masking").
3. In the present case, the skew is 10.46, so yes condition for failure are present. But the injected orders are so extreme (₹14k–40k vs a mean of about ₹1k) that they still clear 3 SD. That makes z-score fragile, and it could fail on milder anomalies.
4. Thus we should deploy IsolationForest. It is multi-feature, needs no distribution assumption, and is nearly as good. Note that its result depends on contamination (0.005 → recall 0.5, 0.02 → precision 0.5).

## 5. Item-based collaborative filtering

Ratings 19694; users present 2996 (ids up to 3000); restaurants 80
Sparsity over present users: 0.9178; over the 3,000-user panel: 0.9179

Protocol: 20% of ratings held out at random (seed 42). User means and item–item cosine similarities (on mean-centred columns, unrated = 0) are fitted on the 80% training ratings only.
Neighbour rule: restaurants the user rated in training with **positive** similarity to the target, the 10 most similar (ties → smaller restaurant_id); prediction = user mean + Σ(sim × centred rating) / Σ|sim|. No positive neighbour → user mean; user with no training rating → global training mean.

| predictor | test RMSE |
|---|---|
| global training mean (2.9384) | 1.1751 |
| item-based CF | 1.0055 |

(Reference run: about 1.175 and about 1.0; matched.)

**CF vs global mean:** CF is lower with RMSE 1.006 vs 1.175. But since, the data is 91.8% sparse, so many users have few neighbours and fall back to their own mean. This limits how much CF can gain.

### Top-5 recommendations (refit on all ratings; already-rated restaurants excluded; ties → smaller id)

User 1:

| restaurant_id | predicted_rating |
|---|---|
| 71 | 2.469076 |
| 58 | 2.343936 |
| 56 | 2.288605 |
| 46 | 2.282392 |
| 6 | 2.278685 |

User 2:

| restaurant_id | predicted_rating |
|---|---|
| 42 | 4.781524 |
| 68 | 4.723649 |
| 10 | 4.698831 |
| 8 | 4.680101 |
| 59 | 4.644614 |

User 3 (only 3 ratings: restaurant 2 → 2, 28 → 4, 39 → 2; mean 2.6667):

| restaurant_id | predicted_rating |
|---|---|
| 1 | 4.000000 |
| 11 | 4.000000 |
| 12 | 4.000000 |
| 13 | 4.000000 |
| 14 | 4.000000 |

These match the reference lists (71, 58, 56, 46, 6 / 42, 68, 10, 8, 59 / 1, 11, 12, 13, 14). Note: the brief describes user 3's 4.0 predictions as "the user's mean"; here the user's mean is 2.6667 and the 4.0 comes from the single positive-similarity neighbour (restaurant 28, rated 4): 2.6667 + 1.3333 = 4.0.
