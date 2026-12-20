# Model card — Delivery-time (ETA) model

**File:** models/eta_pipeline.joblib (build_features → preprocessing → Lasso, alpha 0.0129). Produced by scripts/partB_eta.py.

## Intended use
Show customers an estimated delivery time, in minutes, when they place an order. Not for rider pay or performance decisions.

## Training data
data/train.csv: 9,568 cleaned synthetic orders (80% stratified split of 11,960, seed 42), January to April 2026, five cities. Features known at order time: distance, rider load, items, order value, promo flag, restaurant rating / average prep time / price tier / cuisine, hour (sine, cosine, peak flag), restaurant order frequency, distance × rain, distance band, city, weather, payment mode. Excluded: prep_time_min (actual kitchen time, known only after cooking), identifiers, outcomes (cancelled, refund_issued).

## Metrics (test set, 2,392 orders)
| metric | value |
|---|---|
| baseline RMSE (train mean) | 14.7496 |
| test RMSE | 5.5724 (62.2% below baseline) |
| test MAE | 4.1538 |
| test R² | 0.8573 |

| segment | RMSE |
|---|---|
| Bengaluru / Delhi / Hyderabad / Mumbai / Pune | 5.33 / 5.42 / 5.42 / 5.42 / 6.24 |
| short ≤ 3 km / medium 3–6 km / long > 6 km | 4.35 / 4.95 / 5.93 |
| distance missing (91 orders) | 14.07 |

## Limitations
Errors grow with distance, it's very poor when distance is missing, and the data is synthetic and covers only 4 months.

## Ethical considerations
An under-estimate breaks trust, so show a range, and don't use it to judge riders.
