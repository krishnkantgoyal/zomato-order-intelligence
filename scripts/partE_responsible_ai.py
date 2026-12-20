"""Part E task 6: fairness by city, human-oversight bands, privacy classification of every column.

Run from the repository root:  PYTHONPATH=. python scripts/partE_responsible_ai.py
"""
import json

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold, cross_val_predict

from src.report_utils import show

COST_FN, COST_FP = 120, 15
CALL_COST = 40          # assumption: a human support call costs INR 40 (a confirmation message costs INR 15)

train = pd.read_csv("data/train.csv")
test = pd.read_csv("data/test.csv")
cancel = joblib.load("models/cancel_pipeline.joblib")
threshold = json.load(open("models/cancel_threshold.json"))["threshold"]
proba = cancel.predict_proba(test)[:, 1]
test["flag"] = (proba >= threshold).astype(int)

# ------------------------------------------------------------------ (i) fairness by city
rows = []
for city, g in test.groupby("city"):
    pos, neg = g[g["cancelled"] == 1], g[g["cancelled"] == 0]
    rows.append({"city": city, "orders": len(g), "positives": len(pos), "selection_rate": g["flag"].mean(),
                 "TPR": pos["flag"].mean(), "FPR": neg["flag"].mean(),
                 "precision": g.loc[g["flag"] == 1, "cancelled"].mean()})
fair = pd.DataFrame(rows)
show(f"Fairness by city at threshold {threshold} (test set)", fair)
dpd = fair["selection_rate"].max() - fair["selection_rate"].min()
eod = fair["TPR"].max() - fair["TPR"].min()
ratio = fair["selection_rate"].min() / fair["selection_rate"].max()
print(f"Demographic parity difference: {dpd:.4f}")
print(f"Equal-opportunity difference (TPR): {eod:.4f}")
print(f"Selection ratio (lowest / highest): {ratio:.4f} -> {'FLAG (< 0.80)' if ratio < 0.8 else 'ok (>= 0.80)'}")

# ------------------------------------------------------------------ (iv) human-oversight bands
folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
oof = cross_val_predict(cancel, train, train["cancelled"], cv=folds, method="predict_proba")[:, 1]
ts = np.round(np.arange(0.05, 0.951, 0.01), 2)


def sweep(fp_cost):
    costs = []
    for t in ts:
        pred = oof >= t
        fn = ((~pred) & (train["cancelled"] == 1)).sum()
        fp = (pred & (train["cancelled"] == 0)).sum()
        costs.append((COST_FN * fn + fp_cost * fp) / len(train) * 1000)
    return float(ts[int(np.argmin(costs))])


t_low = sweep(COST_FP)          # = the Stage 2 threshold
t_high = sweep(CALL_COST)       # where a more expensive human call becomes worth it
print(f"\nBand thresholds from the training OOF cost sweep: message from {t_low:.2f} (FP cost {COST_FP}), "
      f"human call from {t_high:.2f} (FP cost {CALL_COST})")
bands = [("low", 0, t_low, "no action", 0), ("medium", t_low, t_high, "proactive confirmation message", COST_FP),
         ("high", t_high, 1.01, "human support call", CALL_COST)]
rows = []
for name, lo, hi, action, unit in bands:
    in_band = (proba >= lo) & (proba < hi)
    per_1000 = in_band.mean() * 1000
    rows.append({"band": name, "probability_range": f"[{lo:.2f}, {min(hi, 1):.2f})", "action": action,
                 "orders_per_1000": per_1000, "cancel_rate_in_band": test.loc[in_band, "cancelled"].mean(),
                 "action_cost_inr_per_1000": per_1000 * unit})
show("Human-oversight policy (volumes from the test set)", pd.DataFrame(rows))

# ------------------------------------------------------------------ (ii) privacy classification
PRIVACY = {
    "orders.csv": {"order_id": "quasi-identifier", "customer_id": "direct identifier (pseudonymous id)",
                   "restaurant_id": "non-identifying (business)", "order_ts": "quasi-identifier",
                   "city": "quasi-identifier", "items": "non-identifying", "order_value_inr": "non-identifying",
                   "distance_km": "quasi-identifier", "prep_time_min": "non-identifying",
                   "rider_load": "non-identifying", "weather": "non-identifying",
                   "payment_mode": "non-identifying", "promo_used": "non-identifying",
                   "delivery_time_min": "non-identifying", "cancelled": "non-identifying",
                   "refund_issued": "non-identifying"},
    "restaurants.csv": {"restaurant_id": "non-identifying (business)", "cuisine": "non-identifying",
                        "rating": "non-identifying", "avg_prep_min": "non-identifying", "price_tier": "non-identifying"},
    "customers.csv": {"customer_id": "direct identifier (pseudonymous id)", "city": "quasi-identifier",
                      "monthly_orders": "quasi-identifier", "avg_order_value_inr": "quasi-identifier",
                      "promo_share": "non-identifying", "late_night_share": "quasi-identifier"},
    "anomaly_truth.csv": {"order_id": "quasi-identifier"},
    "interactions.csv": {"user_id": "direct identifier (pseudonymous id)", "restaurant_id": "non-identifying (business)",
                         "rating": "non-identifying"},
    "tickets.csv": {"ticket_id": "quasi-identifier", "text": "quasi-identifier (free text may contain personal data)",
                    "category": "non-identifying"},
    "help_center.json": {"doc_id": "non-identifying", "text": "non-identifying"},
    "golden_set.json": {"question": "non-identifying", "expected_doc_id": "non-identifying"},
}
covered = 0
for fname, cols in PRIVACY.items():
    path = f"data/{fname}"
    actual = list(json.load(open(path))[0].keys()) if fname.endswith(".json") else list(pd.read_csv(path, nrows=1).columns)
    assert set(actual) == set(cols), f"privacy table does not match the columns of {fname}"
    covered += len(cols)
show("Privacy classification of every column", pd.DataFrame(
    [{"file": f, "column": c, "class": k} for f, cols in PRIVACY.items() for c, k in cols.items()]))
print(f"Columns covered: {covered} (asserted equal to the real columns of all 8 files)")
