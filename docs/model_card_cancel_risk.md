# Model card — Cancellation-risk model

**Files:** models/cancel_pipeline.joblib (build_features → preprocessing with drop="first" → logistic regression), models/cancel_threshold.json (threshold 0.10). Produced by scripts/partB_cancel.py.

## Intended use
Flag orders at order time that are likely to be cancelled, so operations can send a proactive confirmation (and, for the highest band, a human call). Not for refusing service to customers.

## Training data
data/train.csv (9,568 orders, 626 cancelled = 6.54%). Same leak-free feature set as the ETA model; refund_issued and delivery_time_min are excluded because they are only known after the outcome (with them, test ROC-AUC was 0.998 — leakage).

## Metrics
| metric | value |
|---|---|
| CV PR-AUC (5-fold, train) | 0.2615 ± 0.0351 (no-skill 0.0656) |
| test PR-AUC / ROC-AUC | 0.3303 / 0.8058 |
| test at threshold 0.10: recall / precision | 0.5669 / 0.2079 |
| test cost at 0.10 vs 0.50 (INR per 1,000 orders) | 5,537 vs 7,262 |

By city (threshold 0.10, test): selection rate 0.147–0.225, TPR 0.48–0.66, precision 0.16–0.28; selection ratio 0.65 (flagged, below 0.80). See reports/partE_serving_and_responsible_ai.md.

## Limitations
About 4 of 5 flags are false alarms, and there are few cancellations per city.


## Ethical considerations
Never refuse or penalise COD customers because of a flag, and a human reviews the high band.