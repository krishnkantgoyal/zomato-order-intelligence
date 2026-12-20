# Part E — Serving, MLOps, monitoring and responsible AI

Commands and full outputs are in docs/verification_log.md. 

## 1. API (app/main.py)

Endpoints: `GET /`, `GET /health` → `{"status": "ok"}`, `GET /info`, `POST /predict/eta` (eta_minutes, model_version), `POST /predict/cancel-risk` (cancel_probability, flag, threshold, model_version), `POST /support/ask` (answer, refused, sources, guardrails).
Request bodies are Pydantic models (items ≥ 1, weather ∈ {clear, rain, heavy_rain}, city ∈ the five cities, payment_mode ∈ {upi, card, cod, wallet}, promo_used 0/1, order_ts "YYYY-MM-DD HH:MM"). Models load once at start-up (lifespan). Both saved pipelines start with `build_features` (the training function), with the training restaurant counts stored inside the pipeline, so training–serving skew cannot happen.
Serving feature list follows the leakage register: prep_time_min is not requested; rider_load is.

`tests/api_checks.py` passes (exit status 0): every endpoint 200; items = 0 → 422; API = offline pipeline for 5 complete test rows (max difference 2.2e-16 < 1e-9); injection to /support/ask refused.

## 2. Packaging

requirements.txt (exact pins, CPU PyTorch index), .gitignore (`__pycache__/`, virtual environments, `chroma_store/`, `logs/`), .dockerignore, Dockerfile (python:3.12-slim, WORKDIR, requirements copied and installed before the code, Uvicorn on 0.0.0.0:8000). Build/run evidence: docs/verification_log.md.

## 3. Release gates (mlops/pipeline_gates.py)

| gate | checks |
|---|---|
| data quality | no missing values after the pipeline's imputation; exactly 30 features; binary cancelled; no constant feature; minority share ≥ 5% (configurable) |
| model | ETA test RMSE ≥ 30% below baseline; cancel PR-AUC ≥ 2 × positive rate; no NaN probabilities |
| output | cancel labels only 0/1; ETA predictions all positive |

Passing run: all three PASS, exit status 0. Deliberate failure (`--constant-column distance_km`): data-quality gate FAIL ("feature count 27 != expected 30; constant feature(s): ['num__distance_km']"), RELEASE BLOCKED, exit status 1.

**5% minority share:** The gate catches broken data where one class has almost vanished. But for some events (like cancellations at about 6.5%, which are infact rare by nature), the threshold must be adjustable. Otherwise, the gate would block good data.

## 4. Structured logging and metrics (mlops/monitoring.py)

Each prediction writes one JSON line to logs/predictions.jsonl (gitignored): timestamp, endpoint, model_version, prediction, confidence (cancel: max(p, 1−p); ETA: the ±95% band in minutes, 1.96 × test RMSE) and latency_ms. No request body, personal data or key is logged. Counter: total predictions / errors; gauge: flagged share of the last 100 cancel-risk predictions; latency distribution.

200 simulated requests through the test client:

| metric | value |
|---|---|
| p50 latency (ms) | 9.069 |
| p95 latency (ms) | 13.574 |
| p99 latency (ms) | 16.141 |
| mean latency (ms) | 9.852 |
| total predictions (counter) | 200 |
| total errors (counter) | 1 |
| flagged share of last 100 cancel-risk predictions (gauge) | 0.11 |

**P99:** The average hides the slowest requests. P99 is what the unluckiest 1 in 100 customers waits, and that's what they feel and complain about. In our case: p99 is 16.1 ms as compared to mean of 9.9 ms.

## 5. Drift (mlops/drift.py, scripts/partE_drift.py)

Reference: data/train.csv. PSI uses 10 bins with edges at the reference quantiles (duplicate edges dropped; bins column = bins actually used), 1e-4 added to empty bins. Missing weather: train 193 of 9568, test 46 of 2392 Shifted copy: heavy_rain 184 -> 598 rows (414 relabelled; target 25% of 2392 = 598) 

### (a) train vs test

| feature | model_feature | bins | ks_stat | ks_p | psi | flag |
|---|---|---|---|---|---|---|
| items | yes | 6 | 0.0080 | 0.9996 | 0.0007 | no drift |
| order_value_inr | yes | 10 | 0.0133 | 0.8861 | 0.0017 | no drift |
| distance_km | yes | 10 | 0.0142 | 0.8471 | 0.0031 | no drift |
| prep_time_min | no (not a model feature) | 10 | 0.0144 | 0.8324 | 0.0030 | no drift |
| rider_load | yes | 5 | 0.0048 | 1.0000 | 0.0009 | no drift |
| promo_used | yes | 1 | 0.0080 | 0.9996 | 0.0000 | no drift |
| weather (clear/rain/heavy_rain/missing) | yes | 4 | nan | nan | 0.0007 | no drift |

### (b) train vs shifted test (distance + 4 km; heavy_rain relabelled to 25%)

| feature | model_feature | bins | ks_stat | ks_p | psi | flag |
|---|---|---|---|---|---|---|
| items | yes | 6 | 0.0080 | 0.9996 | 0.0007 | no drift |
| order_value_inr | yes | 10 | 0.0133 | 0.8861 | 0.0017 | no drift |
| distance_km | yes | 10 | 0.6178 | 0.0000 | 4.8945 | significant drift |
| prep_time_min | no (not a model feature) | 10 | 0.0144 | 0.8324 | 0.0030 | no drift |
| rider_load | yes | 5 | 0.0048 | 1.0000 | 0.0009 | no drift |
| promo_used | yes | 1 | 0.0080 | 0.9996 | 0.0000 | no drift |
| weather (clear/rain/heavy_rain/missing) | yes | 4 | nan | nan | 0.2326 | significant drift |

Flags: PSI < 0.1 no drift; 0.1–0.2 monitor; > 0.2 significant drift. The shifted set shows significant drift for distance_km (and weather), the unshifted set none above 0.2.

**Retraining rule:** We may retrain when any model feature has PSI > 0.2 (like distance in the shifted test, 4.89), or maybe when live RMSE/PR-AUC gets let say 10% worse than what we had at release. We can even do monthly checks and release only if all the gates pass.

## 6. Responsible AI

### (i) Fairness by city (cancel risk, threshold 0.10, test set)

| city | orders | positives | selection_rate | TPR | FPR | precision |
|---|---|---|---|---|---|---|
| Bengaluru | 518 | 33 | 0.1853 | 0.5455 | 0.1608 | 0.1875 |
| Delhi | 450 | 25 | 0.1467 | 0.4800 | 0.1271 | 0.1818 |
| Hyderabad | 426 | 29 | 0.1737 | 0.6552 | 0.1385 | 0.2568 |
| Mumbai | 525 | 29 | 0.2248 | 0.6552 | 0.1996 | 0.1610 |
| Pune | 473 | 41 | 0.1564 | 0.5122 | 0.1227 | 0.2838 |

Demographic parity difference: 0.0781
Equal-opportunity difference (TPR): 0.1752
Selection ratio (lowest / highest): 0.6525 -> FLAG (< 0.80)

**Fairness:** 
1. There are only 25–41 cancellations per city, so the TPR gaps (0.48–0.66) are noisy.
2. Selection ratio of 0.65 is flagged because Mumbai has been flagged the most (22%), and this matches Mumbai's higher real cancellation rate in Part A. So this isn't necessarily unfair.
3. Mitigation: per-city thresholds shall equalise TPR. The trade-off is higher cost or more false alarms in some cities, plus a more complex system..

### (ii) Privacy

| file | column | class |
|---|---|---|
| orders.csv | order_id | quasi-identifier |
| orders.csv | customer_id | direct identifier (pseudonymous id) |
| orders.csv | restaurant_id | non-identifying (business) |
| orders.csv | order_ts | quasi-identifier |
| orders.csv | city | quasi-identifier |
| orders.csv | items | non-identifying |
| orders.csv | order_value_inr | non-identifying |
| orders.csv | distance_km | quasi-identifier |
| orders.csv | prep_time_min | non-identifying |
| orders.csv | rider_load | non-identifying |
| orders.csv | weather | non-identifying |
| orders.csv | payment_mode | non-identifying |
| orders.csv | promo_used | non-identifying |
| orders.csv | delivery_time_min | non-identifying |
| orders.csv | cancelled | non-identifying |
| orders.csv | refund_issued | non-identifying |
| restaurants.csv | restaurant_id | non-identifying (business) |
| restaurants.csv | cuisine | non-identifying |
| restaurants.csv | rating | non-identifying |
| restaurants.csv | avg_prep_min | non-identifying |
| restaurants.csv | price_tier | non-identifying |
| customers.csv | customer_id | direct identifier (pseudonymous id) |
| customers.csv | city | quasi-identifier |
| customers.csv | monthly_orders | quasi-identifier |
| customers.csv | avg_order_value_inr | quasi-identifier |
| customers.csv | promo_share | non-identifying |
| customers.csv | late_night_share | quasi-identifier |
| anomaly_truth.csv | order_id | quasi-identifier |
| interactions.csv | user_id | direct identifier (pseudonymous id) |
| interactions.csv | restaurant_id | non-identifying (business) |
| interactions.csv | rating | non-identifying |
| tickets.csv | ticket_id | quasi-identifier |
| tickets.csv | text | quasi-identifier (free text may contain personal data) |
| tickets.csv | category | non-identifying |
| help_center.json | doc_id | non-identifying |
| help_center.json | text | non-identifying |
| golden_set.json | question | non-identifying |
| golden_set.json | expected_doc_id | non-identifying |

Columns covered: 38 (asserted equal to the real columns of all 8 files)

**Privacy:** 
1. Pseudonymisation replaces ids with a code that can be linked back with a key. Anonymisation removes identity itself so that it can never be linked back.
2. Decision: logs should store no identifiers. Monitoring doesn't need identifiers, and that means less risk. If we need to debug, we can use a pseudonymised order id with restricted access.

### (iii) Documentation

docs/model_card_eta.md, docs/model_card_cancel_risk.md, docs/decisions.md.

### (iv) Human oversight

Band thresholds from the training OOF cost sweep: message from 0.10 (FP cost 15), human call from 0.27 (FP cost 40)

| band | probability_range | action | orders_per_1000 | cancel_rate_in_band | action_cost_inr_per_1000 |
|---|---|---|---|---|---|
| low | [0.00, 0.10) | no action | 821.0702 | 0.0346 | 0.0000 |
| medium | [0.10, 0.27) | proactive confirmation message | 138.7960 | 0.1416 | 2081.9398 |
| high | [0.27, 1.00) | human support call | 40.1338 | 0.4375 | 1605.3512 |

**Cost of oversight:** About 40 of every 1,000 orders go to a human call (₹1,605 per 1,000) and about 139 get a message (₹2,082). That's about ₹3,700 per 1,000 orders in action cost. The ₹40 call cost is an assumption: if real calls cost more, the high band should start higher.

## 7. Version control and README

See README.md (reproduction commands with one-line results) and the commit history (at least 12 commits on at least 8 days).
