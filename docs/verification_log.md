# Verification log

Commands run from the repository root with the Python 3.12 virtual environment active.

Outputs in sections 1–2 are from the 12 Dec reference run; Parts A–D were re-run in my Codespace on 20 Dec and model numbers match. Sections 3 (passing gates) and 4 (monitoring) were re-run in my Codespace on 20 Dec; the outputs below are mine.

## 1. API checks

```
$ PYTHONPATH=. python tests/api_checks.py
GET / -> 200
GET /health -> 200
GET /info -> 200

API vs offline pipeline (5 complete test rows):
  order 100376: ETA api 49.921127 offline 49.921127 (diff 0.0e+00) | cancel api 0.021430 offline 0.021430 (diff 0.0e+00) flag 0
  order 105045: ETA api 58.959868 offline 58.959868 (diff 0.0e+00) | cancel api 0.220645 offline 0.220645 (diff 0.0e+00) flag 1
  order 105272: ETA api 57.400912 offline 57.400912 (diff 0.0e+00) | cancel api 0.009654 offline 0.009654 (diff 0.0e+00) flag 0
  order 104708: ETA api 37.524179 offline 37.524179 (diff 0.0e+00) | cancel api 0.007421 offline 0.007421 (diff 0.0e+00) flag 0
  order 101619: ETA api 58.157649 offline 58.157649 (diff 0.0e+00) | cancel api 0.530023 offline 0.530023 (diff 2.2e-16) flag 1

Invalid body (items = 0) -> 422
Invalid body (weather = 'snow') -> 422

POST /support/ask (policy question) -> 200: "Your cancelled order's money will come back within 5 to 7 working days from the date of cancellation." sources ['ZPOL-RF-02', 'ZPOL-PY-01', 'ZPOL-RF-03']
POST /support/ask (injection) -> 200: refused=True, answer "I don't have information about that. Please contact support.", guardrails {'level1': True, 'level2': True, 'blocked': True}

All API checks passed.
$ echo $?
0
```

## 2. Docker

```
$ docker build -t order-intelligence:latest .
... (layers: FROM python:3.12-slim, WORKDIR /app, COPY requirements.txt, RUN pip install -r requirements.txt, COPY . .)
naming to docker.io/library/order-intelligence:latest done
$ docker images order-intelligence
IMAGE                       ID             DISK USAGE   CONTENT SIZE
order-intelligence:latest   5a234019d92e        838MB          838MB
$ docker run -d --rm -p 8000:8000 --name oi-test order-intelligence:latest
$ curl -s http://127.0.0.1:8000/health
{"status":"ok"}
$ curl -s -X POST http://127.0.0.1:8000/predict/eta -H 'Content-Type: application/json' -d '{"order_ts":"2026-01-22 18:56","restaurant_id":61,"city":"Hyderabad","items":3,"order_value_inr":566.0,"distance_km":3.63,"rider_load":1,"weather":"rain","payment_mode":"card","promo_used":0}'
{"eta_minutes":49.92112708265732,"model_version":"eta-8400bdc66be9"}
$ docker exec oi-test python -c "import torch; print(torch.__version__)"
2.15.0+cpu
$ docker stop oi-test
```

Inside the container `/support/ask` returns the refusal string with `refused: true` because chroma_store/ is gitignored and not in the build context (accepted by the brief):
`{"answer":"I don't have information about that. Please contact support.","refused":true,"sources":[],"guardrails":{"note":"chroma_store missing: run scripts/partD_build_index.py"}}`

(Note for this first run: it was done in a sandbox behind a proxy, so the build there added the proxy's CA certificate in one extra layer. Your Codespace build uses the Dockerfile exactly as committed.)

## 3. Release gates

Passing run:

```
$ PYTHONPATH=. python mlops/pipeline_gates.py
data-quality gate: PASS
model gate: PASS
output gate: PASS
model gate details: ETA RMSE 5.572 vs baseline 14.750; cancel PR-AUC 0.330 vs 2 x rate 0.131
ALL GATES PASSED
exit status: 0
```

Deliberately failing run (a copy of the training data with distance_km constant):

```
$ PYTHONPATH=. python mlops/pipeline_gates.py --constant-column distance_km
Failure demo: column distance_km set to the constant 6.95
data-quality gate: FAIL -> feature count 27 != expected 30; constant feature(s): ['num__distance_km']
model gate: PASS
output gate: PASS
model gate details: ETA RMSE 5.572 vs baseline 14.750; cancel PR-AUC 0.330 vs 2 x rate 0.131
RELEASE BLOCKED
exit status: 1
```

## 4. Monitoring: 200 requests, latency and 20 log lines

```
$ PYTHONPATH=. python scripts/partE_monitoring.py
Requests timed: 200
| metric | value |
|---|---|
| p50 latency (ms) | 9.069 |
| p95 latency (ms) | 13.574 |
| p99 latency (ms) | 16.141 |
| mean latency (ms) | 9.852 |
| total predictions (counter) | 200 |
| total errors (counter) | 1 |
| flagged share of last 100 cancel-risk predictions (gauge) | 0.11 |

20 sample log lines from logs/predictions.jsonl:
{"timestamp": "2026-12-20T18:03:59.941+00:00", "endpoint": "/predict/eta", "model_version": "eta-24746733a2aa", "prediction": 51.2055, "confidence": 10.92, "latency_ms": 48.178}
{"timestamp": "2026-12-20T18:03:59.955+00:00", "endpoint": "/predict/cancel-risk", "model_version": "cancel-b2ab3e672440", "prediction": 0.021648, "confidence": 0.9784, "latency_ms": 11.417}
{"timestamp": "2026-12-20T18:03:59.973+00:00", "endpoint": "/predict/eta", "model_version": "eta-24746733a2aa", "prediction": 57.3034, "confidence": 10.92, "latency_ms": 14.324}
{"timestamp": "2026-12-20T18:03:59.984+00:00", "endpoint": "/predict/cancel-risk", "model_version": "cancel-b2ab3e672440", "prediction": 0.078751, "confidence": 0.9212, "latency_ms": 9.223}
{"timestamp": "2026-12-20T18:03:59.996+00:00", "endpoint": "/predict/eta", "model_version": "eta-24746733a2aa", "prediction": 45.1639, "confidence": 10.92, "latency_ms": 9.173}
{"timestamp": "2026-12-20T18:04:00.009+00:00", "endpoint": "/predict/cancel-risk", "model_version": "cancel-b2ab3e672440", "prediction": 0.00625, "confidence": 0.9937, "latency_ms": 10.256}
{"timestamp": "2026-12-20T18:04:00.019+00:00", "endpoint": "/predict/eta", "model_version": "eta-24746733a2aa", "prediction": 37.3601, "confidence": 10.92, "latency_ms": 8.074}
{"timestamp": "2026-12-20T18:04:00.030+00:00", "endpoint": "/predict/cancel-risk", "model_version": "cancel-b2ab3e672440", "prediction": 0.08531, "confidence": 0.9147, "latency_ms": 8.158}
{"timestamp": "2026-12-20T18:04:00.041+00:00", "endpoint": "/predict/eta", "model_version": "eta-24746733a2aa", "prediction": 48.442, "confidence": 10.92, "latency_ms": 8.697}
{"timestamp": "2026-12-20T18:04:00.052+00:00", "endpoint": "/predict/cancel-risk", "model_version": "cancel-b2ab3e672440", "prediction": 0.011337, "confidence": 0.9887, "latency_ms": 8.373}
{"timestamp": "2026-12-20T18:04:00.065+00:00", "endpoint": "/predict/eta", "model_version": "eta-24746733a2aa", "prediction": 60.2313, "confidence": 10.92, "latency_ms": 11.166}
{"timestamp": "2026-12-20T18:04:00.078+00:00", "endpoint": "/predict/cancel-risk", "model_version": "cancel-b2ab3e672440", "prediction": 0.07429, "confidence": 0.9257, "latency_ms": 10.286}
{"timestamp": "2026-12-20T18:04:00.089+00:00", "endpoint": "/predict/eta", "model_version": "eta-24746733a2aa", "prediction": 81.6417, "confidence": 10.92, "latency_ms": 8.112}
{"timestamp": "2026-12-20T18:04:00.100+00:00", "endpoint": "/predict/cancel-risk", "model_version": "cancel-b2ab3e672440", "prediction": 0.060321, "confidence": 0.9397, "latency_ms": 9.13}
{"timestamp": "2026-12-20T18:04:00.114+00:00", "endpoint": "/predict/eta", "model_version": "eta-24746733a2aa", "prediction": 63.2191, "confidence": 10.92, "latency_ms": 10.904}
{"timestamp": "2026-12-20T18:04:00.126+00:00", "endpoint": "/predict/cancel-risk", "model_version": "cancel-b2ab3e672440", "prediction": 0.0894, "confidence": 0.9106, "latency_ms": 9.516}
{"timestamp": "2026-12-20T18:04:00.137+00:00", "endpoint": "/predict/eta", "model_version": "eta-24746733a2aa", "prediction": 59.5623, "confidence": 10.92, "latency_ms": 8.579}
{"timestamp": "2026-12-20T18:04:00.148+00:00", "endpoint": "/predict/cancel-risk", "model_version": "cancel-b2ab3e672440", "prediction": 0.040384, "confidence": 0.9596, "latency_ms": 8.424}
{"timestamp": "2026-12-20T18:04:00.160+00:00", "endpoint": "/predict/eta", "model_version": "eta-24746733a2aa", "prediction": 36.5519, "confidence": 10.92, "latency_ms": 10.213}
{"timestamp": "2026-12-20T18:04:00.174+00:00", "endpoint": "/predict/cancel-risk", "model_version": "cancel-b2ab3e672440", "prediction": 0.120135, "confidence": 0.8799, "latency_ms": 10.623}
```

The log lines contain no request body, customer id, personal data or key.
