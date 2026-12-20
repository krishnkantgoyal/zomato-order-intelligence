"""Part E task 4: send 200 simulated requests, report latency percentiles and sample log lines.

Run from the repository root:  PYTHONPATH=. python scripts/partE_monitoring.py
"""
import os

import pandas as pd
from fastapi.testclient import TestClient

from app.main import STATE, app
from mlops.monitoring import LOG_PATH
from src.features import RAW_INPUTS

if os.path.exists(LOG_PATH):
    os.remove(LOG_PATH)                         # start a fresh log for this run

rows = pd.read_csv("data/test.csv").dropna(subset=RAW_INPUTS).sample(100, random_state=42)
bodies = [{c: (r[c].item() if hasattr(r[c], "item") else r[c]) for c in RAW_INPUTS} for _, r in rows.iterrows()]
for b in bodies:
    b["rider_load"], b["items"], b["promo_used"] = int(b["rider_load"]), int(b["items"]), int(b["promo_used"])

with TestClient(app) as client:
    for b in bodies:                            # 100 x 2 endpoints = 200 requests
        assert client.post("/predict/eta", json=b).status_code == 200
        assert client.post("/predict/cancel-risk", json=b).status_code == 200
    client.post("/predict/eta", json=bodies[0] | {"items": 0})      # one invalid request -> error counter
    snap = STATE["monitor"].snapshot()

lat = snap["latency_ms"]
print(f"Requests timed: {lat['n']}")
print("| metric | value |\n|---|---|")
for k in ["p50", "p95", "p99", "mean"]:
    print(f"| {k} latency (ms) | {lat[k]:.3f} |")
print(f"| total predictions (counter) | {snap['total_predictions']} |")
print(f"| total errors (counter) | {snap['total_errors']} |")
print(f"| flagged share of last 100 cancel-risk predictions (gauge) | {snap['flagged_share_last_100']:.2f} |")

print("\n20 sample log lines from logs/predictions.jsonl:")
with open(LOG_PATH) as fh:
    lines = fh.readlines()
for line in lines[:20]:
    print(line.rstrip())
