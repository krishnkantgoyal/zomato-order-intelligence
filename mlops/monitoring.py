"""Structured prediction logging and in-memory metrics: counters, a gauge and a latency distribution."""
import json
import os
import time
from collections import deque
from datetime import datetime, timezone

import numpy as np

LOG_PATH = "logs/predictions.jsonl"


class Monitor:
    def __init__(self, log_path=LOG_PATH):
        self.log_path = log_path
        self.total_predictions = 0          # counter
        self.total_errors = 0               # counter
        self.recent_flags = deque(maxlen=100)   # last 100 cancel-risk flags, for the gauge
        self.latencies_ms = []              # latency distribution
        os.makedirs(os.path.dirname(log_path), exist_ok=True)

    def flagged_share(self):
        """Gauge: share of the last 100 cancel-risk predictions that were flagged."""
        return float(np.mean(self.recent_flags)) if self.recent_flags else 0.0

    def latency_percentiles(self):
        if not self.latencies_ms:
            return {}
        arr = np.array(self.latencies_ms)
        return {"p50": float(np.percentile(arr, 50)), "p95": float(np.percentile(arr, 95)),
                "p99": float(np.percentile(arr, 99)), "mean": float(arr.mean()), "n": len(arr)}

    def record(self, endpoint, model_version, prediction, confidence, latency_ms, flag=None):
        """Write ONE JSON line. Never the request body, personal data or keys."""
        self.total_predictions += 1
        self.latencies_ms.append(latency_ms)
        if flag is not None:
            self.recent_flags.append(int(flag))
        line = {"timestamp": datetime.now(timezone.utc).isoformat(timespec="milliseconds"),
                "endpoint": endpoint, "model_version": model_version, "prediction": prediction,
                "confidence": confidence, "latency_ms": round(latency_ms, 3)}
        with open(self.log_path, "a") as fh:
            fh.write(json.dumps(line) + "\n")

    def record_error(self):
        self.total_errors += 1

    def snapshot(self):
        return {"total_predictions": self.total_predictions, "total_errors": self.total_errors,
                "flagged_share_last_100": self.flagged_share(), "latency_ms": self.latency_percentiles()}


class Timer:
    """with Timer() as t: ...  then t.ms holds the elapsed milliseconds."""

    def __enter__(self):
        self.start = time.perf_counter()
        return self

    def __exit__(self, *exc):
        self.ms = (time.perf_counter() - self.start) * 1000
