"""FastAPI service: ETA, cancel risk and the support assistant behind one API.

Run from the repository root:  PYTHONPATH=. uvicorn app.main:app --host 0.0.0.0 --port 8000
Both pipelines start with build_features (the same function used in training), so training and
serving cannot drift apart; the training restaurant counts live inside the saved pipelines.
"""
import json
import os
from contextlib import asynccontextmanager
from typing import Literal

import joblib
import pandas as pd
from fastapi import FastAPI
from fastapi.exception_handlers import request_validation_exception_handler
from fastapi.exceptions import RequestValidationError
from pydantic import BaseModel, Field

from mlops.monitoring import Monitor, Timer
from src.features import CATEGORICAL, NUMERIC, RAW_INPUTS
from src.report_utils import sha256_of

ETA_PATH = "models/eta_pipeline.joblib"
CANCEL_PATH = "models/cancel_pipeline.joblib"
THRESHOLD_PATH = "models/cancel_threshold.json"
ETA_TEST_RMSE = 5.5724          # FINAL row of experiments/experiment_log.csv (for the ± band)
STATE = {}


class Order(BaseModel):
    """One order at the moment it is placed (only columns known at that time)."""
    order_ts: str = Field(pattern=r"^\d{4}-\d{2}-\d{2} \d{2}:\d{2}$", examples=["2026-03-14 20:15"])
    restaurant_id: int = Field(ge=1)
    city: Literal["Bengaluru", "Mumbai", "Delhi", "Hyderabad", "Pune"]
    items: int = Field(ge=1)
    order_value_inr: float = Field(gt=0)
    distance_km: float = Field(gt=0)
    rider_load: int = Field(ge=0)
    weather: Literal["clear", "rain", "heavy_rain"]
    payment_mode: Literal["upi", "card", "cod", "wallet"]
    promo_used: int = Field(ge=0, le=1)


class Question(BaseModel):
    question: str = Field(min_length=1, max_length=1000)


@asynccontextmanager
async def lifespan(app):
    """Load the models ONCE at start-up (only ever load model files you created yourself)."""
    STATE["eta"] = joblib.load(ETA_PATH)
    STATE["cancel"] = joblib.load(CANCEL_PATH)
    STATE["threshold"] = json.load(open(THRESHOLD_PATH))["threshold"]
    STATE["eta_version"] = "eta-" + sha256_of(ETA_PATH)[:12]
    STATE["cancel_version"] = "cancel-" + sha256_of(CANCEL_PATH)[:12]
    STATE["monitor"] = Monitor()
    yield
    STATE.clear()


app = FastAPI(title="Order Intelligence API", lifespan=lifespan)


@app.exception_handler(RequestValidationError)
async def count_validation_errors(request, exc):
    """Count invalid requests (they still get FastAPI's normal 422 answer)."""
    STATE["monitor"].record_error()
    return await request_validation_exception_handler(request, exc)


def to_frame(order):
    return pd.DataFrame([order.model_dump()])


@app.get("/")
def root():
    return {"message": "Welcome to the Order Intelligence API. See /docs for the endpoints."}


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/info")
def info():
    return {"models": {"eta": {"file": ETA_PATH, "version": STATE["eta_version"],
                               "estimator": type(STATE["eta"].named_steps["model"]).__name__},
                       "cancel_risk": {"file": CANCEL_PATH, "version": STATE["cancel_version"],
                                       "estimator": type(STATE["cancel"].named_steps["model"]).__name__,
                                       "threshold": STATE["threshold"]}},
            "request_fields": RAW_INPUTS, "numeric_features": NUMERIC, "categorical_features": CATEGORICAL,
            "monitoring": STATE["monitor"].snapshot()}


@app.post("/predict/eta")
def predict_eta(order: Order):
    with Timer() as t:
        eta = float(STATE["eta"].predict(to_frame(order))[0])
    STATE["monitor"].record("/predict/eta", STATE["eta_version"], round(eta, 4),
                            confidence=round(1.96 * ETA_TEST_RMSE, 2), latency_ms=t.ms)
    return {"eta_minutes": eta, "model_version": STATE["eta_version"]}


@app.post("/predict/cancel-risk")
def predict_cancel(order: Order):
    with Timer() as t:
        proba = float(STATE["cancel"].predict_proba(to_frame(order))[0, 1])
        flag = int(proba >= STATE["threshold"])
    STATE["monitor"].record("/predict/cancel-risk", STATE["cancel_version"], round(proba, 6),
                            confidence=round(max(proba, 1 - proba), 4), latency_ms=t.ms, flag=flag)
    return {"cancel_probability": proba, "flag": flag, "threshold": STATE["threshold"],
            "model_version": STATE["cancel_version"]}


@app.post("/support/ask")
def support(q: Question):
    from app.assistant import REFUSAL, support_ask      # imported lazily: loads the local models
    with Timer() as t:
        if not os.path.isdir("chroma_store"):
            result = {"answer": REFUSAL, "refused": True, "sources": [],
                      "guardrails": {"note": "chroma_store missing: run scripts/partD_build_index.py"}}
        else:
            result = support_ask(q.question)
    STATE["monitor"].record("/support/ask", "rag-qwen2.5-0.5b", "refused" if result["refused"] else "answered",
                            confidence=None, latency_ms=t.ms)
    return result
