"""Release gates: data quality, model quality and output sanity. Exit status 1 if any gate fails.

Run from the repository root:
  PYTHONPATH=. python mlops/pipeline_gates.py                                 # normal run
  PYTHONPATH=. python mlops/pipeline_gates.py --constant-column distance_km   # deliberate failure
"""
import argparse
import json
import sys

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import average_precision_score, mean_squared_error

EXPECTED_FEATURES = 30        # columns produced by the cancel pipeline's preprocessing
MIN_MINORITY_SHARE = 0.05     # configurable: relaxed for a naturally rare event


def data_quality_gate(train, pipeline, min_minority=MIN_MINORITY_SHARE):
    reasons = []
    prep = clone(pipeline[:-1])                       # build_features + preprocessing, refitted on this data
    X = np.asarray(prep.fit_transform(train), dtype=float)
    names = prep[-1].get_feature_names_out()
    if np.isnan(X).any():
        reasons.append(f"{int(np.isnan(X).sum())} missing values remain after imputation")
    if X.shape[1] != EXPECTED_FEATURES:
        reasons.append(f"feature count {X.shape[1]} != expected {EXPECTED_FEATURES}")
    if set(train["cancelled"].unique()) != {0, 1}:
        reasons.append(f"cancelled is not binary: values {sorted(train['cancelled'].unique())}")
    constant = [n for n, s in zip(names, X.std(axis=0)) if s == 0]
    if constant:
        reasons.append(f"constant feature(s): {constant}")
    share = train["cancelled"].value_counts(normalize=True).min()
    if share < min_minority:
        reasons.append(f"minority-class share {share:.4f} < {min_minority}")
    return not reasons, reasons


def model_gate(train, test, eta, cancel):
    reasons = []
    baseline = np.sqrt(mean_squared_error(test["delivery_time_min"],
                                          np.full(len(test), train["delivery_time_min"].mean())))
    eta_rmse = np.sqrt(mean_squared_error(test["delivery_time_min"], eta.predict(test)))
    if eta_rmse > 0.7 * baseline:
        reasons.append(f"ETA RMSE {eta_rmse:.3f} is not 30% below baseline {baseline:.3f}")
    proba = cancel.predict_proba(test)[:, 1]
    if np.isnan(proba).any():
        reasons.append("cancel probabilities contain NaN")
    pr_auc = average_precision_score(test["cancelled"], proba)
    rate = test["cancelled"].mean()
    if pr_auc < 2 * rate:
        reasons.append(f"cancel PR-AUC {pr_auc:.3f} < 2 x positive rate {2 * rate:.3f}")
    info = f"ETA RMSE {eta_rmse:.3f} vs baseline {baseline:.3f}; cancel PR-AUC {pr_auc:.3f} vs 2 x rate {2 * rate:.3f}"
    return not reasons, reasons, info


def output_gate(test, eta, cancel, threshold):
    reasons = []
    labels = (cancel.predict_proba(test)[:, 1] >= threshold).astype(int)
    if not set(np.unique(labels)) <= {0, 1}:
        reasons.append("cancel labels other than 0/1")
    eta_pred = eta.predict(test)
    if (eta_pred <= 0).any():
        reasons.append(f"{int((eta_pred <= 0).sum())} non-positive ETA predictions")
    return not reasons, reasons


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", default="data/train.csv")
    parser.add_argument("--constant-column", default=None, help="make this column constant (failure demo)")
    parser.add_argument("--min-minority", type=float, default=MIN_MINORITY_SHARE)
    args = parser.parse_args()

    train = pd.read_csv(args.train)
    if args.constant_column:
        train[args.constant_column] = train[args.constant_column].iloc[0]
        print(f"Failure demo: column {args.constant_column} set to the constant {train[args.constant_column].iloc[0]}")
    test = pd.read_csv("data/test.csv")
    eta = joblib.load("models/eta_pipeline.joblib")
    cancel = joblib.load("models/cancel_pipeline.joblib")
    threshold = json.load(open("models/cancel_threshold.json"))["threshold"]

    ok1, r1 = data_quality_gate(train, cancel, args.min_minority)
    ok2, r2, info = model_gate(train, test, eta, cancel)
    ok3, r3 = output_gate(test, eta, cancel, threshold)
    for name, ok, reasons in [("data-quality gate", ok1, r1), ("model gate", ok2, r2), ("output gate", ok3, r3)]:
        print(f"{name}: {'PASS' if ok else 'FAIL'}" + ("" if ok else " -> " + "; ".join(reasons)))
    print("model gate details:", info)
    if not (ok1 and ok2 and ok3):
        print("RELEASE BLOCKED")
        sys.exit(1)
    print("ALL GATES PASSED")


if __name__ == "__main__":
    main()
