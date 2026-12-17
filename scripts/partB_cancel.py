"""Part B Stage 2: cancellation-risk classifier for a rare event.

Run from the repository root:  PYTHONPATH=. python scripts/partB_cancel.py
Every choice (approach, pruning, threshold) uses training data / CV only; test = reporting.
"""
import json
import os

import joblib
import numpy as np
import pandas as pd
import shap
from imblearn.over_sampling import SMOTE
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, confusion_matrix, f1_score, precision_score,
                             recall_score, roc_auc_score)
from sklearn.model_selection import StratifiedKFold, cross_val_predict, cross_validate
from sklearn.tree import DecisionTreeClassifier, export_text
from xgboost import XGBClassifier

from src.features import SEED, get_freq_counts, load_split, make_pipeline
from src.report_utils import sha256_of, show

TARGET = "cancelled"
COST_FN, COST_FP = 120, 15          # INR: missed cancellation, unnecessary confirmation call
MODEL_PATH = "models/cancel_pipeline.joblib"
THRESHOLD_PATH = "models/cancel_threshold.json"

train, test = load_split()
y_train, y_test = train[TARGET], test[TARGET]
freq = get_freq_counts(train)
folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)   # same folds for every approach


def cost_per_1000(y_true, y_pred):
    """Expected cost in INR per 1,000 orders: (120*FN + 15*FP) / n * 1000."""
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return (COST_FN * fn + COST_FP * fp) / len(y_true) * 1000


def cm_table(y_true, y_pred):
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    return pd.DataFrame(cm, index=["actual 0", "actual 1"], columns=["pred 0", "pred 1"])


# ------------------------------------------------------------------ task 9: imbalance diagnostics
counts = pd.DataFrame({"set": ["train", "test"],
                       "not_cancelled (0)": [int((y_train == 0).sum()), int((y_test == 0).sum())],
                       "cancelled (1)": [int(y_train.sum()), int(y_test.sum())],
                       "positive_rate": [y_train.mean(), y_test.mean()]})
show("Class counts (positive class = cancelled)", counts)
dummy = DummyClassifier(strategy="constant", constant=0).fit(train, y_train)
print(f"\n'Never cancelled' dummy accuracy on test: {(dummy.predict(test) == y_test).mean():.4f}")
print(f"No-skill PR-AUC (= test positive rate): {y_test.mean():.4f}")

# ------------------------------------------------------------------ task 10: leakage demonstration
leaky = make_pipeline(LogisticRegression(max_iter=1000), freq, drop_first=True,
                      extra_numeric=["refund_issued", "delivery_time_min"])
leaky.fit(train, y_train)
leaky_auc = roc_auc_score(y_test, leaky.predict_proba(test)[:, 1])
print(f"\nLEAKY logistic regression (with refund_issued, delivery_time_min): test ROC-AUC {leaky_auc:.4f}")
print("These two columns are removed from everything that follows.")

# ------------------------------------------------------------------ task 11: logistic regression
def report_at(pipe, label, threshold=0.5):
    proba = pipe.predict_proba(test)[:, 1]
    pred = (proba >= threshold).astype(int)
    show(f"{label}: confusion matrix at {threshold} (test)", cm_table(y_test, pred), index=True)
    p, r, f = precision_score(y_test, pred, zero_division=0), recall_score(y_test, pred), f1_score(y_test, pred)
    print(f"precision {p:.4f}, recall {r:.4f}, F1 {f:.4f}")
    return proba, pred, p, r, f


lr = make_pipeline(LogisticRegression(max_iter=1000), freq, drop_first=True).fit(train, y_train)
proba, pred, p, r, f = report_at(lr, "Logistic regression (default)")
tn, fp, fn, tp = confusion_matrix(y_test, pred).ravel()
hand_p = tp / (tp + fp) if tp + fp else 0.0
hand_r = tp / (tp + fn)
hand_f = 2 * hand_p * hand_r / (hand_p + hand_r) if hand_p + hand_r else 0.0
assert abs(hand_p - p) < 1e-12 and abs(hand_r - r) < 1e-12 and abs(hand_f - f) < 1e-12
print(f"Hand-computed from cells (TP={tp}, FP={fp}, FN={fn}): precision {hand_p:.4f}, "
      f"recall {hand_r:.4f}, F1 {hand_f:.4f} -> equal to sklearn (asserted)")
show("Five test orders: predicted probability vs predicted class (threshold 0.5)",
     pd.DataFrame({"order_id": test["order_id"].head(5), "probability": proba[:5],
                   "predicted_class": pred[:5], "actual": y_test.head(5)}))
lr_bal = make_pipeline(LogisticRegression(max_iter=1000, class_weight="balanced"), freq,
                       drop_first=True).fit(train, y_train)
report_at(lr_bal, "Logistic regression (class_weight='balanced')")

# ------------------------------------------------------------------ task 12: five approaches, same folds
spw = (y_train == 0).sum() / (y_train == 1).sum()
print(f"\nscale_pos_weight = negatives / positives = {spw:.4f}")
approaches = {
    "(a) LogReg default": make_pipeline(LogisticRegression(max_iter=1000), freq, True),
    "(b) LogReg class weights": make_pipeline(LogisticRegression(max_iter=1000, class_weight="balanced"),
                                              freq, True),
    "(c) LogReg + SMOTE (imblearn)": make_pipeline(LogisticRegression(max_iter=1000), freq, True,
                                                   sampler=SMOTE(random_state=SEED)),
    "(d) RandomForest class weights": make_pipeline(
        RandomForestClassifier(n_estimators=300, min_samples_leaf=5, class_weight="balanced",
                               random_state=SEED, n_jobs=-1), freq, False),
    "(e) XGBoost scale_pos_weight": make_pipeline(
        XGBClassifier(n_estimators=300, learning_rate=0.05, max_depth=3, scale_pos_weight=spw,
                      random_state=SEED, n_jobs=-1, eval_metric="logloss"), freq, False),
}
print("SMOTE pipeline steps:", [name for name, _ in approaches["(c) LogReg + SMOTE (imblearn)"].steps])
scoring = ["precision", "recall", "f1", "average_precision", "roc_auc"]
rows = []
for name, pipe in approaches.items():
    s = cross_validate(pipe, train, y_train, cv=folds, scoring=scoring)
    rows.append({"approach": name, "precision": s["test_precision"].mean(), "recall": s["test_recall"].mean(),
                 "f1": s["test_f1"].mean(), "pr_auc": s["test_average_precision"].mean(),
                 "pr_auc_std": s["test_average_precision"].std(), "roc_auc": s["test_roc_auc"].mean()})
cmp = pd.DataFrame(rows)
show("Five approaches: stratified 5-fold CV on train (mean; pr_auc_std = fold std)", cmp)
ranked = cmp.sort_values("pr_auc", ascending=False).reset_index(drop=True)
best_name = ranked.loc[0, "approach"]
gap = ranked.loc[0, "pr_auc"] - ranked.loc[1, "pr_auc"]
print(f"Best by mean CV PR-AUC: {best_name} ({ranked.loc[0, 'pr_auc']:.4f}); runner-up "
      f"{ranked.loc[1, 'approach']} ({ranked.loc[1, 'pr_auc']:.4f}); gap {gap:.4f} vs fold std "
      f"{ranked.loc[0, 'pr_auc_std']:.4f} -> near-tie: {gap < ranked.loc[0, 'pr_auc_std']}")

# ------------------------------------------------------------------ task 13: decision tree + pruning
def tree_scores(pipe):
    pipe.fit(train, y_train)
    return (average_precision_score(y_train, pipe.predict_proba(train)[:, 1]),
            average_precision_score(y_test, pipe.predict_proba(test)[:, 1]))


full_tree = make_pipeline(DecisionTreeClassifier(criterion="gini", random_state=SEED), freq, False)
pruned = make_pipeline(DecisionTreeClassifier(criterion="gini", max_depth=4, min_samples_leaf=50,
                                              random_state=SEED), freq, False)
tr_full, te_full = tree_scores(full_tree)
tr_pr, te_pr = tree_scores(pruned)
show("Decision tree: unpruned vs pruned (max_depth=4, min_samples_leaf=50)",
     pd.DataFrame({"tree": ["unpruned", "pruned"], "train_pr_auc": [tr_full, tr_pr],
                   "test_pr_auc": [te_full, te_pr], "gap": [tr_full - te_full, tr_pr - te_pr],
                   "depth": [full_tree.named_steps["model"].get_depth(), pruned.named_steps["model"].get_depth()]}))
share = y_train.value_counts(normalize=True)
gini_hand = 1 - (share ** 2).sum()
gini_lib = pruned.named_steps["model"].tree_.impurity[0]
assert abs(gini_hand - gini_lib) < 1e-9
print(f"Root Gini by hand 1 - sum(p^2) = {gini_hand:.10f}; library = {gini_lib:.10f} (asserted within 1e-9)")
tree_names = list(pruned.named_steps["prep"].get_feature_names_out())
print("\nPruned tree rules (depth <= 4):\n")
print(export_text(pruned.named_steps["model"], feature_names=tree_names, max_depth=4, decimals=3,
                  show_weights=True))   # weights = [not cancelled, cancelled] training counts per leaf

# ------------------------------------------------------------------ task 14: threshold by business cost
chosen = approaches[best_name]
oof = cross_val_predict(chosen, train, y_train, cv=folds, method="predict_proba")[:, 1]
thresholds = np.round(np.arange(0.05, 0.951, 0.01), 2)
sweep = pd.DataFrame({"threshold": thresholds,
                      "cost_per_1000": [cost_per_1000(y_train, (oof >= t).astype(int)) for t in thresholds]})
best_t = float(sweep.loc[sweep["cost_per_1000"].idxmin(), "threshold"])
show("Cost sweep on training out-of-fold probabilities (every 5th row)", sweep.iloc[::5])
print(f"Lowest OOF cost at threshold {best_t:.2f}: {sweep['cost_per_1000'].min():.2f} INR per 1,000 orders")
print(f"Cost if no order is ever flagged (train): {cost_per_1000(y_train, np.zeros(len(y_train))):.2f}")

chosen.fit(train, y_train)                    # refit on the whole training set
test_proba = chosen.predict_proba(test)[:, 1]
print(f"\nChosen model test PR-AUC {average_precision_score(y_test, test_proba):.4f}, "
      f"ROC-AUC {roc_auc_score(y_test, test_proba):.4f}")
rows = []
for t in [best_t, 0.5]:
    pr = (test_proba >= t).astype(int)
    show(f"Test confusion matrix at threshold {t:.2f}", cm_table(y_test, pr), index=True)
    rows.append({"threshold": t, "cost_per_1000": cost_per_1000(y_test, pr),
                 "recall": recall_score(y_test, pr), "precision": precision_score(y_test, pr, zero_division=0),
                 "flagged": int(pr.sum())})
show("Test set: chosen threshold vs 0.5", pd.DataFrame(rows))
os.makedirs("models", exist_ok=True)
with open(THRESHOLD_PATH, "w") as fh:
    json.dump({"threshold": best_t, "model": best_name, "chosen_on": "train out-of-fold probabilities",
               "cost_fn_inr": COST_FN, "cost_fp_inr": COST_FP}, fh, indent=1)
print("Saved", THRESHOLD_PATH)

# ------------------------------------------------------------------ task 15: SHAP on the XGBoost model
xgb = approaches["(e) XGBoost scale_pos_weight"]
xgb.fit(train, y_train)
X_test = xgb[:-1].transform(test)
names = list(xgb.named_steps["prep"].get_feature_names_out())
booster = xgb.named_steps["model"]
explainer = shap.TreeExplainer(booster)
sv = explainer.shap_values(X_test)
base = float(np.ravel(explainer.expected_value)[0])
global_imp = pd.Series(np.abs(sv).mean(axis=0), index=names).sort_values(ascending=False)
show("SHAP global importance: top-5 mean |SHAP| (XGBoost, test set)",
     pd.DataFrame({"feature": global_imp.index[:5], "mean_abs_shap": global_imp.to_numpy()[:5]}))
margin = booster.predict(X_test, output_margin=True)
risk = booster.predict_proba(X_test)[:, 1]
order = np.argsort(risk)
picks = {"highest risk": order[-1], "median risk": order[len(order) // 2], "lowest risk": order[0]}
print(f"\nSHAP base value (log-odds): {base:.4f}")
for label, i in picks.items():
    total = base + sv[i].sum()
    assert abs(total - margin[i]) < 1e-4, "SHAP additivity failed"
    top3 = pd.Series(sv[i], index=names).abs().sort_values(ascending=False).head(3).index
    contrib = ", ".join(f"{n} {sv[i][names.index(n)]:+.3f}" for n in top3)
    raw = test.iloc[i]
    print(f"{label}: order {raw['order_id']}, probability {risk[i]:.4f}, margin {margin[i]:.4f}, "
          f"base + sum(SHAP) = {total:.4f} (asserted within 1e-4)")
    print(f"   top-3 contributions: {contrib}")
    print(f"   raw inputs: distance {raw['distance_km']}, rider_load {raw['rider_load']}, weather {raw['weather']}, "
          f"payment {raw['payment_mode']}, value {raw['order_value_inr']}, promo {raw['promo_used']}")

# ------------------------------------------------------------------ task 16: save the final pipeline
joblib.dump(chosen, MODEL_PATH, compress=3)
size_mb = os.path.getsize(MODEL_PATH) / 1e6
assert size_mb < 25
print(f"\nSaved {MODEL_PATH} ({best_name}): {size_mb:.3f} MB, sha256 {sha256_of(MODEL_PATH)}")
print("First step:", chosen.steps[0][0], chosen.steps[0][1].func.__name__)
