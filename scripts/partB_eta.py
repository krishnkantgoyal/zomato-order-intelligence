"""Part B Stage 1: delivery-time (ETA) regression.

Run from the repository root:  PYTHONPATH=. python scripts/partB_eta.py
Protocol: model choice uses 5-fold CV on train and the ETA validation split only.
The test set is used once at the end (FINAL row) plus the reporting figures the brief asks for.
"""
import json
import os

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.linear_model import ElasticNet, Lasso, LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GridSearchCV, KFold, RandomizedSearchCV, cross_validate
from sklearn.neighbors import KNeighborsRegressor
from xgboost import XGBRegressor

from src.features import (SEED, eta_validation_split, get_freq_counts, load_split, make_pipeline)
from src.report_utils import sha256_of, show

TARGET = "delivery_time_min"
LOG_PATH = "experiments/experiment_log.csv"
MODEL_PATH = "models/eta_pipeline.joblib"


def rmse(y_true, y_pred):
    return float(np.sqrt(mean_squared_error(y_true, y_pred)))


def strip(params):
    """Turn {'model__alpha': np.float64(0.1)} into {'alpha': 0.1} for printing and logging."""
    out = {}
    for k, v in params.items():
        if isinstance(v, np.floating):
            v = float(v)
        elif isinstance(v, np.integer):
            v = int(v)
        out[k.replace("model__", "")] = v
    return out


train, test = load_split()
y_train, y_test = train[TARGET], test[TARGET]
freq = get_freq_counts(train)
fit_part, val_part = eta_validation_split(train)          # the ONE validation split
cv = KFold(n_splits=5, shuffle=True, random_state=SEED)
data_version = sha256_of("data/train.csv")
print("data_version (sha256 of data/train.csv):", data_version)

# ------------------------------------------------------------------ task 1: baseline
baseline_rmse = rmse(y_test, np.full(len(y_test), y_train.mean()))
print(f"\nBaseline (train mean {y_train.mean():.4f}) test RMSE: {baseline_rmse:.4f}")
print(f"Target: final test RMSE <= {0.7 * baseline_rmse:.4f} (30% lower)")

# ------------------------------------------------------------------ task 2: rank check
lin = make_pipeline(LinearRegression(), freq, drop_first=True)
lin.fit(train, y_train)
X = lin[:-1].transform(train)                 # features + preprocessing, fitted on train
X = np.asarray(X, dtype=float)
rank = np.linalg.matrix_rank(np.column_stack([np.ones(len(X)), X]))
print(f"\nLinear design matrix: {X.shape[1]} columns + intercept = {X.shape[1] + 1}; rank = {rank}")
assert rank == X.shape[1] + 1

# ------------------------------------------------------------------ experiment log helpers
runs = []


def log_run(run_id, name, pipe, params, notes=""):
    """5-fold CV RMSE on train + val RMSE (fit on the 80% part). No test numbers here."""
    scores = cross_validate(pipe, train, y_train, cv=cv, scoring="neg_root_mean_squared_error")
    cv_scores = -scores["test_score"]
    pipe.fit(fit_part, fit_part[TARGET])
    val = rmse(val_part[TARGET], pipe.predict(val_part))
    runs.append({"run_id": run_id, "model": name, "data_version": data_version,
                 "params_json": json.dumps(params, sort_keys=True),
                 "cv_rmse_mean": round(cv_scores.mean(), 4), "cv_rmse_std": round(cv_scores.std(), 4),
                 "val_rmse": round(val, 4), "test_rmse": "", "test_mae": "", "test_r2": "",
                 "notes": notes, "_pipe": pipe, "_params": params})
    print(f"  {run_id:4s} {name:28s} cv {cv_scores.mean():.4f} ± {cv_scores.std():.4f} | val {val:.4f}")


# ------------------------------------------------------------------ task 3: linear + kNN
print("\nLinear regression coefficients (top 3 by absolute value, scaled features):")
names = lin.named_steps["prep"].get_feature_names_out()
coefs = pd.Series(lin.named_steps["model"].coef_, index=names)
top = coefs.abs().sort_values(ascending=False).head(3).index
show("Top-3 linear coefficients", pd.DataFrame({"feature": top, "coef_minutes": coefs[top].to_numpy()}))
cat_baselines = {c: cats[0] for c, cats in zip(
    ["city", "weather", "payment_mode", "cuisine", "distance_band"],
    lin.named_steps["prep"].named_transformers_["cat"].named_steps["onehot"].categories_)}
print("Baseline (dropped) category of each one-hot variable:", cat_baselines)
num_scaler = lin.named_steps["prep"].named_transformers_["num"].named_steps["scale"]
print("Std dev of numeric features (1 scaled unit = this many raw units):",
      {c: round(float(v), 3) for c, v in zip(lin.named_steps["prep"].transformers_[0][2], num_scaler.scale_)})

knn_grid = GridSearchCV(make_pipeline(KNeighborsRegressor(), freq, drop_first=False),
                        {"model__n_neighbors": list(range(3, 32, 2))},
                        cv=cv, scoring="neg_root_mean_squared_error")
knn_grid.fit(train, y_train)
knn_table = pd.DataFrame({"k": knn_grid.cv_results_["param_model__n_neighbors"].astype(int),
                          "cv_rmse_mean": -knn_grid.cv_results_["mean_test_score"],
                          "cv_rmse_std": knn_grid.cv_results_["std_test_score"]})
show("kNN: 5-fold CV RMSE per k", knn_table)
best_k = int(knn_grid.best_params_["model__n_neighbors"])
print("Best k:", best_k)

# ------------------------------------------------------------------ task 4: regularisation
alphas = np.logspace(-3, 2, 10)       # 10 values from 0.001 to 100
print("\nAlpha grid:", np.round(alphas, 4).tolist())
reg_results = {}
for name, model, extra in [("Ridge", Ridge(), {}),
                           ("Lasso", Lasso(max_iter=20000), {}),
                           ("ElasticNet", ElasticNet(max_iter=20000), {"model__l1_ratio": [0.2, 0.5, 0.8]})]:
    grid = GridSearchCV(make_pipeline(model, freq, drop_first=True),
                        {"model__alpha": alphas, **extra}, cv=cv, scoring="neg_root_mean_squared_error")
    grid.fit(train, y_train)
    reg_results[name] = grid
    table = pd.DataFrame(grid.cv_results_["params"])
    table["cv_rmse_mean"] = -grid.cv_results_["mean_test_score"]
    table.columns = [c.replace("model__", "") for c in table.columns]
    show(f"{name}: CV RMSE over the grid", table)
    print(f"{name} best: {strip(grid.best_params_)}, CV RMSE {-grid.best_score_:.4f}")

lasso_best = reg_results["Lasso"].best_estimator_
lasso_coefs = pd.Series(lasso_best.named_steps["model"].coef_,
                        index=lasso_best.named_steps["prep"].get_feature_names_out())
zeroed = lasso_coefs[lasso_coefs == 0].index.tolist()
print(f"\nLasso (alpha={reg_results['Lasso'].best_params_['model__alpha']:.4f}) zeroed "
      f"{len(zeroed)} of {len(lasso_coefs)} coefficients: {zeroed}")
ridge_coefs = reg_results["Ridge"].best_estimator_.named_steps["model"].coef_
print("Ridge coefficients exactly zero:", int((ridge_coefs == 0).sum()))

# ------------------------------------------------------------------ task 5: tree ensembles
rf = make_pipeline(RandomForestRegressor(n_estimators=200, min_samples_leaf=5, oob_score=True,
                                         random_state=SEED, n_jobs=-1), freq, drop_first=False)
rf.fit(fit_part, fit_part[TARGET])
rf_model = rf.named_steps["model"]
rf_val_r2 = r2_score(val_part[TARGET], rf.predict(val_part))
rf_test_r2 = r2_score(y_test, rf.predict(test))
print(f"\nRandom forest: OOB R2 {rf_model.oob_score_:.4f} | validation R2 {rf_val_r2:.4f} "
      f"| test R2 {rf_test_r2:.4f} (reporting figure only)")

# XGBoost with early stopping on the ETA validation split ONLY (never inside CV).
xgb_es = make_pipeline(XGBRegressor(n_estimators=2000, learning_rate=0.05, max_depth=4,
                                    early_stopping_rounds=50, random_state=SEED, n_jobs=-1),
                       freq, drop_first=False)
prep_only = xgb_es[:-1].fit(fit_part)
xgb_es.named_steps["model"].fit(prep_only.transform(fit_part), fit_part[TARGET],
                                eval_set=[(prep_only.transform(val_part), val_part[TARGET])],
                                verbose=False)
best_iter = int(xgb_es.named_steps["model"].best_iteration)
print(f"XGBoost early stopping: best iteration {best_iter} "
      f"(val RMSE {xgb_es.named_steps['model'].best_score:.4f})")

# Importances: impurity (from training) vs permutation (on the validation split), same feature space.
rf_names = rf.named_steps["prep"].get_feature_names_out()
impurity = pd.Series(rf_model.feature_importances_, index=rf_names).sort_values(ascending=False)
X_val = rf[:-1].transform(val_part)
perm = permutation_importance(rf_model, X_val, val_part[TARGET], n_repeats=5,
                              random_state=SEED, n_jobs=-1)
perm_s = pd.Series(perm.importances_mean, index=rf_names).sort_values(ascending=False)
show("Random forest top-5 features: impurity vs permutation",
     pd.DataFrame({"rank": range(1, 6), "impurity_feature": impurity.index[:5],
                   "impurity": impurity.to_numpy()[:5], "permutation_feature": perm_s.index[:5],
                   "permutation_rmse_increase": perm_s.to_numpy()[:5]}))

# ------------------------------------------------------------------ task 6: tuning + experiment log
print("\nExhaustive grid search on the random forest:")
rf_grid = GridSearchCV(make_pipeline(RandomForestRegressor(random_state=SEED, n_jobs=-1), freq, False),
                       {"model__n_estimators": [100, 200], "model__max_depth": [8, 16],
                        "model__min_samples_leaf": [5, 10]},
                       cv=cv, scoring="neg_root_mean_squared_error")
rf_grid.fit(train, y_train)
print("  best:", strip(rf_grid.best_params_), f"CV RMSE {-rf_grid.best_score_:.4f}")

print("Randomised search on XGBoost (20 configurations):")
xgb_rand = RandomizedSearchCV(
    make_pipeline(XGBRegressor(random_state=SEED, n_jobs=-1), freq, False),
    {"model__n_estimators": [200, 300, 400, 600, 800], "model__learning_rate": [0.02, 0.03, 0.05, 0.1],
     "model__max_depth": [2, 3, 4, 5, 6], "model__subsample": [0.7, 0.85, 1.0],
     "model__colsample_bytree": [0.7, 0.85, 1.0], "model__min_child_weight": [1, 5, 10]},
    n_iter=20, cv=cv, scoring="neg_root_mean_squared_error", random_state=SEED)
xgb_rand.fit(train, y_train)
print("  best:", strip(xgb_rand.best_params_), f"CV RMSE {-xgb_rand.best_score_:.4f}")


print("\nExperiment runs (CV on train, val on the ETA validation split):")
log_run("R01", "LinearRegression", make_pipeline(LinearRegression(), freq, True), {}, "drop=first")
log_run("R02", "KNN k=5", make_pipeline(KNeighborsRegressor(5), freq, False), {"n_neighbors": 5})
log_run("R03", f"KNN k={best_k}", make_pipeline(KNeighborsRegressor(best_k), freq, False),
        {"n_neighbors": best_k}, "k chosen by 5-fold CV")
for i, name in enumerate(["Ridge", "Lasso", "ElasticNet"]):
    p = strip(reg_results[name].best_params_)
    model = {"Ridge": Ridge, "Lasso": Lasso, "ElasticNet": ElasticNet}[name]
    kw = {} if name == "Ridge" else {"max_iter": 20000}
    log_run(f"R0{4 + i}", name, make_pipeline(model(**p, **kw), freq, True), p, "alpha chosen by CV")
log_run("R07", "Ridge alpha=100", make_pipeline(Ridge(alpha=100), freq, True), {"alpha": 100},
        "strong penalty for comparison")
rf_params = {"n_estimators": 200, "min_samples_leaf": 5}
log_run("R08", "RandomForest", make_pipeline(RandomForestRegressor(**rf_params, random_state=SEED, n_jobs=-1),
                                             freq, False), rf_params, "OOB run settings")
xgb_params = {"n_estimators": best_iter + 1, "learning_rate": 0.05, "max_depth": 4}
log_run("R09", "XGBoost (best iteration)", make_pipeline(XGBRegressor(**xgb_params, random_state=SEED,
                                                                      n_jobs=-1), freq, False),
        xgb_params, "n_estimators from early stopping on val split")
p = strip(rf_grid.best_params_)
log_run("R10", "RandomForest GridSearch", make_pipeline(RandomForestRegressor(**p, random_state=SEED,
                                                                             n_jobs=-1), freq, False),
        p, "best of 8-config grid")
p = strip(xgb_rand.best_params_)
log_run("R11", "XGBoost RandomizedSearch", make_pipeline(XGBRegressor(**p, random_state=SEED, n_jobs=-1),
                                                         freq, False), p, "best of 20 sampled configs")
xgb_shallow = {"n_estimators": 300, "learning_rate": 0.1, "max_depth": 2}
log_run("R12", "XGBoost shallow", make_pipeline(XGBRegressor(**xgb_shallow, random_state=SEED, n_jobs=-1),
                                                freq, False), xgb_shallow, "depth-2 comparison")

# Choose the run with the lowest mean CV RMSE (no test data involved).
best = min(runs, key=lambda r: r["cv_rmse_mean"])
print(f"\nChosen: {best['run_id']} {best['model']} (lowest CV RMSE {best['cv_rmse_mean']})")
final = best["_pipe"]
final.fit(train, y_train)                         # refit on the whole training set
pred = final.predict(test)                        # the test set, used once
test_rmse, test_mae, test_r2 = rmse(y_test, pred), mean_absolute_error(y_test, pred), r2_score(y_test, pred)
runs.append({**{k: v for k, v in best.items() if not k.startswith("_")}, "run_id": "FINAL",
             "test_rmse": round(test_rmse, 4), "test_mae": round(test_mae, 4), "test_r2": round(test_r2, 4),
             "notes": f"refit of {best['run_id']} on full train; val_rmse from the 80% fit"})
log_df = pd.DataFrame([{k: v for k, v in r.items() if not k.startswith("_")} for r in runs])
os.makedirs("experiments", exist_ok=True)
log_df.to_csv(LOG_PATH, index=False)
print(f"Experiment log: {len(log_df) - 1} runs + FINAL -> {LOG_PATH}")
show("Experiment log", log_df.drop(columns=["data_version", "params_json"]))
print(f"\nFINAL test RMSE {test_rmse:.4f}, MAE {test_mae:.4f}, R2 {test_r2:.4f}")
reduction = 1 - test_rmse / baseline_rmse
print(f"Reduction vs baseline: {reduction * 100:.1f}% -> target met: {reduction >= 0.30}")

# ------------------------------------------------------------------ task 7: residuals and segments
resid = y_test - pred
print(f"\nResiduals (actual - predicted): mean {resid.mean():.4f}, std {resid.std():.4f}")
seg = pd.DataFrame({"city": test["city"], "dist": test["distance_km"], "resid": resid})
by_city = seg.groupby("city")["resid"].agg(n="count", rmse=lambda r: np.sqrt((r ** 2).mean()),
                                           resid_std="std").reset_index()
show("Test RMSE by city", by_city)
seg["band"] = pd.cut(seg["dist"], bins=[0, 3, 6, np.inf], labels=["short (<=3 km)", "medium (3-6 km)",
                                                                 "long (>6 km)"]).astype(str)
seg.loc[seg["dist"].isna(), "band"] = "distance missing"
order = ["short (<=3 km)", "medium (3-6 km)", "long (>6 km)", "distance missing"]
by_band = seg.groupby("band")["resid"].agg(
    n="count", rmse=lambda r: np.sqrt((r ** 2).mean()), resid_std="std").loc[order].reset_index()
show("Test RMSE by distance band", by_band)

# ------------------------------------------------------------------ task 8: artefact
os.makedirs("models", exist_ok=True)
joblib.dump(final, MODEL_PATH, compress=3)
size_mb = os.path.getsize(MODEL_PATH) / 1e6
print(f"\nSaved {MODEL_PATH}: {size_mb:.3f} MB (limit 25 MB), sha256 {sha256_of(MODEL_PATH)}")
assert size_mb < 25
loaded = joblib.load(MODEL_PATH)                 # only ever load model files you created yourself
print("First step of the saved pipeline:", loaded.steps[0][0], loaded.steps[0][1].func.__name__)
print("Predictions for 5 test rows:", np.round(loaded.predict(test.head(5)), 2).tolist())
print("Actual values:              ", test[TARGET].head(5).tolist())
