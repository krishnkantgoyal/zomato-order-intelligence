"""Part E task 5: drift of test and shifted-test inputs against the training reference.

Run from the repository root:  PYTHONPATH=. python scripts/partE_drift.py
"""
import numpy as np
import pandas as pd

from mlops.drift import categorical_psi, drift_flag, ks_test, numeric_psi
from src.features import NUMERIC
from src.report_utils import show

FEATURES = ["items", "order_value_inr", "distance_km", "prep_time_min", "rider_load", "promo_used"]
WEATHER = ["clear", "rain", "heavy_rain", "missing"]

train = pd.read_csv("data/train.csv")
test = pd.read_csv("data/test.csv")
print(f"Missing weather: train {train['weather'].isna().sum()} of {len(train)}, "
      f"test {test['weather'].isna().sum()} of {len(test)}")

# Shifted copy: distance + 4 km; relabel other weather rows (missing included) to heavy_rain until 25%.
shifted = test.copy()
shifted["distance_km"] = shifted["distance_km"] + 4
target = int(round(0.25 * len(shifted)))
current = int((shifted["weather"] == "heavy_rain").sum())
others = shifted.index[shifted["weather"] != "heavy_rain"].to_numpy()
pick = np.random.default_rng(42).choice(others, size=target - current, replace=False)
shifted.loc[pick, "weather"] = "heavy_rain"
print(f"Shifted copy: heavy_rain {current} -> {(shifted['weather'] == 'heavy_rain').sum()} rows "
      f"({target - current} relabelled; target 25% of {len(shifted)} = {target})")

for label, current_df in [("(a) train vs test", test), ("(b) train vs shifted test", shifted)]:
    rows = []
    for col in FEATURES:
        stat, p = ks_test(train[col], current_df[col])
        psi, bins = numeric_psi(train[col], current_df[col])
        rows.append({"feature": col, "model_feature": "yes" if col in NUMERIC else "no (not a model feature)",
                     "bins": bins, "ks_stat": stat, "ks_p": p, "psi": psi, "flag": drift_flag(psi)})
    psi_w, ref_c, cur_c = categorical_psi(train["weather"], current_df["weather"], WEATHER)
    rows.append({"feature": "weather (clear/rain/heavy_rain/missing)", "model_feature": "yes", "bins": 4,
                 "ks_stat": float("nan"), "ks_p": float("nan"), "psi": psi_w, "flag": drift_flag(psi_w)})
    show(f"Drift {label}", pd.DataFrame(rows))
    print(f"weather counts reference {dict(zip(WEATHER, ref_c))} | current {dict(zip(WEATHER, cur_c))}")
