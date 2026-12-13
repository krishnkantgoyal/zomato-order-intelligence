"""Part A: clean, check, split, flag outliers, impute, merge, NumPy check, EDA, hypothesis tests.

Run from the repository root:  PYTHONPATH=. python scripts/partA_clean_and_audit.py
Every statistic below is computed on the TRAINING set only (the test set is only transformed).
"""
import numpy as np
import pandas as pd
from scipy import stats

from src.cleaning import (CITIES, SEED, check_cleaned, clean_orders, flag_outliers,
                          impute_train_test, load_raw_orders, missing_count, split_train_test)
from src.report_utils import show

WEATHERS = ["clear", "rain", "heavy_rain"]
ALPHA = 0.05

# ---------------------------------------------------------------- task 2: clean
raw = load_raw_orders()
clean, log = clean_orders(raw)

# ---------------------------------------------------------------- task 3: assertions
check_cleaned(clean)
print("All cleaning assertions passed.")
print("Cleaned row count:", len(clean))

# ---------------------------------------------------------------- task 4: split, outliers, impute
train, test = split_train_test(clean)
train, test, (low, high) = flag_outliers(train, test)
print(f"Train rows {len(train)}, test rows {len(test)}")
print(f"IQR fences from train: low {low:.2f}, high {high:.2f}")
print("Outliers flagged: train", train["is_value_outlier"].sum(), "| test", test["is_value_outlier"].sum())

# Save the split WITH missing values (Part B pipelines impute inside cross-validation).
train.to_csv("data/train.csv", index=False, date_format="%Y-%m-%d %H:%M")
test.to_csv("data/test.csv", index=False, date_format="%Y-%m-%d %H:%M")

train_imp, test_imp, fill_values = impute_train_test(train, test)
train_imp.to_csv("data/train_imputed.csv", index=False, date_format="%Y-%m-%d %H:%M")
test_imp.to_csv("data/test_imputed.csv", index=False, date_format="%Y-%m-%d %H:%M")
print("Fill values (from train):", {k: (round(float(v), 2) if not isinstance(v, str) else v) for k, v in fill_values.items()})
print("Missing after imputation: train", int(train_imp.isna().sum().sum()), "| test", int(test_imp.isna().sum().sum()))

# Append the outlier and imputation steps to the cleaning log table.
_, miss_train = missing_count(train)
_, miss_test = missing_count(test)
log_rows = [(step, rows, miss) for step, rows, miss, _ in log]
log_rows.append(("Step 5: flag value outliers (train)", len(train), miss_train))
log_rows.append(("Step 5: flag value outliers (test)", len(test), miss_test))
log_rows.append(("Step 6: impute (train)", len(train_imp), int(train_imp.isna().sum().sum())))
log_rows.append(("Step 6: impute (test)", len(test_imp), int(test_imp.isna().sum().sum())))
show("Cleaning log", pd.DataFrame(log_rows, columns=["step", "rows", "missing_cells"]))

# ---------------------------------------------------------------- task 5: merge + groupby tables
restaurants = pd.read_csv("data/restaurants.csv")
customers = pd.read_csv("data/customers.csv")
merged = train_imp.merge(restaurants, on="restaurant_id", how="left", indicator="_merge_restaurant")
merged = merged.merge(customers.drop(columns=["city"]), on="customer_id", how="left",
                      indicator="_merge_customer")
assert (merged["_merge_restaurant"] == "left_only").sum() == 0
assert (merged["_merge_customer"] == "left_only").sum() == 0
assert "city_cust" not in merged.columns and "city_x" not in merged.columns
print("\nMerged shape:", merged.shape, "| left_only rows: 0 and 0")

by_city_weather = (merged.groupby(["city", "weather"])
                   .agg(mean_delivery_min=("delivery_time_min", "mean"),
                        orders=("order_id", "count"),
                        cancel_rate=("cancelled", "mean"))
                   .reset_index())
show("Mean delivery time, orders and cancel rate by city and weather", by_city_weather)

pct_over_60 = (merged.groupby("city")["delivery_time_min"]
               .apply(lambda s: (s > 60).mean() * 100)
               .rename("pct_over_60").reset_index())
show("Percentage of orders with delivery_time_min above 60, by city", pct_over_60)

# ---------------------------------------------------------------- task 6: NumPy, no row loops
eta = train_imp["delivery_time_min"].to_numpy()
city = train_imp["city"].to_numpy()
weather = train_imp["weather"].to_numpy()
cities = np.array(sorted(CITIES))          # same order as the pandas groupby
weathers = np.array(sorted(WEATHERS))

city_mask = city[None, :] == cities[:, None]           # shape (5, n)
weather_mask = weather[None, :] == weathers[:, None]   # shape (3, n)
late = eta > 60
np_pct = (city_mask & late).sum(axis=1) / city_mask.sum(axis=1) * 100

both = city_mask[:, None, :] & weather_mask[None, :, :]   # shape (5, 3, n)
np_mean = (both * eta).sum(axis=2) / both.sum(axis=2)     # 5 x 3 matrix

pd_pct = pct_over_60.set_index("city").loc[cities, "pct_over_60"].to_numpy()
pd_mean = (by_city_weather.pivot(index="city", columns="weather", values="mean_delivery_min")
           .loc[cities, weathers].to_numpy())
diff_pct = np.abs(np_pct - pd_pct).max()
diff_mean = np.abs(np_mean - pd_mean).max()
assert diff_pct < 1e-6 and diff_mean < 1e-6
print(f"\nNumPy vs pandas max abs difference: pct_over_60 {diff_pct:.2e}, 5x3 mean matrix {diff_mean:.2e}")
show("NumPy 5 x 3 mean delivery time (rows = city, columns = weather)",
     pd.DataFrame(np_mean, index=cities, columns=weathers), index=True)

# ---------------------------------------------------------------- task 7: EDA (train only)
skew_rows = []
for col in ["delivery_time_min", "order_value_inr"]:
    skew_rows.append((col, train_imp[col].skew(), np.log(train_imp[col]).skew()))
show("Skewness before and after log transform (train)",
     pd.DataFrame(skew_rows, columns=["column", "skew_before", "skew_after_log"]))

id_cols = ["order_id", "customer_id", "restaurant_id"]
numeric = merged.select_dtypes("number").drop(columns=id_cols + ["delivery_time_min"])
corr = numeric.corrwith(merged["delivery_time_min"])
top3 = corr.abs().sort_values(ascending=False).head(3).index
show("Top-3 features correlated with delivery_time_min (train, merged)",
     pd.DataFrame({"feature": top3, "pearson_r": corr[top3].to_numpy()}))

# Data-quality counts measured on the de-duplicated raw rows (before cleaning steps 2-4).
dedup = raw.drop_duplicates(keep="first")
city_txt = dedup["city"]
bad_city = (city_txt != city_txt.str.strip().str.title()) | (city_txt.str.strip().str.title() == "Bangalore")
day_first = dedup["order_ts"].str.contains("/")
value_text = dedup["order_value_inr"].astype(str).str.contains("INR")
zero_items = (dedup["items"] == 0).sum()
neg_dist = (dedup["distance_km"] < 0).sum()
na_text = (dedup["weather"] == "NA").sum()
num_missing = dedup[["distance_km", "prep_time_min", "rider_load"]].isna().sum().sum()
outside = (~clean["order_ts"].between("2026-01-01 00:00", "2026-04-30 23:59")).sum()
future = (clean["order_ts"] > pd.Timestamp("2026-12-01")).sum()
quality = pd.DataFrame([
    ("accuracy", "items = 0 and negative distance_km", int(zero_items + neg_dist),
     f"step 4 ({zero_items} zero items + {neg_dist} negative distance)"),
    ("completeness", "empty numeric cells + text 'NA' in weather", int(num_missing + na_text),
     f"step 2 turns {na_text} 'NA' into missing; {num_missing} numeric gaps left for imputation"),
    ("consistency", "day-first dates / city case-space-spelling / value as text",
     f"{day_first.sum()} / {bad_city.sum()} / {value_text.sum()}", "steps 2 (city) and 3 (dates, value)"),
    ("timeliness", "timestamps outside 2026-01-01..2026-04-30 or in the future", int(outside + future),
     "none found, 0 rows"),
], columns=["dimension", "defect", "rows_affected", "fixed_by"])
show("Data-quality table", quality)

# ---------------------------------------------------------------- task 8: hypothesis tests (imputed train)
df = train_imp
clear_s = df.loc[df["weather"] == "clear", "delivery_time_min"].sample(500, random_state=SEED)
rain_s = df.loc[df["weather"] == "rain", "delivery_time_min"].sample(500, random_state=SEED)
sw_clear = stats.shapiro(clear_s)
sw_rain = stats.shapiro(rain_s)
both_normal = sw_clear.pvalue > ALPHA and sw_rain.pvalue > ALPHA
print("\n### Test 1: clear vs rain delivery time")
print(f"Shapiro-Wilk clear: W={sw_clear.statistic:.4f}, p={sw_clear.pvalue:.4g}")
print(f"Shapiro-Wilk rain:  W={sw_rain.statistic:.4f}, p={sw_rain.pvalue:.4g}")
print(f"Sample means: clear {clear_s.mean():.2f}, rain {rain_s.mean():.2f}")
if both_normal:
    t1 = stats.ttest_ind(clear_s, rain_s)
    print(f"Both look normal -> independent t-test: t={t1.statistic:.4f}, p={t1.pvalue:.4g}")
else:
    t1 = stats.mannwhitneyu(clear_s, rain_s, alternative="two-sided")
    print(f"Not both normal -> Mann-Whitney U: U={t1.statistic:.1f}, p={t1.pvalue:.4g}")
print("Decision:", "reject H0" if t1.pvalue < ALPHA else "fail to reject H0")

print("\n### Test 2: delivery time across the five cities")
groups = [df.loc[df["city"] == c, "delivery_time_min"] for c in sorted(CITIES)]
if both_normal:
    t2 = stats.f_oneway(*groups)
    print(f"One-way ANOVA: F={t2.statistic:.4f}, p={t2.pvalue:.4g}")
else:
    t2 = stats.kruskal(*groups)
    print(f"Normality rejected in test 1 -> Kruskal-Wallis: H={t2.statistic:.4f}, p={t2.pvalue:.4g}")
print("City means:", {c: round(float(g.mean()), 2) for c, g in zip(sorted(CITIES), groups)})
print("Decision:", "reject H0" if t2.pvalue < ALPHA else "fail to reject H0")

print("\n### Test 3: payment_mode vs cancelled (chi-square)")
observed = pd.crosstab(df["payment_mode"], df["cancelled"])
chi2, p3, dof, expected = stats.chi2_contingency(observed)
show("Observed frequencies", observed, index=True)
show("Expected frequencies", pd.DataFrame(expected, index=observed.index, columns=observed.columns),
     digits=1, index=True)
print(f"\nchi2={chi2:.4f}, dof={dof}, p={p3:.4g}")
print("Cancel rate by payment mode:", df.groupby("payment_mode")["cancelled"].mean().round(4).to_dict())
print("Decision:", "reject H0" if p3 < ALPHA else "fail to reject H0")

print("\n### Test 4: 95% confidence interval of mean delivery_time_min")
x = df["delivery_time_min"]
xbar, s, n = x.mean(), x.std(ddof=1), len(x)
half = 1.96 * s / np.sqrt(n)
print(f"n={n}, mean={xbar:.4f}, s={s:.4f}, CI=({xbar - half:.4f}, {xbar + half:.4f})")
