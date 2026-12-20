# Part A — Data foundation and statistical audit

All numbers below are printed by `PYTHONPATH=. python scripts/partA_clean_and_audit.py`.


## 1. Cleaning log

Raw file loaded with `pd.read_csv("data/orders.csv", keep_default_na=False, na_values=[""])`.
Missing cells = total missing cells (only distance_km, prep_time_min, rider_load and weather ever have gaps).

| step | rows | missing_cells |
|---|---|---|
| Original data (before cleaning) | 12400 | 1245 |
| Step 1: remove duplicates | 12000 | 1200 |
| Step 2: String Correction | 12000 | 1440 |
| Step 3: Data Type Correction | 12000 | 1440 |
| Step 4: After removing impossible values | 11960 | 1437 |
| Step 5: flag value outliers (train) | 9568 | 1148 |
| Step 5: flag value outliers (test) | 2392 | 289 |
| Step 6: impute (train) | 9568 | 0 |
| Step 6: impute (test) | 2392 | 0 |

These match the reference run (12,400 / 12,000 / 12,000 / 12,000 / 11,960 rows; 1,245 / 1,200 / 1,440 / 1,440 / 1,437 missing).

**Explaination of the numbers above:** Since the data was loaded with "pd.read_csv("data/orders.csv", keep_default_na=False, na_values=[""])" the NAs were not converted automatically and we had missing values = 1245. Total rows which were duplicate were 800 having 90 missing values. We dropped the duplicated rows and kept first occurance, which therefore removed 400 duplicate rows (having 45 missing values) and hence the total missing values dropped to 1,200. In Step 2, we made string corrections and thus "NA" values got converted to missing values thus this added 240 missing values to the existing 1,200 making a total missing value count = 1,440. In Step 3, only data type was corrected making no changes to the missing values and hence they remained the same. In Step 4: Removing impossible values, we removed those rows which had either item = 0 or negative distance (40 rows), 3 of which contained missing values as well. Thus total missing values came down to 1437. In Step 5, 1437 missing values got divided in 1148 values in training set (~80%) and 289 values in test set (~20%). In Step 6, we filled in all the missing values using Median and Mode, thereby reducing missing value to 0.

Dates: each format is parsed with its own explicit format string (`%Y-%m-%d %H:%M`, then `%d/%m/%Y %H:%M`), never `format="mixed"`.

This is beause pd.to_datetime over the whole column without a format raises a ValueError (in pandas 3.1.1 on this file); with format="mixed" the day-first strings whose day is 12 or less are silently read month-first (except where day and month are equal), and with format="mixed", dayfirst=True the year-first strings whose day is 12 or less are swapped instead (this swap is the pandas 3.x behaviour; pandas 2.3 does not swap them). For eg. 04/10 may be 4th Oct or 10th Apr. Mixed format puts month first so some dates may get incorrectly converted.

## 2. Assertions and cleaned row count

All assertions in `src/cleaning.py::check_cleaned` pass (no duplicates; exactly 5 cities; items ≥ 1; distance_km > 0 where present; every order_ts parsed and inside 2026-01-01 00:00 – 2026-04-30 23:59; order_value_inr numeric).
**Cleaned row count: 11,960.**

## 3. Split, outliers and imputation (training data only)

- Split: 80/20, `random_state=42`, stratified on `cancelled` → train 9,568 rows, test 2,392 rows. The split happens before any statistic is computed.
- IQR fences on order_value_inr, computed on train only: low −589.00, high 2,059.00.

| set | rows flagged is_value_outlier = 1 |
|---|---|
| train | 124 |
| test | 30 |

Flagged rows are kept (not removed or capped), so the extreme baskets stay for Part C.

| column | fill value (learned on train) |
|---|---|
| distance_km | median 3.56 |
| prep_time_min | median 18.2 |
| rider_load | median 2.0 |
| weather | mode "clear" |

Missing values after imputation: train 0, test 0. Saved: data/train.csv, data/test.csv (with gaps), data/train_imputed.csv, data/test_imputed.csv.

**why fences and fill values must come from the training set only.:** Fences and fill values must come from training set only because if also include test set it will lead to data leakage. We do not want data leakage as it will lead to inaccurate performance reading in test environment and bad performance in production when actual untested data comes in for prediction.

## 4. Merge and group tables (imputed training set)

Left joins with `indicator="_merge_restaurant"` and `indicator="_merge_customer"`; customers.city is dropped before the merge, so there is no duplicate city column. Merged shape (9568, 27); left_only rows: 0 and 0.

### Mean delivery time, order count and cancellation rate by city and weather

| city | weather | mean_delivery_min | orders | cancel_rate |
|---|---|---|---|---|
| Bengaluru | clear | 51.6830 | 1332 | 0.0593 |
| Bengaluru | heavy_rain | 65.6164 | 140 | 0.1643 |
| Bengaluru | rain | 57.9879 | 420 | 0.0524 |
| Delhi | clear | 51.3877 | 1304 | 0.0521 |
| Delhi | heavy_rain | 64.7141 | 149 | 0.1342 |
| Delhi | rain | 57.2132 | 409 | 0.0465 |
| Hyderabad | clear | 51.4180 | 1249 | 0.0568 |
| Hyderabad | heavy_rain | 65.8387 | 119 | 0.1176 |
| Hyderabad | rain | 56.6504 | 365 | 0.0630 |
| Mumbai | clear | 51.4955 | 1502 | 0.0732 |
| Mumbai | heavy_rain | 64.6113 | 186 | 0.1344 |
| Mumbai | rain | 58.1499 | 431 | 0.0742 |
| Pune | clear | 51.6214 | 1372 | 0.0510 |
| Pune | heavy_rain | 67.6938 | 162 | 0.1605 |
| Pune | rain | 57.2152 | 428 | 0.0561 |

### Percentage of orders with delivery_time_min above 60, by city

| city | pct_over_60 |
|---|---|
| Bengaluru | 30.2854 |
| Delhi | 30.7197 |
| Hyderabad | 29.1979 |
| Mumbai | 30.1085 |
| Pune | 30.0204 |

**weather versus city:** We can draw below conclusions from weather vs city table:
1. rain is a rare event and heavy rain is even rarer
2. rain and heavy rain result in higher and higerer delivery time which matches the general phenomenan observed in real world. rain leads to congestion and traffic and thus higher delivery time.
3. The cancellation rate is quite higher in heavy rains. While rain also slightly increases the cancellation rate generally, it is opposite in case of Delhi and Bengaluru. However, since the rain events/records are very less and the difference between avg is very less it may not be the correct conclusion.
4. City does not have much significance. ~30% orders of each city are delivered in more than 60 mins. Order delivery time across all 5 cities are also similar.

## 5. NumPy check (Boolean masks, no row loops)

Maximum absolute difference NumPy vs pandas: per-city percentage 0.00e+00; 5 × 3 mean matrix 1.42e-14 (both below 1e-6, asserted).

| city | clear | heavy_rain | rain |
|---|---|---|---|
| Bengaluru | 51.6830 | 65.6164 | 57.9879 |
| Delhi | 51.3877 | 64.7141 | 57.2132 |
| Hyderabad | 51.4180 | 65.8387 | 56.6504 |
| Mumbai | 51.4955 | 64.6113 | 58.1499 |
| Pune | 51.6214 | 67.6938 | 57.2152 |

## 6. Exploratory analysis (training set)

### Skewness before and after a log transform

| column | skew_before | skew_after_log |
|---|---|---|
| delivery_time_min | 0.7173 | -0.0892 |
| order_value_inr | 10.5778 | 0.6672 |

### Top-3 features correlated with delivery_time_min

| feature | pearson_r |
|---|---|
| distance_km | 0.7820 |
| prep_time_min | 0.3703 |
| avg_prep_min | 0.3310 |

**skewness:** There are about 120 huge orders (14k to 40K) due to maybe party orders making the values skew with long right tail. Similarly for delivery time we have factors like distance, preparation time, weather making the data slightly skewed. Taking log sqeashes these values and hece the skewness reduces. For correlation: distance (0.78) is the strongest, prep time (0.37) and avg prep (0.33) are moderate and overlap, and correlation isn't cause.

### Data-quality table

Counts measured on the 12,000 de-duplicated raw rows.

| dimension | defect found | rows affected | fixed by |
|---|---|---|---|
| accuracy | items = 0 and negative distance_km | 40 (25 zero items + 15 negative distance) | cleaning step 4 (rows removed) |
| completeness | empty numeric cells + text "NA" in weather | 1,440 (1,200 numeric gaps + 240 "NA") | cleaning step 2 turns "NA" into missing; gaps imputed in task 4 (train statistics) |
| consistency | day-first dates / city case, spaces, "Bangalore" / value stored as text "INR 1,240" | 2,400 / 1,438 / 1,200 | cleaning step 2 (city), step 3 (dates, value) |
| timeliness | timestamps outside 2026-01-01 – 2026-04-30 or in the future | none found, 0 rows | — (checked by assertion) |

## 7. Hypothesis tests (imputed training set, alpha = 0.05)

### Test 1 — clear vs rain delivery time

- Normality (Shapiro-Wilk, 500 random rows each, seed 42): clear W = 0.9658, p = 2.175e-09; rain W = 0.9823, p = 9.232e-06.
- Sample means: clear 51.50 min, rain 58.28 min.
- Test used: Mann-Whitney U (two-sided), U = 89128.5, p = 3.996e-15 → reject H0.

**Test 1 Hypothesis:**
H0: Crear and rainy weather have same distribution;
H1: They have different distributions;
Why Mann-Whitney and not the t-test: The Shapiro p-values are < 0.05. This means that the data does not follow normal distribution. The t-test assumes that data being tested is normally distributed;
Business decision: Since p = ~0, it means H0 is rejected. Thus it means that rainy weather will take more time to deliver and hence ETA should take rainy weather in consideration.

### Test 2 — delivery time across the five cities

- Kruskal-Wallis (normality was rejected in test 1): H = 2.9936, p = 0.5589 → fail to reject H0.
- City means: Bengaluru 54.11, Delhi 53.73, Hyderabad 53.51, Mumbai 54.00, Pune 54.17.

**Test 2 Hypothesis:**
H0: Delivery time is similar in all 5 cities
H1: Delivery time is different in atleast 1 city
What do results means for the business: We fail to reject H0; Since city does not impact delivery time, we need not consider city as a factor for ETA

### Test 3 — payment_mode vs cancelled (chi-square test of independence)

Observed:

| payment_mode | 0 | 1 |
|---|---|---|
| card | 1841 | 96 |
| cod | 1574 | 247 |
| upi | 4653 | 245 |
| wallet | 874 | 38 |

Expected:

| payment_mode | 0 | 1 |
|---|---|---|
| card | 1810.3 | 126.7 |
| cod | 1701.9 | 119.1 |
| upi | 4577.5 | 320.5 |
| wallet | 852.3 | 59.7 |

chi2 = 182.2249, dof = 3, p = 2.917e-39 → reject H0. Cancel rate: card 0.0496, cod 0.1356, upi 0.0500, wallet 0.0417.

**Test 3 Hypothesis::** 
H0: Payment mode and cancellation are independent of each other
H1: Payment mode and cancellation are dependent
Business decision: Since we reject H0, it means payment mode and cancellation are dependent. It has been seen that COD are more prone for cancellation. However, COD is not the cause of cancellation there maybe other factors involved. Payment mode shall be accounted for while calculating cancellation risk.

### Test 4 — 95% confidence interval of mean delivery_time_min

n = 9,568, mean = 53.9166, s = 14.5575 → 95% CI = (53.6249, 54.2083) using x̄ ± 1.96·s/√n.

**CI and errors:** one sentence on the correct interpretation of a 95% interval; one sentence each on what a Type I and a Type II error would mean for test 1.
CI: The 95% Confidence means that if we repeat the sampling many times, 95% of such intervals would contain the true mean. It does not mean that we have 95% chances that the mean is in the current interval.
Type I error: concluding that rain delays deliveries when it doesn't.
Type II error: Missing a delay actually caused by rain.