"""Part C: customer segmentation, anomaly detection and an item-based recommender.

Run from the repository root:  PYTHONPATH=. python scripts/partC_customer_intelligence.py
"""
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from src.cleaning import iqr_fences
from src.customer_intel import ItemCF, dunn_index, score_flags
from src.report_utils import show

SEED = 42
CHOSEN_K = 3          # chosen from the K table below (elbow in WCSS + highest Dunn index)

# ------------------------------------------------------------------ task 1: K-Means, K = 2..7
customers = pd.read_csv("data/customers.csv")
FEATURES = ["monthly_orders", "avg_order_value_inr", "promo_share", "late_night_share"]
X = StandardScaler().fit_transform(customers[FEATURES])
rows = []
for k in range(2, 8):
    km = KMeans(n_clusters=k, n_init=10, random_state=SEED).fit(X)
    rows.append({"K": k, "WCSS": km.inertia_, "dunn_index": dunn_index(X, km.labels_)})
show("K-Means: within-cluster sum of squares and Dunn index", pd.DataFrame(rows))

# ------------------------------------------------------------------ task 2: profiles + PCA
km = KMeans(n_clusters=CHOSEN_K, n_init=10, random_state=SEED).fit(X)
customers["segment"] = km.labels_
profile = customers.groupby("segment")[FEATURES].mean()
profile.insert(0, "size", customers["segment"].value_counts().sort_index())
show(f"Segment profiles for K = {CHOSEN_K} (unscaled means)", profile, index=True)

pca = PCA(random_state=SEED).fit(X)
ratio = pca.explained_variance_ratio_
n95 = int(np.searchsorted(np.cumsum(ratio), 0.95) + 1)
show("PCA explained-variance ratio", pd.DataFrame({"component": [f"PC{i + 1}" for i in range(len(ratio))],
                                                    "explained_ratio": ratio, "cumulative": np.cumsum(ratio)}))
assert abs(ratio.sum() - 1) < 1e-6
print(f"Sum of ratios: {ratio.sum():.6f}; components needed for 95%: {n95}")
centre_2d = pca.transform(km.cluster_centers_)[:, :2]
show("Cluster centroids in 2-D PCA coordinates",
     pd.DataFrame({"segment": range(CHOSEN_K), "PC1": centre_2d[:, 0], "PC2": centre_2d[:, 1]}))

# ------------------------------------------------------------------ task 3: anomaly detection
orders = pd.concat([pd.read_csv("data/train.csv"), pd.read_csv("data/test.csv")], ignore_index=True)
truth_ids = set(pd.read_csv("data/anomaly_truth.csv")["order_id"])
truth = orders["order_id"].isin(truth_ids).to_numpy()
print(f"\nCleaned orders (train + test): {len(orders)}; injected anomalies present: {truth.sum()} of 120")
NUM = ["items", "order_value_inr", "distance_km", "prep_time_min", "rider_load"]
orders[NUM] = orders[NUM].fillna(orders[NUM].median())

value = orders["order_value_inr"]
z = (value - value.mean()) / value.std()
low, high = iqr_fences(value)
print(f"order_value_inr: mean {value.mean():.1f}, std {value.std():.1f}, skew {value.skew():.4f}; "
      f"IQR fences {low:.1f} .. {high:.1f}")
iso = IsolationForest(contamination=0.01, random_state=SEED).fit(orders[NUM])
methods = {"z-score |z| > 3": (z.abs() > 3).to_numpy(),
           "IQR fences": ((value < low) | (value > high)).to_numpy(),
           "IsolationForest (0.01)": iso.predict(orders[NUM]) == -1}
show("Anomaly detection vs anomaly_truth.csv",
     pd.DataFrame([{"method": m, **score_flags(f, truth)} for m, f in methods.items()]))

# ------------------------------------------------------------------ task 4: contamination sensitivity
rows = []
for c in [0.005, 0.01, 0.02]:
    flags = IsolationForest(contamination=c, random_state=SEED).fit(orders[NUM]).predict(orders[NUM]) == -1
    rows.append({"contamination": c, **score_flags(flags, truth)})
show("IsolationForest contamination sensitivity", pd.DataFrame(rows))

# ------------------------------------------------------------------ task 5: item-based CF
ratings = pd.read_csv("data/interactions.csv")
n_users, n_items = ratings["user_id"].max(), ratings["restaurant_id"].max()
present_users = ratings["user_id"].nunique()
print(f"\nRatings {len(ratings)}; users present {present_users} (ids up to {n_users}); restaurants {n_items}")
print(f"Sparsity over present users: {1 - len(ratings) / (present_users * n_items):.4f}; "
      f"over the 3,000-user panel: {1 - len(ratings) / (3000 * n_items):.4f}")
r_train, r_test = train_test_split(ratings, test_size=0.2, random_state=SEED)
cf = ItemCF(n_users, n_items, k=10).fit(r_train)
pred_global = np.full(len(r_test), cf.global_mean)
pred_cf = np.array([cf.predict(u, i) for u, i in zip(r_test["user_id"], r_test["restaurant_id"])])
actual = r_test["rating"].to_numpy()
rmse_global = np.sqrt(((actual - pred_global) ** 2).mean())
rmse_cf = np.sqrt(((actual - pred_cf) ** 2).mean())
print(f"Held-out ratings: {len(r_test)}; global training mean {cf.global_mean:.4f}")
print(f"RMSE global mean: {rmse_global:.4f} | RMSE item-based CF: {rmse_cf:.4f}")

full = ItemCF(n_users, n_items, k=10).fit(ratings)        # refit on ALL ratings for the lists
for user in [1, 2, 3]:
    n_rated = int(full.rated[user - 1].sum())
    show(f"Top-5 for user {user} ({n_rated} ratings, mean {full.user_mean[user - 1]:.4f})",
         full.recommend(user, 5), digits=6)
