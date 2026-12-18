"""Helpers for Part C: Dunn index, scoring anomaly flags, item-based collaborative filtering."""
import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist


def dunn_index(X, labels):
    """min distance between points of DIFFERENT clusters / max distance between points of the SAME cluster."""
    clusters = np.unique(labels)
    min_between = np.inf
    max_within = 0.0
    for a in clusters:
        pa = X[labels == a]
        max_within = max(max_within, cdist(pa, pa).max())
        for b in clusters:
            if b > a:
                min_between = min(min_between, cdist(pa, X[labels == b]).min())
    return min_between / max_within


def score_flags(flags, truth):
    """flags: Boolean array; truth: Boolean array of real anomalies. Returns a metrics dict."""
    tp = int((flags & truth).sum())
    flagged = int(flags.sum())
    precision = tp / flagged if flagged else 0.0
    recall = tp / truth.sum()
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"flagged": flagged, "true_positives": tp, "precision": precision, "recall": recall, "f1": f1}


class ItemCF:
    """Item-based collaborative filtering with mean-centred ratings and cosine similarity."""

    def __init__(self, n_users, n_items, k=10):
        self.n_users, self.n_items, self.k = n_users, n_items, k

    def fit(self, ratings):
        """ratings: DataFrame with user_id, restaurant_id, rating (ids start at 1)."""
        u = ratings["user_id"].to_numpy() - 1
        i = ratings["restaurant_id"].to_numpy() - 1
        r = ratings["rating"].to_numpy(dtype=float)
        self.global_mean = r.mean()
        self.rated = np.zeros((self.n_users, self.n_items), dtype=bool)
        self.rated[u, i] = True
        raw = np.zeros((self.n_users, self.n_items))
        raw[u, i] = r
        counts = self.rated.sum(axis=1)
        sums = raw.sum(axis=1)
        self.user_mean = np.where(counts > 0, sums / np.maximum(counts, 1), np.nan)
        # centred matrix: rating - user mean where rated, 0 where unrated
        self.centred = np.where(self.rated, raw - np.nan_to_num(self.user_mean)[:, None], 0.0)
        norms = np.linalg.norm(self.centred, axis=0)
        dot = self.centred.T @ self.centred
        with np.errstate(divide="ignore", invalid="ignore"):
            sim = dot / np.outer(norms, norms)
        self.sim = np.nan_to_num(sim)          # a column with zero norm gets similarity 0
        return self

    def predict(self, user_id, item_id):
        u, i = user_id - 1, item_id - 1
        if not self.rated[u].any():
            return self.global_mean            # user has no training rating
        cand = np.where(self.rated[u] & (self.sim[i] > 0))[0]
        cand = cand[cand != i]
        if len(cand) == 0:
            return self.user_mean[u]           # no neighbour with positive similarity
        # highest similarity first; ties broken by smaller restaurant_id
        order = np.lexsort((cand, -self.sim[i, cand]))
        top = cand[order][: self.k]
        s = self.sim[i, top]
        return self.user_mean[u] + (s * self.centred[u, top]).sum() / np.abs(s).sum()

    def recommend(self, user_id, n=5):
        """Top-n unrated restaurants, by prediction rounded to 6 decimals, ties by smaller id."""
        u = user_id - 1
        items = np.where(~self.rated[u])[0] + 1
        preds = np.array([round(self.predict(user_id, it), 6) for it in items])
        order = np.lexsort((items, -preds))[:n]
        return pd.DataFrame({"restaurant_id": items[order], "predicted_rating": preds[order]})
