"""Drift detection: two-sample Kolmogorov-Smirnov test and the Population Stability Index (PSI)."""
import numpy as np
import pandas as pd
from scipy import stats

EPS = 1e-4          # added to empty bins so the log is defined


def psi_from_counts(expected_counts, actual_counts):
    """PSI = sum over bins of (actual share - expected share) * ln(actual share / expected share)."""
    e = np.asarray(expected_counts, dtype=float)
    a = np.asarray(actual_counts, dtype=float)
    e = e / e.sum()
    a = a / a.sum()
    e = np.where(e == 0, EPS, e)
    a = np.where(a == 0, EPS, a)
    return float(np.sum((a - e) * np.log(a / e)))


def numeric_psi(reference, current, n_bins=10):
    """10 bins whose edges are the reference quantiles; duplicate edges are dropped.

    Returns (psi, number of bins actually used)."""
    ref = pd.Series(reference).dropna().to_numpy()
    cur = pd.Series(current).dropna().to_numpy()
    edges = np.unique(np.quantile(ref, np.linspace(0, 1, n_bins + 1)))
    n_used = max(len(edges) - 1, 1)
    if n_used == 1:
        return 0.0, 1                       # a single bin has PSI 0 by definition
    bins = np.concatenate([[-np.inf], edges[1:-1], [np.inf]])
    ref_counts, _ = np.histogram(ref, bins=bins)
    cur_counts, _ = np.histogram(cur, bins=bins)
    return psi_from_counts(ref_counts, cur_counts), n_used


def categorical_psi(reference, current, categories):
    """PSI over fixed categories; a missing value is its own category called 'missing'."""
    ref = pd.Series(reference).fillna("missing")
    cur = pd.Series(current).fillna("missing")
    ref_counts = [int((ref == c).sum()) for c in categories]
    cur_counts = [int((cur == c).sum()) for c in categories]
    return psi_from_counts(ref_counts, cur_counts), ref_counts, cur_counts


def ks_test(reference, current):
    res = stats.ks_2samp(pd.Series(reference).dropna(), pd.Series(current).dropna())
    return float(res.statistic), float(res.pvalue)


def drift_flag(psi):
    if psi < 0.1:
        return "no drift"
    if psi <= 0.2:
        return "monitor"
    return "significant drift"
