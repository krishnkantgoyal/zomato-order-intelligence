"""Feature engineering and the shared preprocessing used by every Part B model and by the API.

build_features(df, freq_counts) is the FIRST step of every saved pipeline, through
FunctionTransformer(build_features, kw_args={"freq_counts": freq_counts}).
The restaurant frequency counts therefore travel inside the pickled pipeline.
"""
import numpy as np
import pandas as pd
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

SEED = 42
RESTAURANTS = pd.read_csv("data/restaurants.csv")

# Leakage decision (see the leakage register in reports/partB_eta_model.md):
# prep_time_min is the ACTUAL kitchen time, only known after cooking -> excluded.
# rider_load is the rider's queue at the moment the order is placed -> kept.
NUMERIC = ["distance_km", "rider_load", "items", "order_value_inr", "promo_used",
           "rating", "avg_prep_min", "price_tier", "hour_sin", "hour_cos", "peak",
           "rest_freq", "dist_x_rain"]
CATEGORICAL = ["city", "weather", "payment_mode", "cuisine", "distance_band"]

# Columns the API must receive (the raw inputs build_features needs).
RAW_INPUTS = ["order_ts", "restaurant_id", "city", "items", "order_value_inr", "distance_km",
              "rider_load", "weather", "payment_mode", "promo_used"]

DISTANCE_BINS = [0, 3, 6, np.inf]
DISTANCE_LABELS = ["short", "medium", "long"]


def build_features(df, freq_counts):
    """Return a new DataFrame with engineered features added (the input is not changed)."""
    out = df.copy()
    # (a) join the restaurant table
    out = out.drop(columns=["cuisine", "rating", "avg_prep_min", "price_tier"], errors="ignore")
    out = out.merge(RESTAURANTS, on="restaurant_id", how="left")
    # (b) hour and peak-hour flag (19 to 21 inclusive)
    ts = pd.to_datetime(out["order_ts"], format="%Y-%m-%d %H:%M")
    hour = ts.dt.hour
    out["peak"] = hour.between(19, 21).astype(int)
    # (c) cyclical hour: 23:00 and 00:00 end up close together
    out["hour_sin"] = np.sin(2 * np.pi * hour / 24)
    out["hour_cos"] = np.cos(2 * np.pi * hour / 24)
    # (d) frequency encoding from TRAINING counts; an unseen id gets 0
    out["rest_freq"] = out["restaurant_id"].map(freq_counts).fillna(0).astype(float)
    # (e) interaction feature and binned feature
    rain = out["weather"].isin(["rain", "heavy_rain"]).astype(int)
    out["dist_x_rain"] = out["distance_km"] * rain
    band = pd.cut(out["distance_km"], bins=DISTANCE_BINS, labels=DISTANCE_LABELS)
    out["distance_band"] = band.astype(object).where(band.notna(), "missing")
    out.index = df.index
    return out


def make_preprocessor(drop_first, extra_numeric=()):
    """Impute + scale numeric columns, impute + one-hot categorical columns.

    extra_numeric is only used by the Stage 2 leakage demonstration.
    """
    numeric_steps = Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("scale", StandardScaler()),
    ])
    drop = "first" if drop_first else None
    categorical_steps = Pipeline([
        ("impute", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(drop=drop, handle_unknown="ignore", sparse_output=False)),
    ])
    return ColumnTransformer([
        ("num", numeric_steps, NUMERIC + list(extra_numeric)),
        ("cat", categorical_steps, CATEGORICAL),
    ])


def make_pipeline(model, freq_counts, drop_first, extra_numeric=(), sampler=None):
    """build_features -> preprocessing -> (optional sampler) -> model.

    drop_first=True for linear-family models. A sampler (SMOTE) needs imblearn's Pipeline,
    which applies it only while fitting, i.e. only to training folds.
    """
    steps = [
        ("features", FunctionTransformer(build_features, kw_args={"freq_counts": freq_counts})),
        ("prep", make_preprocessor(drop_first, extra_numeric)),
    ]
    if sampler is not None:
        steps.append(("sampler", sampler))
        steps.append(("model", model))
        return ImbPipeline(steps)
    steps.append(("model", model))
    return Pipeline(steps)


def get_freq_counts(train):
    """{restaurant_id: number of training orders}. Uses no target, computed once on train."""
    return train["restaurant_id"].value_counts().to_dict()


def eta_validation_split(train):
    """The ONE ETA validation split (80/20 of train, seed 42), reused everywhere in Stage 1."""
    return train_test_split(train, test_size=0.2, random_state=SEED)


def load_split():
    """Read the Part A split (with missing values; pipelines impute)."""
    return pd.read_csv("data/train.csv"), pd.read_csv("data/test.csv")
