import pandas as pd
from sklearn.model_selection import train_test_split


def missing_count(ord_df):
    total_missing = 0
    missing_col = []
    for col in ord_df.columns:
        n = ord_df[col].isna().sum()
        if n > 0:
            total_missing += n
            missing_col.append(col)
    return missing_col, int(total_missing)


def clean_orders(ord_df):
    cols, total = missing_count(ord_df)
    log = [("Original data (before cleaning)", len(ord_df), total, cols)]


    # cleaning step 1: remove exact duplicates, keep first
    ord_df = ord_df.drop_duplicates(keep="first").reset_index(drop=True)
    cols, total = missing_count(ord_df)
    log.append(("Step 1: remove duplicates", len(ord_df), total, cols))


    # cleaning step 2: string operations - remove white spaces, titles, name standardization
    for col in ord_df.columns:
        if pd.api.types.is_string_dtype(ord_df[col]):
            ord_df[col] = ord_df[col].str.strip()

    ord_df["city"] = ord_df["city"].str.title()
    ord_df["city"] = ord_df["city"].replace("Bangalore", "Bengaluru")
    ord_df["weather"] = ord_df["weather"].replace("NA", pd.NA)

    cols, total = missing_count(ord_df)
    log.append(("Step 2: String Correction", len(ord_df), total, cols))


    # cleaning step 3: data type correction - currency and date_time
    ord_df["order_value_inr"] = ord_df["order_value_inr"].str.replace("INR", "")
    ord_df["order_value_inr"] = ord_df["order_value_inr"].str.replace(",", "")
    ord_df["order_value_inr"] = ord_df["order_value_inr"].str.strip()
    
    ord_df["order_value_inr"] = pd.to_numeric(ord_df["order_value_inr"])

    a = pd.to_datetime(ord_df["order_ts"], format="%Y-%m-%d %H:%M", errors="coerce")
    b = pd.to_datetime(ord_df["order_ts"], format="%d/%m/%Y %H:%M", errors="coerce")
    ord_df["order_ts"] = a.fillna(b)

    cols, total = missing_count(ord_df)
    log.append(("Step 3: Data Type Correction", len(ord_df), total, cols))


    # cleaning step 4: remove impossible values
    ord_df = ord_df.drop(ord_df[ord_df["items"] == 0].index)
    ord_df = ord_df.drop(ord_df[ord_df["distance_km"] < 0].index).reset_index(drop=True)

    cols, total = missing_count(ord_df)
    log.append(("Step 4: After removing impossible values", len(ord_df), total, cols))


    return ord_df, log


# ---------------------------------------------------------------------------
# Everything below is used after clean_orders (Part A tasks 3 and 4).
# ---------------------------------------------------------------------------
RAW_PATH = "data/orders.csv"
CITIES = ["Bengaluru", "Mumbai", "Delhi", "Hyderabad", "Pune"]
SEED = 42


def load_raw_orders(path=RAW_PATH):
    """Load the raw file so that the text NA stays text until cleaning step 2."""
    return pd.read_csv(path, keep_default_na=False, na_values=[""])


def check_cleaned(df):
    """Plain assert checks that fail loudly if cleaning went wrong."""
    assert df.duplicated().sum() == 0, "duplicate rows remain"
    assert set(df["city"].unique()) == set(CITIES), "city values are not the five cities"
    assert (df["items"] >= 1).all(), "items below 1 found"
    dist = df["distance_km"].dropna()
    assert (dist > 0).all(), "non-positive distance found"
    assert df["order_ts"].notna().all(), "some order_ts did not parse"
    start = pd.Timestamp("2026-01-01 00:00")
    end = pd.Timestamp("2026-04-30 23:59")
    assert df["order_ts"].between(start, end).all(), "order_ts outside the window"
    assert pd.api.types.is_numeric_dtype(df["order_value_inr"]), "order_value_inr is not numeric"


def split_train_test(df):
    """80/20 split, seed 42, stratified on cancelled. Done BEFORE any statistics."""
    train, test = train_test_split(df, test_size=0.2, random_state=SEED, stratify=df["cancelled"])
    return train.reset_index(drop=True), test.reset_index(drop=True)


def iqr_fences(values):
    """Return (lower, upper) IQR fences: Q1 - 1.5*IQR and Q3 + 1.5*IQR."""
    q1 = values.quantile(0.25)
    q3 = values.quantile(0.75)
    iqr = q3 - q1
    return q1 - 1.5 * iqr, q3 + 1.5 * iqr


def flag_outliers(train, test):
    """Add is_value_outlier (1/0). Fences come from TRAIN only; no row is removed."""
    low, high = iqr_fences(train["order_value_inr"])
    train = train.copy()
    test = test.copy()
    for df in (train, test):
        outside = (df["order_value_inr"] < low) | (df["order_value_inr"] > high)
        df["is_value_outlier"] = outside.astype(int)
    return train, test, (low, high)


def impute_train_test(train, test):
    """Fill gaps: median for numeric columns, mode for weather, both learned on TRAIN only."""
    train = train.copy()
    test = test.copy()
    fill_values = {}
    for col in train.columns:
        if train[col].isna().sum() == 0 and test[col].isna().sum() == 0:
            continue
        if pd.api.types.is_numeric_dtype(train[col]):
            fill_values[col] = train[col].median()
        else:
            fill_values[col] = train[col].mode()[0]
    train = train.fillna(fill_values)
    test = test.fillna(fill_values)
    assert train.isna().sum().sum() == 0, "train still has missing values"
    assert test.isna().sum().sum() == 0, "test still has missing values"
    return train, test, fill_values
