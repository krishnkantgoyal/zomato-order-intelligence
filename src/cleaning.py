import pandas as pd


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
