"""Data loading and cleaning for the mule-account detection pipeline.

This mirrors the cleaning performed in the notebook (with the bug fixes applied)
so that the notebook, training script, and API all share one definition of
"clean transaction data".
"""
from __future__ import annotations

import re

import numpy as np
import pandas as pd

from . import config


def parse_hour(value) -> float:
    """Extract the hour (0-23) from the messy ``transaction_time`` column.

    The values come in many shapes: ``"00:41"``, ``"23:58:56"``, ``"8:5:29"``,
    ``"10h33m29s"``. In every case the leading number is the hour.
    """
    match = re.match(r"\s*(\d{1,2})", str(value))
    if not match:
        return np.nan
    hour = int(match.group(1))
    return hour if 0 <= hour <= 23 else np.nan


def load_raw(path=config.DATA_PATH) -> pd.DataFrame:
    return pd.read_csv(path)


def clean_transactions(df: pd.DataFrame) -> pd.DataFrame:
    """Return a cleaned, transaction-level dataframe.

    Keeps identity columns (``user_id``, ``ip_address``, ``card_last_4``) because
    they are required for account aggregation and graph construction.
    """
    df = df.copy()

    # --- normalise junk tokens to NaN -------------------------------------
    df = df.replace(config.JUNK_VALUES, np.nan)

    # --- categorical missing -> "Unknown" --------------------------------
    for col in config.CATEGORICAL_MISSING:
        if col in df.columns:
            df[col] = df[col].fillna("Unknown")

    # --- numeric missing -> median ---------------------------------------
    for col in config.NUMERIC_MISSING:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
            df[col] = df[col].fillna(df[col].median())

    if "ip_address" in df.columns:
        df["ip_address"] = df["ip_address"].fillna("0.0.0.0")

    # --- fix dtypes ------------------------------------------------------
    for col in config.NUMERIC_COLS:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
            if df[col].isnull().any():
                df[col] = df[col].fillna(df[col].median())

    df["transaction_date"] = pd.to_datetime(df["transaction_date"], errors="coerce")

    # --- duplicates ------------------------------------------------------
    df = df.drop_duplicates(keep="first").reset_index(drop=True)

    # --- outliers --------------------------------------------------------
    df["amount"] = df["amount"].abs()
    df.loc[df["user_age"] < 18, "user_age"] = np.nan
    df.loc[df["user_age"] > 100, "user_age"] = np.nan
    df["user_age"] = df["user_age"].fillna(df["user_age"].median())

    df["is_high_amount"] = (df["amount"] > df["amount"].quantile(0.99)).astype(int)

    distance_cap = df["distance_from_last_transaction"].quantile(0.99)
    df["distance_from_last_transaction"] = df["distance_from_last_transaction"].clip(upper=distance_cap)

    # --- text / categorical normalisation --------------------------------
    df["merchant"] = df["merchant"].astype(str).str.strip().str.title()
    df["merchant_category"] = df["merchant_category"].astype(str).str.strip().str.title()
    df["card_type"] = df["card_type"].astype(str).str.strip().str.title()
    df["country"] = df["country"].astype(str).str.strip().str.upper()

    # --- temporal --------------------------------------------------------
    df["transaction_month"] = df["transaction_date"].dt.month
    df["transaction_dayofweek"] = df["transaction_date"].dt.dayofweek
    # Real hour comes from transaction_time, NOT the constant-time transaction_date.
    df["transaction_hour"] = df["transaction_time"].apply(parse_hour)
    df["transaction_hour"] = df["transaction_hour"].fillna(df["transaction_hour"].median())
    df["is_night"] = ((df["transaction_hour"] >= 22) | (df["transaction_hour"] < 6)).astype(int)

    # --- behavioural transaction flags -----------------------------------
    df["amount_to_avg_ratio"] = df["amount"] / (df["avg_transaction_amount"] + 1)
    df["is_high_frequency"] = (df["transaction_count_24h"] > 5).astype(int)
    df["is_far_transaction"] = (df["distance_from_last_transaction"] > 1000).astype(int)
    df["is_low_reputation"] = (df["merchant_reputation_score"] < 50).astype(int)
    # Round-number amounts are a classic structuring / mule signal.
    df["is_round_amount"] = (df["amount"] % 10 == 0).astype(int)

    return df


if __name__ == "__main__":
    raw = load_raw()
    clean = clean_transactions(raw)
    print("raw:", raw.shape, "-> clean:", clean.shape)
    print("unique hours:", clean["transaction_hour"].nunique())
    print("fraud txn rate: %.2f%%" % (clean["is_fraud"].mean() * 100))
    print("unique users:", clean["user_id"].nunique())
