"""Account-level feature engineering for mule detection.

A mule account is an *entity* whose *behaviour over time* is anomalous. We
therefore aggregate the cleaned transaction table to one row per ``user_id`` and
engineer features that capture real-world mule patterns:

* velocity / bursts            -> txn counts, 24h velocity
* monetary structuring         -> amount stats, round-number ratio, Benford gap
* scatter / diversity          -> distinct merchants/countries/devices, entropy
* timing                       -> night & weekend ratios
* geography                    -> international ratio, distance stats
* account maturity             -> new-account-high-value, age ratios
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import config

# Benford's Law expected distribution for leading digits 1..9
BENFORD = np.log10(1 + 1 / np.arange(1, 10))


def _entropy_by_group(df: pd.DataFrame, group_col: str, value_col: str) -> pd.Series:
    """Vectorised Shannon entropy of ``value_col`` within each ``group_col``."""
    counts = df.groupby([group_col, value_col], observed=True).size().rename("c").reset_index()
    totals = counts.groupby(group_col)["c"].transform("sum")
    p = counts["c"] / totals
    counts["plogp"] = -p * np.log2(p)
    return counts.groupby(group_col)["plogp"].sum()


def _benford_mad_by_group(df: pd.DataFrame, group_col: str, amount_col: str) -> pd.Series:
    """Vectorised Benford leading-digit MAD per group (NaN if < 5 valid txns)."""
    amt = df.loc[df[amount_col] >= 1, [group_col, amount_col]].copy()
    lead = (amt[amount_col] / np.power(10, np.floor(np.log10(amt[amount_col])))).astype(int)
    amt["lead"] = lead.clip(1, 9)
    dig = (
        amt.groupby([group_col, "lead"]).size().unstack(fill_value=0)
        .reindex(columns=range(1, 10), fill_value=0)
    )
    totals = dig.sum(axis=1)
    prop = dig.div(totals, axis=0)
    mad = (prop - BENFORD).abs().mean(axis=1)
    mad[totals < 5] = np.nan
    return mad


def build_account_features(df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate a cleaned transaction dataframe into account-level features."""
    g = df.groupby(config.ID_COL)

    feat = pd.DataFrame(index=g.size().index)
    feat["n_transactions"] = g.size()

    # --- monetary --------------------------------------------------------
    amt = g["amount"]
    feat["amount_sum"] = amt.sum()
    feat["amount_mean"] = amt.mean()
    feat["amount_std"] = amt.std().fillna(0.0)
    feat["amount_max"] = amt.max()
    feat["amount_min"] = amt.min()
    feat["amount_median"] = amt.median()
    feat["amount_cv"] = feat["amount_std"] / (feat["amount_mean"] + 1e-9)
    feat["round_amount_ratio"] = g["is_round_amount"].mean()
    feat["high_amount_ratio"] = g["is_high_amount"].mean()
    feat["mean_amount_to_avg_ratio"] = g["amount_to_avg_ratio"].mean()

    # --- velocity / frequency -------------------------------------------
    feat["mean_txn_count_24h"] = g["transaction_count_24h"].mean()
    feat["max_txn_count_24h"] = g["transaction_count_24h"].max()
    feat["high_frequency_ratio"] = g["is_high_frequency"].mean()

    # --- diversity / scatter --------------------------------------------
    feat["n_unique_merchants"] = g["merchant"].nunique()
    feat["n_unique_categories"] = g["merchant_category"].nunique()
    feat["n_unique_countries"] = g["country"].nunique()
    feat["n_unique_devices"] = g["device_type"].nunique()
    feat["n_unique_cards"] = g["card_last_4"].nunique()
    feat["n_unique_ips"] = g["ip_address"].nunique()
    feat["merchant_category_entropy"] = _entropy_by_group(df, config.ID_COL, "merchant_category")
    feat["country_entropy"] = _entropy_by_group(df, config.ID_COL, "country")
    feat[["merchant_category_entropy", "country_entropy"]] = feat[
        ["merchant_category_entropy", "country_entropy"]
    ].fillna(0.0)
    feat["merchants_per_txn"] = feat["n_unique_merchants"] / feat["n_transactions"]
    feat["ips_per_txn"] = feat["n_unique_ips"] / feat["n_transactions"]
    feat["cards_per_txn"] = feat["n_unique_cards"] / feat["n_transactions"]

    # --- timing ----------------------------------------------------------
    feat["night_ratio"] = g["is_night"].mean()
    feat["weekend_ratio"] = g["is_weekend"].mean()

    # --- geography -------------------------------------------------------
    feat["intl_ratio"] = g["is_international"].mean()
    feat["avg_distance"] = g["distance_from_last_transaction"].mean()
    feat["max_distance"] = g["distance_from_last_transaction"].max()
    feat["far_transaction_ratio"] = g["is_far_transaction"].mean()

    # --- reputation ------------------------------------------------------
    feat["avg_reputation"] = g["merchant_reputation_score"].mean()
    feat["min_reputation"] = g["merchant_reputation_score"].min()
    feat["low_reputation_ratio"] = g["is_low_reputation"].mean()

    # --- account maturity ------------------------------------------------
    feat["account_age_days"] = g["account_age_days"].min()
    feat["user_age"] = g["user_age"].median()
    feat["account_to_user_age_ratio"] = feat["account_age_days"] / (feat["user_age"] * 365 + 1)
    feat["new_account_high_value"] = (
        (feat["account_age_days"] < 90) & (feat["high_amount_ratio"] > 0)
    ).astype(int)

    # --- Benford structuring signal --------------------------------------
    benford = _benford_mad_by_group(df, config.ID_COL, "amount").reindex(feat.index)
    feat["benford_mad"] = benford.fillna(benford.median())

    # --- label (account is a mule if ANY of its txns is fraud) ----------
    feat[config.TARGET] = g[config.TARGET].max()

    return feat.reset_index()


def get_feature_columns(account_df: pd.DataFrame) -> list[str]:
    """Numeric feature columns used for modelling (excludes id + target)."""
    drop = {config.ID_COL, config.TARGET}
    return [c for c in account_df.columns if c not in drop]


if __name__ == "__main__":
    from .data import clean_transactions, load_raw

    clean = clean_transactions(load_raw())
    accounts = build_account_features(clean)
    print("account feature matrix:", accounts.shape)
    print("mule accounts: %d (%.2f%%)" % (
        accounts[config.TARGET].sum(),
        accounts[config.TARGET].mean() * 100,
    ))
    print("features:", get_feature_columns(accounts))
