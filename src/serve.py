"""Serving helpers shared by the FastAPI service and the Streamlit dashboard.

Loads the trained model bundle once and exposes:
  * accounts_from_transactions(raw_tx_df) -> account-level feature table
  * score_accounts(accounts_df)           -> scores + SHAP reason codes
"""
from __future__ import annotations

from functools import lru_cache

import joblib
import numpy as np
import pandas as pd
import shap

from . import config
from .data import clean_transactions
from .features import build_account_features
from .graph import build_ring_features
from .model import ModelBundle  # noqa: F401  (needed for joblib unpickling)


@lru_cache(maxsize=1)
def load_bundle() -> ModelBundle:
    return joblib.load(config.MODEL_FILE)


@lru_cache(maxsize=1)
def _explainer():
    return shap.TreeExplainer(load_bundle().model)


def accounts_from_transactions(raw_tx: pd.DataFrame) -> pd.DataFrame:
    """Clean raw transactions and build the account feature table the model wants.

    Ring features are computed within the supplied batch (no neighbour labels).
    Any base feature missing from this batch is filled with 0.
    """
    clean = clean_transactions(raw_tx)
    accounts = build_account_features(clean)
    rings = build_ring_features(clean)  # no labels -> no ring_fraud_rate
    accounts = accounts.merge(rings, on=config.ID_COL, how="left")

    bundle = load_bundle()
    for col in bundle.base_features:
        if col not in accounts.columns:
            accounts[col] = 0.0
    accounts[bundle.base_features] = accounts[bundle.base_features].fillna(0.0)
    return accounts


def _reason_codes(shap_values: np.ndarray, names: list[str], k: int = 3) -> list[str]:
    out = []
    for row in shap_values:
        idx = np.argsort(row)[::-1][:k]
        out.append(", ".join(f"{names[i]}(+{row[i]:.2f})" for i in idx if row[i] > 0))
    return out


def score_accounts(accounts: pd.DataFrame) -> pd.DataFrame:
    """Return a dataframe with user_id, mule_score, flagged, reason_codes."""
    bundle = load_bundle()
    scores = bundle.score(accounts)

    X_base = accounts[bundle.base_features]
    anom = bundle.anomaly_scorer.transform(bundle.scaler.transform(X_base))
    X_model = pd.concat([X_base.reset_index(drop=True), anom.reset_index(drop=True)], axis=1)[
        bundle.model_features
    ]
    shap_values = _explainer().shap_values(X_model)

    out = pd.DataFrame()
    if config.ID_COL in accounts.columns:
        out[config.ID_COL] = accounts[config.ID_COL].values
    out["mule_score"] = scores
    out["flagged"] = (scores >= bundle.threshold).astype(int)
    out["reason_codes"] = _reason_codes(shap_values, bundle.model_features)
    return out
