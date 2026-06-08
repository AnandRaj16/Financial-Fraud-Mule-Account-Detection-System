"""Hybrid mule-detection model: supervised gradient boosting + unsupervised
anomaly features, with imbalance-aware evaluation and SHAP explainability.

The model bundle saved here (``mule_model.joblib``) is consumed by both the
FastAPI scoring service and the Streamlit dashboard, so training and serving use
exactly the same feature pipeline.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

from . import config
from .unsupervised import AnomalyScorer

ANOMALY_COLS = ["iso_score", "lof_score", "pca_recon_error", "kmeans_distance"]


@dataclass
class ModelBundle:
    """Everything needed to score a new account end-to-end."""

    model: XGBClassifier
    scaler: StandardScaler
    anomaly_scorer: AnomalyScorer
    base_features: list[str]
    model_features: list[str]
    threshold: float

    def score(self, accounts: pd.DataFrame) -> np.ndarray:
        X_base = accounts[self.base_features]
        X_scaled = self.scaler.transform(X_base)
        anom = self.anomaly_scorer.transform(X_scaled)
        X_full = pd.concat([X_base.reset_index(drop=True), anom.reset_index(drop=True)], axis=1)
        return self.model.predict_proba(X_full[self.model_features])[:, 1]


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------
def precision_recall_at_budget(y_true, scores, budget=config.REVIEW_BUDGET):
    """Precision & recall if analysts review the top ``budget`` fraction."""
    n = max(1, int(len(scores) * budget))
    order = np.argsort(scores)[::-1][:n]
    flagged = np.zeros(len(scores), dtype=int)
    flagged[order] = 1
    return (
        precision_score(y_true, flagged, zero_division=0),
        recall_score(y_true, flagged, zero_division=0),
        n,
    )


def tune_threshold(y_true, scores) -> float:
    """Pick the probability threshold maximising F1 (tuned on TRAIN only)."""
    best_t, best_f1 = 0.5, -1.0
    for t in np.linspace(0.05, 0.95, 91):
        f1 = f1_score(y_true, (scores >= t).astype(int), zero_division=0)
        if f1 > best_f1:
            best_f1, best_t = f1, t
    return float(best_t)


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------
def train(accounts: pd.DataFrame, base_features: list[str], verbose: bool = True):
    """Train the hybrid model and return (bundle, metrics, scored_test_df)."""
    X = accounts[base_features]
    y = accounts[config.TARGET].astype(int)

    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=config.TEST_SIZE, random_state=config.RANDOM_STATE, stratify=y
    )

    # Scale base features (for the anomaly scorers, which are distance based).
    scaler = StandardScaler().fit(X_tr)
    Xtr_scaled = scaler.transform(X_tr)
    Xte_scaled = scaler.transform(X_te)

    # Fit unsupervised scorers on TRAIN only, derive anomaly features.
    scorer = AnomalyScorer().fit(Xtr_scaled)
    anom_tr = scorer.transform(Xtr_scaled)
    anom_te = scorer.transform(Xte_scaled)

    Xtr_full = pd.concat([X_tr.reset_index(drop=True), anom_tr.reset_index(drop=True)], axis=1)
    Xte_full = pd.concat([X_te.reset_index(drop=True), anom_te.reset_index(drop=True)], axis=1)
    model_features = base_features + ANOMALY_COLS

    pos_weight = float((y_tr == 0).sum() / max(1, (y_tr == 1).sum()))
    model = XGBClassifier(
        n_estimators=400,
        max_depth=6,
        learning_rate=0.05,
        subsample=0.9,
        colsample_bytree=0.8,
        reg_lambda=1.0,
        scale_pos_weight=pos_weight,
        eval_metric="aucpr",
        tree_method="hist",
        random_state=config.RANDOM_STATE,
        n_jobs=-1,
    )
    model.fit(Xtr_full[model_features], y_tr)

    proba_tr = model.predict_proba(Xtr_full[model_features])[:, 1]
    proba_te = model.predict_proba(Xte_full[model_features])[:, 1]
    threshold = tune_threshold(y_tr, proba_tr)

    # ---- metrics -------------------------------------------------------
    pr_auc = average_precision_score(y_te, proba_te)
    roc_auc = roc_auc_score(y_te, proba_te)
    prec_b, rec_b, n_b = precision_recall_at_budget(y_te.to_numpy(), proba_te)
    y_pred = (proba_te >= threshold).astype(int)
    cm = confusion_matrix(y_te, y_pred)

    # baseline: unsupervised-only (IsolationForest score) for comparison
    iso_pr_auc = average_precision_score(y_te, anom_te["iso_score"].to_numpy())
    # baseline: supervised WITHOUT anomaly features
    base_model = XGBClassifier(
        n_estimators=400, max_depth=6, learning_rate=0.05, subsample=0.9,
        colsample_bytree=0.8, scale_pos_weight=pos_weight, eval_metric="aucpr",
        tree_method="hist", random_state=config.RANDOM_STATE, n_jobs=-1,
    ).fit(X_tr, y_tr)
    base_pr_auc = average_precision_score(y_te, base_model.predict_proba(X_te)[:, 1])

    metrics = {
        "n_accounts": int(len(accounts)),
        "mule_rate": float(y.mean()),
        "test_size": int(len(y_te)),
        "pr_auc_hybrid": float(pr_auc),
        "pr_auc_supervised_only": float(base_pr_auc),
        "pr_auc_unsupervised_only": float(iso_pr_auc),
        "roc_auc": float(roc_auc),
        "review_budget": config.REVIEW_BUDGET,
        "precision_at_budget": float(prec_b),
        "recall_at_budget": float(rec_b),
        "n_reviewed_at_budget": int(n_b),
        "threshold": threshold,
        "f1_at_threshold": float(f1_score(y_te, y_pred, zero_division=0)),
        "confusion_matrix": cm.tolist(),
        "scale_pos_weight": pos_weight,
    }

    if verbose:
        print("Hybrid PR-AUC:        %.4f" % pr_auc)
        print("Supervised-only PR-AUC: %.4f" % base_pr_auc)
        print("Unsup-only  PR-AUC:   %.4f" % iso_pr_auc)
        print("ROC-AUC:              %.4f" % roc_auc)
        print("Precision@%d%%:        %.4f" % (config.REVIEW_BUDGET * 100, prec_b))
        print("Recall@%d%%:           %.4f" % (config.REVIEW_BUDGET * 100, rec_b))
        print("Confusion @thr=%.2f:\n%s" % (threshold, cm))

    bundle = ModelBundle(model, scaler, scorer, base_features, model_features, threshold)

    scored_test = X_te.copy()
    scored_test[config.TARGET] = y_te.values
    scored_test["mule_score"] = proba_te
    return bundle, metrics, scored_test


def cross_val_pr_auc(accounts: pd.DataFrame, base_features: list[str], n_splits: int = 5):
    """Stratified CV PR-AUC of the supervised core (robustness check)."""
    X, y = accounts[base_features], accounts[config.TARGET].astype(int)
    pos_weight = float((y == 0).sum() / max(1, (y == 1).sum()))
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=config.RANDOM_STATE)
    scores = []
    for tr, te in skf.split(X, y):
        m = XGBClassifier(
            n_estimators=300, max_depth=6, learning_rate=0.05, subsample=0.9,
            colsample_bytree=0.8, scale_pos_weight=pos_weight, eval_metric="aucpr",
            tree_method="hist", random_state=config.RANDOM_STATE, n_jobs=-1,
        ).fit(X.iloc[tr], y.iloc[tr])
        scores.append(average_precision_score(y.iloc[te], m.predict_proba(X.iloc[te])[:, 1]))
    return float(np.mean(scores)), float(np.std(scores))
