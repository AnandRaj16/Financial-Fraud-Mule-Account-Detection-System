"""End-to-end training entry point for the mule-account detection system.

Run:  python train.py

Produces in ./models and ./reports:
  - models/mule_model.joblib     (full scoring bundle)
  - reports/account_features.csv (engineered account table)
  - reports/scored_accounts.csv  (every account + mule_score + reason codes)
  - reports/metrics.json         (evaluation metrics)
  - reports/figures/*.png        (PR curve, confusion matrix, SHAP, distributions)
"""
from __future__ import annotations

import json

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from sklearn.metrics import ConfusionMatrixDisplay, precision_recall_curve

from src import config, model
from src.data import clean_transactions, load_raw
from src.features import build_account_features, get_feature_columns
from src.graph import build_ring_features

# Ring features that depend on neighbour labels are kept for analysis/dashboard
# but excluded from the model to keep evaluation leakage-free.
LEAKY_RING_COLS = ["ring_fraud_rate"]


def assemble_accounts() -> pd.DataFrame:
    clean = clean_transactions(load_raw())
    accounts = build_account_features(clean)
    labels = accounts.set_index(config.ID_COL)[config.TARGET]
    rings = build_ring_features(clean, labels)
    accounts = accounts.merge(rings, on=config.ID_COL, how="left")
    return accounts


def top_reason_codes(shap_values: np.ndarray, feature_names: list[str], k: int = 3) -> list[str]:
    """For each row, return the k features pushing the score UP the most."""
    reasons = []
    for row in shap_values:
        idx = np.argsort(row)[::-1][:k]
        reasons.append(", ".join(f"{feature_names[i]}(+{row[i]:.2f})" for i in idx if row[i] > 0))
    return reasons


def main() -> None:
    print("=" * 70)
    print("MULE ACCOUNT DETECTION - END TO END TRAINING")
    print("=" * 70)

    accounts = assemble_accounts()
    print(f"Accounts: {len(accounts):,} | mule rate: {accounts[config.TARGET].mean() * 100:.2f}%")

    base_features = [c for c in get_feature_columns(accounts) if c not in LEAKY_RING_COLS]

    bundle, metrics, scored_test = model.train(accounts, base_features)
    cv_mean, cv_std = model.cross_val_pr_auc(accounts, base_features)
    metrics["cv_pr_auc_mean"] = cv_mean
    metrics["cv_pr_auc_std"] = cv_std
    print(f"CV PR-AUC: {cv_mean:.4f} +/- {cv_std:.4f}")

    # ---- score every account + SHAP reason codes -----------------------
    full_scores = bundle.score(accounts)
    X_full = accounts[base_features].copy()
    anom = bundle.anomaly_scorer.transform(bundle.scaler.transform(X_full))
    X_model = pd.concat([X_full.reset_index(drop=True), anom.reset_index(drop=True)], axis=1)[
        bundle.model_features
    ]

    explainer = shap.TreeExplainer(bundle.model)
    shap_values = explainer.shap_values(X_model)

    scored = accounts[[config.ID_COL, config.TARGET]].copy()
    scored["mule_score"] = full_scores
    scored["flagged"] = (full_scores >= bundle.threshold).astype(int)
    scored["reason_codes"] = top_reason_codes(shap_values, bundle.model_features)
    for col in ["n_transactions", "amount_sum", "night_ratio", "ip_ring_size", "intl_ratio"]:
        if col in accounts.columns:
            scored[col] = accounts[col].values
    scored = scored.sort_values("mule_score", ascending=False)

    # ---- persist artifacts ---------------------------------------------
    joblib.dump(bundle, config.MODEL_FILE)
    accounts.to_csv(config.ACCOUNT_FEATURES_FILE, index=False)
    scored.to_csv(config.SCORED_ACCOUNTS_FILE, index=False)
    with open(config.METRICS_FILE, "w") as fh:
        json.dump(metrics, fh, indent=2)
    print(f"Saved model -> {config.MODEL_FILE}")

    # ---- figures -------------------------------------------------------
    _figures(scored_test, shap_values, X_model, bundle)
    print(f"Saved figures -> {config.FIGURES_DIR}")
    print("Done.")


def _figures(scored_test, shap_values, X_model, bundle):
    y_te = scored_test[config.TARGET].to_numpy()
    proba = scored_test["mule_score"].to_numpy()

    # PR curve
    prec, rec, _ = precision_recall_curve(y_te, proba)
    plt.figure(figsize=(6, 5))
    plt.plot(rec, prec)
    plt.xlabel("Recall"); plt.ylabel("Precision"); plt.title("Precision-Recall (test)")
    plt.tight_layout(); plt.savefig(config.FIGURES_DIR / "pr_curve.png", dpi=120); plt.close()

    # Confusion matrix
    y_pred = (proba >= bundle.threshold).astype(int)
    ConfusionMatrixDisplay.from_predictions(y_te, y_pred, cmap="Blues")
    plt.title(f"Confusion matrix (thr={bundle.threshold:.2f})")
    plt.tight_layout(); plt.savefig(config.FIGURES_DIR / "confusion_matrix.png", dpi=120); plt.close()

    # Score distribution by class
    plt.figure(figsize=(6, 5))
    plt.hist(proba[y_te == 0], bins=50, alpha=0.6, label="legit", density=True)
    plt.hist(proba[y_te == 1], bins=50, alpha=0.6, label="mule", density=True)
    plt.xlabel("mule_score"); plt.ylabel("density"); plt.legend()
    plt.title("Score distribution by class")
    plt.tight_layout(); plt.savefig(config.FIGURES_DIR / "score_distribution.png", dpi=120); plt.close()

    # SHAP summary (global importance)
    plt.figure()
    shap.summary_plot(shap_values, X_model, plot_type="bar", show=False, max_display=15)
    plt.tight_layout(); plt.savefig(config.FIGURES_DIR / "shap_importance.png", dpi=120); plt.close()


if __name__ == "__main__":
    main()
