"""Unsupervised anomaly scorers.

These models learn what "normal" account behaviour looks like and flag outliers
WITHOUT using labels. The scores are useful two ways:

1. As standalone detectors for accounts we have no labels for (cold start).
2. As extra features for the supervised model (a hybrid / stacked detector).

All scorers are oriented so that **higher = more anomalous**. Every scorer is fit
on the training split only and then applied to unseen accounts to avoid leakage.

We use a PCA reconstruction-error scorer in place of a deep autoencoder because
TensorFlow does not support Python 3.14; PCA reconstruction error captures the
same "can the normal subspace explain this account?" intuition with no heavy
dependency.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest
from sklearn.neighbors import LocalOutlierFactor

from . import config


class AnomalyScorer:
    """Bundle of unsupervised detectors that emit anomaly-score features."""

    def __init__(self, n_pca: int = 10, n_clusters: int = 8, contamination: float = 0.07):
        self.n_pca = n_pca
        self.n_clusters = n_clusters
        self.contamination = contamination

    def fit(self, X: np.ndarray) -> "AnomalyScorer":
        self.iso_ = IsolationForest(
            n_estimators=200,
            contamination=self.contamination,
            random_state=config.RANDOM_STATE,
            n_jobs=-1,
        ).fit(X)

        self.lof_ = LocalOutlierFactor(
            n_neighbors=20, novelty=True, contamination=self.contamination
        ).fit(X)

        n_comp = min(self.n_pca, X.shape[1])
        self.pca_ = PCA(n_components=n_comp, random_state=config.RANDOM_STATE).fit(X)

        self.kmeans_ = KMeans(
            n_clusters=self.n_clusters, random_state=config.RANDOM_STATE, n_init=10
        ).fit(X)
        return self

    def transform(self, X: np.ndarray) -> pd.DataFrame:
        # IsolationForest / LOF: score_samples is higher for NORMAL points -> negate.
        iso = -self.iso_.score_samples(X)
        lof = -self.lof_.score_samples(X)

        # PCA reconstruction error in the original feature space.
        recon = self.pca_.inverse_transform(self.pca_.transform(X))
        pca_err = np.mean((X - recon) ** 2, axis=1)

        # Distance to nearest KMeans centroid.
        kdist = self.kmeans_.transform(X).min(axis=1)

        return pd.DataFrame(
            {
                "iso_score": iso,
                "lof_score": lof,
                "pca_recon_error": pca_err,
                "kmeans_distance": kdist,
            }
        )

    def fit_transform(self, X: np.ndarray) -> pd.DataFrame:
        return self.fit(X).transform(X)


if __name__ == "__main__":
    from sklearn.preprocessing import StandardScaler

    from .data import clean_transactions, load_raw
    from .features import build_account_features, get_feature_columns

    accounts = build_account_features(clean_transactions(load_raw()))
    cols = get_feature_columns(accounts)
    X = StandardScaler().fit_transform(accounts[cols])

    scores = AnomalyScorer().fit_transform(X)
    scores[config.TARGET] = accounts[config.TARGET].values
    print(scores.head())
    print("\nMean anomaly score by class (higher = more anomalous):")
    print(scores.groupby(config.TARGET).mean())
