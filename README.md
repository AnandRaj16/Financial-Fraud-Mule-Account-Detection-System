# Mule Account Detection System

An end-to-end system to detect **money-mule accounts** in financial transaction
data, built for the Phase 1 challenge (EDA + supervised & unsupervised feature
design for anomalous mule behaviour).

The key idea: a mule is an **account** (an entity whose behaviour over time is
anomalous), not a single transaction. So we aggregate the raw transaction log to
the `user_id` level and detect suspicious *accounts* using a **hybrid** of
supervised gradient boosting and unsupervised anomaly detection, enriched with
**graph-based mule-ring** signals and **SHAP** reason codes for every decision.

## Results (held-out test set)

| Detector             | PR-AUC | Notes                                   |
| -------------------- | ------ | --------------------------------------- |
| **Hybrid (final)**   | ~0.49  | supervised + anomaly features           |
| Supervised only      | ~0.48  | XGBoost on engineered account features  |
| Unsupervised only    | ~0.14  | Isolation Forest score                  |
| Random baseline      | ~0.07  | = mule prevalence                       |

- **ROC-AUC ≈ 0.89**, CV PR-AUC ≈ 0.48 ± 0.005 (stable).
- Reviewing the **top 5%** of accounts catches **~38%** of all mules at **~56%** precision.

## Architecture

```
fraud_detection_dataset.csv
        │
        ▼
 src/data.py        cleaning (missing, dtypes, dups, outliers, real-time parsing)
        │
        ▼
 src/features.py    account-level aggregation (velocity, monetary, diversity,
        │           entropy, timing, geography, maturity, Benford structuring)
        ├── src/graph.py         IP-linkage graph → mule-ring features
        └── src/unsupervised.py  IsolationForest / LOF / PCA recon / KMeans
        │
        ▼
 src/model.py       hybrid XGBoost (scale_pos_weight) + imbalance-aware metrics
        │
        ▼
 train.py           trains, evaluates, SHAP, saves artifacts + figures
        │
        ├── api/main.py        FastAPI scoring service
        └── dashboard/app.py   Streamlit analyst dashboard
```

## Quickstart

```bash
pip install -r requirements.txt

# 1. Train end-to-end (writes models/ and reports/)
python train.py

# 2. Launch the scoring API  ->  http://127.0.0.1:8000/docs
uvicorn api.main:app --reload

# 3. Launch the analyst dashboard
streamlit run dashboard/app.py
```

## Feature design (mapped to real fraud patterns)

| Pattern                       | Feature(s)                                              |
| ----------------------------- | ------------------------------------------------------- |
| Burst / rapid pass-through    | `mean/max_txn_count_24h`, `high_frequency_ratio`        |
| Structuring / smurfing        | `round_amount_ratio`, `benford_mad`, `amount_cv`        |
| Scatter across destinations   | `n_unique_merchants/countries`, `*_entropy`             |
| Odd-hour activity             | `night_ratio`                                           |
| Geographic impossibility      | `intl_ratio`, `avg/max_distance`, `far_transaction_ratio` |
| New account, high value       | `new_account_high_value`, `account_to_user_age_ratio`   |
| Mule farms (shared infra)     | `ip_ring_size`, `shares_ip`, `max_users_per_ip`         |
| Generic anomaly               | `iso_score`, `lof_score`, `pca_recon_error`, `kmeans_distance` |

## Project layout

```
src/            data, features, graph, unsupervised, model, serve
train.py        training orchestration
api/main.py     FastAPI service (/health, /metrics, /top, /score)
dashboard/app.py Streamlit dashboard (review queue, performance, rings)
fraud-detection-system.ipynb  EDA + narrative notebook
models/ reports/  generated artifacts (after running train.py)
```

## Notes / honest caveats

- The dataset is **synthetic**; the IP-ring signal is real but mild (largest ring
  of 4, ~1.3x fraud lift), so ring features add modest value here. The methodology
  is what matters and would scale to real money-flow graphs.
- `ring_fraud_rate` is computed for analysis/dashboard only and is **excluded
  from the model** to keep evaluation leakage-free.
- TensorFlow is unavailable on Python 3.14, so the autoencoder is approximated by
  a **PCA reconstruction-error** anomaly scorer (same intuition, no heavy dep).
