"""Central configuration: paths and constants used across the pipeline."""
from pathlib import Path

# ----------------------------------------------------------------------------
# Paths
# ----------------------------------------------------------------------------
ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT_DIR / "fraud_detection_dataset.csv"
MODELS_DIR = ROOT_DIR / "models"
REPORTS_DIR = ROOT_DIR / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"

for _d in (MODELS_DIR, REPORTS_DIR, FIGURES_DIR):
    _d.mkdir(parents=True, exist_ok=True)

# Artifact files
MODEL_FILE = MODELS_DIR / "mule_model.joblib"
ACCOUNT_FEATURES_FILE = REPORTS_DIR / "account_features.csv"
METRICS_FILE = REPORTS_DIR / "metrics.json"
SCORED_ACCOUNTS_FILE = REPORTS_DIR / "scored_accounts.csv"

# ----------------------------------------------------------------------------
# Column groups (raw transaction schema)
# ----------------------------------------------------------------------------
TARGET = "is_fraud"
ID_COL = "user_id"

CATEGORICAL_MISSING = ["merchant", "card_type", "device_type", "country"]
NUMERIC_MISSING = [
    "user_age",
    "avg_transaction_amount",
    "distance_from_last_transaction",
    "merchant_reputation_score",
]
NUMERIC_COLS = [
    "user_age",
    "amount",
    "account_age_days",
    "transaction_count_24h",
    "avg_transaction_amount",
    "distance_from_last_transaction",
    "merchant_reputation_score",
]

JUNK_VALUES = [
    "na", "NA", "N/A", "nan", "NaN", "null", "NULL",
    "none", "NONE", "", " ", "__",
]

# ----------------------------------------------------------------------------
# Modeling
# ----------------------------------------------------------------------------
RANDOM_STATE = 42
TEST_SIZE = 0.2
# Fraction of top-scored accounts an investigation team can realistically review.
REVIEW_BUDGET = 0.05
