from pathlib import Path

# ── Paths ────────────────────────────────────────────────────
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data" / "raw"
MODELS_DIR = BASE_DIR / "models"
STATIC_DIR = BASE_DIR / "static"

MODELS_DIR.mkdir(parents=True, exist_ok=True)

# ── Model Artifacts ──────────────────────────────────────────
MODEL_PATH = MODELS_DIR / "lgbm_fraud_model.pkl"
PREPROCESSOR_PATH = MODELS_DIR / "preprocessor.pkl"
METADATA_PATH = MODELS_DIR / "model_metadata.json"

# ── Features ─────────────────────────────────────────────────
TRANSACTION_TYPES = ["CASH_IN", "CASH_OUT", "DEBIT", "PAYMENT", "TRANSFER"]

NUMERIC_FEATURES = [
    "amount", "oldbalanceOrg", "oldbalanceDest",
    "hour_of_day", "day_of_month",
    "amount_log", "balance_change_orig", "balance_change_dest",
    "balance_orig_ratio", "balance_dest_ratio",
    "amount_balance_diff", "error_balance_orig", "error_balance_dest",
]

BINARY_FEATURES = [
    "is_night", "is_dest_merchant",
    "orig_balance_zero", "dest_balance_zero",
]

CATEGORICAL_FEATURES = ["type"]

ALL_FEATURES = NUMERIC_FEATURES + BINARY_FEATURES + ["type_encoded"]

DROP_COLUMNS = ["nameOrig", "nameDest", "isFlaggedFraud", "isFraud"]

# ── LightGBM Hyperparameters ──────────────────────────────────
LGBM_PARAMS = {
    "learning_rate": 0.05,
    "n_estimators": 200,
    "max_depth": 6,
    "num_leaves": 31,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "min_child_samples": 100,
    "random_state": 42,
    "n_jobs": -1,
    "verbose": -1,
}

EARLY_STOPPING_ROUNDS = 20

# ── Risk Thresholds ───────────────────────────────────────────
RISK_LOW_THRESHOLD = 0.3
RISK_HIGH_THRESHOLD = 0.7

# ── API Settings ──────────────────────────────────────────────
API_HOST = "127.0.0.1"
API_PORT = 8000
API_TITLE = "Real-Time Fraud Detection API"
API_VERSION = "1.0.0"
BATCH_MAX_SIZE = 100

CORS_ORIGINS = ["*"]