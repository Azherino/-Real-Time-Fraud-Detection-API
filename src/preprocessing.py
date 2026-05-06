import numpy as np
import pandas as pd
import joblib
from sklearn.preprocessing import LabelEncoder
from pathlib import Path


class FraudPreprocessor:
    """
    Handles all feature engineering and encoding for fraud detection.
    Supports both training (fit_transform) and inference (transform) modes.
    """

    def __init__(self):
        self.label_encoder = LabelEncoder()
        self.feature_names: list[str] = []
        self._is_fitted = False

    # ── Core Interface ────────────────────────────────────────

    def fit_transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """Training mode: fit encoders then transform."""
        df = df.copy()
        df = self._filter_transaction_types(df)
        df = self._engineer_features(df)
        df["type_encoded"] = self.label_encoder.fit_transform(df["type"])
        df = self._drop_columns(df)
        self.feature_names = [c for c in df.columns if c != "isFraud"]
        self._is_fitted = True
        return df

    def transform(self, data: dict) -> pd.DataFrame:
        """Inference mode: transform a single transaction dict -> feature DataFrame."""
        if not self._is_fitted:
            raise RuntimeError("Preprocessor is not fitted. Load a saved preprocessor.")

        df = pd.DataFrame([data])
        # Handle unknown types safely (default to first category if unknown)
        if df["type"].iloc[0] not in self.label_encoder.classes_:
            df["type_encoded"] = 0 
        else:
            df["type_encoded"] = self.label_encoder.transform(df["type"])

        df = df.reindex(columns=self.feature_names, fill_value=0)
        return df

    # ── Feature Engineering ───────────────────────────────────

    def _engineer_features(self, df: pd.DataFrame) -> pd.DataFrame:
        step = df.get("step", pd.Series([1] * len(df)))
        if isinstance(step, pd.Series):
            df = df.copy()
        else:
            df["step"] = step

        # Time features
        df["hour_of_day"] = df["step"] % 24
        df["day_of_month"] = df["step"] // 24
        df["is_night"] = df["hour_of_day"].between(0, 6).astype(int)

        # Amount features
        df["amount_log"] = np.log1p(df["amount"])
        df["amount_balance_diff"] = df["amount"] - df["oldbalanceOrg"]

        # Balance change features
        df["balance_change_orig"] = df["newbalanceOrig"] - df["oldbalanceOrg"]
        df["balance_change_dest"] = df["newbalanceDest"] - df["oldbalanceDest"]

        # Ratio features
        df["balance_orig_ratio"] = df["amount"] / (df["oldbalanceOrg"] + 1)
        df["balance_dest_ratio"] = df["amount"] / (df["oldbalanceDest"] + 1)

        # Error balance features (fraud indicator)
        df["error_balance_orig"] = (
            df["newbalanceOrig"] + df["amount"] - df["oldbalanceOrg"]
        )
        df["error_balance_dest"] = (
            df["oldbalanceDest"] + df["amount"] - df["newbalanceDest"]
        )

        # Binary flags
        df["orig_balance_zero"] = (df["oldbalanceOrg"] == 0).astype(int)
        df["dest_balance_zero"] = (df["oldbalanceDest"] == 0).astype(int)

        # Merchant destination flag
        if "nameDest" in df.columns:
            df["is_dest_merchant"] = df["nameDest"].str.startswith("M").astype(int)
        else:
            df["is_dest_merchant"] = 0

        return df

    def _filter_transaction_types(self, df: pd.DataFrame) -> pd.DataFrame:
        """Only TRANSFER and CASH_OUT can be fraud in PaySim."""
        return df[df["type"].isin(["TRANSFER", "CASH_OUT"])].copy()

    def _drop_columns(self, df: pd.DataFrame) -> pd.DataFrame:
        drop = ["nameOrig", "nameDest", "isFlaggedFraud", "step", "type"]
        existing = [c for c in drop if c in df.columns]
        return df.drop(columns=existing)

    # ── Serialization ─────────────────────────────────────────

    def save(self, path: str | Path) -> None:
        joblib.dump(self, path)
        print(f"[OK] Preprocessor saved -> {path}")

    @classmethod
    def load(cls, path: str | Path) -> "FraudPreprocessor":
        obj = joblib.load(path)
        if not isinstance(obj, cls):
            raise ValueError(f"Loaded object is not a FraudPreprocessor: {type(obj)}")
        return obj