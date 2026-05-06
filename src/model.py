import json
import time
import uuid
import joblib
import numpy as np
from datetime import datetime
from pathlib import Path
from typing import Optional

from src.config import (
    MODEL_PATH, PREPROCESSOR_PATH, METADATA_PATH,
    RISK_LOW_THRESHOLD, RISK_HIGH_THRESHOLD, API_VERSION
)
from src.preprocessing import FraudPreprocessor
from src.schemas import PredictionResponse, RiskLevel, TransactionRequest


class FraudDetector:
    """
    Singleton class for loading and running fraud detection inference.
    """
    _instance: Optional["FraudDetector"] = None

    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
            cls._instance._initialized = False
        return cls._instance

    def __init__(self):
        if self._initialized:
            return
        self.model = None
        self.preprocessor: Optional[FraudPreprocessor] = None
        self.metadata: dict = {}
        self._initialized = True

    # ── Loading ───────────────────────────────────────────────

    def load(self) -> None:
        """Load model + preprocessor at API startup."""
        if not MODEL_PATH.exists():
            raise FileNotFoundError(
                f"Model not found at {MODEL_PATH}. "
                "Run notebooks/train_model.py first."
            )
        if not PREPROCESSOR_PATH.exists():
            raise FileNotFoundError(
                f"Preprocessor not found at {PREPROCESSOR_PATH}. "
                "Run notebooks/train_model.py first."
            )

        self.model = joblib.load(MODEL_PATH)
        self.preprocessor = FraudPreprocessor.load(PREPROCESSOR_PATH)

        if METADATA_PATH.exists():
            with open(METADATA_PATH) as f:
                self.metadata = json.load(f)

        print(f"[OK] Model loaded -> {MODEL_PATH.name}")
        print(f"[OK] Preprocessor loaded -> {PREPROCESSOR_PATH.name}")

    @property
    def is_loaded(self) -> bool:
        return self.model is not None and self.preprocessor is not None

    # ── Inference ─────────────────────────────────────────────

    def predict(self, transaction: TransactionRequest) -> PredictionResponse:
        """Single transaction prediction."""
        if not self.is_loaded:
            raise RuntimeError("Model not loaded. Call load() first.")

        start = time.perf_counter()

        features = self.preprocessor.transform(transaction.model_dump())
        prob = float(self.model.predict_proba(features)[0][1])
        is_fraud = prob >= RISK_HIGH_THRESHOLD
        risk_level = self._get_risk_level(prob)

        elapsed_ms = (time.perf_counter() - start) * 1000

        return PredictionResponse(
            transaction_id=str(uuid.uuid4()),
            is_fraud=is_fraud,
            fraud_probability=round(prob, 6),
            risk_level=risk_level,
            processing_time_ms=round(elapsed_ms, 3),
            timestamp=datetime.utcnow(),
        )

    def predict_batch(self, transactions: list[TransactionRequest]) -> list[PredictionResponse]:
        """Batch prediction."""
        return [self.predict(t) for t in transactions]

    def get_info(self) -> dict:
        """Return model metadata."""
        return {
            "model_type": type(self.model).__name__ if self.model else "unknown",
            "training_date": self.metadata.get("training_date"),
            "auc_roc": self.metadata.get("auc_roc"),
            "f1_score": self.metadata.get("f1_score"),
            "feature_count": len(self.preprocessor.feature_names) if self.preprocessor else 0,
            "feature_names": self.preprocessor.feature_names if self.preprocessor else [],
            "version": API_VERSION,
        }

    # ── Helpers ───────────────────────────────────────────────

    def _get_risk_level(self, prob: float) -> RiskLevel:
        if prob < RISK_LOW_THRESHOLD:
            return RiskLevel.LOW
        elif prob < RISK_HIGH_THRESHOLD:
            return RiskLevel.MEDIUM
        return RiskLevel.HIGH


# Singleton instance
detector = FraudDetector()