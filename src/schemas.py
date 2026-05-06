from pydantic import BaseModel, Field, field_validator
from typing import Optional, List
from datetime import datetime
from enum import Enum


class TransactionType(str, Enum):
    CASH_IN = "CASH_IN"
    CASH_OUT = "CASH_OUT"
    DEBIT = "DEBIT"
    PAYMENT = "PAYMENT"
    TRANSFER = "TRANSFER"


class RiskLevel(str, Enum):
    LOW = "LOW"
    MEDIUM = "MEDIUM"
    HIGH = "HIGH"


# ── Request Schemas ───────────────────────────────────────────

class TransactionRequest(BaseModel):
    type: TransactionType
    amount: float = Field(..., gt=0, description="Transaction amount")
    oldbalanceOrg: float = Field(..., ge=0, description="Sender balance before transaction")
    newbalanceOrig: float = Field(..., ge=0, description="Sender balance after transaction")
    oldbalanceDest: float = Field(..., ge=0, description="Receiver balance before transaction")
    newbalanceDest: float = Field(..., ge=0, description="Receiver balance after transaction")
    nameOrig: Optional[str] = Field(None, description="Sender account ID")
    nameDest: Optional[str] = Field(None, description="Receiver account ID")
    step: int = Field(default=1, ge=1, description="Time step (1 step = 1 hour)")

    model_config = {
        "json_schema_extra": {
            "examples": [
                {
                    "type": "TRANSFER",
                    "amount": 181.00,
                    "oldbalanceOrg": 181.00,
                    "newbalanceOrig": 0.00,
                    "oldbalanceDest": 0.00,
                    "newbalanceDest": 0.00,
                    "nameOrig": "C1305486145",
                    "nameDest": "C553264065",
                    "step": 1
                }
            ]
        }
    }


class BatchRequest(BaseModel):
    transactions: List[TransactionRequest] = Field(
        ..., min_length=1, max_length=100
    )


# ── Response Schemas ──────────────────────────────────────────

class PredictionResponse(BaseModel):
    transaction_id: str
    is_fraud: bool
    fraud_probability: float = Field(..., ge=0.0, le=1.0)
    risk_level: RiskLevel
    processing_time_ms: float
    timestamp: datetime


class BatchPredictionResponse(BaseModel):
    total: int
    fraud_count: int
    results: List[PredictionResponse]
    total_processing_time_ms: float


class ModelInfoResponse(BaseModel):
    model_type: str
    training_date: Optional[str]
    auc_roc: Optional[float]
    f1_score: Optional[float]
    feature_count: int
    feature_names: List[str]
    version: str


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    version: str
    timestamp: datetime