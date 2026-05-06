import time
from datetime import datetime
from fastapi import APIRouter, HTTPException

from src.model import detector
from src.schemas import (
    TransactionRequest, PredictionResponse,
    BatchRequest, BatchPredictionResponse,
    ModelInfoResponse, HealthResponse
)
from src.config import API_VERSION

router = APIRouter()


@router.post("/predict", response_model=PredictionResponse, summary="Single transaction prediction")
async def predict(transaction: TransactionRequest):
    """
    Classify a single mobile money transaction as fraud or legitimate.

    Returns fraud probability, risk level (LOW/MEDIUM/HIGH), and processing time.
    """
    if not detector.is_loaded:
        raise HTTPException(status_code=503, detail="Model not loaded")
    try:
        return detector.predict(transaction)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/predict/batch", response_model=BatchPredictionResponse, summary="Batch prediction")
async def predict_batch(batch: BatchRequest):
    """
    Classify up to 100 transactions in a single request.
    """
    if not detector.is_loaded:
        raise HTTPException(status_code=503, detail="Model not loaded")
    try:
        start = time.perf_counter()
        results = detector.predict_batch(batch.transactions)
        total_ms = (time.perf_counter() - start) * 1000
        fraud_count = sum(1 for r in results if r.is_fraud)

        return BatchPredictionResponse(
            total=len(results),
            fraud_count=fraud_count,
            results=results,
            total_processing_time_ms=round(total_ms, 3),
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/model/info", response_model=ModelInfoResponse, summary="Model metadata")
async def model_info():
    """Return training metadata, AUC, F1-score, and feature list."""
    if not detector.is_loaded:
        raise HTTPException(status_code=503, detail="Model not loaded")
    info = detector.get_info()
    return ModelInfoResponse(**info)


@router.get("/health", response_model=HealthResponse, summary="Health check")
async def health():
    """API health check endpoint."""
    return HealthResponse(
        status="healthy" if detector.is_loaded else "degraded",
        model_loaded=detector.is_loaded,
        version=API_VERSION,
        timestamp=datetime.utcnow(),
    )