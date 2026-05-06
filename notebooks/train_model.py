"""
Train LightGBM fraud detection model on PaySim1 dataset.

Usage:
    python notebooks/train_model.py

Dataset:
    Download from https://www.kaggle.com/datasets/ealaxi/paysim1
    Place CSV in data/raw/ directory.
"""

import sys
import json
import joblib
import numpy as np
import pandas as pd
from pathlib import Path
from datetime import datetime

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from lightgbm import LGBMClassifier, early_stopping, log_evaluation
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    roc_auc_score, f1_score, classification_report, confusion_matrix
)

from src.config import (
    DATA_DIR, MODELS_DIR, MODEL_PATH, PREPROCESSOR_PATH, METADATA_PATH,
    LGBM_PARAMS, EARLY_STOPPING_ROUNDS
)
from src.preprocessing import FraudPreprocessor


# ── 1. Load Data ──────────────────────────────────────────────
def load_data(sample_size: int = 1_000_000) -> pd.DataFrame:
    csv_files = list(DATA_DIR.glob("*.csv"))
    if not csv_files:
        raise FileNotFoundError(
            f"No CSV found in {DATA_DIR}\n"
            "Download PaySim1 from: https://www.kaggle.com/datasets/ealaxi/paysim1"
        )
    path = csv_files[0]
    print(f"[DATA] Loading: {path.name}")
    df = pd.read_csv(path)
    print(f"   Original Shape: {df.shape}")

    # Faster training: keep all fraud, sample legit
    if len(df) > sample_size:
        print(f"   [INFO] Subsampling to {sample_size:,} rows for speed...")
        fraud_df = df[df["isFraud"] == 1]
        legit_df = df[df["isFraud"] == 0].sample(
            n=sample_size - len(fraud_df), random_state=42
        )
        df = pd.concat([fraud_df, legit_df]).sample(frac=1, random_state=42)
        print(f"   New Shape: {df.shape} (Frauds: {len(fraud_df)})")
    
    return df


# ── 2. EDA Summary ────────────────────────────────────────────
def print_eda(df: pd.DataFrame) -> None:
    print("\n[SUMMARY] Dataset Summary")
    print(f"   Rows        : {len(df):,}")
    print(f"   Columns     : {df.shape[1]}")
    print(f"   Fraud count : {df['isFraud'].sum():,}")
    print(f"   Fraud rate  : {df['isFraud'].mean()*100:.4f}%")
    print(f"\n   Transaction types:")
    for t, count in df['type'].value_counts().items():
        fraud_rate = df[df['type'] == t]['isFraud'].mean() * 100
        print(f"   {t:<12} {count:>9,}  (fraud rate: {fraud_rate:.2f}%)")


# ── 3. Main Training Pipeline ─────────────────────────────────
def main():
    print("=" * 55)
    print("  Fraud Detection Model Training")
    print("=" * 55)

    # Load
    df = load_data()
    print_eda(df)

    # Preprocess
    print("\n[PROCESS] Preprocessing features...")
    preprocessor = FraudPreprocessor()
    df_processed = preprocessor.fit_transform(df)

    target = df_processed["isFraud"]
    features = df_processed.drop(columns=["isFraud"])

    print(f"   Features: {features.shape[1]}")
    print(f"   Feature names: {features.columns.tolist()}")

    # Split
    print("\n[SPLIT] Splitting train/test (80/20, stratified)...")
    X_train, X_test, y_train, y_test = train_test_split(
        features, target,
        test_size=0.2,
        random_state=42,
        stratify=target
    )
    print(f"   Train: {X_train.shape}, Test: {X_test.shape}")
    print(f"   Train fraud: {y_train.sum():,} / {len(y_train):,}")

    # Class weight
    neg = (y_train == 0).sum()
    pos = (y_train == 1).sum()
    scale_pos_weight = neg / pos
    print(f"   scale_pos_weight: {scale_pos_weight:.1f}")

    # Train
    print(f"\n[TRAIN] Training LightGBM...")
    params = {**LGBM_PARAMS, "scale_pos_weight": scale_pos_weight}
    model = LGBMClassifier(**params)

    model.fit(
        X_train, y_train,
        eval_set=[(X_test, y_test)],
        eval_metric="auc",
        callbacks=[
            early_stopping(EARLY_STOPPING_ROUNDS, verbose=False),
            log_evaluation(100),
        ],
    )
    print(f"   Best iteration: {model.best_iteration_}")

    # Evaluate
    print("\n[EVAL] Evaluation")
    y_prob = model.predict_proba(X_test)[:, 1]
    y_pred = model.predict(X_test)

    auc = roc_auc_score(y_test, y_prob)
    f1 = f1_score(y_test, y_pred)

    print(f"   AUC-ROC : {auc:.4f}")
    print(f"   F1 Score: {f1:.4f}")
    print(f"\n{classification_report(y_test, y_pred, target_names=['Legit', 'Fraud'])}")

    cm = confusion_matrix(y_test, y_pred)
    print(f"   Confusion Matrix:")
    print(f"   TN={cm[0,0]:,}  FP={cm[0,1]:,}")
    print(f"   FN={cm[1,0]:,}  TP={cm[1,1]:,}")

    # Save artifacts
    print("\n[SAVE] Saving artifacts...")
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    joblib.dump(model, MODEL_PATH)
    print(f"   [OK] Model -> {MODEL_PATH}")

    preprocessor.save(PREPROCESSOR_PATH)

    metadata = {
        "model_type": "LGBMClassifier",
        "training_date": datetime.utcnow().isoformat(),
        "auc_roc": round(auc, 6),
        "f1_score": round(f1, 6),
        "best_iteration": model.best_iteration_,
        "feature_count": features.shape[1],
        "feature_names": features.columns.tolist(),
        "train_samples": len(X_train),
        "test_samples": len(X_test),
        "fraud_rate_train": float(y_train.mean()),
        "scale_pos_weight": scale_pos_weight,
    }
    with open(METADATA_PATH, "w") as f:
        json.dump(metadata, f, indent=2)
    print(f"   [OK] Metadata -> {METADATA_PATH}")

    print("\n" + "=" * 55)
    print("  Training complete!")
    print(f"  AUC: {auc:.4f}  |  F1: {f1:.4f}")
    print("  Run: uvicorn app.main:app --reload")
    print("=" * 55)


if __name__ == "__main__":
    main()