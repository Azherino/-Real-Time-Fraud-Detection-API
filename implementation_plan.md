# 🛡️ Real-Time Fraud Detection API

Build a **production-grade REST API** yang mengklasifikasikan transaksi mobile money sebagai **fraud** atau **legitimate** secara real-time, menggunakan dataset **PaySim1** dari Kaggle.

## User Review Required

> [!IMPORTANT]
> **Dataset**: Download PaySim1 dari Kaggle:
> - URL: https://www.kaggle.com/datasets/ealaxi/paysim1
> - File: `PS_20174392719_1491204439457_log.csv` (~470MB, 6.3M rows)
> - Letakkan di folder `e:\Project\Real-Time Fraud Detection API\data\raw\`
> - Alternatif CLI: `kaggle datasets download -d ealaxi/paysim1`

## Open Questions

1. **Model Complexity**: Cukup **LightGBM single model** (recommended, inference ~5ms) atau perlu ensemble?
2. **Docker**: Perlu Dockerization untuk deployment?

## Dataset: PaySim1

Synthetic dataset yang mensimulasikan transaksi mobile money. **11 kolom**, ~6.3 juta rows:

| Column | Type | Description |
|--------|------|-------------|
| `step` | int | Unit waktu (1 step = 1 jam), total 744 steps (30 hari) |
| `type` | str | Jenis transaksi: CASH_IN, CASH_OUT, DEBIT, PAYMENT, TRANSFER |
| `amount` | float | Jumlah transaksi |
| `nameOrig` | str | Customer pengirim (prefix 'C') |
| `oldbalanceOrg` | float | Saldo awal pengirim |
| `newbalanceOrig` | float | Saldo akhir pengirim |
| `nameDest` | str | Customer/merchant penerima (prefix 'C' atau 'M') |
| `oldbalanceDest` | float | Saldo awal penerima |
| `newbalanceDest` | float | Saldo akhir penerima |
| **`isFraud`** | int | **Target**: 1 = fraud, 0 = legitimate |
| `isFlaggedFraud` | int | Flag sistem (transfer > 200,000) |

> [!WARNING]
> **Data Leakage**: Fraud hanya terjadi pada tipe `TRANSFER` dan `CASH_OUT`. Field `isFlaggedFraud` tidak dipakai sebagai feature karena bisa leak.

## Proposed Changes

```
Real-Time Fraud Detection API/
├── data/
│   └── raw/                         # PaySim CSV (user download)
├── notebooks/
│   └── train_model.py               # Data preprocessing + Model training
├── models/                          # Saved model + pipeline artifacts
├── src/
│   ├── __init__.py
│   ├── config.py                    # Configuration & constants
│   ├── preprocessing.py             # Feature engineering pipeline
│   ├── model.py                     # Model loading & prediction
│   └── schemas.py                   # Pydantic request/response schemas
├── app/
│   ├── __init__.py
│   ├── main.py                      # FastAPI application entry point
│   └── routes/
│       ├── __init__.py
│       └── predict.py               # Prediction endpoints
├── static/
│   └── index.html                   # Interactive dashboard UI
├── requirements.txt
├── Dockerfile
├── docker-compose.yml
└── README.md
```

---

### Component 1: Configuration

#### [NEW] [config.py](file:///e:/Project/Real-Time%20Fraud%20Detection%20API/src/config.py)
- Path configurations (data, models directories)
- Feature lists & categorical/numeric splits
- Model hyperparameters
- API settings (host, port, CORS)

---

### Component 2: Data Preprocessing & Feature Engineering

#### [NEW] [preprocessing.py](file:///e:/Project/Real-Time%20Fraud%20Detection%20API/src/preprocessing.py)
- **FraudPreprocessor class**:
  - `fit_transform(df)` — Training mode: fit encoders lalu transform
  - `transform(data)` — Inference mode: transform saja (single transaction dict → feature array)
  - `save(path)` / `load(path)` — Serialize via joblib
- **Feature Engineering**:
  - `hour_of_day` = step % 24 (extract jam dari step)
  - `day_of_month` = step // 24 (extract hari)
  - `is_night` = 1 if hour ∈ [0-6] (transaksi malam hari)
  - `amount_log` = log1p(amount) — normalize skewed distribution
  - `balance_change_orig` = newbalanceOrig - oldbalanceOrg — perubahan saldo pengirim
  - `balance_change_dest` = newbalanceDest - oldbalanceDest — perubahan saldo penerima
  - `balance_orig_ratio` = amount / (oldbalanceOrg + 1) — rasio amount vs saldo
  - `balance_dest_ratio` = amount / (oldbalanceDest + 1)
  - `is_dest_merchant` = 1 if nameDest starts with 'M' — penerima merchant?
  - `orig_balance_zero` = 1 if oldbalanceOrg == 0 — saldo kosong?
  - `dest_balance_zero` = 1 if oldbalanceDest == 0
  - `amount_balance_diff` = amount - oldbalanceOrg — selisih amount vs saldo
  - `error_balance_orig` = newbalanceOrig + amount - oldbalanceOrg — error indikasi manipulasi
  - `error_balance_dest` = oldbalanceDest + amount - newbalanceDest
- **Encoding**: LabelEncoder untuk `type` column
- **Drop columns**: `nameOrig`, `nameDest`, `isFlaggedFraud` (leak/tidak berguna)

---

### Component 3: Model Training

#### [NEW] [train_model.py](file:///e:/Project/Real-Time%20Fraud%20Detection%20API/notebooks/train_model.py)
- Load CSV, basic EDA prints (shape, fraud ratio, type distribution)
- Apply `FraudPreprocessor.fit_transform()`
- **Stratified train/test split** (80/20, stratify on isFraud)
- Train **LightGBM** classifier:
  - `scale_pos_weight` = auto-computed dari class ratio
  - Hyperparameters: `learning_rate=0.05`, `n_estimators=1000`, `max_depth=8`, `num_leaves=128`, `subsample=0.8`, `colsample_bytree=0.8`, `min_child_samples=100`
  - Early stopping (patience=50) pada validation AUC
- **Evaluation**:
  - AUC-ROC (target > 0.99, dataset relatif "mudah")
  - Precision, Recall, F1-Score
  - Confusion Matrix
  - Classification Report
- **Save artifacts** ke `models/`:
  - `lgbm_fraud_model.pkl` — trained model
  - `preprocessor.pkl` — fitted FraudPreprocessor
  - `model_metadata.json` — training metrics, date, feature names

---

### Component 4: Model Inference

#### [NEW] [model.py](file:///e:/Project/Real-Time%20Fraud%20Detection%20API/src/model.py)
- **FraudDetector class** (singleton):
  - `load()` — Load model + preprocessor saat startup
  - `predict(transaction)` → `(is_fraud, probability, risk_level)`
  - `predict_batch(transactions)` → list of predictions
  - `get_info()` → model metadata
- **Risk Levels**:
  - `< 0.3` → **LOW** 🟢
  - `0.3 - 0.7` → **MEDIUM** 🟡
  - `> 0.7` → **HIGH** 🔴

---

### Component 5: Pydantic Schemas

#### [NEW] [schemas.py](file:///e:/Project/Real-Time%20Fraud%20Detection%20API/src/schemas.py)
- **TransactionRequest**:
  - `type` (str, enum: CASH_IN/CASH_OUT/DEBIT/PAYMENT/TRANSFER) — required
  - `amount` (float, > 0) — required
  - `oldbalanceOrg` (float, >= 0) — required
  - `newbalanceOrig` (float, >= 0) — required
  - `oldbalanceDest` (float, >= 0) — required
  - `newbalanceDest` (float, >= 0) — required
  - `nameOrig` (str, optional) — untuk extract features
  - `nameDest` (str, optional) — untuk detect merchant
  - `step` (int, optional, default=1)
- **PredictionResponse**:
  - `transaction_id`, `is_fraud`, `fraud_probability`, `risk_level`, `processing_time_ms`, `timestamp`
- **BatchRequest/Response**, **ModelInfoResponse**, **HealthResponse**

---

### Component 6: FastAPI Application

#### [NEW] [main.py](file:///e:/Project/Real-Time%20Fraud%20Detection%20API/app/main.py)
- Lifespan: load model on startup
- CORS middleware
- Mount static files
- Root → redirect ke dashboard

#### [NEW] [predict.py](file:///e:/Project/Real-Time%20Fraud%20Detection%20API/app/routes/predict.py)
- `POST /api/predict` — Single prediction
- `POST /api/predict/batch` — Batch prediction (max 100)
- `GET /api/model/info` — Model metadata
- `GET /api/health` — Health check

---

### Component 7: Interactive Dashboard

#### [NEW] [index.html](file:///e:/Project/Real-Time%20Fraud%20Detection%20API/static/index.html)
- **Dark theme glassmorphism** dashboard
- Sections:
  - **🔴 Live API Status** indicator
  - **📊 Stats Cards**: Total predictions, fraud detected, avg latency, model AUC
  - **📝 Transaction Form**: Input sesuai PaySim fields
    - Quick-fill buttons: "🔴 Sample Fraud" / "🟢 Sample Legitimate"
    - Dropdown type (CASH_IN, CASH_OUT, TRANSFER, PAYMENT, DEBIT)
  - **📈 Result Panel**: Animated gauge, color-coded verdict, risk badge
  - **📁 Batch Upload**: CSV drag-and-drop
  - **📖 API Docs**: Endpoint reference
- Design: dark `#0a0a1a`, gradient purple→cyan, Inter font, micro-animations

---

### Component 8: DevOps

#### [NEW] [requirements.txt](file:///e:/Project/Real-Time%20Fraud%20Detection%20API/requirements.txt)
```
fastapi>=0.115.0
uvicorn[standard]>=0.30.0
lightgbm>=4.5.0
scikit-learn>=1.5.0
pandas>=2.2.0
numpy>=1.26.0
joblib>=1.4.0
pydantic>=2.9.0
python-multipart>=0.0.9
```

#### [NEW] [Dockerfile](file:///e:/Project/Real-Time%20Fraud%20Detection%20API/Dockerfile) + [docker-compose.yml](file:///e:/Project/Real-Time%20Fraud%20Detection%20API/docker-compose.yml)

#### [NEW] [README.md](file:///e:/Project/Real-Time%20Fraud%20Detection%20API/README.md)

---

## Tech Stack

| Component | Technology |
|-----------|-----------|
| **ML Model** | LightGBM |
| **API** | FastAPI + Uvicorn |
| **Data** | Pandas, NumPy, Scikit-learn |
| **Serialization** | Joblib |
| **Frontend** | Vanilla HTML/CSS/JS |
| **Validation** | Pydantic v2 |
| **Container** | Docker |

## Architecture

```mermaid
graph LR
    A["Client / Dashboard"] -->|"POST /api/predict"| B["FastAPI"]
    B --> C["Pydantic Validation"]
    C --> D["FraudPreprocessor"]
    D --> E["LightGBM Model"]
    E --> F["Risk Classification"]
    F -->|JSON Response| A

    G["train_model.py"] --> H["PaySim CSV"]
    H --> I["Feature Engineering"]
    I --> J["LightGBM Training"]
    J --> K["Model Artifacts"]
    K -.->|loaded at startup| E
```

## Verification Plan

### Automated
1. Training script → AUC > 0.99
2. API endpoints test via curl
3. Response time < 50ms single prediction

### Manual
- Dashboard testing di browser
- Sample fraud/legitimate predictions
- Batch CSV upload
