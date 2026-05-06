# 🛡️ Real-Time Fraud Detection API

API Deteksi Fraud Real-Time yang dibangun dengan **FastAPI** dan **LightGBM**. Project ini dirancang untuk mendeteksi transaksi mencurigakan pada sistem pembayaran mobile money (berdasarkan dataset PaySim).

## 🚀 Fitur Utama
- **Inference Real-Time**: Deteksi fraud dalam hitungan milidetik.
- **Batch Processing**: Kirim hingga 100 transaksi sekaligus via CSV atau JSON.
- **Dashboard Interaktif**: Interface modern untuk simulasi transaksi dan visualisasi risiko.
- **Model Machine Learning**: Menggunakan LightGBM yang dioptimalkan untuk dataset tidak seimbang.
- **Docker Ready**: Mudah di-deploy menggunakan Docker dan Docker Compose.

---

## 🛠️ Tech Stack
- **Backend**: FastAPI (Python 3.11+)
- **ML Engine**: LightGBM, Scikit-learn, Pandas, Numpy
- **API Documentation**: Swagger UI / ReDoc (built-in FastAPI)
- **Containerization**: Docker, Docker Compose
- **Styling**: Vanilla CSS (Modern glassmorphism design)

---

## 📂 Struktur Project
```text
.
├── app/                  # Kode aplikasi FastAPI
│   ├── routes/           # Endpoint API (predict, health, info)
│   └── main.py           # Entry point aplikasi
├── src/                  # Core logic & ML pipeline
│   ├── config.py         # Konfigurasi global & hyperparameter
│   ├── model.py          # Wrapper inference model (Singleton)
│   ├── preprocessing.py  # Feature engineering & encoding
│   └── schemas.py        # Pydantic models (Request/Response)
├── models/               # Artifact model (.pkl) & metadata
├── notebooks/            # Script training & EDA
├── static/               # Frontend (HTML/JS/CSS)
├── Dockerfile            # Konfigurasi Docker image
├── docker-compose.yml    # Konfigurasi Docker services
└── requirements.txt      # Python dependencies
```

---

## 🚦 Instalasi & Menjalankan Project

### 1. Persiapan Environment (Local)
Pastikan kamu menggunakan Python 3.11+ dan install library yang dibutuhkan:
```bash
python -m venv .venv
source .venv/bin/activate  # Linux/Mac
.venv\Scripts\activate     # Windows

pip install -r requirements.txt
```

### 2. Training Model
Jika file di folder `models/` belum ada, kamu perlu melatih model terlebih dahulu menggunakan script yang disediakan:
```bash
python -m notebooks.train_model
```
*Script ini akan memproses dataset, melatih LightGBM, dan menyimpan artifact ke folder `models/`.*

### 3. Menjalankan API
Jalankan server uvicorn melalui script `main.py`:
```bash
python -m app.main
```
Aplikasi akan berjalan di: **[http://127.0.0.1:8000](http://127.0.0.1:8000)**

### 4. Menjalankan dengan Docker
Kamu juga bisa menjalankan seluruh stack menggunakan Docker:
```bash
docker-compose up --build
```

---

## 📖 Dokumentasi API
Setelah server berjalan, kamu bisa mengakses dokumentasi interaktif di:
- **Swagger UI**: `http://127.0.0.1:8000/docs`
- **ReDoc**: `http://127.0.0.1:8000/redoc`

### Endpoint Utama:
- `POST /api/predict`: Prediksi tunggal (JSON).
- `POST /api/predict/batch`: Prediksi batch (JSON/CSV).
- `GET /api/health`: Cek status API dan model.
- `GET /api/model/info`: Informasi metadata model & AUC.

---

## 🧪 Testing Manual
Gunakan dashboard yang terbuka di halaman utama (`/`) untuk mencoba:
1. Klik tombol **Sample Fraud** atau **Sample Legit** untuk mengisi data otomatis.
2. Klik **Analyze Transaction**.
3. Gunakan fitur **Batch Upload** dengan file CSV yang memiliki header: `type, amount, oldbalanceOrg, newbalanceOrig, oldbalanceDest, newbalanceDest, step`.

---

## 📝 Catatan Penting
- **Windows User**: Jika terminal kamu tidak mendukung emoji, log aplikasi sudah disesuaikan menggunakan prefix `[OK]`, `[INFO]`, dsb.
- **Feature Names**: Model dilatih dengan fitur-fitur tertentu. Pastikan input JSON sesuai dengan schema yang ada di Swagger UI.
