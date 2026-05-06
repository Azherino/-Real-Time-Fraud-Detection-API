from contextlib import asynccontextmanager
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import RedirectResponse

from src.config import (
    API_TITLE, API_VERSION, CORS_ORIGINS, STATIC_DIR
)
from src.model import detector
from app.routes.predict import router


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Startup
    print("[START] Starting Fraud Detection API...")
    try:
        detector.load()
        print("[OK] Model ready")
        print(f"[INFO] Checking static directory: {STATIC_DIR} (Exists: {STATIC_DIR.exists()})")
    except FileNotFoundError as e:
        print(f"[WARN] {e}")
        print("   Run: python notebooks/train_model.py")
    yield
    # Shutdown
    print("[STOP] Shutting down API")


app = FastAPI(
    title=API_TITLE,
    version=API_VERSION,
    description="Production-grade real-time fraud detection for mobile money transactions.",
    lifespan=lifespan,
)

# ── Middleware ────────────────────────────────────────────────
app.add_middleware(
    CORSMiddleware,
    allow_origins=CORS_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── Routes ────────────────────────────────────────────────────
app.include_router(router, prefix="/api", tags=["Prediction"])

# ── Static Files ──────────────────────────────────────────────
if STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


@app.get("/", include_in_schema=False)
async def root():
    return RedirectResponse(url="/static/index.html")


if __name__ == "__main__":
    import uvicorn
    from src.config import API_HOST, API_PORT
    uvicorn.run(app, host=API_HOST, port=API_PORT)