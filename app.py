
from fastapi import FastAPI, UploadFile, File, HTTPException, Response
from PIL import Image, UnidentifiedImageError
from io import BytesIO
from functools import lru_cache
from model import VisionModel
from prometheus_client import (
    Counter, Histogram, generate_latest,
    CONTENT_TYPE_LATEST, CollectorRegistry
)
import time

app = FastAPI(title="VisionServe API")

# Monitoring metrics
registry = CollectorRegistry()

REQUESTS = Counter(
    "visionserve_requests_total",
    "Total prediction requests",
    registry=registry
)

ERRORS = Counter(
    "visionserve_errors_total",
    "Total failed prediction requests",
    registry=registry
)

LATENCY = Histogram(
    "visionserve_inference_seconds",
    "Model inference duration",
    registry=registry
)

@lru_cache(maxsize=1)
def get_model():
    return VisionModel()

@app.get("/health")
def health():
    return {"status": "online"}

@app.get("/metrics")
def metrics():
    return Response(
        content=generate_latest(registry),
        media_type=CONTENT_TYPE_LATEST
    )

@app.post("/predict")
def predict(file: UploadFile = File(...)):
    REQUESTS.inc()

    try:
        image = Image.open(
            BytesIO(file.file.read())
        ).convert("RGB")
    except (UnidentifiedImageError, OSError):
        ERRORS.inc()
        raise HTTPException(
            status_code=400,
            detail="Invalid image"
        )

    try:
        model = get_model()

        start = time.perf_counter()
        predictions = model.predict(image)
        latency = time.perf_counter() - start

        LATENCY.observe(latency)

        return {
            "filename": file.filename,
            "predictions": predictions,
            "latency_ms": round(latency * 1000, 2)
        }

    except Exception:
        ERRORS.inc()
        raise HTTPException(
            status_code=500,
            detail="Inference failed"
        )
