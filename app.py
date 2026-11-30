
from fastapi import FastAPI, UploadFile, File, HTTPException
from PIL import Image, UnidentifiedImageError
from io import BytesIO
from functools import lru_cache
from model import VisionModel
import time

app = FastAPI(title="VisionServe API")

@lru_cache(maxsize=1)
def get_model():
    return VisionModel()

@app.get("/health")
def health():
    return {"status": "online"}

@app.post("/predict")
def predict(file: UploadFile = File(...)):
    try:
        image = Image.open(
            BytesIO(file.file.read())
        ).convert("RGB")
    except (UnidentifiedImageError, OSError):
        raise HTTPException(
            status_code=400,
            detail="Invalid image"
        )

    model = get_model()

    start = time.perf_counter()
    predictions = model.predict(image)
    latency = time.perf_counter() - start

    return {
        "filename": file.filename,
        "predictions": predictions,
        "latency_ms": round(latency * 1000, 2)
    }
