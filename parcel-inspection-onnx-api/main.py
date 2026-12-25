import io
import json
import time
import numpy as np
import onnxruntime as ort
from fastapi import FastAPI, File, HTTPException, UploadFile
from PIL import Image, UnidentifiedImageError
from preprocessing import preprocess

with open("/srv/model/classes.json", encoding="utf-8") as fh:
    CLASSES = json.load(fh)

SESSION = ort.InferenceSession("/srv/model/shape_cnn.onnx", providers=["CPUExecutionProvider"])
INPUT_NAME = SESSION.get_inputs()[0].name

app = FastAPI(title="ParcelVision shape classifier", version="1.0")


def softmax(z):
    e = np.exp(z - z.max())
    return e / e.sum()


@app.get("/health")
def health():
    return {"status": "ok", "model": "shape_cnn.onnx", "classes": CLASSES}


@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    payload = await file.read()
    try:
        img = Image.open(io.BytesIO(payload))
        img.load()
    except (UnidentifiedImageError, OSError):
        raise HTTPException(status_code=400, detail="uploaded file is not a valid image")

    t0 = time.perf_counter()
    probs = softmax(SESSION.run(None, {INPUT_NAME: preprocess(img)})[0][0])
    k = int(probs.argmax())
    return {
        "filename": file.filename,
        "class": CLASSES[k],
        "confidence": round(float(probs[k]), 4),
        "probabilities": {c: round(float(p), 4) for c, p in zip(CLASSES, probs)},
        "latency_ms": round((time.perf_counter() - t0) * 1000, 3),
    }
