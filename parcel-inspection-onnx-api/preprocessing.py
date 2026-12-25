import numpy as np
from PIL import Image


def preprocess(img: Image.Image) -> np.ndarray:
    img = img.convert("RGB").resize((64, 64), Image.Resampling.BILINEAR)
    a = np.asarray(img, dtype=np.float32) / 255.0
    a = (a - 0.5) / 0.5
    return a.transpose(2, 0, 1)[np.newaxis].astype(np.float32)
