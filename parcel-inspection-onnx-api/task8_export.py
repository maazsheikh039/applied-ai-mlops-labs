#!/usr/bin/env python3
import glob
import json
import time
import numpy as np
import onnx
import onnxruntime as ort
import torch
from PIL import Image
from model import ShapeCNN


def load(path):
    a = (
        np.asarray(
            Image.open(path).convert("RGB").resize((64, 64), Image.Resampling.BILINEAR),
            dtype=np.float32,
        )
        / 255.0
    )
    return ((a - 0.5) / 0.5).transpose(2, 0, 1)


def bench(fn, n=200):
    for _ in range(10):
        fn()
    t0 = time.perf_counter()
    for _ in range(n):
        fn()
    return (time.perf_counter() - t0) / n * 1000


def main():
    torch.set_num_threads(2)
    with open("models/classes.json", encoding="utf-8") as fh:
        classes = json.load(fh)

    model = ShapeCNN(len(classes))
    model.load_state_dict(torch.load("models/shape_cnn.pt", map_location="cpu"))
    model.eval()

    torch.onnx.export(
        model,
        torch.randn(1, 3, 64, 64),
        "models/shape_cnn.onnx",
        input_names=["input"],
        output_names=["logits"],
        dynamic_axes={"input": {0: "batch"}, "logits": {0: "batch"}},
        opset_version=17,
    )
    onnx.checker.check_model(onnx.load("models/shape_cnn.onnx"))
    print("ONNX model exported and checked: models/shape_cnn.onnx")

    files = sorted(glob.glob("data/cls/val/*/*.png"))[::7]
    batch = np.stack([load(f) for f in files]).astype(np.float32)

    sess = ort.InferenceSession("models/shape_cnn.onnx", providers=["CPUExecutionProvider"])
    with torch.no_grad():
        ref = model(torch.from_numpy(batch)).numpy()
    onx = sess.run(["logits"], {"input": batch})[0]

    max_diff = float(np.abs(ref - onx).max())
    agree = float((ref.argmax(1) == onx.argmax(1)).mean())
    print(f"parity on {len(files)} images: max|diff|={max_diff:.2e} argmax agreement={agree:.3f}")

    x1 = batch[:1]
    with torch.no_grad():
        t_torch = bench(lambda: model(torch.from_numpy(x1)))
    t_ort = bench(lambda: sess.run(None, {"input": x1}))
    print(f"latency batch=1: torch={t_torch:.3f} ms onnxruntime={t_ort:.3f} ms")

    with open("out/task8_metrics.json", "w", encoding="utf-8") as fh:
        json.dump(
            {
                "max_abs_diff": max_diff,
                "argmax_agreement": agree,
                "torch_ms": round(t_torch, 3),
                "ort_ms": round(t_ort, 3),
            },
            fh,
            indent=2,
        )


if __name__ == "__main__":
    main()
