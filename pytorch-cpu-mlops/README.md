# PyTorch CPU Deep Learning, ONNX Export & Inference API

## Objectives
- Verify PyTorch autograd against analytic gradients and implement manual gradient descent.
- Build a reproducible Fashion-MNIST data pipeline with train-split normalization and a reusable training engine.
- Diagnose gradient flow and repair five common training bugs, then benchmark regularization and early stopping.
- Compare `MLP` against `SmallCNN` (`BatchNorm`, cosine LR, confusion analysis), train an `LSTMForecaster` with gradient clipping, and export to TorchScript/ONNX Runtime behind FastAPI.

## Tools Used
- Python 3.12, NumPy 1.26.4, PyTorch 2.3.1+cpu, torchvision 0.18.1+cpu, ONNX 1.16.1, ONNX Runtime 1.18.1, Matplotlib 3.8.4, FastAPI 0.110.3, Pydantic 2.7.1, Uvicorn 0.29.0

## Key Skills Demonstrated
- Gradient verification, vanishing-gradient diagnostics, and deterministic evaluation fixes
- Overfitting control (`AdamW`, dropout, early stopping) and inductive-bias comparisons
- Framework-neutral ONNX export, parity/latency benchmarking, and REST serving

## Troubleshooting Log
- Fixed PDF OCR/syntax defects in `autograd_check.py`, `data.py`, `engine.py`, `models.py`, `fixed_train.py`, `train_cnn.py`, `forecast_lstm.py`, and `export.py`.
