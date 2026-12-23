# PyTorch CPU Deep Learning & ONNX Runtime Service

## Objectives
- Implement tensor operations, autograd gradient accumulation checks, and manual gradient descent from scratch.
- Build a leakage-free Fashion-MNIST pipeline and benchmark an MLP baseline against a BatchNorm + Dropout CNN.
- Diagnose training failures (`Softmax` + `CrossEntropyLoss`, LR divergence, missing `zero_grad`, missing `eval()`/`no_grad()`), run regularization/scheduler/early-stopping ablations, and train a gradient-clipped LSTM forecaster.
- Export the CNN to ONNX, verify numerical parity and 50/50 PyTorch/API agreement, and serve it in a PyTorch-free Dockerized FastAPI container.

## Tools Used
- Python 3.12, PyTorch 2.3.1+cpu, torchvision 0.18.1+cpu, NumPy 1.26.4, scikit-learn 1.5.1
- ONNX 1.16.1, ONNX Runtime 1.18.1, FastAPI, Pydantic, Uvicorn, Docker

## Key Skills Demonstrated
- CPU-efficient training loops, checkpointing, and error analysis (confusion matrices)
- Overfitting gap measurement (`clean_train_acc - val_acc`) and time-series forecasting vs. naive baselines
- Training/serving skew guards and containerised ONNX Runtime inference

## Troubleshooting Log
- Fixed `evaluate()` tuple unpacking in `experiments.py` before computing generalization gaps.
- Corrected OCR-damaged operators (`!=`), Dockerfile `COPY` syntax, and `validate.sh` assertions.
