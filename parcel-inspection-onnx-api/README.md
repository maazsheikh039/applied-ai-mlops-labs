# Conveyor Parcel Inspection & ONNX API Pipeline

## Objectives
Build a terminal-only computer vision pipeline for conveyor inspection: deterministic synthetic data generation, PSNR-benchmarked denoising, HSV/Otsu morphological segmentation, contour shape/colour classification, ORB + RANSAC homography label rectification, MOG2 centroid line-crossing tracking, PyTorch CNN training, custom NumPy NMS vs. Faster R-CNN parity, and ONNX Runtime serving inside a non-root Docker container.

## Tools Used
- **Vision & Geometry:** OpenCV (`opencv-python-headless`), NumPy, scikit-image, Pillow
- **Deep Learning & Serving:** PyTorch (`cpu`), torchvision, ONNX, ONNX Runtime, FastAPI, Uvicorn, Docker, `requests`, `jq`

## Key Skills Demonstrated
- Quantitative denoising comparison (PSNR) and hue wrap-around-safe colour voting
- Rotation-invariant homography estimation and inverse-warp label rectification
- Multi-object centroid tracking with warm-up handling and line-crossing state
- Greedy NumPy NMS parity verification against `torchvision.ops.batched_nms`
- Training/serving preprocessing parity, ONNX numerical verification, and containerised HTTP evaluation

## Troubleshooting Log
- Fixed corrupted OCR/syntax artifacts across dataset generation, segmentation, contour IoU union math, homography/rotation tests, centroid tracking, CNN training, ONNX export, FastAPI/Dockerfile definitions, and `validate.py`.
- Used `opencv-python-headless` and CPU PyTorch wheels to match headless Linux server constraints.
