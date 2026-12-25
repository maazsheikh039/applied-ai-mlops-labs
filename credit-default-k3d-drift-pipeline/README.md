# Credit Default Inference & MLOps Pipeline

## Objectives
Build, version, track, package, serve, deploy, and monitor a loan-default probability API end-to-end: DVC dataset versioning, MLflow experiment tracking and alias-based registry promotion, `joblib` + ONNX export with parity verification, FastAPI serving with Prometheus metrics, non-root Docker + Compose, `k3d` rolling updates/rollbacks, and Evidently drift detection.

## Tools Used
- **Data & Lineage:** Git, DVC (`localremote`), YAML, pandas, NumPy
- **Experimentation & Artifacts:** MLflow (`sqlite` backend, proxied artifacts, REST API), scikit-learn, XGBoost (`xgboost-cpu`), `joblib`, `skl2onnx`, `onnx`, `onnxruntime`
- **Serving & Testing:** FastAPI, Uvicorn, Pydantic, `prometheus-client`, `pytest`, `httpx`
- **Containers & Orchestration:** Docker, Docker Compose, Prometheus, `k3d` (`k3s`), `kubectl`, Traefik Ingress
- **Monitoring:** Evidently (`DataDriftPreset`), `jq`, `curl`

## Key Skills Demonstrated
- Reproducible dataset lineage linking DVC MD5 digests to MLflow runs and exported model metadata
- Registry alias promotion (`@champion`) and decoupled serving artifacts (`model.joblib`, `metadata.json`)
- Framework-portability checks (ONNX `opset=17` numerical parity and batch latency comparison)
- Input validation (HTTP 422), lifespan model loading, health probes, and Prometheus counters/histograms
- Hardened non-root containers, zero-downtime `RollingUpdate` (`maxUnavailable: 0`), ConfigMap restarts, `ImagePullBackOff` diagnosis, and rollback
- Automated batch drift gating with exit codes and covariate-vs-concept-drift analysis

## Troubleshooting Log
- Fixed corrupted shell/Python snippets across data generation, MLflow logging, ONNX conversion, FastAPI/Pytest definitions, Compose YAML, and Kubernetes manifests.
- Corrected `k3d` install/flag syntax, `kubectl` rollout/field-selector commands, and `curl` retry flags for reliable terminal execution.
- Pinned `xgboost-cpu` and matching serving dependencies to avoid CUDA bloat and unpickling mismatches.
