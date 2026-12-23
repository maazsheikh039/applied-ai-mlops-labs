# Fraud Detection & Drift-Monitored MLOps Service

## Objectives
- Build a leakage-safe imbalanced-learning pipeline with class weighting, CV-scoped SMOTE, and out-of-fold business-cost thresholding.
- Benchmark bagging, boosting, and stacking ensembles; tune XGBoost with Optuna TPE + pruning; register and alias the champion model in MLflow.
- Provide TreeSHAP additivity explanations, isotonic calibration, Dockerized FastAPI serving with parity checks, and PSI/KS drift-triggered retrain decisions.

## Tools Used
- Python 3.12, NumPy 1.26.4, pandas 2.2.2, SciPy 1.13.1, scikit-learn 1.5.1, imbalanced-learn 0.12.3, XGBoost 2.1.1 (CPU), Optuna 3.6.1, MLflow 2.15.1, FastAPI, Docker

## Key Skills Demonstrated
- Out-of-fold cost minimization (`COST_FN=200`, `COST_FP=5`) and resampling-leakage verification
- MLflow model registry aliases (`@champion`), TreeSHAP aggregation, and probability calibration
- Containerized parity testing (`max |local - api|`) and PSI/KS monitoring gates

## Troubleshooting Log
- Fixed PDF OCR/syntax defects in `env.sh`, `start_mlflow.sh`, `ColumnTransformer` feature-name splitting (`__`), `libgomp1`, and `Dockerfile` `COPY` targets.
