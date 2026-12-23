# Customer Churn Prediction & Drift-Monitored Service

## Objectives
- Audit raw customer records for duplicates, missing values, and post-outcome target leakage (`retention_call_made`).
- Build a leakage-safe `ColumnTransformer` pipeline and compare five models under 5-fold stratified CV.
- Tune `HistGradientBoostingClassifier`, optimize an out-of-fold cost threshold, and package metadata, subgroup slices, and a model card.
- Serve predictions through a schema-validated FastAPI app in a non-root Docker container with parity checks and PSI drift gating.

## Tools Used
- Python 3.12, NumPy 1.26.4, pandas 2.2.2, SciPy 1.13.0, scikit-learn 1.4.2, joblib 1.4.2, FastAPI 0.110.3, Pydantic 2.7.1, Docker

## Key Skills Demonstrated
- Leakage screening and fixed preprocessing pipelines (`Pipeline` + `ColumnTransformer`)
- Cost-sensitive out-of-fold thresholding (`COST_FN=500`, `COST_CONTACT=50`) and `senior_citizen` fairness slices
- Strict API boundary validation (`Literal`), non-root container parity testing, and PSI drift monitoring

## Troubleshooting Log
- Repaired PDF OCR/syntax errors in `src/features.py`, `src/tune.py`, `src/train_final.py`, `serve/app.py`, `src/monitor.py`, `.dockerignore`, and `Dockerfile`.
