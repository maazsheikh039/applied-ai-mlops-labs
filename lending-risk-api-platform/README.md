# Multi-Task AI & Containerized Risk Scoring Platform

## Objectives
- Benchmark classical route planning (BFS, UCS, A* with Manhattan heuristic) on a warehouse grid.
- Build a leakage-safe credit-risk pipeline with feature engineering, overfitting diagnostics, cross-validated model selection, and cost-optimal thresholding.
- Train and evaluate a TF-IDF support-ticket router and an unsupervised customer-segmentation pipeline (k-means, silhouette selection, PCA).
- Audit group fairness (disparate impact, TPR gap), inspect permutation feature importance, publish a model card, and serve the approved model inside a non-root, health-checked Dockerized FastAPI service.

## Tools Used
- Python 3.12, NumPy, SciPy, Pandas, scikit-learn, joblib
- FastAPI, Uvicorn, Pydantic
- Docker Engine, `jq`, `curl`, `ss`, Bash

## Key Skills Demonstrated
- Classical search and admissibility/optimality trade-offs
- Leakage-safe preprocessing (`ColumnTransformer`, out-of-fold cost thresholding)
- Applied NLP vectorization, error analysis, and unsupervised clustering/scaling checks
- Fairness auditing, model cards, and reproducible container deployment with runtime version gates

## Troubleshooting Log
- Fixed OCR-corrupted `astar` path-relaxation comparisons, argument order, and grid neighbor arithmetic.
- Restored missing `=` assignments, `clf__*` grid-search parameter keys, and scikit-learn `coef_` / `__version__` attributes.
- Resolved `ModuleNotFoundError: No module named 'features'` during unpickling by bundling `features.py` alongside `loan_model_fair.joblib` inside the container image.
- Corrected malformed Docker/curl flags, Pydantic batch/single scoring calls, and shell assertions in `validate.sh`.
