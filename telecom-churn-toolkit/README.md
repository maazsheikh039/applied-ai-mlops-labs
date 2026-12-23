# Telecom Churn Prediction Toolkit (`mlkit`)

## Objectives
- Build a reproducible Python ML toolkit with an editable local package, pinned requirements, and a lock file.
- Implement vectorized NumPy helpers, safe CSV loading, pure data-cleaning functions, headless matplotlib charts, and leakage-safe scikit-learn pipelines.
- Tune models with 5-fold stratified grid search, choose an out-of-fold threshold for `recall >= 0.75`, persist versioned metadata, and serve batch + REST predictions.

## Tools Used
- Python 3.12, NumPy, SciPy, Pandas, scikit-learn, Matplotlib, joblib, pytest
- FastAPI, Pydantic, Uvicorn, `curl`, `jq`, Bash

## Key Skills Demonstrated
- TDD numerical helpers and overflow-safe math (`sigmoid`, `log_loss`, `standardize`)
- Silent-NA and schema-drift prevention across training, CLI batch scoring, and FastAPI (`422` vs `400`)
- Recall-driven operating-point selection without test-set leakage

## Troubleshooting Log
- Fixed `rng.choice` probability-length mismatch in `scripts/generate_data.py` and restored missing `=` / `()` typos in `mlkit/clean.py` and `mlkit/train.py`.
- Corrected `clf__*` grid-search keys, `precision_recall_curve` unpacking, and `jq -e` filters in `mlkit/tune.py`.
- Fixed `uvicorn` startup flags, `validate.sh` conditional server startup, and `curl`/`jq` syntax.
