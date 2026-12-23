# Classical ML Mathematics & Python Implementation (`mlmath`)

## Objectives
- Implement linear algebra conditioning diagnostics, normal-equation and SVD least squares, gradient descent with finite-difference checks, and Hessian stability bounds from scratch.
- Implement numerically stable logistic regression, rank/trapezoid ROC-AUC, ridge regression with k-fold cross-validation, and PCA via SVD and eigendecomposition.
- Verify every component numerically against `scikit-learn`, persist a leakage-safe churn `Pipeline` with CLI validation, and protect it with a `pytest` suite.

## Tools Used
- Python 3.12, NumPy 1.26.4, SciPy 1.13.1, pandas 2.2.2, scikit-learn 1.5.1, matplotlib 3.8.4, joblib 1.4.2, pytest 8.2.2

## Key Skills Demonstrated
- Numerical linear algebra (`np.linalg.solve`, `lstsq`, `svd`, `eigh`) and condition-number diagnostics
- Exact `L2` to `C = 1 / (n * l2)` equivalence and threshold selection under recall constraints
- Leakage-safe `Pipeline` + `GridSearchCV` persistence, CLI input contracts, and unit testing

## Troubleshooting Log
- Fixed `PCA.fit()` SVD unpacking (`_, S, Vt`) and scikit-learn-compatible `components_` / `explained_variance_ratio_` attributes.
- Repaired PDF OCR/syntax defects across `mlmath`, `scripts`, and `tests/test_mlmath.py` before running `pytest`.
