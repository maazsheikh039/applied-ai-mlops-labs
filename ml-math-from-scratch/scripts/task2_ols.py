"""Task 2: OLS via the normal equation, residual orthogonality, collinearity."""
import json
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from mlmath.linreg import (
    add_bias, fit_lstsq, fit_normal_equation, mse, predict, r2_score, train_test_split_idx
)

FEATURES = ["size_m2", "rooms", "age_years", "distance_km"]
df = pd.read_csv("data/housing_clean.csv")
X = df[FEATURES].to_numpy(float)
y = df["price_k"].to_numpy(float)
tr, te = train_test_split_idx(len(y), 0.2, seed=7)
Xtr, Xte, ytr, yte = X[tr], X[te], y[tr], y[te]
Xb_tr, Xb_te = add_bias(Xtr), add_bias(Xte)

w_ne = fit_normal_equation(Xb_tr, ytr)
w_ls = fit_lstsq(Xb_tr, ytr)
sk = LinearRegression().fit(Xtr, ytr)
w_sk = np.r_[sk.intercept_, sk.coef_]

max_diff = float(np.max(np.abs(w_ne - w_sk)))
r = ytr - predict(Xb_tr, w_ne)
orth = float(np.linalg.norm(Xb_tr.T @ r) / np.linalg.norm(Xb_tr.T @ ytr))
yhat = predict(Xb_te, w_ne)
test_mse = mse(yte, yhat)

Xb_col = add_bias(np.column_stack([Xtr, 2.0 * Xtr[:, 0]]))
rank = int(np.linalg.matrix_rank(Xb_col))
w_min = fit_lstsq(Xb_col, ytr)
size_sum = float(w_min[1] + 2.0 * w_min[5])

print(f"max_diff={max_diff:.2e}, orth={orth:.2e}, test_rmse={np.sqrt(test_mse):.2f}, r2={r2_score(yte, yhat):.4f}")
with open("outputs/task2_ols.json", "w") as f:
    json.dump({
        "coef_normal_eq": w_ne.tolist(),
        "max_diff_sklearn": max_diff,
        "residual_orthogonality": orth,
        "test_rmse": float(np.sqrt(test_mse)),
        "test_r2": r2_score(yte, yhat),
        "collinear_rank": rank,
        "collinear_size_sum": size_sum,
    }, f, indent=2)
