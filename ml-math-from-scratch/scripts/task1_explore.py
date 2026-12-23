"""Task 1: inspect, clean and analyse the housing design matrix."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from mlmath.prep import Standardizer, impute_median

FEATURES = ["size_m2", "rooms", "age_years", "distance_km"]
TARGET = "price_k"
Path("outputs").mkdir(exist_ok=True)

df = pd.read_csv("data/housing.csv")
Xb_dirty = np.column_stack([np.ones(len(df)), df[FEATURES].to_numpy(float)])
print("X^T X contains NaN (dirty data):", bool(np.isnan(Xb_dirty.T @ Xb_dirty).any()))

clean, medians = impute_median(df, FEATURES)
clean.to_csv("data/housing_clean.csv", index=False)

X = clean[FEATURES].to_numpy(float)
Xb_raw = np.column_stack([np.ones(len(X)), X])
Xb_std = np.column_stack([np.ones(len(X)), Standardizer().fit_transform(X)])

rank = int(np.linalg.matrix_rank(Xb_raw))
cond_raw = float(np.linalg.cond(Xb_raw))
cond_std = float(np.linalg.cond(Xb_std))
XtX = Xb_std.T @ Xb_std
eig = np.linalg.eigvalsh(XtX)

print(f"rank={rank}, cond_raw={cond_raw:.1f}, cond_std={cond_std:.3f}, min_eig={eig.min():.1f}")
with open("outputs/task1.json", "w") as f:
    json.dump({
        "rank": rank,
        "cond_raw": cond_raw,
        "cond_std": cond_std,
        "min_eig_std": float(eig.min()),
        "medians": medians,
    }, f, indent=2)
