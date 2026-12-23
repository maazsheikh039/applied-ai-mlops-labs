#!/usr/bin/env python3
"""Task 8: score an incoming batch and check data/prediction drift with PSI."""
import json
import sys
import joblib
import numpy as np
import pandas as pd
from features import ALL_FEATURES, CATEGORICAL_FEATURES

PSI_MODERATE = 0.10
PSI_MAJOR = 0.20
PRED_SHIFT_LIMIT = 0.05
BATCH = "data/incoming/batch_2024_07.csv"


def psi_categorical(ref, cur):
    ref_s = pd.Series(ref).astype(object).where(pd.Series(ref).notna(), "_missing_").astype(str)
    cur_s = pd.Series(cur).astype(object).where(pd.Series(cur).notna(), "_missing_").astype(str)
    cats = sorted(set(ref_s) | set(cur_s))
    r = np.clip(ref_s.value_counts(normalize=True).reindex(cats, fill_value=0).to_numpy(), 1e-6, None)
    c = np.clip(cur_s.value_counts(normalize=True).reindex(cats, fill_value=0).to_numpy(), 1e-6, None)
    return float(np.sum((c - r) * np.log(c / r)))


def psi_numeric(ref, cur, bins=10):
    ref_a = np.asarray(ref, dtype=float)
    cur_a = np.asarray(cur, dtype=float)
    ref_a = ref_a[~np.isnan(ref_a)]
    cur_a = cur_a[~np.isnan(cur_a)]
    edges = np.unique(np.quantile(ref_a, np.linspace(0, 1, bins + 1)))
    edges[0], edges[-1] = -np.inf, np.inf
    r = np.clip(np.histogram(ref_a, bins=edges)[0] / len(ref_a), 1e-6, None)
    c = np.clip(np.histogram(cur_a, bins=edges)[0] / len(cur_a), 1e-6, None)
    return float(np.sum((c - r) * np.log(c / r)))


def feature_psi(ref, cur):
    if ref.name in CATEGORICAL_FEATURES or ref.dropna().nunique() <= 10:
        return psi_categorical(ref, cur), "categorical"
    return psi_numeric(ref, cur), "binned"


def main():
    meta = json.load(open("models/metadata.json"))
    model = joblib.load("models/churn_model.joblib")
    ref = pd.read_csv("data/processed/train.csv")
    batch = pd.read_csv(BATCH)

    missing = set(ALL_FEATURES) - set(batch.columns)
    if missing:
        sys.exit(f"schema check failed, batch is missing columns: {sorted(missing)}")

    features = {}
    for col in ALL_FEATURES:
        psi, method = feature_psi(ref[col], batch[col])
        status = "MAJOR" if psi >= PSI_MAJOR else "MODERATE" if psi >= PSI_MODERATE else "OK"
        features[col] = {"psi": round(psi, 4), "method": method, "status": status}
        print(f"  {col:18s} psi={psi:6.3f} ({method:11s}) {status}")

    proba = model.predict_proba(batch[ALL_FEATURES])[:, 1]
    thr = float(meta["decision_threshold"])
    ref_mean = float(meta["reference_stats"]["mean_predicted_proba_test"])
    batch_mean = float(proba.mean())
    contact_rate = float((proba >= thr).mean())

    scored = batch[["customer_id"]].copy()
    scored["churn_probability"] = proba.round(4)
    scored["contact_customer"] = proba >= thr
    scored.to_csv("data/incoming/batch_2024_07_scored.csv", index=False)

    major = [c for c, v in features.items() if v["status"] == "MAJOR"]
    retrain = bool(major) or abs(batch_mean - ref_mean) > PRED_SHIFT_LIMIT

    report = {
        "model_version": meta["model_version"],
        "batch": BATCH,
        "rows": int(len(batch)),
        "features": features,
        "prediction": {
            "reference_mean": ref_mean,
            "batch_mean": round(batch_mean, 4),
            "batch_contact_rate": round(contact_rate, 4),
        },
        "major_drift_features": major,
        "recommendation": "RETRAIN_RECOMMENDED" if retrain else "NO_ACTION",
    }
    with open("reports/drift_report.json", "w") as f:
        json.dump(report, f, indent=2)

    sample = json.loads(batch.head(3).to_json(orient="records"))
    with open("run/batch_sample_request.json", "w") as f:
        json.dump({"customers": sample}, f, indent=2)
    print(f"\nrecommendation: {report['recommendation']} (major drift: {major})")


if __name__ == "__main__":
    main()
