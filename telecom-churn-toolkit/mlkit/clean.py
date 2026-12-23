"""Data-cleaning helpers for churn datasets."""
import numpy as np
import pandas as pd

CONTRACT_MAP = {
    "month-to-month": "Month-to-month",
    "one year": "One year",
    "two year": "Two year",
}

MONTHLY_MIN = 0.0
MONTHLY_MAX = 200.0


def normalize_contract(s: pd.Series) -> pd.Series:
    """Strip whitespace, lower-case, map through CONTRACT_MAP.

    Missing values stay missing. Any NON-missing value that cannot be mapped must raise
    ValueError("Unknown contract values: ...") listing the sorted offending raw values.
    """
    na_mask = s.isna()
    cleaned = s.where(na_mask, s.astype(str).str.strip().str.lower())
    mapped = cleaned.map(CONTRACT_MAP)

    unknown_mask = (~na_mask) & mapped.isna()
    if unknown_mask.any():
        bad_vals = sorted(s[unknown_mask].astype(str).unique().tolist())
        raise ValueError(f"Unknown contract values: {bad_vals}")

    return mapped


def coerce_numeric(s: pd.Series) -> pd.Series:
    """Convert to float; anything unparseable (e.g. '') becomes NaN."""
    return pd.to_numeric(s, errors="coerce").astype(float)


def mask_outliers(s: pd.Series, lower: float, upper: float) -> pd.Series:
    """Convert to numeric first, then replace values outside [lower, upper] with NaN.
    Existing NaN stays NaN."""
    numeric = coerce_numeric(s)
    out_of_bounds = (numeric < lower) | (numeric > upper)
    return numeric.where(~out_of_bounds, np.nan)


def encode_target(s: pd.Series) -> pd.Series:
    """Map 'Yes'->1, 'No'->0 (ignore case and surrounding spaces), return int dtype.
    Raise ValueError if any value cannot be mapped."""
    target_map = {"yes": 1, "no": 0}
    na_mask = s.isna()
    normalized = s.where(na_mask, s.astype(str).str.strip().str.lower())
    mapped = normalized.map(target_map)

    if mapped.isna().any():
        bad_vals = sorted(s[mapped.isna()].astype(str).unique().tolist())
        raise ValueError(f"Unknown target values: {bad_vals}")

    return mapped.astype(int)


def clean_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """Return a NEW cleaned DataFrame (never modify the input):
    1. drop exact duplicate rows
    2. normalise 'contract'
    3. coerce 'total_charges' to numeric
    4. mask 'monthly_charges' outside [MONTHLY_MIN, MONTHLY_MAX]
    5. encode 'churn' ONLY if the column exists (inference data has no target)
    6. reset the index
    """
    out = df.drop_duplicates().copy()

    if "contract" in out.columns:
        out["contract"] = normalize_contract(out["contract"])
    if "total_charges" in out.columns:
        out["total_charges"] = coerce_numeric(out["total_charges"])
    if "monthly_charges" in out.columns:
        out["monthly_charges"] = mask_outliers(out["monthly_charges"], MONTHLY_MIN, MONTHLY_MAX)
    if "churn" in out.columns:
        out["churn"] = encode_target(out["churn"])

    return out.reset_index(drop=True)
