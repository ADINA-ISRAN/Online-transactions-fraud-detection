"""Dataset validation, cleaning and the (leak-free) preprocessing pipeline."""
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

import config

NUMERIC = ["amount", "oldbalanceOrg", "newbalanceOrig", "balance_diff"]
FEATURES = ["type"] + NUMERIC


class DataError(Exception):
    """User-facing validation error."""


def read_csv(file_or_path):
    try:
        df = pd.read_csv(file_or_path)
    except Exception as e:  # noqa: BLE001
        raise DataError(f"Could not read the CSV file: {e}")
    if df.empty:
        raise DataError("The CSV file is empty.")
    df.columns = [str(c).strip() for c in df.columns]
    return df


def check_columns(df, need_label):
    need = config.REQUIRED + ([config.LABEL] if need_label else [])
    missing = [c for c in need if c not in df.columns]
    if missing:
        raise DataError(f"Missing required column(s): {', '.join(missing)}. "
                        f"Expected: {', '.join(need)}.")


def add_features(df):
    """Deterministic row-wise transformations (no fitted state, so no leakage)."""
    check_columns(df, need_label=False)
    df = df.copy()
    df["type"] = df["type"].fillna("UNKNOWN").astype(str).str.strip().str.upper()
    for c in config.REQUIRED[1:]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df["balance_diff"] = df["oldbalanceOrg"] - df["newbalanceOrig"]
    return df


def clean_training(raw):
    check_columns(raw, need_label=True)
    report = {"rows_in": int(len(raw)), "columns": list(raw.columns)}
    df = add_features(raw)
    label = pd.to_numeric(df[config.LABEL], errors="coerce")
    bad = ~label.isin([0, 1])
    report["dropped_invalid_label"] = int(bad.sum())
    df = df.loc[~bad].copy()
    df[config.LABEL] = label[~bad].astype(int)
    report["missing_values"] = {c: int(v) for c, v in df[config.REQUIRED + [config.LABEL]].isna().sum().items()}
    report["duplicate_rows"] = int(df.duplicated().sum())
    report["rows_out"] = int(len(df))
    if df[config.LABEL].nunique() < 2:
        raise DataError("The dataset must contain both fraud (1) and legitimate (0) transactions.")
    return df.reset_index(drop=True), report


def stats(df):
    desc = df[NUMERIC].describe().T.round(2)
    desc.insert(0, "feature", desc.index)
    return {
        "rows": int(len(df)), "cols": int(df.shape[1]),
        "memory_mb": round(float(df.memory_usage(deep=True).sum()) / 1e6, 2),
        "dtypes": [{"column": c, "dtype": str(t), "missing": int(df[c].isna().sum())} for c, t in df.dtypes.items()],
        "describe": desc.reset_index(drop=True).to_dict("records"),
        "fraud": int((df[config.LABEL] == 1).sum()),
        "types": sorted(df["type"].unique().tolist()),
    }


def build_preprocessor(categories):
    """Imputer + scaler for numerics, fixed-category one-hot for `type`.
    Fitted ONLY on the training split by models.train()."""
    num = Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())])
    cat = OneHotEncoder(categories=[list(categories)], handle_unknown="ignore", sparse_output=False)
    return ColumnTransformer([("num", num, NUMERIC), ("cat", cat, ["type"])], sparse_threshold=0)


def feature_names(categories):
    return NUMERIC + [f"type_{c}" for c in categories]
