"""Dataset loading, validation and data-quality summaries."""
from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from config import (
    DATA_DICTIONARY_PATH,
    DATA_PATH,
    FEATURES,
    NHANES_DATA_PATH,
    NHANES_FEATURES,
    NHANES_SEX_ENCODING,
    TARGET,
    ZERO_AS_MISSING,
)

PIMA_REQUIRED_COLUMNS = FEATURES + [TARGET]
NHANES_RAW_COLUMNS = ["Cycle", "Sex", "Age", "BMI", "SystolicBP", "DiastolicBP", "FastingGlucose", "Outcome"]


# ---------------------------------------------------------------------------
# Pima Indians Diabetes dataset
# ---------------------------------------------------------------------------
def load_pima(path: Path | str = DATA_PATH) -> pd.DataFrame:
    """Load and clean the Pima dataset.

    Zero values in ZERO_AS_MISSING are replaced by NaN (documented dataset
    convention). Returns a DataFrame with FEATURES + TARGET only.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"Pima dataset not found: {path}. Place the Pima Indians Diabetes CSV there "
            "(columns: Pregnancies, Glucose, BloodPressure, SkinThickness, Insulin, BMI, "
            "DiabetesPedigreeFunction, Age, Outcome)."
        )
    df = pd.read_csv(path)
    missing = [c for c in PIMA_REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"Pima dataset is missing required columns: {missing}")
    df = df[PIMA_REQUIRED_COLUMNS].copy()
    for col in PIMA_REQUIRED_COLUMNS:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df.dropna(subset=[TARGET]).copy()
    df[TARGET] = df[TARGET].astype(int)
    if not set(df[TARGET].unique()).issubset({0, 1}):
        raise ValueError("Pima Outcome must contain only 0 (non-diabetic) and 1 (diabetic).")
    for col in ZERO_AS_MISSING:
        df.loc[df[col] == 0, col] = np.nan
    # Rows without any usable predictor cannot be used.
    df = df.dropna(subset=["Glucose", "BloodPressure", "BMI", "Age"]).reset_index(drop=True)
    return df


def pima_data_quality(path: Path | str = DATA_PATH) -> dict:
    """Summarise the raw Pima file before imputation."""
    raw = pd.read_csv(path)
    cleaned = load_pima(path)
    zero_counts = {c: int((raw[c] == 0).sum()) for c in ZERO_AS_MISSING if c in raw.columns}
    return {
        "rows_raw": int(len(raw)),
        "rows_used": int(len(cleaned)),
        "columns": list(raw.columns),
        "duplicates": int(raw.duplicated().sum()),
        "outcome_counts": {str(k): int(v) for k, v in raw[TARGET].value_counts().sort_index().items()},
        "outcome_rate": round(float(raw[TARGET].mean()), 4),
        "zero_counts_before_treatment": zero_counts,
        "missing_pct_after_zero_as_missing": {
            c: round(float(cleaned[c].isna().mean() * 100), 2) for c in FEATURES
        },
        "age_range": [int(raw["Age"].min()), int(raw["Age"].max())],
        "sex_composition": "Female only (Pima Indians Diabetes dataset; no sex column).",
        "range_checks": {
            c: [float(cleaned[c].min()), float(cleaned[c].max())] for c in FEATURES
        },
        "issues": [
            "Zeros in Glucose, BloodPressure, SkinThickness, Insulin and BMI are treated as missing (Pima convention).",
            "Insulin is missing for roughly half of participants; SkinThickness for roughly a third.",
            "All participants are women of Pima Indian heritage aged 21+; the data cannot support male or gestational-diabetes prediction.",
        ],
    }


# ---------------------------------------------------------------------------
# NHANES 2015-2018 adult cohort
# ---------------------------------------------------------------------------
def load_nhanes(path: Path | str = NHANES_DATA_PATH, encode_sex: bool = True) -> pd.DataFrame:
    """Load the derived NHANES adult dataset.

    Returns columns NHANES_FEATURES + Outcome (+ Cycle when available). Sex is
    encoded as Male=1, Female=0 when encode_sex is True.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"NHANES dataset not found: {path}. Run: python scripts/build_nhanes_dataset.py"
        )
    df = pd.read_csv(path)
    missing = [c for c in NHANES_RAW_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"NHANES dataset is missing required columns: {missing}")
    keep = NHANES_RAW_COLUMNS + (["Cycle"] if "Cycle" in df.columns and "Cycle" not in NHANES_RAW_COLUMNS else [])
    df = df[keep].copy()
    for col in ["Age", "BMI", "SystolicBP", "DiastolicBP", "FastingGlucose", "Outcome"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df[df["Sex"].isin(["Male", "Female"])].copy()
    df["Outcome"] = df["Outcome"].astype("Int64")
    df = df.dropna(subset=["Outcome", "Age", "FastingGlucose"]).copy()
    df["Outcome"] = df["Outcome"].astype(int)
    if not set(df["Outcome"].unique()).issubset({0, 1}):
        raise ValueError("NHANES Outcome must contain only 0 and 1.")
    if encode_sex:
        df["Sex"] = df["Sex"].map(NHANES_SEX_ENCODING).astype(int)
    return df.reset_index(drop=True)


def nhanes_data_quality(path: Path | str = NHANES_DATA_PATH) -> dict:
    raw = pd.read_csv(path)
    encoded = load_nhanes(path)
    by_sex = raw.groupby("Sex")["Outcome"].agg(["count", "mean"]).round(4)
    by_cycle = raw.groupby("Cycle")["Outcome"].agg(["count", "mean"]).round(4) if "Cycle" in raw.columns else None
    compare = {c: {"min": float(encoded[c].min()), "max": float(encoded[c].max())} for c in NHANES_FEATURES}
    return {
        "rows_used": int(len(encoded)),
        "columns": list(raw.columns),
        "duplicates": int(raw.duplicated().sum()),
        "outcome_counts": {str(k): int(v) for k, v in raw["Outcome"].value_counts().sort_index().items()},
        "outcome_rate": round(float(raw["Outcome"].mean()), 4),
        "by_sex": {str(k): {"n": int(v["count"]), "outcome_rate": float(v["mean"])} for k, v in by_sex.iterrows()},
        "by_cycle": {str(k): {"n": int(v["count"]), "outcome_rate": float(v["mean"])} for k, v in by_cycle.iterrows()} if by_cycle is not None else {},
        "missing_pct": {c: round(float(encoded[c].isna().mean() * 100), 2) for c in NHANES_FEATURES + ["Outcome"]},
        "ranges": compare,
        "data_dictionary_available": Path(DATA_DICTIONARY_PATH).exists(),
        "issues": [
            "Label is self-reported clinician-diagnosed diabetes; undiagnosed diabetes is labelled 0.",
            "Fasting plasma glucose is itself part of diagnostic testing, so the high AUC partly reflects a diagnostic measurement.",
            "Only the morning fasting subsample is included; survey weights are not applied for model fitting.",
            "Sex is a model feature, so subgroup performance (male vs female) is monitored and reported.",
        ],
    }


def data_quality_report() -> dict:
    """Combined data-quality snapshot used by the admin page and reports."""
    report: dict = {"generated_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds")}
    try:
        report["pima"] = pima_data_quality()
    except Exception as exc:  # pragma: no cover - defensive
        report["pima"] = {"error": str(exc)}
    try:
        report["nhanes"] = nhanes_data_quality()
    except Exception as exc:  # pragma: no cover - defensive
        report["nhanes"] = {"error": str(exc)}
    return report
