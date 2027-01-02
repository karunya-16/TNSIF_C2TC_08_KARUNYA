"""Server-side validation for the three assessment pathways.

Pathways
--------
pima_female   Female, not pregnant -> Pima adult-female model (8 Pima features).
nhanes_male   Male                   -> NHANES mixed-sex model (sex fixed to Male).
pregnancy     Female, pregnant       -> Pregnancy safety pathway (no ML prediction).

Validation never trusts client-side checks. Every function returns a dictionary:
    {"pathway": str, "ok": bool, "errors": {field: message}, "data": {...}, "display": {...}}
where "data" contains numeric model inputs (NaN for missing optional Pima values)
and "display" contains human-readable strings for reports and the UI.
"""
from __future__ import annotations

from typing import Any

import numpy as np

from config import (
    FEATURES,
    NHANES_FEATURE_META,
    NHANES_INPUT_FIELDS,
    NHANES_SEX_ENCODING,
    PIMA_FEATURE_META,
    PIMA_OPTIONAL_FIELDS,
    PREGNANCY_FEATURE_META,
    PREGNANCY_FIELDS,
)


def _fmt(value: float) -> str:
    if value is None or (isinstance(value, float) and (np.isnan(value) or np.isinf(value))):
        return "Not provided"
    value = float(value)
    if value.is_integer():
        return str(int(value))
    return f"{value:.4g}" if abs(value) < 1 else f"{value:.2f}".rstrip("0").rstrip(".")


def _parse_number(raw: Any, meta: dict, whole_number: bool = False):
    """Return (value, error_message). Blank optional fields return (nan, None)."""
    text = "" if raw is None else str(raw).strip()
    label = meta["label"]
    if text == "":
        if meta.get("required", True):
            return None, f"{label} is required."
        return float("nan"), None
    try:
        value = float(text)
    except (TypeError, ValueError):
        return None, f"{label} must be a number."
    if not np.isfinite(value):
        return None, f"{label} must be a finite number."
    if value < 0:
        return None, f"{label} cannot be negative."
    if whole_number and not float(value).is_integer():
        return None, f"{label} must be a whole number."
    lo, hi = meta.get("min"), meta.get("max")
    unit = f" {meta['unit']}" if meta.get("unit") else ""
    if lo is not None and value < lo:
        return None, f"{label} must be at least {lo:g}{unit}."
    if hi is not None and value > hi:
        return None, f"{label} must be at most {hi:g}{unit}."
    return value, None


def _display_with_unit(value: float, meta: dict) -> str:
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return "Not provided"
    unit = meta.get("unit") or ""
    # Use a plain ASCII micro sign in PDFs; the web UI renders the Unicode unit from metadata.
    return f"{_fmt(value)} {unit}".strip()


# ---------------------------------------------------------------------------
# Pima pathway (female, not pregnant)
# ---------------------------------------------------------------------------
def validate_pima(form: dict) -> dict:
    errors: dict[str, str] = {}
    data: dict[str, float] = {}
    display: dict[str, str] = {}

    for field in FEATURES:
        meta = PIMA_FEATURE_META[field]
        whole = field in ("Pregnancies", "Age")
        raw = form.get(field, "")
        # Pima convention: zero in optional skinfold / insulin means "not recorded" -> missing.
        if field in PIMA_OPTIONAL_FIELDS and str(raw).strip() not in ("", "0", "0.0"):
            value, error = _parse_number(raw, meta, whole_number=False)
        elif field in PIMA_OPTIONAL_FIELDS:
            value, error = (float("nan"), None) if str(raw).strip() in ("", "0", "0.0") else _parse_number(raw, meta)
        else:
            value, error = _parse_number(raw, meta, whole_number=whole)
        if error:
            errors[field] = error
            continue
        data[field] = float(value) if not (isinstance(value, float) and np.isnan(value)) else float("nan")
        if field in PIMA_OPTIONAL_FIELDS and isinstance(value, float) and np.isnan(value):
            display[field] = "Not provided (model imputes the training median)"
        else:
            display[field] = _display_with_unit(value, meta)

    return {"pathway": "pima_female", "ok": not errors, "errors": errors, "data": data, "display": display}


# ---------------------------------------------------------------------------
# NHANES pathway (male)
# ---------------------------------------------------------------------------
def validate_nhanes(form: dict) -> dict:
    errors: dict[str, str] = {}
    data: dict[str, float] = {}
    display: dict[str, str] = {}

    for field in NHANES_INPUT_FIELDS:
        meta = NHANES_FEATURE_META[field]
        whole = field == "Age"
        value, error = _parse_number(form.get(field, ""), meta, whole_number=whole)
        if error:
            errors[field] = error
            continue
        data[field] = float(value)
        display[field] = _display_with_unit(value, meta)

    if "SystolicBP" in data and "DiastolicBP" in data and data["DiastolicBP"] >= data["SystolicBP"]:
        errors["DiastolicBP"] = (
            "Diastolic blood pressure should be lower than systolic blood pressure. "
            "Please check your readings (systolic is the upper number)."
        )

    # Age is top-coded at 80 in NHANES; the model input is still valid at 80.
    data["Sex"] = float(NHANES_SEX_ENCODING["Male"])
    display["Sex"] = "Male"
    return {"pathway": "nhanes_male", "ok": not errors, "errors": errors, "data": data, "display": display}


# ---------------------------------------------------------------------------
# Pregnancy pathway (female, pregnant) - no ML model is used
# ---------------------------------------------------------------------------
def validate_pregnancy(form: dict) -> dict:
    errors: dict[str, str] = {}
    data: dict[str, Any] = {}
    display: dict[str, str] = {}

    for field in PREGNANCY_FIELDS:
        meta = PREGNANCY_FEATURE_META[field]
        if "choices" in meta:
            raw = str(form.get(field, "")).strip().lower()
            valid = {value for value, _ in meta["choices"]}
            if raw not in valid:
                errors[field] = f"Please choose an option for: {meta['label']}"
                continue
            data[field] = raw
            display[field] = dict(meta["choices"])[raw]
        else:
            whole = field in ("Age", "Pregnancies")
            value, error = _parse_number(form.get(field, ""), meta, whole_number=whole)
            if error:
                errors[field] = error
                continue
            data[field] = float(value)
            display[field] = _display_with_unit(value, meta)

    return {"pathway": "pregnancy", "ok": not errors, "errors": errors, "data": data, "display": display}


# ---------------------------------------------------------------------------
# Dispatcher
# ---------------------------------------------------------------------------
def validate_assessment(form: dict) -> dict:
    """Route by gender / pregnancy status and validate the relevant fieldset."""
    gender = str(form.get("gender", "")).strip().lower()
    pregnant = str(form.get("pregnant", "no")).strip().lower()

    if gender not in ("male", "female"):
        return {
            "pathway": None, "ok": False,
            "errors": {"gender": "Please select Male or Female."},
            "data": {}, "display": {},
        }

    if gender == "male":
        result = validate_nhanes(form)
        result["gender"] = "male"
        result["pregnant"] = False
        return result

    if pregnant not in ("yes", "no"):
        return {
            "pathway": None, "ok": False,
            "errors": {"pregnant": "Please tell us whether you are currently pregnant (Yes or No)."},
            "data": {}, "display": {},
        }
    if pregnant == "yes":
        result = validate_pregnancy(form)
        result["gender"] = "female"
        result["pregnant"] = True
        return result

    result = validate_pima(form)
    result["gender"] = "female"
    result["pregnant"] = False
    return result
