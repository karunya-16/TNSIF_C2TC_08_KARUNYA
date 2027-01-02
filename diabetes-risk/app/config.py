"""Central configuration for the Diabetes Risk Assessment project.

All paths, feature definitions, input validation ranges and user-facing text
templates live here so that training, the Flask application and the tests stay
consistent.
"""
from __future__ import annotations

import os
from pathlib import Path

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
DATA_PATH = DATA_DIR / "diabetes.csv"                      # Pima Indians Diabetes dataset (unchanged)
NHANES_DATA_PATH = DATA_DIR / "nhanes_adults.csv"          # Derived NHANES 2015-2018 adult cohort
DATA_DICTIONARY_PATH = DATA_DIR / "data_dictionary.json"   # Provenance and variable definitions

MODEL_DIR = BASE_DIR / "models"
MODEL_PATH = MODEL_DIR / "best_diabetes_model.joblib"      # Pima model bundle (legacy filename kept)
NHANES_MODEL_PATH = MODEL_DIR / "nhanes_mixed_sex_model.joblib"
METRICS_PATH = MODEL_DIR / "model_metrics.json"
EXPLAINABILITY_PATH = MODEL_DIR / "explainability.json"
TRAINING_CONFIG_PATH = MODEL_DIR / "training_config.json"

REPORTS_DIR = BASE_DIR / "reports"
FIGURES_DIR = BASE_DIR / "static" / "images" / "generated"

INSTANCE_DIR = BASE_DIR / "instance"
HISTORY_DB_PATH = Path(os.environ.get("DIABETES_HISTORY_DB", INSTANCE_DIR / "history.sqlite3"))

RANDOM_STATE = 42

# ---------------------------------------------------------------------------
# Pima Indians Diabetes dataset (legacy model, female-only cohort)
# ---------------------------------------------------------------------------
FEATURES = [
    "Pregnancies",
    "Glucose",
    "BloodPressure",
    "SkinThickness",
    "Insulin",
    "BMI",
    "DiabetesPedigreeFunction",
    "Age",
]
TARGET = "Outcome"

# In the Pima dataset a zero in these fields is generally a missing-value code.
ZERO_AS_MISSING = ["Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI"]
# The form lets users leave these two optional (blank -> missing).
PIMA_OPTIONAL_FIELDS = ["SkinThickness", "Insulin"]
PIMA_LOG_FEATURES = ["Insulin"]

PIMA_MODEL_KEY = "pima"
PIMA_MODEL_NAME = "Pima adult-female model"
PIMA_POPULATION = (
    "Adult women aged 21+ of Pima Indian heritage, as represented in the Pima Indians "
    "Diabetes dataset (NIDDK). The dataset contains no men and no pregnancy-status field."
)
PIMA_LABEL_DESCRIPTION = (
    "Diabetes label from the Pima Indians Diabetes dataset (WHO criteria based on a "
    "2-hour oral glucose tolerance test)."
)

PIMA_FEATURE_META = {
    "Pregnancies": {
        "label": "Number of pregnancies",
        "unit": "times",
        "help": "Total number of times pregnant (including current pregnancy if any).",
        "min": 0, "max": 20, "step": 1, "required": True, "placeholder": "e.g. 2",
        "group": "History",
    },
    "Glucose": {
        "label": "Plasma glucose (2-hour OGTT)",
        "unit": "mg/dL",
        "help": "Plasma glucose 2 hours after a glucose load, as recorded in the Pima dataset.",
        "min": 40, "max": 600, "step": 0.1, "required": True, "placeholder": "e.g. 120",
        "group": "Blood tests",
    },
    "BloodPressure": {
        "label": "Diastolic blood pressure",
        "unit": "mm Hg",
        "help": "The lower blood-pressure number, measured at rest.",
        "min": 30, "max": 200, "step": 0.1, "required": True, "placeholder": "e.g. 72",
        "group": "Measurements",
    },
    "SkinThickness": {
        "label": "Triceps skinfold thickness (optional)",
        "unit": "mm",
        "help": "Leave blank if unknown; the model handles missing values.",
        "min": 5, "max": 100, "step": 0.1, "required": False, "placeholder": "leave blank if unknown",
        "group": "Measurements",
    },
    "Insulin": {
        "label": "2-hour serum insulin (optional)",
        "unit": "\u00b5U/mL",
        "help": "Serum insulin 2 hours after a glucose load. Leave blank if unknown.",
        "min": 10, "max": 1000, "step": 0.1, "required": False, "placeholder": "leave blank if unknown",
        "group": "Blood tests",
    },
    "BMI": {
        "label": "Body mass index (BMI)",
        "unit": "kg/m\u00b2",
        "help": "Weight in kilograms divided by height in metres squared.",
        "min": 12, "max": 80, "step": 0.1, "required": True, "placeholder": "e.g. 30.5",
        "group": "Measurements",
    },
    "DiabetesPedigreeFunction": {
        "label": "Diabetes pedigree function",
        "unit": "score",
        "help": "Family-history score used in the Pima dataset (typically 0.08 to 2.42).",
        "min": 0.05, "max": 3.0, "step": 0.001, "required": True, "placeholder": "e.g. 0.47",
        "group": "History",
    },
    "Age": {
        "label": "Age",
        "unit": "years",
        "help": "The Pima dataset includes adults aged 21 and older.",
        "min": 21, "max": 100, "step": 1, "required": True, "placeholder": "e.g. 33",
        "group": "About you",
    },
}

# ---------------------------------------------------------------------------
# NHANES 2015-2018 mixed-sex cohort (used for male users)
# ---------------------------------------------------------------------------
NHANES_FEATURES = ["Age", "Sex", "BMI", "SystolicBP", "DiastolicBP", "FastingGlucose"]
NHANES_INPUT_FIELDS = ["Age", "BMI", "SystolicBP", "DiastolicBP", "FastingGlucose"]
NHANES_SEX_ENCODING = {"Female": 0, "Male": 1}

NHANES_MODEL_KEY = "nhanes"
NHANES_MODEL_NAME = "NHANES mixed-sex model"
NHANES_POPULATION = (
    "Non-pregnant US adults aged 20-80 who attended the morning fasting examination "
    "in NHANES 2015-2016 and 2017-2018 (mixed-sex, all races/ethnicities). In this app "
    "the model is used for male users."
)
NHANES_LABEL_DESCRIPTION = (
    "Self-reported clinician-diagnosed diabetes (NHANES DIQ010 = Yes; question excludes "
    "diabetes only during pregnancy). People with undiagnosed diabetes are labelled 0."
)

NHANES_FEATURE_META = {
    "Age": {
        "label": "Age",
        "unit": "years",
        "help": "NHANES top-codes age at 80, so the model is validated for ages 20-80.",
        "min": 20, "max": 80, "step": 1, "required": True, "placeholder": "e.g. 45",
        "group": "About you",
    },
    "BMI": {
        "label": "Body mass index (BMI)",
        "unit": "kg/m\u00b2",
        "help": "Weight in kilograms divided by height in metres squared.",
        "min": 12, "max": 90, "step": 0.1, "required": True, "placeholder": "e.g. 27.5",
        "group": "Measurements",
    },
    "SystolicBP": {
        "label": "Systolic blood pressure",
        "unit": "mm Hg",
        "help": "The upper blood-pressure number (average of resting readings is best).",
        "min": 60, "max": 260, "step": 0.1, "required": True, "placeholder": "e.g. 122",
        "group": "Measurements",
    },
    "DiastolicBP": {
        "label": "Diastolic blood pressure",
        "unit": "mm Hg",
        "help": "The lower blood-pressure number (average of resting readings is best).",
        "min": 30, "max": 150, "step": 0.1, "required": True, "placeholder": "e.g. 78",
        "group": "Measurements",
    },
    "FastingGlucose": {
        "label": "Fasting plasma glucose",
        "unit": "mg/dL",
        "help": "Glucose measured after at least 8 hours without eating (a laboratory blood test).",
        "min": 40, "max": 600, "step": 0.1, "required": True, "placeholder": "e.g. 98",
        "group": "Blood tests",
    },
}

NHANES_SHAP_LABELS = {
    "Age": "Age",
    "Sex": "Sex (male=1, female=0)",
    "BMI": "Body mass index",
    "SystolicBP": "Systolic blood pressure",
    "DiastolicBP": "Diastolic blood pressure",
    "FastingGlucose": "Fasting plasma glucose",
}

# ---------------------------------------------------------------------------
# Pregnancy safety pathway (no ML diagnosis is produced)
# ---------------------------------------------------------------------------
PREGNANCY_FIELDS = ["Age", "PrePregnancyBMI", "Pregnancies", "PriorGDM", "FamilyHistory"]
PREGNANCY_FEATURE_META = {
    "Age": {
        "label": "Age",
        "unit": "years",
        "help": "Age at the time of this assessment.",
        "min": 15, "max": 55, "step": 1, "required": True, "placeholder": "e.g. 28",
        "group": "About you",
    },
    "PrePregnancyBMI": {
        "label": "Pre-pregnancy BMI (or current BMI if unknown)",
        "unit": "kg/m\u00b2",
        "help": "Weight in kilograms divided by height in metres squared.",
        "min": 12, "max": 70, "step": 0.1, "required": True, "placeholder": "e.g. 24.5",
        "group": "Measurements",
    },
    "Pregnancies": {
        "label": "Number of pregnancies so far (including this one)",
        "unit": "times",
        "help": "Count the current pregnancy and any previous pregnancies.",
        "min": 0, "max": 20, "step": 1, "required": True, "placeholder": "e.g. 1",
        "group": "Pregnancy history",
    },
    "PriorGDM": {
        "label": "Have you ever been told you had gestational diabetes?",
        "unit": "",
        "help": "Diabetes first found during a pregnancy.",
        "choices": [("no", "No"), ("yes", "Yes"), ("unsure", "Not sure")],
        "required": True, "group": "Pregnancy history",
    },
    "FamilyHistory": {
        "label": "Does a parent or sibling have diabetes?",
        "unit": "",
        "help": "Type 1 or type 2 diabetes in a first-degree relative.",
        "choices": [("no", "No"), ("yes", "Yes"), ("unsure", "Not sure")],
        "required": True, "group": "Family history",
    },
}

# ---------------------------------------------------------------------------
# Risk bands (model-derived, NOT clinical thresholds)
# ---------------------------------------------------------------------------
# Low: p < LOW_FACTOR * decision threshold; Moderate: up to the threshold; High: >= threshold.
# The decision threshold itself is tuned on out-of-fold training predictions (Youden's J).
RISK_LOW_FACTOR = 0.5

RISK_CATEGORY_INFO = {
    "Low": {
        "label": "Low (model-derived)",
        "summary": "Your estimated probability is below half of the model's decision threshold.",
    },
    "Moderate": {
        "label": "Moderate (model-derived)",
        "summary": "Your estimated probability sits between half of the decision threshold and the threshold itself.",
    },
    "High": {
        "label": "High (model-derived)",
        "summary": "Your estimated probability is at or above the model's decision threshold (the screening-positive zone).",
    },
}

# ---------------------------------------------------------------------------
# General text
# ---------------------------------------------------------------------------
APP_NAME = "Diabetes Risk Assessment"
APP_TAGLINE = "Educational, explainable diabetes risk screening support"

DISCLAIMER = (
    "Educational risk estimation only. This application is not a medical device, does not "
    "diagnose diabetes or gestational diabetes, and must not be used to start, stop or change "
    "any medicine. Always discuss screening and treatment with a qualified healthcare professional."
)

PREGNANCY_DISCLAIMER = (
    "This pregnancy pathway provides general screening education and does not diagnose "
    "gestational diabetes. It does not recommend weight loss, calorie restriction, fasting, "
    "or any change to medicines during pregnancy. Please discuss screening with your "
    "obstetrician or healthcare provider."
)

# Validated laboratory diagnostic thresholds (ADA Standards of Care in Diabetes).
# Used ONLY for educational screening notes when a user's own glucose value is compared
# with guideline cut-offs - never to label the ML output as a diagnosis.
ADA_THRESHOLDS = {
    "fasting_glucose_diagnostic": 126,      # mg/dL, fasting plasma glucose
    "ogtt_2h_diagnostic": 200,              # mg/dL, 2-hour 75-g OGTT
    "prediabetes_fasting_glucose": 100,     # mg/dL, impaired fasting glucose 100-125
}

MODEL_FILES = {
    PIMA_MODEL_KEY: MODEL_PATH,
    NHANES_MODEL_KEY: NHANES_MODEL_PATH,
}
