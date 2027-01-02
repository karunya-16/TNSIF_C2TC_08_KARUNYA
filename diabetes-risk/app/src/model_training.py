"""Candidate algorithms, cross-validated tuning, calibration and final fitting.

Design principles
-----------------
* Every learned preprocessing step sits inside a scikit-learn Pipeline, so it is
  fitted only on the training part of each cross-validation fold.
* Hyper-parameters are tuned with RandomizedSearchCV (scoring = ROC-AUC) using
  StratifiedKFold on the training split only. The test split is never touched
  until the final selected model is evaluated once.
* The classification threshold is chosen from out-of-fold training predictions
  by maximising Youden's J.
* Calibration (uncalibrated / sigmoid / isotonic) is chosen by comparing
  out-of-fold Brier score on the training split. The recalibration map is fitted
  on the out-of-fold predictions of the selected algorithm and applied to one
  final model fitted on the whole training split (single-model inference cost).
* The final model is a single fitted estimator + probability map, so an
  individual SHAP explanation needs one model evaluation per perturbed row
  instead of an ensemble of cross-validation refits.
"""
from __future__ import annotations

import time
import warnings
from typing import Callable

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit, logit as scipy_logit
from scipy.stats import loguniform, randint, uniform
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.ensemble import (
    AdaBoostClassifier,
    ExtraTreesClassifier,
    GradientBoostingClassifier,
    HistGradientBoostingClassifier,
    RandomForestClassifier,
    VotingClassifier,
)
from sklearn.linear_model import LogisticRegression
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss, roc_auc_score
from sklearn.model_selection import RandomizedSearchCV, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC

from src.evaluation import compute_binary_metrics, youden_threshold
from src.preprocessing import build_pipeline

ALGORITHM_ORDER = [
    "Logistic Regression",
    "Random Forest",
    "Extra Trees",
    "Support Vector Machine",
    "AdaBoost",
    "Gradient Boosting",
    "HistGradientBoosting",
    "XGBoost",
    "LightGBM",
    "CatBoost",
    "Explainable Boosting Machine",
    "Soft Voting Ensemble",
]

ENSEMBLE_NAME = "Soft Voting Ensemble"

# Logistic Regression is a linear model: it is fitted on the same imputed/scaled
# features as every other pipeline. All other preprocessing is identical too.
CALIBRATION_METHODS = ["uncalibrated", "sigmoid", "isotonic"]


def _slug(name: str) -> str:
    return (
        name.lower()
        .replace("support vector machine", "svm")
        .replace(" ", "_")
        .replace("-", "_")
    )


def jsonable(value):
    """Convert numpy / scipy parameter values into JSON-serialisable Python types."""
    if isinstance(value, dict):
        return {str(k): jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [jsonable(v) for v in value]
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, (np.bool_,)):
        return bool(value)
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    return str(value)


def _pipeline(estimator, feature_names, log_features):
    return build_pipeline(estimator, feature_names, log_features)


def candidate_specs(feature_names, log_features, random_state: int = 42) -> dict:
    """Return {display name: (pipeline, param_distributions)} for the 11 base algorithms."""
    from xgboost import XGBClassifier
    from lightgbm import LGBMClassifier
    from catboost import CatBoostClassifier
    from interpret.glassbox import ExplainableBoostingClassifier

    rs = random_state
    specs: dict[str, tuple[Pipeline, dict]] = {}

    specs["Logistic Regression"] = (
        _pipeline(LogisticRegression(max_iter=5000, solver="lbfgs", random_state=rs), feature_names, log_features),
        {
            "model__C": loguniform(0.01, 100.0),
            "model__class_weight": [None, "balanced"],
        },
    )

    # n_jobs=1 on the forests: parallelism comes from RandomizedSearchCV. Keeping
    # prediction single-threaded avoids spawning joblib workers on every call, which
    # would make SHAP's hundreds of small predict_proba calls extremely slow.
    specs["Random Forest"] = (
        _pipeline(RandomForestClassifier(n_estimators=300, random_state=rs, n_jobs=1), feature_names, log_features),
        {
            "model__max_depth": [None, 4, 6, 8, 12, 16],
            "model__min_samples_leaf": randint(1, 12),
            "model__max_features": ["sqrt", "log2", 0.5, 0.8],
            "model__class_weight": [None, "balanced_subsample"],
        },
    )

    specs["Extra Trees"] = (
        _pipeline(ExtraTreesClassifier(n_estimators=300, random_state=rs, n_jobs=1), feature_names, log_features),
        {
            "model__max_depth": [None, 6, 10, 14, 20],
            "model__min_samples_leaf": randint(1, 12),
            "model__max_features": ["sqrt", "log2", 0.5, 0.8],
            "model__class_weight": [None, "balanced"],
        },
    )

    specs["Support Vector Machine"] = (
        _pipeline(SVC(kernel="rbf", probability=True, cache_size=600, random_state=rs), feature_names, log_features),
        {
            "model__C": loguniform(0.1, 100.0),
            "model__gamma": ["scale", 0.01, 0.03, 0.1, 0.3, 1.0],
            "model__class_weight": [None, "balanced"],
        },
    )

    specs["AdaBoost"] = (
        _pipeline(AdaBoostClassifier(random_state=rs), feature_names, log_features),
        {
            "model__n_estimators": randint(80, 450),
            "model__learning_rate": loguniform(0.05, 1.0),
        },
    )

    specs["Gradient Boosting"] = (
        _pipeline(GradientBoostingClassifier(random_state=rs), feature_names, log_features),
        {
            "model__n_estimators": randint(100, 400),
            "model__learning_rate": loguniform(0.01, 0.2),
            "model__max_depth": randint(2, 4),
            "model__min_samples_leaf": randint(5, 30),
            "model__subsample": uniform(0.7, 0.3),
        },
    )

    specs["HistGradientBoosting"] = (
        _pipeline(HistGradientBoostingClassifier(random_state=rs, early_stopping=False), feature_names, log_features),
        {
            "model__learning_rate": loguniform(0.02, 0.2),
            "model__max_iter": randint(100, 400),
            "model__max_leaf_nodes": randint(8, 40),
            "model__min_samples_leaf": randint(10, 40),
            "model__l2_regularization": loguniform(0.01, 10.0),
        },
    )

    specs["XGBoost"] = (
        _pipeline(
            XGBClassifier(
                random_state=rs, eval_metric="logloss", tree_method="hist",
                n_jobs=2, verbosity=0,
            ),
            feature_names,
            log_features,
        ),
        {
            "model__n_estimators": randint(150, 600),
            "model__learning_rate": loguniform(0.01, 0.2),
            "model__max_depth": randint(2, 7),
            "model__min_child_weight": loguniform(0.5, 20.0),
            "model__subsample": uniform(0.7, 0.3),
            "model__colsample_bytree": uniform(0.6, 0.4),
            "model__reg_lambda": loguniform(0.1, 20.0),
            "model__gamma": loguniform(1e-3, 5.0),
        },
    )

    specs["LightGBM"] = (
        _pipeline(
            LGBMClassifier(random_state=rs, n_jobs=2, verbose=-1, verbosity=-1),
            feature_names,
            log_features,
        ),
        {
            "model__n_estimators": randint(150, 600),
            "model__learning_rate": loguniform(0.01, 0.2),
            "model__num_leaves": randint(7, 50),
            "model__max_depth": [-1, 3, 5, 8],
            "model__min_child_samples": randint(10, 60),
            "model__subsample": uniform(0.7, 0.3),
            "model__subsample_freq": [1],
            "model__colsample_bytree": uniform(0.6, 0.4),
            "model__reg_lambda": loguniform(0.01, 20.0),
        },
    )

    specs["CatBoost"] = (
        _pipeline(
            CatBoostClassifier(
                random_seed=rs, verbose=0, allow_writing_files=False,
                thread_count=2, eval_metric="AUC",
            ),
            feature_names,
            log_features,
        ),
        {
            "model__iterations": randint(200, 700),
            "model__learning_rate": loguniform(0.02, 0.2),
            "model__depth": randint(3, 8),
            "model__l2_leaf_reg": loguniform(1.0, 20.0),
        },
    )

    # Explainable Boosting Machine (interpret). Early stopping keeps fits fast;
    # outer_bags=4 and inner_bags=0 are fixed for speed with small data.
    specs["Explainable Boosting Machine"] = (
        _pipeline(
            ExplainableBoostingClassifier(
                random_state=rs, outer_bags=4, inner_bags=0,
                validation_size=0.15, early_stopping_rounds=50,
                n_jobs=2, max_bins=256,
            ),
            feature_names,
            log_features,
        ),
        {
            # Learning rates below ~0.01 make EBM fits ~30x slower on these small
            # datasets with no meaningful gain, so the search stays at 0.01+.
            "model__learning_rate": loguniform(0.01, 0.08),
            "model__max_rounds": [400, 1000, 2000],
            "model__interactions": [0, 10],
            "model__min_samples_leaf": randint(5, 30),
        },
    )

    return specs


# ---------------------------------------------------------------------------
# Tuning
# ---------------------------------------------------------------------------
def tune_candidate(
    name: str,
    pipeline: Pipeline,
    param_distributions: dict,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    cv,
    n_iter: int,
    random_state: int = 42,
    verbose: bool = True,
) -> dict:
    """RandomizedSearchCV with ROC-AUC on stratified CV folds of the training split."""
    start = time.time()
    search = RandomizedSearchCV(
        estimator=pipeline,
        param_distributions=param_distributions,
        n_iter=n_iter,
        scoring="roc_auc",
        cv=cv,
        random_state=random_state,
        n_jobs=2,
        refit=True,
        verbose=0,
        error_score="raise",
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        search.fit(X_train, y_train)
    elapsed = round(time.time() - start, 1)
    if verbose:
        print(f"  [{name}] tuned {n_iter} candidates x {cv.get_n_splits()} folds in {elapsed}s; best CV ROC-AUC={search.best_score_:.4f}", flush=True)
    return {
        "name": name,
        "estimator": search.best_estimator_,
        "best_params": jsonable(search.best_params_),
        "search_best_score": round(float(search.best_score_), 4),
        "search_best_std": round(float(search.cv_results_["std_test_score"][search.best_index_]), 4),
        "n_iter": int(n_iter),
        "tuning_seconds": elapsed,
    }


def oof_probabilities(estimator, X: pd.DataFrame, y: pd.Series, cv) -> np.ndarray:
    """Out-of-fold positive-class probabilities on the training split."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        prob = cross_val_predict(estimator, X, y, cv=cv, method="predict_proba", n_jobs=1)
    return np.asarray(prob)[:, 1]


def summarise_oof(name: str, y_train, oof_prob: np.ndarray) -> dict:
    """CV/OOF metrics for one candidate. The decision threshold comes from OOF predictions."""
    threshold = youden_threshold(y_train, oof_prob)
    metrics = compute_binary_metrics(y_train, oof_prob, threshold)
    return {
        "model": name,
        "cv_roc_auc": metrics["roc_auc"],
        "cv_pr_auc": metrics["pr_auc"],
        "oof_brier": metrics["brier_score"],
        "oof_log_loss": metrics["log_loss"],
        "oof_threshold": threshold,
        "oof_recall": metrics["recall"],
        "oof_specificity": metrics["specificity"],
        "oof_precision": metrics["precision"],
        "oof_f1": metrics["f1_score"],
        "oof_accuracy": metrics["accuracy"],
        "oof_brier_curve": [],  # filled later for the selected model only
        "_oof_prob": oof_prob,
    }


def make_soft_voting_ensemble(top: list[tuple[str, Pipeline]], random_state: int = 42) -> VotingClassifier:
    """Soft-voting ensemble of tuned pipelines (each pipeline keeps its own preprocessing)."""
    estimators = [(_slug(name), clone(est)) for name, est in top]
    return VotingClassifier(estimators=estimators, voting="soft", n_jobs=1)


# ---------------------------------------------------------------------------
# Calibration and threshold selection for the chosen algorithm
# ---------------------------------------------------------------------------
def _logit(p) -> np.ndarray:
    return scipy_logit(np.clip(np.asarray(p, dtype=float), 1e-6, 1.0 - 1e-6))


class ProbabilityCalibrator:
    """Picklable probability recalibration map fitted on out-of-fold predictions.

    * ``uncalibrated``: identity.
    * ``sigmoid``: Platt-style logistic recalibration of the logit(probability),
      fitted by maximum likelihood with a positive slope (a = exp(alpha) > 0) and
      a tiny ridge penalty for numerical stability.
    * ``isotonic``: monotone piecewise-linear (pool-adjacent-violators) mapping.
    """

    def __init__(self, method: str = "uncalibrated"):
        if method not in CALIBRATION_METHODS:
            raise ValueError(f"Unknown calibration method: {method!r}")
        self.method = method
        self.a = 1.0
        self.b = 0.0
        self.x_thresholds: list[float] = []
        self.y_thresholds: list[float] = []

    def fit(self, p_raw, y) -> "ProbabilityCalibrator":
        p = np.clip(np.asarray(p_raw, dtype=float).reshape(-1), 1e-6, 1.0 - 1e-6)
        y = np.asarray(y, dtype=float).reshape(-1)
        if self.method == "sigmoid":
            z = _logit(p)

            def negative_log_likelihood(params):
                alpha, b = float(params[0]), float(params[1])
                eta = np.exp(alpha) * z + b
                loss = np.logaddexp(0.0, eta) - y * eta
                return float(loss.mean() + 1e-4 * (alpha ** 2 + b ** 2))

            res = minimize(negative_log_likelihood, x0=np.array([0.0, 0.0]), method="BFGS")
            alpha, b = float(res.x[0]), float(res.x[1])
            self.a = float(np.exp(np.clip(alpha, -3.0, 3.0)))
            self.b = float(np.clip(b, -20.0, 20.0))
        elif self.method == "isotonic":
            iso = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip").fit(p, y)
            self.x_thresholds = [float(v) for v in np.atleast_1d(iso.X_thresholds_)]
            self.y_thresholds = [float(v) for v in np.atleast_1d(iso.y_thresholds_)]
        return self

    def transform(self, p_raw) -> np.ndarray:
        p = np.clip(np.asarray(p_raw, dtype=float), 0.0, 1.0)
        if self.method == "sigmoid":
            return expit(self.a * _logit(p) + self.b)
        if self.method == "isotonic":
            if len(self.x_thresholds) == 0:
                return p
            return np.interp(p, self.x_thresholds, self.y_thresholds)
        return p

    def describe(self) -> dict:
        """JSON-friendly description of the fitted map (for model transparency pages)."""
        if self.method == "sigmoid":
            return {"method": self.method, "slope_a": round(self.a, 4), "intercept_b": round(self.b, 4)}
        if self.method == "isotonic":
            return {"method": self.method, "n_knots": len(self.x_thresholds)}
        return {"method": self.method}


class CalibratedProbabilityClassifier(ClassifierMixin, BaseEstimator):
    """Single fitted estimator + probability recalibration map.

    ``predict_proba`` evaluates the base estimator once and passes its positive-class
    probability through the calibrator. This keeps inference (and each perturbed row
    of a SHAP explanation) at the cost of one base-model call.
    """

    def __init__(self, estimator=None, calibrator=None):
        self.estimator = estimator
        self.calibrator = calibrator

    def fit(self, X, y):
        base = clone(self.estimator).fit(X, y)
        self.estimator_ = base
        self.calibrator_ = self.calibrator if self.calibrator is not None else ProbabilityCalibrator("uncalibrated")
        self.classes_ = getattr(base, "classes_", np.array([0, 1]))
        return self

    def predict_proba(self, X):
        base = self.estimator_ if hasattr(self, "estimator_") else self.estimator
        cal = self.calibrator_ if hasattr(self, "calibrator_") else (
            self.calibrator if self.calibrator is not None else ProbabilityCalibrator("uncalibrated")
        )
        p = np.asarray(base.predict_proba(X), dtype=float)[:, 1]
        p = np.clip(cal.transform(p), 0.0, 1.0)
        return np.column_stack([1.0 - p, p])

    def predict(self, X):
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)

    @property
    def base_estimator(self):
        return self.estimator_ if hasattr(self, "estimator_") else self.estimator


def _calibration_metrics(y_true, oof: np.ndarray) -> dict:
    return {
        "brier": round(float(brier_score_loss(y_true, oof)), 4),
        "log_loss": round(float(log_loss(y_true, np.clip(oof, 1e-6, 1 - 1e-6), labels=[0, 1])), 4),
        "roc_auc": round(float(roc_auc_score(y_true, oof)), 4),
        "pr_auc": round(float(average_precision_score(y_true, oof)), 4),
    }


def select_calibration(
    estimator,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    cv,
    cv_inner: int = 5,
    random_state: int = 42,
    verbose: bool = True,
) -> dict:
    """Compare calibration maps with nested out-of-fold predictions on the training split.

    1. Base estimator out-of-fold probabilities are computed once with the outer CV.
    2. For sigmoid / isotonic, a calibrator is fitted on the out-of-fold predictions of
       all other folds and evaluated on the held-out fold (so the Brier comparison is
       not optimistic). Uncalibrated uses the raw out-of-fold probabilities.
    3. Lowest OOF Brier wins (tie-break: log loss, then the simpler method).
    4. The winning calibrator is fitted on all training out-of-fold predictions and
       wrapped around a single base estimator fitted on the full training split.
    """
    y_arr = np.asarray(y_train).reshape(-1)
    base_oof = np.asarray(oof_probabilities(estimator, X_train, y_train, cv), dtype=float).reshape(-1)
    splits = list(cv.split(X_train, y_train))
    results = {}
    for method in CALIBRATION_METHODS:
        if method == "uncalibrated":
            oof = base_oof.copy()
        else:
            oof = np.zeros(len(y_arr), dtype=float)
            for tr, te in splits:
                calibrator_fold = ProbabilityCalibrator(method).fit(base_oof[tr], y_arr[tr])
                oof[te] = calibrator_fold.transform(base_oof[te])
        row = _calibration_metrics(y_arr, oof)
        row["oof"] = oof
        results[method] = row
        if verbose:
            print(f"  calibration={method:12s} OOF Brier={row['brier']:.4f} log-loss={row['log_loss']:.4f} ROC-AUC={row['roc_auc']:.4f}", flush=True)
    # Lowest OOF Brier wins; tie-break by log loss, preferring the simpler method.
    best_method = min(
        CALIBRATION_METHODS,
        key=lambda m: (results[m]["brier"], results[m]["log_loss"], CALIBRATION_METHODS.index(m)),
    )
    oof = results[best_method]["oof"]
    threshold = youden_threshold(y_train, oof)
    summary = {m: {k: v for k, v in results[m].items() if k != "oof"} for m in CALIBRATION_METHODS}
    calibrator = ProbabilityCalibrator(best_method).fit(base_oof, y_arr)
    if verbose:
        print(f"  Selected calibration: {best_method}; threshold (Youden J on OOF) = {threshold:.4f}", flush=True)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fitted_base = clone(estimator).fit(X_train, y_train)
    final_estimator = CalibratedProbabilityClassifier(estimator=fitted_base, calibrator=calibrator)
    final_estimator.calibrator_ = calibrator
    final_estimator.classes_ = getattr(fitted_base, "classes_", np.array([0, 1]))
    return {
        "method": best_method,
        "estimator": final_estimator,
        "calibrator": calibrator,
        "base_oof": base_oof,
        "oof_prob": oof,
        "threshold": threshold,
        "comparison": summary,
        "cv_inner": cv_inner,
    }
