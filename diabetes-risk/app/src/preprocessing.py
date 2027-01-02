"""Leakage-free preprocessing pipelines.

Every learned preprocessing step (median imputation, optional log transform,
standardisation) lives inside the scikit-learn Pipeline that is fitted inside
each cross-validation fold. Nothing is fitted on validation or test data.
"""
from __future__ import annotations

from typing import Iterable, Sequence

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


class Log1pColumns(BaseEstimator, TransformerMixin):
    """Apply log1p to selected columns (by position) after imputation.

    Used for skewed positive variables such as serum insulin so that linear and
    distance-based models are not dominated by a few extreme values. Tree
    models are invariant to this monotonic transformation.
    """

    def __init__(self, columns: Sequence[int] | None = None):
        # Keep the parameter exactly as passed so sklearn.base.clone works.
        self.columns = columns

    def fit(self, X, y=None):
        self.n_features_in_ = np.asarray(X).shape[1]
        return self

    def transform(self, X):
        arr = np.array(X, dtype=float, copy=True)
        for idx in (self.columns or []):
            arr[:, idx] = np.log1p(np.clip(arr[:, idx], 0, None))
        return arr

    def get_feature_names_out(self, input_features=None):
        if input_features is None:
            input_features = [f"x{i}" for i in range(self.n_features_in_)]
        return np.asarray(input_features, dtype=object)


def build_preprocessor(feature_names: Sequence[str], log_features: Iterable[str] = ()) -> Pipeline:
    """Median imputation -> optional log1p -> standardisation (all inside CV folds)."""
    names = list(feature_names)
    log_idx = [names.index(c) for c in log_features if c in names]
    steps: list[tuple[str, object]] = [("imputer", SimpleImputer(strategy="median"))]
    if log_idx:
        steps.append(("log1p", Log1pColumns(columns=log_idx)))
    steps.append(("scaler", StandardScaler()))
    return Pipeline(steps)


def build_pipeline(estimator, feature_names: Sequence[str], log_features: Iterable[str] = ()) -> Pipeline:
    """Wrap an estimator with the preprocessing pipeline: ("prep", ...) -> ("model", estimator)."""
    return Pipeline([
        ("prep", build_preprocessor(feature_names, log_features)),
        ("model", estimator),
    ])


def make_feature_frame(values: dict, feature_names: Sequence[str]) -> pd.DataFrame:
    """Build a one-row DataFrame with columns in the exact training order."""
    missing = [c for c in feature_names if c not in values]
    if missing:
        raise ValueError(f"Missing model input(s): {missing}")
    return pd.DataFrame([[values[c] for c in feature_names]], columns=list(feature_names))
