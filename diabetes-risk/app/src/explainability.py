"""SHAP-based explainability (global importance and individual explanations).

Method
------
* Local explanation: SHAP values are estimated with shap.PermutationExplainer
  (interventional feature perturbation) against a single reference profile - the
  median of the training features. Predictions are the model's probability of
  the positive class, so SHAP values are in probability units and sum to
  (predicted probability - baseline probability). This is model-agnostic, so the
  same method works for linear models, SVM, EBM, boosting models, the calibrated
  model wrapper and the soft-voting ensemble.
* If SHAP cannot be constructed or fails at run time, the code falls back to a
  one-at-a-time occlusion explanation (replace a feature with its reference
  value and measure the probability change) and records method="occlusion".
* Global importance: mean absolute SHAP value over a sample of test rows,
  computed once at training time and stored in models/explainability.json.

SHAP explains the model's output. It does not show causation and does not prove
that changing a feature changes a person's real-world risk.
"""
from __future__ import annotations

import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

EXPLANATION_NOTES = [
    "SHAP values describe how the model used each input relative to a typical reference profile (training medians).",
    "A positive value means the feature pushed the model's estimated probability up; a negative value pushed it down.",
    "Feature importance and SHAP explain model behaviour only. They do not prove causation or that changing a factor will change your real risk.",
    "Contributions are calculated for this model and dataset; a different model or population can rely on different features.",
]


def predict_positive_proba(model, X: pd.DataFrame) -> np.ndarray:
    return np.asarray(model.predict_proba(X))[:, 1]


def reference_profile(X_train: pd.DataFrame, feature_names) -> dict:
    """Median of each training feature (of observed values); used as the SHAP reference profile."""
    return {c: float(np.nanmedian(np.asarray(X_train[c], dtype=float))) for c in feature_names}


def _predict_fn(model, feature_names):
    cols = list(feature_names)

    def fn(z):
        arr = np.asarray(z, dtype=float)
        if arr.ndim == 1:
            arr = arr.reshape(1, -1)
        return predict_positive_proba(model, pd.DataFrame(arr, columns=cols))

    return fn


class ShapExplainer:
    """Model-agnostic probability-scale SHAP explainer with occlusion fallback."""

    def __init__(self, model, feature_names, reference_row: dict, seed: int = 42):
        self.model = model
        self.feature_names = list(feature_names)
        self.reference_dict = {c: float(reference_row[c]) for c in self.feature_names}
        self.reference = np.asarray([[self.reference_dict[c] for c in self.feature_names]], dtype=float)
        self.seed = int(seed)
        self.predict_fn = _predict_fn(model, self.feature_names)
        self.base_probability = float(self.predict_fn(self.reference)[0])
        # Each random permutation costs (2 * n_features + 1) model evaluations.
        # 12 permutations (capped at the exhaustive 2^n + 2n budget) is a good
        # accuracy/speed trade-off: stable local values and a global explanation
        # over 50 test rows in about a minute.
        n = len(self.feature_names)
        self.n_permutations = 12
        self.max_evals = min(2 ** n + 2 * n, 1024, self.n_permutations * (2 * n + 1))
        self._explainer = None
        self._shap_error = None
        self.method = "permutation_shap"
        try:
            import shap  # imported lazily so the rest of the app works without it

            self._explainer = shap.PermutationExplainer(self.predict_fn, self.reference, seed=self.seed)
        except Exception as exc:  # pragma: no cover - depends on optional library state
            self._shap_error = f"{type(exc).__name__}: {exc}"
            self.method = "occlusion"

    def _occlusion_row(self, row: np.ndarray) -> np.ndarray:
        base = float(self.predict_fn(row.reshape(1, -1))[0])
        vals = np.zeros(len(self.feature_names), dtype=float)
        for i in range(len(self.feature_names)):
            perturbed = row.copy()
            perturbed[i] = self.reference[0, i]
            vals[i] = base - float(self.predict_fn(perturbed.reshape(1, -1))[0])
        return vals

    def explain_row(self, x_row) -> np.ndarray:
        """SHAP values (in probability units) for one raw feature row."""
        row = np.asarray(x_row, dtype=float).reshape(-1)
        if len(row) != len(self.feature_names):
            raise ValueError(f"Expected {len(self.feature_names)} features, got {len(row)}")
        if self._explainer is not None:
            try:
                sv = self._explainer(row.reshape(1, -1), max_evals=self.max_evals, silent=True)
                vals = np.asarray(sv.values, dtype=float).reshape(-1)
                if vals.shape[0] == len(self.feature_names) and np.all(np.isfinite(vals)):
                    self.method = "permutation_shap"
                    return vals
            except Exception as exc:  # pragma: no cover - runtime fallback
                self._shap_error = f"{type(exc).__name__}: {exc}"
        self.method = "occlusion"
        return self._occlusion_row(row)

    def explain_matrix(self, X: np.ndarray) -> np.ndarray:
        rows = [self.explain_row(row) for row in np.asarray(X, dtype=float)]
        return np.vstack(rows) if rows else np.zeros((0, len(self.feature_names)))


def local_explanation(explainer: ShapExplainer, feature_values: dict, display_values: dict | None = None,
                      top_k: int | None = None) -> dict:
    """Explain one prediction and return a JSON-friendly structure.

    feature_values: raw model inputs in training order/names.
    display_values: optional user-facing values (e.g. "Male" for Sex=1).
    """
    names = explainer.feature_names
    row = np.asarray([feature_values[c] for c in names], dtype=float)
    vals = explainer.explain_row(row)
    predicted = float(explainer.predict_fn(row.reshape(1, -1))[0])
    display_values = display_values or {}
    contributions = []
    for name, value, sv in zip(names, row, vals):
        contributions.append({
            "feature": name,
            "value": display_values.get(name, float(value)),
            "shap": round(float(sv), 5),
            "abs_shap": round(abs(float(sv)), 5),
            "direction": "increases" if sv > 0 else ("decreases" if sv < 0 else "neutral"),
        })
    contributions.sort(key=lambda d: d["abs_shap"], reverse=True)
    if top_k is not None:
        contributions = contributions[:top_k]
    return {
        "method": explainer.method,
        "baseline_probability": round(explainer.base_probability, 5),
        "predicted_probability": round(predicted, 5),
        "contributions": contributions,
        "note": (
            "Contributions are SHAP values in probability units relative to the training-median "
            "reference profile. Positive values raise the estimated probability, negative values lower it. "
            "They describe model behaviour, not causation."
        ),
    }


def compute_global_explanation(
    model,
    feature_names,
    X_train: pd.DataFrame,
    X_eval: pd.DataFrame,
    seed: int = 42,
    max_rows: int = 60,
) -> tuple[dict, ShapExplainer, np.ndarray, np.ndarray]:
    """Compute mean |SHAP| on a sample of evaluation rows (called once at training time)."""
    reference = reference_profile(X_train, feature_names)
    explainer = ShapExplainer(model, feature_names, reference, seed=seed)
    n = min(max_rows, len(X_eval))
    sample = X_eval.sample(n=n, random_state=seed) if n < len(X_eval) else X_eval.copy()
    X_sample = sample[list(feature_names)].astype(float).to_numpy()
    import time as _time

    _t0 = _time.time()
    shap_matrix = explainer.explain_matrix(X_sample)
    print(
        f"    SHAP ({explainer.method}) over {n} rows x {len(feature_names)} features: "
        f"{_time.time() - _t0:.1f}s",
        flush=True,
    )
    mean_abs = np.abs(shap_matrix).mean(axis=0)
    mean_signed = shap_matrix.mean(axis=0)
    total = float(mean_abs.sum()) or 1.0
    importance = []
    for i, name in enumerate(feature_names):
        importance.append({
            "feature": name,
            "mean_abs_shap": round(float(mean_abs[i]), 5),
            "mean_signed_shap": round(float(mean_signed[i]), 5),
            "share": round(float(mean_abs[i] / total), 4),
            "direction": "increases" if mean_signed[i] > 0 else ("decreases" if mean_signed[i] < 0 else "neutral"),
        })
    importance.sort(key=lambda d: d["mean_abs_shap"], reverse=True)
    payload = {
        "method": explainer.method,
        "reference_profile": {c: round(float(reference[c]), 4) for c in feature_names},
        "base_probability": round(float(explainer.base_probability), 5),
        "sample_size": int(n),
        "global_importance": importance,
        "notes": EXPLANATION_NOTES,
        "generated_with_seed": int(seed),
    }
    return payload, explainer, shap_matrix, X_sample  # type: ignore[return-value]


def plot_shap_beeswarm(shap_matrix, X_values, feature_names, out_path: Path, title: str) -> None:
    """Compact SHAP summary plot: one dot per sampled row and feature (probability units)."""
    shap_matrix = np.asarray(shap_matrix, dtype=float)
    X_values = np.asarray(X_values, dtype=float)
    order = np.argsort(np.abs(shap_matrix).mean(axis=0))  # ascending -> bottom to top
    labels = [feature_names[i] for i in order]
    fig, ax = plt.subplots(figsize=(7.2, max(3.2, 0.45 * len(order) + 1.3)))
    rng = np.random.default_rng(0)
    for pos, idx in enumerate(order):
        col = shap_matrix[:, idx]
        raw = X_values[:, idx]
        if np.nanstd(raw) > 0:
            ranks = pd.Series(raw).rank(pct=True).to_numpy()
        else:
            ranks = np.full(len(raw), 0.5)
        jitter = rng.uniform(-0.16, 0.16, size=len(col))
        ax.scatter(col, np.full(len(col), pos) + jitter, c=ranks, cmap="coolwarm", vmin=0, vmax=1,
                   s=18, alpha=0.85, edgecolors="none")
    ax.axvline(0, color="#64748b", lw=1.0, linestyle="--")
    ax.set_yticks(np.arange(len(order)), labels, fontsize=9)
    ax.set_xlabel("SHAP value (change in estimated probability)")
    ax.set_title(title, fontsize=11, loc="left", fontweight="bold")
    ax.grid(axis="x", color="#e2e8f0")
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    sm = plt.cm.ScalarMappable(cmap="coolwarm", norm=plt.Normalize(0, 1))
    cbar = fig.colorbar(sm, ax=ax, fraction=0.035, pad=0.02)
    cbar.set_ticks([0, 1])
    cbar.set_ticklabels(["Low", "High"])
    cbar.set_label("Feature value (within-sample percentile)", fontsize=8)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out_path, dpi=130, bbox_inches="tight", facecolor="white")
    plt.close(fig)
