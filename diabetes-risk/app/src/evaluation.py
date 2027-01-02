"""Evaluation metrics, calibration checks, subgroup fairness analysis and figures."""
from __future__ import annotations

import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.calibration import calibration_curve  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.metrics import (  # noqa: E402
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    log_loss,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

PALETTE = {
    "primary": "#0e7490",
    "secondary": "#475569",
    "accent": "#b45309",
    "good": "#15803d",
    "bad": "#b91c1c",
    "grid": "#e2e8f0",
}


def _r(value, digits: int = 4):
    if value is None:
        return None
    if isinstance(value, (int, np.integer)):
        return int(value)
    value = float(value)
    if math.isnan(value) or math.isinf(value):
        return None
    return round(value, digits)


# ---------------------------------------------------------------------------
# Threshold selection and core metrics
# ---------------------------------------------------------------------------
def youden_threshold(y_true, y_prob, low: float = 0.05, high: float = 0.95) -> float:
    """Choose a probability threshold by maximising Youden's J (TPR - FPR).

    Youden's J (Youden, 1950) gives equal weight to sensitivity and specificity.
    It is computed ONLY on out-of-fold training predictions, never on the test set.
    """
    y_true = np.asarray(y_true).astype(int)
    y_prob = np.asarray(y_prob, dtype=float)
    fpr, tpr, thresholds = roc_curve(y_true, y_prob)
    j = tpr - fpr
    finite = np.isfinite(thresholds)
    if not finite.any():
        return 0.5
    j_finite = np.where(finite, j, -np.inf)
    best_idx = int(np.argmax(j_finite))
    threshold = float(np.clip(thresholds[best_idx], low, high))
    return round(threshold, 4)


def compute_binary_metrics(y_true, y_prob, threshold: float) -> dict:
    """Threshold-based and threshold-free metrics for the positive (diabetes) class."""
    y_true = np.asarray(y_true).astype(int)
    y_prob = np.asarray(y_prob, dtype=float)
    preds = (y_prob >= threshold).astype(int)

    tn, fp, fn, tp = confusion_matrix(y_true, preds, labels=[0, 1]).ravel()
    sensitivity = tp / (tp + fn) if (tp + fn) else 0.0
    specificity = tn / (tn + fp) if (tn + fp) else 0.0
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    npv = tn / (tn + fn) if (tn + fn) else 0.0
    fpr = fp / (fp + tn) if (fp + tn) else 0.0
    fnr = fn / (fn + tp) if (fn + tp) else 0.0

    two_classes = len(np.unique(y_true)) == 2
    metrics = {
        "threshold": _r(threshold),
        "n": int(len(y_true)),
        "positives": int(y_true.sum()),
        "prevalence": _r(y_true.mean()),
        "accuracy": _r(accuracy_score(y_true, preds)),
        "balanced_accuracy": _r(0.5 * (sensitivity + specificity)),
        "precision": _r(precision),
        "npv": _r(npv),
        "recall": _r(sensitivity),
        "sensitivity": _r(sensitivity),
        "specificity": _r(specificity),
        "f1_score": _r(f1_score(y_true, preds, zero_division=0)),
        "fpr": _r(fpr),
        "fnr": _r(fnr),
        "predicted_positive_rate": _r(preds.mean()),
        "roc_auc": _r(roc_auc_score(y_true, y_prob)) if two_classes else None,
        "pr_auc": _r(average_precision_score(y_true, y_prob)) if two_classes else None,
        "brier_score": _r(brier_score_loss(y_true, y_prob)),
        "log_loss": _r(log_loss(y_true, np.clip(y_prob, 1e-6, 1 - 1e-6), labels=[0, 1])),
        "confusion_matrix": [[int(tn), int(fp)], [int(fn), int(tp)]],
        "tp": int(tp), "fp": int(fp), "tn": int(tn), "fn": int(fn),
    }
    return metrics


def calibration_table(y_true, y_prob, n_bins: int = 5) -> list[dict]:
    """Reliability table using quantile bins (equal number of predictions per bin)."""
    y_true = np.asarray(y_true).astype(int)
    y_prob = np.asarray(y_prob, dtype=float)
    quantiles = np.unique(np.quantile(y_prob, np.linspace(0, 1, n_bins + 1)))
    if len(quantiles) < 3:
        return [{
            "bin": 1, "n": int(len(y_prob)),
            "mean_predicted": round(float(y_prob.mean()), 4),
            "observed_rate": round(float(y_true.mean()), 4),
        }]
    bin_idx = np.clip(np.digitize(y_prob, quantiles[1:-1], right=True), 0, len(quantiles) - 2)
    rows = []
    for b in range(len(quantiles) - 1):
        mask = bin_idx == b
        if mask.sum() == 0:
            continue
        rows.append({
            "bin": int(b + 1),
            "n": int(mask.sum()),
            "mean_predicted": round(float(y_prob[mask].mean()), 4),
            "observed_rate": round(float(y_true[mask].mean()), 4),
        })
    return rows


def calibration_summary(y_true, y_prob) -> dict:
    """Brier score, log loss, ECE (equal-width bins over predicted probability) and slope/intercept."""
    y_true = np.asarray(y_true).astype(int)
    y_prob = np.clip(np.asarray(y_prob, dtype=float), 1e-6, 1 - 1e-6)

    # Expected calibration error with 5 quantile bins
    table = calibration_table(y_true, y_prob, n_bins=5)
    n = len(y_true)
    ece = sum(row["n"] / n * abs(row["mean_predicted"] - row["observed_rate"]) for row in table)

    slope = intercept = None
    if len(np.unique(y_true)) == 2:
        logit = np.log(y_prob / (1 - y_prob)).reshape(-1, 1)
        try:
            lr = LogisticRegression(C=1e6, max_iter=1000).fit(logit, y_true)
            slope = _r(lr.coef_[0][0], 3)
            intercept = _r(lr.intercept_[0], 3)
        except Exception:  # pragma: no cover - degenerate input
            pass
    return {
        "brier_score": _r(brier_score_loss(y_true, y_prob)),
        "log_loss": _r(log_loss(y_true, y_prob, labels=[0, 1])),
        "expected_calibration_error": _r(ece),
        "calibration_slope": slope,
        "calibration_intercept_logit": intercept,
        "mean_predicted": _r(y_prob.mean()),
        "observed_rate": _r(y_true.mean()),
        "reliability_bins": table,
    }


# ---------------------------------------------------------------------------
# Subgroup / fairness evaluation
# ---------------------------------------------------------------------------
def _fnr_fpr(y_true, y_prob, threshold):
    preds = (y_prob >= threshold).astype(int)
    pos = y_true == 1
    neg = y_true == 0
    fnr = float((preds[pos] == 0).mean()) if pos.any() else None
    fpr = float((preds[neg] == 1).mean()) if neg.any() else None
    tpr = 1 - fnr if fnr is not None else None
    tnr = 1 - fpr if fpr is not None else None
    precision = float(y_true[preds == 1].mean()) if (preds == 1).any() else 0.0
    return fnr, fpr, tpr, tnr, precision, float(preds.mean())


def subgroup_analysis(
    y_true,
    y_prob,
    groups,
    threshold: float,
    group_order: tuple[str, str] = ("Male", "Female"),
    n_boot: int = 500,
    seed: int = 42,
) -> dict:
    """Metrics per group and fairness gaps (second group minus first group).

    Gaps reported: false-negative-rate gap, false-positive-rate gap, equalized-odds
    gap (max of |FNR gap| and |FPR gap|), demographic-parity difference (predicted
    positive rate gap) and AUC gap. Bootstrap 95% percentile intervals (stratified
    within group, resampling rows) communicate the uncertainty of the two gaps.
    """
    y_true = np.asarray(y_true).astype(int)
    y_prob = np.asarray(y_prob, dtype=float)
    groups = np.asarray(groups)
    group_metrics = {}
    for g in group_order:
        mask = groups == g
        if mask.sum() == 0:
            group_metrics[g] = {"n": 0}
            continue
        sub = compute_binary_metrics(y_true[mask], y_prob[mask], threshold)
        group_metrics[g] = {
            "n": int(mask.sum()), "positives": int(y_true[mask].sum()),
            "prevalence": _r(y_true[mask].mean()),
            "roc_auc": sub["roc_auc"], "pr_auc": sub["pr_auc"],
            "sensitivity": sub["sensitivity"], "specificity": sub["specificity"],
            "recall": sub["recall"], "precision": sub["precision"],
            "f1_score": sub["f1_score"], "accuracy": sub["accuracy"],
            "fnr": sub["fnr"], "fpr": sub["fpr"],
            "brier_score": sub["brier_score"],
            "predicted_positive_rate": sub["predicted_positive_rate"],
            "confusion_matrix": sub["confusion_matrix"],
        }

    g0, g1 = group_order
    m0, m1 = group_metrics.get(g0, {}), group_metrics.get(g1, {})
    fairness: dict = {"reference_group": g0, "comparison_group": g1, "threshold": threshold}

    def _gap(key):
        if m0.get(key) is None or m1.get(key) is None:
            return None
        return _r(m1[key] - m0[key])

    fairness["fnr_gap"] = _gap("fnr")
    fairness["fpr_gap"] = _gap("fpr")
    fairness["tpr_gap"] = _gap("sensitivity")
    fairness["sensitivity_gap"] = _gap("sensitivity")
    fairness["specificity_gap"] = _gap("specificity")
    fairness["auc_gap"] = _gap("roc_auc")
    fairness["demographic_parity_difference"] = _gap("predicted_positive_rate")
    if fairness["fnr_gap"] is not None and fairness["fpr_gap"] is not None:
        fairness["equalized_odds_gap"] = _r(max(abs(fairness["fnr_gap"]), abs(fairness["fpr_gap"])))
    else:
        fairness["equalized_odds_gap"] = None
    if fairness["auc_gap"] is not None:
        fairness["auc_gap_abs"] = _r(abs(fairness["auc_gap"]))

    # Bootstrap CIs for FNR and FPR gaps (row-level resampling within each group).
    rng = np.random.default_rng(seed)
    masks = {g: groups == g for g in group_order}
    boot_fnr, boot_fpr, boot_auc = [], [], []
    if all(masks[g].sum() > 0 for g in group_order):
        for _ in range(n_boot):
            vals = {}
            ok = True
            for g in group_order:
                idx_pool = np.flatnonzero(masks[g])
                idx = rng.choice(idx_pool, size=len(idx_pool), replace=True)
                yt, yp = y_true[idx], y_prob[idx]
                if yt.min() == yt.max():
                    ok = False
                    break
                fnr, fpr, *_ = _fnr_fpr(yt, yp, threshold)
                if fnr is None or fpr is None:
                    ok = False
                    break
                vals[g] = (fnr, fpr, roc_auc_score(yt, yp))
            if not ok:
                continue
            a, b = vals[g0], vals[g1]
            boot_fnr.append(b[0] - a[0])
            boot_fpr.append(b[1] - a[1])
            boot_auc.append(b[2] - a[2])

    def _ci(samples):
        if len(samples) < 30:
            return None
        arr = np.asarray(samples)
        return [_r(np.quantile(arr, 0.025)), _r(np.quantile(arr, 0.975))]

    fairness["fnr_gap_ci95"] = _ci(boot_fnr)
    fairness["fpr_gap_ci95"] = _ci(boot_fpr)
    fairness["auc_gap_ci95"] = _ci(boot_auc)
    fairness["bootstrap_samples_used"] = len(boot_fnr)
    fairness["notes"] = [
        "Gaps are comparison-group minus reference-group (Female minus Male).",
        "Fairness gaps are descriptive for one test split; bootstrap intervals quantify sampling uncertainty only.",
        "Equalized odds gap = max(|FNR gap|, |FPR gap|). Demographic parity difference = |predicted positive rate gap|.",
        "Small subgroup counts limit precision; subgroup performance should be re-checked on external data before any deployment.",
    ]
    return {"groups": group_metrics, "fairness": fairness}


# ---------------------------------------------------------------------------
# Figures (matplotlib, saved as PNG for the dashboards)
# ---------------------------------------------------------------------------
def _save(fig, out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out_path, dpi=130, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def plot_model_comparison(results: list[dict], out_path: Path, title: str) -> None:
    rows = [r for r in results if r.get("cv_roc_auc") is not None]
    rows = sorted(rows, key=lambda r: r["cv_roc_auc"])
    names = [r["model"] for r in rows]
    y = np.arange(len(rows))
    fig, ax = plt.subplots(figsize=(7.6, max(3.4, 0.38 * len(rows) + 1.2)))
    ax.barh(y + 0.19, [r["cv_roc_auc"] for r in rows], height=0.36, color=PALETTE["primary"], label="CV ROC-AUC")
    ax.barh(y - 0.19, [r["cv_pr_auc"] for r in rows], height=0.36, color="#94a3b8", label="CV PR-AUC")
    ax.set_yticks(y, names, fontsize=8.5)
    ax.set_xlim(0.5, 1.0)
    ax.set_xlabel("Cross-validated score (training folds only)")
    ax.set_title(title, fontsize=11, loc="left", fontweight="bold")
    ax.grid(axis="x", color=PALETTE["grid"])
    ax.set_axisbelow(True)
    ax.legend(loc="lower right", fontsize=8, frameon=False)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    _save(fig, out_path)


def plot_roc_curve(y_true, y_prob, out_path: Path, title: str, auc: float | None = None) -> None:
    fpr, tpr, _ = roc_curve(y_true, y_prob)
    fig, ax = plt.subplots(figsize=(5.2, 4.4))
    ax.plot(fpr, tpr, color=PALETTE["primary"], lw=2.2, label=f"Model (AUC = {auc:.3f})" if auc is not None else "Model")
    ax.plot([0, 1], [0, 1], linestyle="--", color="#94a3b8", lw=1.2, label="Chance")
    ax.set_xlabel("False positive rate (1 - specificity)")
    ax.set_ylabel("True positive rate (sensitivity)")
    ax.set_title(title, fontsize=11, loc="left", fontweight="bold")
    ax.legend(loc="lower right", frameon=False, fontsize=8.5)
    ax.grid(color=PALETTE["grid"])
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    _save(fig, out_path)


def plot_pr_curve(y_true, y_prob, out_path: Path, title: str, ap: float | None = None) -> None:
    precision, recall, _ = precision_recall_curve(y_true, y_prob)
    baseline = float(np.mean(y_true))
    fig, ax = plt.subplots(figsize=(5.2, 4.4))
    ax.plot(recall, precision, color=PALETTE["accent"], lw=2.2, label=f"Model (PR-AUC = {ap:.3f})" if ap is not None else "Model")
    ax.axhline(baseline, linestyle="--", color="#94a3b8", lw=1.2, label=f"Prevalence = {baseline:.3f}")
    ax.set_xlabel("Recall (sensitivity)")
    ax.set_ylabel("Precision (positive predictive value)")
    ax.set_title(title, fontsize=11, loc="left", fontweight="bold")
    ax.set_ylim(0, 1.02)
    ax.legend(loc="lower left", frameon=False, fontsize=8.5)
    ax.grid(color=PALETTE["grid"])
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    _save(fig, out_path)


def plot_calibration(y_true, y_prob, out_path: Path, title: str) -> None:
    table = calibration_table(y_true, y_prob, n_bins=5)
    x = [row["mean_predicted"] for row in table]
    y = [row["observed_rate"] for row in table]
    fig, ax = plt.subplots(figsize=(5.2, 4.4))
    ax.plot([0, 1], [0, 1], linestyle="--", color="#94a3b8", lw=1.2, label="Perfect calibration")
    ax.plot(x, y, marker="o", color=PALETTE["primary"], lw=2.2, label="Selected model (test set)")
    for xi, yi, row in zip(x, y, table):
        ax.annotate(f"n={row['n']}", (xi, yi), textcoords="offset points", xytext=(0, 8), ha="center", fontsize=7.5, color="#475569")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_xlabel("Mean predicted probability")
    ax.set_ylabel("Observed proportion with outcome")
    ax.set_title(title, fontsize=11, loc="left", fontweight="bold")
    ax.legend(loc="upper left", frameon=False, fontsize=8.5)
    ax.grid(color=PALETTE["grid"])
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    _save(fig, out_path)


def plot_confusion(y_true, y_pred, out_path: Path, title: str, labels=("No (0)", "Yes (1)")) -> None:
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    fig, ax = plt.subplots(figsize=(4.6, 3.9))
    im = ax.imshow(cm, cmap="Blues")
    for i in range(2):
        for j in range(2):
            ax.text(j, i, f"{cm[i, j]}", ha="center", va="center", fontsize=15,
                    color="white" if cm[i, j] > cm.max() * 0.55 else "#0f172a", fontweight="bold")
    ax.set_xticks([0, 1], labels)
    ax.set_yticks([0, 1], labels)
    ax.set_xlabel("Predicted label")
    ax.set_ylabel("True label")
    ax.set_title(title, fontsize=11, loc="left", fontweight="bold")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    _save(fig, out_path)


def comparison_dataframe(results: list[dict]) -> pd.DataFrame:
    columns = [
        "model", "cv_roc_auc", "cv_roc_auc_std", "cv_pr_auc", "oof_brier", "oof_log_loss",
        "oof_threshold", "oof_recall", "oof_specificity", "oof_precision", "oof_f1",
        "selected", "tuning_seconds",
    ]
    rows = []
    for r in results:
        rows.append({c: r.get(c) for c in columns})
    return pd.DataFrame(rows).sort_values("cv_roc_auc", ascending=False, na_position="last")
