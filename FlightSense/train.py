"""Train FlightSense clustering and multi-model supervised delay predictors."""

from __future__ import annotations

from pathlib import Path
import argparse
import joblib
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor, RandomForestClassifier, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
    root_mean_squared_error,
    silhouette_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from dataset import DEFAULT_DATASET, engineer_airline_features, load_dataset

BASE_DIR = Path(__file__).resolve().parent
MODEL_DIR = BASE_DIR / "models"


def _make_preprocessor(categorical: list[str], numeric: list[str]) -> ColumnTransformer:
    return ColumnTransformer([
        (
            "cat",
            Pipeline([
                ("imputer", SimpleImputer(strategy="most_frequent")),
                ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
            ]),
            categorical,
        ),
        (
            "num",
            Pipeline([
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
            ]),
            numeric,
        ),
    ])


def train_kmeans(data: pd.DataFrame) -> tuple[pd.DataFrame, float]:
    features = engineer_airline_features(data)
    feature_cols = [
        "average_departure_delay",
        "average_arrival_delay",
        "delay_frequency",
        "cancellation_rate",
    ]
    scaler = StandardScaler()
    scaled = scaler.fit_transform(features[feature_cols])

    n_clusters = min(3, max(1, len(features)))
    model = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
    cluster_ids = model.fit_predict(scaled)
    features["cluster_id"] = cluster_ids

    centroid_profile = features.groupby("cluster_id")[feature_cols].mean()
    centroid_profile["risk_score"] = (
        centroid_profile["average_departure_delay"] * 0.35
        + centroid_profile["average_arrival_delay"] * 0.25
        + centroid_profile["delay_frequency"] * 0.25
        + centroid_profile["cancellation_rate"] * 0.15
    )
    ranked = centroid_profile["risk_score"].sort_values().index.tolist()
    label_names = ["Low Delay", "Medium Delay", "High Delay"] if n_clusters == 3 else [f"Tier {i+1}" for i in range(n_clusters)]
    label_map = {cid: label_names[idx] for idx, cid in enumerate(ranked)}
    features["cluster_label"] = features["cluster_id"].map(label_map)

    silhouette = float(silhouette_score(scaled, cluster_ids)) if len(features) > n_clusters >= 2 else 0.0

    joblib.dump(model, MODEL_DIR / "kmeans_model.joblib")
    joblib.dump(scaler, MODEL_DIR / "scaler.joblib")
    features.to_csv(MODEL_DIR / "airline_clusters.csv", index=False)

    print("=== K-Means Airline Clustering ===")
    print(f"Silhouette score: {silhouette:.3f}")
    print(features[["airline", "average_departure_delay", "delay_frequency", "cancellation_rate", "cluster_label"]].round(2).to_string(index=False))
    return features, silhouette


def _extract_feature_importance(pipeline: Pipeline, categorical: list[str], numeric: list[str]) -> list[dict]:
    """Aggregate one-hot encoded feature importances back to original column names."""
    pre = pipeline.named_steps["preprocessor"]
    est = pipeline.named_steps["model"]

    names: list[str] = []
    if categorical:
        enc = pre.named_transformers_["cat"].named_steps["encoder"]
        names.extend(enc.get_feature_names_out(categorical).tolist())
    names.extend(numeric)

    if hasattr(est, "feature_importances_"):
        weights = np.asarray(est.feature_importances_, dtype=float)
    elif hasattr(est, "coef_"):
        weights = np.abs(np.ravel(est.coef_))
    else:
        return []

    grouped: dict[str, float] = {}
    for name, w in zip(names, weights):
        base = name
        for cat in categorical:
            if name.startswith(cat + "_"):
                base = cat
                break
        grouped[base] = grouped.get(base, 0.0) + float(w)

    total = sum(grouped.values()) or 1.0
    items = [
        {"feature": k, "importance": round(v / total * 100, 2)}
        for k, v in sorted(grouped.items(), key=lambda kv: kv[1], reverse=True)
    ]
    return items


def train_supervised(data: pd.DataFrame) -> dict:
    categorical = [c for c in ["airline", "origin", "destination", "weather_severity", "airport_congestion"] if c in data.columns]
    numeric = [c for c in ["scheduled_hour", "distance_km", "day_of_week", "month", "historical_route_delay_min"] if c in data.columns]

    active = data[data["cancelled"] == 0].copy()
    X = active[categorical + numeric]
    y_cls = active["delayed_status"].astype(int)
    y_reg = active["departure_delay_min"].clip(lower=0).astype(float)

    stratify = y_cls if y_cls.nunique() > 1 else None
    Xc_train, Xc_test, yc_train, yc_test = train_test_split(X, y_cls, test_size=0.2, random_state=42, stratify=stratify)

    classifiers = {
        "Random Forest": RandomForestClassifier(
            n_estimators=220, max_depth=16, min_samples_leaf=2,
            class_weight="balanced", random_state=42, n_jobs=-1,
        ),
        "Hist Gradient Boosting": HistGradientBoostingClassifier(
            max_iter=200, max_depth=8, learning_rate=0.06,
            class_weight="balanced", random_state=42,
        ),
        "Logistic Regression": LogisticRegression(
            max_iter=600, class_weight="balanced", random_state=42,
        ),
    }

    cls_results = []
    best_cls_name, best_cls_score, best_cls_pipe, best_cm = None, -1.0, None, [[0, 0], [0, 0]]

    print("\n=== Classification Model Comparison (Delay >= 30 min) ===")
    for name, est in classifiers.items():
        pipe = Pipeline([
            ("preprocessor", _make_preprocessor(categorical, numeric)),
            ("model", est),
        ])
        pipe.fit(Xc_train, yc_train)
        preds = pipe.predict(Xc_test)
        proba = pipe.predict_proba(Xc_test)[:, 1] if hasattr(pipe, "predict_proba") and yc_test.nunique() > 1 else preds
        acc = float(accuracy_score(yc_test, preds))
        prec = float(precision_score(yc_test, preds, zero_division=0))
        rec = float(recall_score(yc_test, preds, zero_division=0))
        f1 = float(f1_score(yc_test, preds, zero_division=0))
        auc = float(roc_auc_score(yc_test, proba)) if yc_test.nunique() > 1 else acc
        cls_results.append({
            "model": name,
            "accuracy": round(acc, 4),
            "precision": round(prec, 4),
            "recall": round(rec, 4),
            "f1_score": round(f1, 4),
            "roc_auc": round(auc, 4),
        })
        print(f"  {name:24s} | Acc={acc:.3f} | Prec={prec:.3f} | Rec={rec:.3f} | F1={f1:.3f} | AUC={auc:.3f}")
        score = 0.6 * auc + 0.4 * f1
        if score > best_cls_score:
            best_cls_score = score
            best_cls_name = name
            best_cls_pipe = pipe
            best_cm = confusion_matrix(yc_test, preds, labels=[0, 1]).tolist()

    print(f"-> Selected Classifier: {best_cls_name}")

    Xr_train, Xr_test, yr_train, yr_test = train_test_split(X, y_reg, test_size=0.2, random_state=42)
    regressors = {
        "Random Forest": RandomForestRegressor(
            n_estimators=180, max_depth=16, min_samples_leaf=2,
            random_state=42, n_jobs=-1,
        ),
        "Hist Gradient Boosting": HistGradientBoostingRegressor(
            max_iter=200, max_depth=8, learning_rate=0.06, random_state=42,
        ),
        "Ridge Regression": Ridge(alpha=1.0),
    }

    reg_results = []
    best_reg_name, best_reg_mae, best_reg_pipe = None, float("inf"), None

    print("\n=== Regression Model Comparison (Delay Minutes) ===")
    for name, est in regressors.items():
        pipe = Pipeline([
            ("preprocessor", _make_preprocessor(categorical, numeric)),
            ("model", est),
        ])
        pipe.fit(Xr_train, yr_train)
        preds = np.clip(pipe.predict(Xr_test), 0, None)
        mae = float(mean_absolute_error(yr_test, preds))
        rmse = float(root_mean_squared_error(yr_test, preds))
        r2 = float(r2_score(yr_test, preds))
        reg_results.append({
            "model": name,
            "mae_min": round(mae, 2),
            "rmse_min": round(rmse, 2),
            "r2_score": round(r2, 4),
        })
        print(f"  {name:24s} | MAE={mae:.2f} min | RMSE={rmse:.2f} min | R2={r2:.3f}")
        if mae < best_reg_mae:
            best_reg_mae = mae
            best_reg_name = name
            best_reg_pipe = pipe

    print(f"-> Selected Regressor: {best_reg_name}")

    # Extract feature importance from the Random Forest pipeline (reliable & interpretable)
    rf_cls_pipe = None
    for name, est in classifiers.items():
        if name == best_cls_name and hasattr(est, "feature_importances_"):
            rf_cls_pipe = best_cls_pipe
            break
    if rf_cls_pipe is None:
        rf_cls_pipe = Pipeline([
            ("preprocessor", _make_preprocessor(categorical, numeric)),
            ("model", classifiers["Random Forest"]),
        ])
        rf_cls_pipe.fit(Xc_train, yc_train)

    feature_importance = _extract_feature_importance(rf_cls_pipe, categorical, numeric)

    joblib.dump(best_cls_pipe, MODEL_DIR / "delay_classifier.joblib")
    joblib.dump(best_reg_pipe, MODEL_DIR / "delay_duration.joblib")
    joblib.dump({"categorical": categorical, "numeric": numeric}, MODEL_DIR / "prediction_features.joblib")

    return {
        "best_classifier": best_cls_name,
        "best_regressor": best_reg_name,
        "classifier_comparison": cls_results,
        "regressor_comparison": reg_results,
        "confusion_matrix": best_cm,
        "feature_importance": feature_importance,
    }


def main():
    parser = argparse.ArgumentParser(description="Train FlightSense ML models")
    parser.add_argument("--input", default=str(DEFAULT_DATASET), help="Flight CSV path")
    args = parser.parse_args()

    data = load_dataset(args.input)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    airline_clusters, silhouette = train_kmeans(data)
    sup_metrics = train_supervised(data)

    summary = {
        "airlines": int(len(airline_clusters)),
        "records": int(len(data)),
        "active_records": int((data["cancelled"] == 0).sum()),
        "silhouette_score": round(float(silhouette), 4),
        "trained_at": pd.Timestamp.now().strftime("%Y-%m-%d %H:%M"),
        **sup_metrics,
    }
    joblib.dump(summary, MODEL_DIR / "training_summary.joblib")
    print(f"\nAll models and metrics saved in: {MODEL_DIR}")


if __name__ == "__main__":
    main()
