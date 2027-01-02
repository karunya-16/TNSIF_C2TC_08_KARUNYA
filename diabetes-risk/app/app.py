"""Flask application for the Diabetes Risk Assessment project.

Pathways
--------
* Female, not pregnant  -> Pima adult-female model (Pima dataset, women aged 21+).
* Male                  -> NHANES mixed-sex model (sex feature = Male, used for men).
* Female, pregnant      -> Pregnancy safety pathway (no ML prediction, screening guidance).

Run locally:
    python app.py            (development server on http://127.0.0.1:5000)
    flask --app app run      (Flask CLI)
"""
from __future__ import annotations

import hashlib
import hmac
import io
import json
import logging
import os
import secrets
import time
from datetime import datetime, timezone
from pathlib import Path

from werkzeug.security import check_password_hash

import joblib
import numpy as np
from flask import (
    Flask,
    abort,
    flash,
    jsonify,
    make_response,
    redirect,
    render_template,
    request,
    send_file,
    session,
    url_for,
)

import config
from src.datasets import data_quality_report
from src.explainability import ShapExplainer, local_explanation
from src.history import HistoryStore, new_client_token, utc_now_iso
from src.preprocessing import make_feature_frame
from src.recommendation_engine import (
    band_cutoffs,
    build_pregnancy_guidance,
    build_recommendations,
    pathway_display_name,
    pathway_short_name,
    risk_category,
)
from src.reporting import build_pdf_report
from src.validation import validate_assessment

logger = logging.getLogger(__name__)

PATHWAY_LABELS = {
    "pima_female": "Female · general assessment",
    "nhanes_male": "Male · general assessment",
    "pregnancy": "Pregnancy · screening guidance",
}

# ---------------------------------------------------------------------------
# Cached file / model access
# ---------------------------------------------------------------------------
class ModelRegistry:
    """Loads joblib bundles and JSON artefacts, reloading only when files change."""

    def __init__(self):
        self._bundles: dict[str, tuple[float, dict]] = {}
        self._explainers: dict[str, tuple[dict, ShapExplainer]] = {}
        self._json: dict[str, tuple[float, object]] = {}
        self._json_sources = {
            "metrics": config.METRICS_PATH,
            "explainability": config.EXPLAINABILITY_PATH,
            "training_config": config.TRAINING_CONFIG_PATH,
            "data_dictionary": config.DATA_DICTIONARY_PATH,
        }

    def model(self, key: str) -> dict | None:
        path = config.MODEL_FILES.get(key)
        if path is None or not Path(path).exists():
            return None
        mtime = Path(path).stat().st_mtime
        cached = self._bundles.get(key)
        if cached and cached[0] == mtime:
            return cached[1]
        try:
            bundle = joblib.load(path)
        except Exception as exc:  # pragma: no cover - corrupted artefact
            logger.exception("Could not load model bundle %s: %s", path, exc)
            return None
        self._bundles[key] = (mtime, bundle)
        self._explainers.pop(key, None)
        return bundle

    def explainer(self, key: str) -> ShapExplainer | None:
        bundle = self.model(key)
        if bundle is None:
            return None
        cached = self._explainers.get(key)
        if cached and cached[0] is bundle:
            return cached[1]
        explainer = ShapExplainer(bundle["estimator"], bundle["features"], bundle["reference_profile"], seed=config.RANDOM_STATE)
        self._explainers[key] = (bundle, explainer)
        return explainer

    def json_artefact(self, name: str):
        path = self._json_sources.get(name)
        if path is None or not Path(path).exists():
            return None
        mtime = Path(path).stat().st_mtime
        cached = self._json.get(name)
        if cached and cached[0] == mtime:
            return cached[1]
        try:
            data = json.loads(Path(path).read_text(encoding="utf-8"))
        except Exception as exc:  # pragma: no cover
            logger.warning("Could not read %s: %s", path, exc)
            return None
        self._json[name] = (mtime, data)
        return data


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _json_safe(values: dict) -> dict:
    out = {}
    for k, v in values.items():
        if isinstance(v, (float, np.floating)) and (np.isnan(v) or np.isinf(v)):
            out[k] = None
        elif isinstance(v, (np.integer,)):
            out[k] = int(v)
        elif isinstance(v, (np.floating,)):
            out[k] = float(v)
        else:
            out[k] = v
    return out


def _secret_key(instance_dir: Path) -> str:
    env = os.environ.get("FLASK_SECRET_KEY")
    if env:
        return env
    instance_dir.mkdir(parents=True, exist_ok=True)
    key_file = instance_dir / "secret.key"
    if key_file.exists():
        value = key_file.read_text(encoding="utf-8").strip()
        if value:
            return value
    value = secrets.token_hex(32)
    key_file.write_text(value, encoding="utf-8")
    return value


def _sha256_short(path: Path) -> str | None:
    try:
        h = hashlib.sha256()
        with open(path, "rb") as fh:
            for chunk in iter(lambda: fh.read(65536), b""):
                h.update(chunk)
        return h.hexdigest()[:16]
    except OSError:
        return None


def _dt_filter(value: str) -> str:
    try:
        dt = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.strftime("%d %b %Y, %H:%M UTC")
    except Exception:
        return str(value)


def _pct_filter(value, digits: int = 1) -> str:
    try:
        return f"{float(value) * 100:.{digits}f}"
    except (TypeError, ValueError):
        return "-"


def _num_filter(value, digits: int = 2) -> str:
    try:
        return f"{float(value):.{digits}f}"
    except (TypeError, ValueError):
        return "-"


def _signed_pp_filter(value) -> str:
    """SHAP value (probability units) -> signed percentage points."""
    try:
        v = float(value) * 100
        return f"{v:+.1f}"
    except (TypeError, ValueError):
        return "-"


def _feature_label(record: dict, feature: str) -> str:
    labels = record.get("feature_labels") or {}
    return labels.get(feature, feature)


def create_app(config_overrides: dict | None = None) -> Flask:
    app = Flask(__name__)
    instance_dir = config.INSTANCE_DIR
    app.config.update(
        SECRET_KEY=_secret_key(instance_dir),
        HISTORY_DB=str(config.HISTORY_DB_PATH),
        SESSION_COOKIE_HTTPONLY=True,
        SESSION_COOKIE_SAMESITE="Lax",
        SESSION_COOKIE_SECURE=bool(os.environ.get("SESSION_COOKIE_SECURE")),
        PERMANENT_SESSION_LIFETIME=60 * 60 * 24 * 30,
        MAX_CONTENT_LENGTH=128 * 1024,
        JSON_SORT_KEYS=False,
        TEMPLATES_AUTO_RELOAD=False,
        DIABETES_ACCESS_USERNAME=os.environ.get("DIABETES_ACCESS_USERNAME", ""),
        DIABETES_ACCESS_PASSWORD_HASH=os.environ.get("DIABETES_ACCESS_PASSWORD_HASH", ""),
    )
    if config_overrides:
        app.config.update(config_overrides)

    registry = ModelRegistry()
    history = HistoryStore(app.config["HISTORY_DB"])
    app.extensions["registry"] = registry
    app.extensions["history"] = history

    app.jinja_env.filters["dt"] = _dt_filter
    app.jinja_env.filters["pct"] = _pct_filter
    app.jinja_env.filters["num"] = _num_filter
    app.jinja_env.filters["signed_pp"] = _signed_pp_filter
    app.jinja_env.globals.update(
        APP_NAME=config.APP_NAME,
        APP_TAGLINE=config.APP_TAGLINE,
        DISCLAIMER=config.DISCLAIMER,
        PREGNANCY_DISCLAIMER=config.PREGNANCY_DISCLAIMER,
        PATHWAY_LABELS=PATHWAY_LABELS,
    )

    # ------------------------------------------------------------------ session
    def client_token() -> str:
        token = session.get("client_token")
        if not token:
            token = new_client_token()
            session["client_token"] = token
        session.permanent = True
        return token

    def csrf_token() -> str:
        token = session.get("csrf_token")
        if not token:
            token = secrets.token_urlsafe(24)
            session["csrf_token"] = token
        return token

    def require_csrf() -> None:
        sent = request.form.get("csrf_token", "")
        expected = session.get("csrf_token", "")
        if not expected or not sent or not hmac.compare_digest(str(sent), str(expected)):
            abort(400, description="Your session security token was missing or expired. Please reload the page and try again.")

    @app.context_processor
    def inject_globals():
        return {
            "csrf_token": csrf_token(),
            "models_ready": {"pima": registry.model("pima") is not None, "nhanes": registry.model("nhanes") is not None},
            "now_year": datetime.now(timezone.utc).year,
        }

    @app.before_request
    def require_access_authentication():
        # Tests may opt out; every non-test deployment fails closed until an access
        # account is configured. This is especially important when the app is internet-facing.
        if app.testing:
            return None

        expected_username = str(app.config.get("DIABETES_ACCESS_USERNAME", ""))
        password_hash = str(app.config.get("DIABETES_ACCESS_PASSWORD_HASH", ""))
        if not expected_username or not password_hash:
            return make_response("Access control is not configured. Contact the administrator.", 503)

        credentials = request.authorization
        username_ok = bool(
            credentials
            and hmac.compare_digest(str(credentials.username or ""), expected_username)
        )
        try:
            password_ok = bool(
                credentials
                and check_password_hash(password_hash, str(credentials.password or ""))
            )
        except (ValueError, TypeError):
            password_ok = False

        if username_ok and password_ok:
            return None

        response = make_response("Authentication required.", 401)
        response.headers["WWW-Authenticate"] = 'Basic realm="Diabetes Risk Assessment", charset="UTF-8"'
        response.headers["Cache-Control"] = "no-store"
        return response

    @app.after_request
    def security_headers(response):
        response.headers.setdefault("X-Content-Type-Options", "nosniff")
        response.headers.setdefault("X-Frame-Options", "DENY")
        response.headers.setdefault("Referrer-Policy", "no-referrer")
        response.headers.setdefault(
            "Content-Security-Policy",
            "default-src 'self'; img-src 'self' data:; style-src 'self' 'unsafe-inline'; "
            "script-src 'self'; font-src 'self'; connect-src 'self'; frame-ancestors 'none'; base-uri 'self'; form-action 'self'",
        )
        if request.endpoint != "static":
            # Override any Cache-Control set by send_file so reports/pages are never cached.
            response.headers["Cache-Control"] = "no-store"
        return response

    # ------------------------------------------------------------------ errors
    def _error_page(code: int, title: str, message: str):
        return render_template("error.html", code=code, title=title, message=message), code

    @app.errorhandler(400)
    def handle_400(error):
        return _error_page(400, "Bad request", getattr(error, "description", "The request could not be processed."))

    @app.errorhandler(404)
    def handle_404(_error):
        return _error_page(404, "Page not found", "The page or assessment record you requested does not exist for this browser session.")

    @app.errorhandler(413)
    def handle_413(_error):
        return _error_page(413, "Request too large", "The submitted form was too large to process.")

    @app.errorhandler(500)
    def handle_500(_error):  # pragma: no cover
        return _error_page(500, "Something went wrong", "An unexpected error occurred. No data was changed. Please try again.")

    # ------------------------------------------------------------------ pages
    @app.route("/")
    def home():
        metrics = registry.json_artefact("metrics") or {}
        models = metrics.get("models", {})
        cards = []
        for key in ("pima", "nhanes"):
            m = models.get(key)
            if m:
                cards.append({
                    "key": key,
                    "display_name": m["display_name"],
                    "model_name": m["model_name"],
                    "population": m["population"],
                    "test_roc_auc": m["test_metrics"]["roc_auc"],
                    "test_pr_auc": m["test_metrics"]["pr_auc"],
                    "test_recall": m["test_metrics"]["recall"],
                    "test_specificity": m["test_metrics"]["specificity"],
                    "threshold": m["threshold"],
                    "test_n": m["test_size"],
                    "train_n": m["train_size"],
                })
        return render_template("index.html", model_cards=cards)

    @app.route("/assess")
    def assess():
        prefill = {}
        pathway = request.args.get("pathway", "")
        if pathway == "male":
            prefill = {"gender": "male", "pregnant": "no"}
        elif pathway == "pregnancy":
            prefill = {"gender": "female", "pregnant": "yes"}
        elif pathway == "female":
            prefill = {"gender": "female", "pregnant": "no"}
        return render_template(
            "assess.html",
            prefill=prefill, errors={}, form={}, selected_gender=prefill.get("gender", "female"),
            selected_pregnant=prefill.get("pregnant", "no"),
            pima_meta=config.PIMA_FEATURE_META, pima_fields=config.FEATURES,
            nhanes_meta=config.NHANES_FEATURE_META, nhanes_fields=config.NHANES_INPUT_FIELDS,
            pregnancy_meta=config.PREGNANCY_FEATURE_META, pregnancy_fields=config.PREGNANCY_FIELDS,
        )

    @app.route("/predict", methods=["POST"])
    def predict():
        require_csrf()
        form = request.form.to_dict()
        validated = validate_assessment(form)
        if not validated["pathway"] or not validated["ok"]:
            ctx = dict(
                prefill={}, errors=validated.get("errors", {}), form=form,
                selected_gender=str(form.get("gender", "female")).lower() or "female",
                selected_pregnant=str(form.get("pregnant", "no")).lower() or "no",
                pima_meta=config.PIMA_FEATURE_META, pima_fields=config.FEATURES,
                nhanes_meta=config.NHANES_FEATURE_META, nhanes_fields=config.NHANES_INPUT_FIELDS,
                pregnancy_meta=config.PREGNANCY_FEATURE_META, pregnancy_fields=config.PREGNANCY_FIELDS,
                top_error="Please correct the highlighted field(s) below.",
            )
            return render_template("assess.html", **ctx), 400

        pathway = validated["pathway"]
        data = validated["data"]
        display = validated["display"]
        token = client_token()
        created_at = utc_now_iso()

        if pathway == "pregnancy":
            guidance = build_pregnancy_guidance(data)
            record = _build_pregnancy_record(data, display, guidance, created_at)
        else:
            model_key = "pima" if pathway == "pima_female" else "nhanes"
            bundle = registry.model(model_key)
            if bundle is None:
                ctx = dict(
                    prefill={}, errors={}, form=form, selected_gender=validated["gender"],
                    selected_pregnant="yes" if validated["pregnant"] else "no",
                    pima_meta=config.PIMA_FEATURE_META, pima_fields=config.FEATURES,
                    nhanes_meta=config.NHANES_FEATURE_META, nhanes_fields=config.NHANES_INPUT_FIELDS,
                    pregnancy_meta=config.PREGNANCY_FEATURE_META, pregnancy_fields=config.PREGNANCY_FIELDS,
                    top_error="The prediction model has not been trained yet. Run 'python train.py', then restart the app.",
                )
                return render_template("assess.html", **ctx), 503
            record = _build_model_record(pathway, model_key, bundle, data, display, created_at)

        record_id = history.add(token, record)
        record["id"] = record_id
        return redirect(url_for("result_view", record_id=record_id))

    def _model_display_features(bundle: dict, pathway: str, display: dict) -> dict:
        labels = {}
        values = {}
        if pathway == "nhanes_male":
            labels = {"Age": "Age", "Sex": "Sex", "BMI": "BMI", "SystolicBP": "SystolicBP",
                      "DiastolicBP": "DiastolicBP", "FastingGlucose": "FastingGlucose"}
            for k in ("Age", "BMI", "SystolicBP", "DiastolicBP", "FastingGlucose"):
                values[k] = display.get(k, "")
            values["Sex"] = "Male"
        else:
            for k in config.FEATURES:
                labels[k] = k
                values[k] = display.get(k, "")
        return labels, values

    def _build_model_record(pathway: str, model_key: str, bundle: dict, data: dict, display: dict, created_at: str) -> dict:
        X = make_feature_frame(data, bundle["features"])
        probability = float(bundle["estimator"].predict_proba(X)[0, 1])
        threshold = float(bundle["threshold"])
        category = risk_category(probability, threshold)
        explainer = registry.explainer(model_key)
        labels, display_for_shap = _model_display_features(bundle, pathway, display)
        explanation = local_explanation(explainer, data, display_values=display_for_shap)
        explanation["contributions"] = [
            {**c, "label": labels.get(c["feature"], c["feature"])} for c in explanation["contributions"]
        ]
        explanation["note"] = (
            "SHAP contributions are in probability points relative to a typical reference profile "
            "(training medians). Positive values pushed the estimate up, negative values pushed it down. "
            "Contributions describe how this model used your inputs - they do not prove causation."
        )
        recommendations = build_recommendations(pathway, data, probability, threshold)
        display_inputs = _display_inputs(pathway, display)
        return {
            "created_at": created_at,
            "pathway": pathway,
            "pathway_display": pathway_display_name(pathway),
            "pathway_short": pathway_short_name(pathway),
            "gender": "female" if pathway == "pima_female" else "male",
            "pregnant": False,
            "model_key": model_key,
            "model_name": bundle["model_name"],
            "display_name": bundle["display_name"],
            "calibration_method": bundle.get("calibration_method", "uncalibrated"),
            "probability": round(probability, 6),
            "probability_pct": round(probability * 100, 1),
            "threshold": threshold,
            "risk_category": category,
            "risk_label": recommendations["risk_label"],
            "category_explanation": recommendations["category_explanation"],
            "band_cutoffs": band_cutoffs(threshold),
            "inputs": _json_safe(data),
            "display_inputs": display_inputs,
            "feature_labels": labels,
            "explanation": explanation,
            "recommendations": recommendations,
            "screening_notes": recommendations["screening_notes"],
            "pregnancy_guidance": None,
            "population": bundle["population"],
            "label_description": bundle["label_description"],
            "disclaimer": config.DISCLAIMER,
            "summary_age": data.get("Age"),
            "summary_sex": "Female" if pathway == "pima_female" else "Male",
            "shap_method": explanation.get("method"),
            "trained_at_utc": bundle.get("trained_at_utc"),
        }

    def _display_inputs(pathway: str, display: dict) -> list[dict]:
        if pathway == "pregnancy":
            return [
                {"key": f, "label": config.PREGNANCY_FEATURE_META[f]["label"], "value": display.get(f, "")}
                for f in config.PREGNANCY_FIELDS
            ]
        if pathway == "nhanes_male":
            return [{"key": "Sex", "label": "Sex", "value": "Male"}] + [
                {"key": f, "label": config.NHANES_FEATURE_META[f]["label"], "value": display.get(f, "")}
                for f in config.NHANES_INPUT_FIELDS
            ]
        return [
            {"key": f, "label": config.PIMA_FEATURE_META[f]["label"], "value": display.get(f, "")}
            for f in config.FEATURES
        ]

    def _build_pregnancy_record(data: dict, display: dict, guidance: dict, created_at: str) -> dict:
        return {
            "created_at": created_at,
            "pathway": "pregnancy",
            "pathway_display": pathway_display_name("pregnancy"),
            "pathway_short": pathway_short_name("pregnancy"),
            "gender": "female",
            "pregnant": True,
            "model_key": None,
            "model_name": None,
            "display_name": None,
            "calibration_method": None,
            "probability": None,
            "probability_pct": None,
            "threshold": None,
            "risk_category": "Screening guidance",
            "risk_label": "Pregnancy screening guidance (no ML diagnosis)",
            "band_cutoffs": None,
            "inputs": _json_safe(data),
            "display_inputs": _display_inputs("pregnancy", display),
            "feature_labels": {},
            "explanation": None,
            "recommendations": None,
            "screening_notes": [],
            "pregnancy_guidance": guidance,
            "population": "Pregnant users (any population) - separate safety pathway. No machine-learning model is applied.",
            "label_description": "Not applicable - no model prediction is generated during pregnancy.",
            "disclaimer": config.PREGNANCY_DISCLAIMER,
            "summary_age": data.get("Age"),
            "summary_sex": "Female",
            "shap_method": None,
            "trained_at_utc": None,
        }

    @app.route("/result/<int:record_id>")
    def result_view(record_id: int):
        token = client_token()
        record = history.get(token, record_id)
        if record is None:
            abort(404)
        previous_id = None
        for item in history.list(token, limit=200):
            if item["id"] < record_id and item["pathway"] == record["pathway"]:
                previous_id = item["id"]
                break
        template = "pregnancy_result.html" if record["pathway"] == "pregnancy" else "result.html"
        return render_template(template, record=record, previous_id=previous_id)

    @app.route("/history")
    def history_view():
        token = client_token()
        records = history.list(token, limit=200)
        return render_template("history.html", records=records, history_count=len(records))

    @app.route("/history/<int:record_id>/delete", methods=["POST"])
    def history_delete(record_id: int):
        require_csrf()
        token = client_token()
        deleted = history.delete(token, record_id)
        flash("Assessment deleted." if deleted else "Assessment not found.", "success" if deleted else "error")
        return redirect(url_for("history_view"))

    @app.route("/history/clear", methods=["POST"])
    def history_clear():
        require_csrf()
        removed = history.clear(client_token())
        flash(f"Cleared {removed} assessment record(s) from this browser's history.", "success")
        return redirect(url_for("history_view"))

    @app.route("/compare")
    def compare():
        token = client_token()
        ids = request.args.getlist("ids")
        if len(ids) != 2:
            flash("Select exactly two assessments to compare.", "error")
            return redirect(url_for("history_view"))
        try:
            left_id, right_id = int(ids[0]), int(ids[1])
        except ValueError:
            flash("Invalid assessment selection.", "error")
            return redirect(url_for("history_view"))
        if left_id == right_id:
            flash("Please select two different assessments to compare.", "error")
            return redirect(url_for("history_view"))
        left = history.get(token, left_id)
        right = history.get(token, right_id)
        if left is None or right is None:
            flash("One of the selected assessments was not found for this browser session.", "error")
            return redirect(url_for("history_view"))
        if left["id"] > right["id"]:
            left, right = right, left
        same_model = (left.get("model_key") == right.get("model_key")) and (left["pathway"] == right["pathway"])
        comparison = _build_comparison(left, right)
        return render_template("compare.html", left=left, right=right, comparison=comparison, same_model=same_model)

    def _build_comparison(left: dict, right: dict) -> dict:
        def _row(label, lv, rv):
            return {"label": label, "left": lv, "right": rv}

        rows = []
        left_inputs = {i["key"]: i["value"] for i in left.get("display_inputs", [])}
        right_inputs = {i["key"]: i["value"] for i in right.get("display_inputs", [])}
        labels = {i["key"]: i["label"] for i in right.get("display_inputs", [])}
        for key in right_inputs:
            rows.append(_row(labels.get(key, key), left_inputs.get(key, "—"), right_inputs[key]))

        prob_change = None
        if left.get("probability") is not None and right.get("probability") is not None:
            prob_change = {
                "left": left["probability"], "right": right["probability"],
                "pp_delta": (right["probability"] - left["probability"]) * 100,
                "category_from": left.get("risk_category"), "category_to": right.get("risk_category"),
            }
        left_contrib = {}
        if left.get("explanation"):
            left_contrib = {c["feature"]: c for c in left["explanation"]["contributions"]}
        right_contrib = {}
        if right.get("explanation"):
            right_contrib = {c["feature"]: c for c in right["explanation"]["contributions"]}
        contrib_rows = []
        if right_contrib:
            all_features = list(dict.fromkeys(list(right_contrib.keys()) + list(left_contrib.keys())))
            for feat in all_features:
                lc, rc = left_contrib.get(feat), right_contrib.get(feat)
                contrib_rows.append({
                    "label": _feature_label(right, feat),
                    "left_shap": lc["shap"] if lc else None,
                    "right_shap": rc["shap"] if rc else None,
                    "left_value": lc["value"] if lc else "—",
                    "right_value": rc["value"] if rc else "—",
                    "delta_pp": ((rc["shap"] - lc["shap"]) * 100) if (lc and rc) else None,
                })
            contrib_rows.sort(key=lambda c: abs(c["delta_pp"] or 0), reverse=True)

        pregnancy_rows = []
        lg, rg = left.get("pregnancy_guidance"), right.get("pregnancy_guidance")
        if lg and rg:
            lmap = {f["key"]: f for f in lg["risk_factors"]}
            for f in rg["risk_factors"]:
                lf = lmap.get(f["key"], {})
                state = lambda x: "Reported" if x.get("present") else ("Unsure" if x.get("unsure") else "Not reported")
                pregnancy_rows.append(_row(f["label"], state(lf), state(f)))
        return {
            "input_rows": rows,
            "probability": prob_change,
            "contribution_rows": contrib_rows,
            "pregnancy_rows": pregnancy_rows,
            "risk_factors_left": left.get("pregnancy_guidance", {}).get("risk_factor_count") if left.get("pregnancy_guidance") else None,
            "risk_factors_right": right.get("pregnancy_guidance", {}).get("risk_factor_count") if right.get("pregnancy_guidance") else None,
        }

    @app.route("/explain")
    def explain():
        explain_data = registry.json_artefact("explainability") or {}
        models = explain_data.get("models", {})
        metrics = registry.json_artefact("metrics") or {}
        m_models = metrics.get("models", {})
        cards = []
        for key in ("pima", "nhanes"):
            if key in models and key in m_models:
                g = models[key]
                m = m_models[key]
                cards.append({
                    "key": key, "display_name": m["display_name"], "model_name": m["model_name"],
                    "method": g.get("method"), "sample_size": g.get("sample_size"),
                    "base_probability": g.get("base_probability"),
                    "global_importance": g["global_importance"],
                    "feature_labels": g.get("feature_labels", {}),
                    "reference_profile": g.get("reference_profile", {}),
                    "shap_figure": m["figures"].get("shap_summary"),
                    "test_auc": m["test_metrics"]["roc_auc"],
                    "population": m["population"],
                })
        return render_template("explain.html", cards=cards, notes=config_explain_notes(explain_data))

    def config_explain_notes(explain_data: dict) -> list[str]:
        from src.explainability import EXPLANATION_NOTES
        return EXPLANATION_NOTES

    @app.route("/performance")
    def performance():
        metrics = registry.json_artefact("metrics") or {}
        models = metrics.get("models", {})
        panels = []
        for key in ("pima", "nhanes"):
            m = models.get(key)
            if not m:
                continue
            results = m.get("results", [])
            chart = {
                "labels": [r["model"] for r in results],
                "roc": [r["cv_roc_auc"] for r in results],
                "pr": [r["cv_pr_auc"] for r in results],
                "selected": [bool(r.get("selected")) for r in results],
            }
            panels.append({"key": key, "metrics": m, "chart": chart})
        return render_template(
            "performance.html", panels=panels, metrics_meta={
                "selection_rule": metrics.get("selection_rule"),
                "calibration_rule": metrics.get("calibration_rule"),
                "risk_bands": metrics.get("risk_bands"),
                "generated_at_utc": metrics.get("generated_at_utc"),
            },
        )

    @app.route("/about")
    def about():
        dictionary = registry.json_artefact("data_dictionary") or {}
        metrics = registry.json_artefact("metrics") or {}
        config_data = registry.json_artefact("training_config") or {}
        counts = (dictionary.get("counts") or {}).get("final_rows")
        return render_template(
            "about.html",
            dictionary=dictionary, counts=counts,
            algorithm_count=len((metrics.get("models", {}).get("pima", {}) or {}).get("results", [])) or 12,
            library_versions=config_data.get("library_versions", {}),
        )

    @app.route("/admin")
    def admin():
        config_data = registry.json_artefact("training_config") or {}
        metrics = registry.json_artefact("metrics") or {}
        dq = registry.json_artefact("data_quality") or data_quality_report()
        dictionary = registry.json_artefact("data_dictionary") or {}
        artifacts = []
        for label, path in [
            ("Pima model bundle", config.MODEL_PATH),
            ("NHANES model bundle", config.NHANES_MODEL_PATH),
            ("Metrics", config.METRICS_PATH),
            ("Explainability", config.EXPLAINABILITY_PATH),
            ("Training config", config.TRAINING_CONFIG_PATH),
            ("Pima dataset", config.DATA_PATH),
            ("NHANES dataset", config.NHANES_DATA_PATH),
            ("Data dictionary", config.DATA_DICTIONARY_PATH),
        ]:
            p = Path(path)
            exists = p.exists()
            stat = p.stat() if exists else None
            artifacts.append({
                "label": label,
                "path": str(p.relative_to(config.BASE_DIR)).replace("\\", "/"),
                "exists": exists,
                "size_kb": round(stat.st_size / 1024, 1) if stat else None,
                "modified": datetime.fromtimestamp(stat.st_mtime, tz=timezone.utc).strftime("%d %b %Y, %H:%M UTC") if stat else None,
                "sha256_short": _sha256_short(p) if exists else None,
            })
        return render_template(
            "admin.html",
            training_config=config_data, metrics_models=metrics.get("models", {}),
            data_quality=dq, dictionary=dictionary, artifacts=artifacts,
        )

    @app.route("/download-report/<int:record_id>")
    def download_report(record_id: int):
        token = client_token()
        record = history.get(token, record_id)
        if record is None:
            abort(404)
        try:
            pdf = build_pdf_report(record)
        except Exception:  # pragma: no cover
            logger.exception("PDF generation failed for record %s", record_id)
            abort(500)
        return send_file(
            io.BytesIO(pdf), mimetype="application/pdf", as_attachment=True,
            download_name=f"diabetes_risk_report_{record_id}.pdf", max_age=0,
        )

    @app.route("/healthz")
    def healthz():
        return jsonify({
            "status": "ok",
            "models": {k: registry.model(k) is not None for k in ("pima", "nhanes")},
            "time_utc": utc_now_iso(),
        })

    return app


# Module-level app for `flask --app app run` and `python app.py`.
app = create_app()


if __name__ == "__main__":
    debug = os.environ.get("FLASK_DEBUG", "0") == "1"
    port = int(os.environ.get("PORT", "5000"))
    app.run(host="127.0.0.1", port=port, debug=debug)
