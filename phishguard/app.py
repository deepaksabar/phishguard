"""PhishGuard - Flask application."""
from __future__ import annotations

import json
import os
import threading
import time
from collections import defaultdict, deque
from pathlib import Path
from typing import Any

from flask import Flask, jsonify, render_template, request

from config import ARTIFACT_DIR, MAX_BATCH_SIZE
from ml.predictor import ModelNotReadyError, Predictor
from ml.features import URLValidationError
from ml.registry import MODEL_SPECS
from scan_store import ScanStore

BASE_DIR = Path(__file__).resolve().parent
app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 64 * 1024
app.json.sort_keys = False

predictor = Predictor()
store = ScanStore()

_RATE_LIMIT = 120
_rate_lock = threading.Lock()
_rate_windows: dict[str, deque[float]] = defaultdict(deque)


def _client_key() -> str:
    forwarded = request.headers.get("X-Forwarded-For", "")
    if forwarded:
        return forwarded.split(",")[0].strip()
    return request.remote_addr or "local"


def _rate_ok() -> bool:
    now = time.monotonic()
    with _rate_lock:
        window = _rate_windows[_client_key()]
        while window and now - window[0] > 60:
            window.popleft()
        if len(window) >= _RATE_LIMIT:
            return False
        window.append(now)
        return True


def _metadata() -> dict[str, Any] | None:
    try:
        predictor.ensure_loaded()
        return predictor.metadata
    except ModelNotReadyError:
        return None
    except Exception:  # noqa: BLE001 - keep pages usable if artifacts are corrupt
        return None


@app.context_processor
def inject_globals() -> dict[str, Any]:
    metadata = _metadata() or {}
    models = metadata.get("models", [])
    best = next((model for model in models if model.get("key") == metadata.get("best_model")), None)
    dataset = metadata.get("dataset", {})
    return {
        "best_model_name": metadata.get("best_model_name", "Not trained"),
        "best_accuracy": best.get("accuracy") if best else None,
        "best_f1": best.get("f1") if best else None,
        "models_evaluated": len(models) if models else 9,
        "dataset_rows": dataset.get("rows"),
        "feature_count": dataset.get("feature_count", 48),
        "app_version": "1.0.0",
    }


def _json_error(message: str, status: int = 400):
    return jsonify({"ok": False, "error": message}), status


@app.after_request
def add_security_headers(response):
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["X-Frame-Options"] = "DENY"
    response.headers["Referrer-Policy"] = "strict-origin-when-cross-origin"
    response.headers["Permissions-Policy"] = "camera=(), microphone=(), geolocation=()"
    response.headers["Content-Security-Policy"] = (
        "default-src 'self'; script-src 'self'; style-src 'self' 'unsafe-inline'; img-src 'self' data:; "
        "font-src 'self'; connect-src 'self'; object-src 'none'; base-uri 'self'; "
        "form-action 'self'; frame-ancestors 'none'"
    )
    if request.path.startswith("/api/"):
        response.headers["Cache-Control"] = "no-store"
    return response


@app.errorhandler(404)
def not_found(_error):
    if request.path.startswith("/api/"):
        return _json_error("Endpoint not found.", 404)
    return render_template("404.html"), 404


@app.errorhandler(405)
def method_not_allowed(_error):
    if request.path.startswith("/api/"):
        return _json_error("Method not allowed.", 405)
    return render_template("404.html"), 405


@app.errorhandler(413)
def payload_too_large(_error):
    return _json_error("Request body is too large.", 413)


@app.errorhandler(500)
def internal_error(_error):
    if request.path.startswith("/api/"):
        return _json_error("An unexpected server error occurred.", 500)
    return render_template("500.html"), 500


@app.get("/")
def index():
    return render_template("index.html", active="scanner")


@app.get("/analytics")
def analytics():
    return render_template("analytics.html", active="analytics")


@app.get("/api/health")
def health():
    metadata = _metadata()
    if not metadata:
        return jsonify({"ok": False, "status": "model-missing"}), 503
    return jsonify(
        {
            "ok": True,
            "status": "ready",
            "model": metadata.get("best_model_name"),
            "models": len(metadata.get("models", [])),
            "features": metadata.get("dataset", {}).get("feature_count"),
        }
    )


@app.post("/api/predict")
def predict():
    if not _rate_ok():
        return _json_error("Too many requests. Please wait a minute and try again.", 429)
    payload = request.get_json(silent=True)
    if not isinstance(payload, dict):
        return _json_error("Send a JSON body with a 'url' field.")
    url = payload.get("url")
    if not isinstance(url, str) or not url.strip():
        return _json_error("A non-empty 'url' string is required.")
    try:
        result = predictor.predict_url(url)
    except ModelNotReadyError as exc:
        return _json_error(str(exc), 503)
    except URLValidationError as exc:
        return _json_error(str(exc), 400)
    except ValueError as exc:
        return _json_error(str(exc), 400)
    store.record(result)
    return jsonify({"ok": True, "result": result})


@app.post("/api/batch")
def batch():
    if not _rate_ok():
        return _json_error("Too many requests. Please wait a minute and try again.", 429)
    payload = request.get_json(silent=True)
    if not isinstance(payload, dict):
        return _json_error("Send a JSON body with a 'urls' array.")
    urls = payload.get("urls")
    if not isinstance(urls, list) or not urls:
        return _json_error("'urls' must be a non-empty array.")
    if len(urls) > MAX_BATCH_SIZE:
        return _json_error(f"A batch can contain at most {MAX_BATCH_SIZE} URLs.")
    if any(not isinstance(url, str) for url in urls):
        return _json_error("Every URL in the batch must be a string.")
    try:
        response = predictor.predict_many(urls)
    except ModelNotReadyError as exc:
        return _json_error(str(exc), 503)
    except ValueError as exc:
        return _json_error(str(exc), 400)
    for result in response["results"]:
        if result:
            store.record(result)
    return jsonify({"ok": True, **response})


@app.get("/api/models")
def models():
    metadata = _metadata()
    if not metadata:
        return _json_error("Models are not trained yet. Run `python -m ml.train`.", 503)
    return jsonify(
        {
            "ok": True,
            "best_model": metadata.get("best_model"),
            "best_model_name": metadata.get("best_model_name"),
            "dataset": metadata.get("dataset"),
            "split": metadata.get("split"),
            "robustness": metadata.get("robustness"),
            "models": metadata.get("models"),
        }
    )


@app.get("/api/analytics")
def analytics_data():
    metadata = _metadata()
    if not metadata:
        return _json_error("Models are not trained yet. Run `python -m ml.train`.", 503)
    return jsonify(
        {
            "ok": True,
            "metadata": metadata,
            "live": store.stats(),
            "model_catalogue": [
                {
                    "key": spec.key,
                    "name": spec.name,
                    "short": spec.short,
                    "color": spec.color,
                    "description": spec.description,
                }
                for spec in MODEL_SPECS
            ],
        }
    )


@app.get("/api/stats")
def stats():
    return jsonify({"ok": True, **store.stats()})


@app.get("/api/examples")
def examples():
    path = ARTIFACT_DIR / "examples.json"
    items: list[dict[str, Any]] = []
    if path.exists():
        try:
            items = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            items = []
    if not items:
        items = [
            {"url": "https://www.paypal.com/signin", "label": "benign", "probability": 0.03},
            {"url": "https://paypal.com.secure-login.xyz/verify/account", "label": "phishing", "probability": 0.99},
            {"url": "https://github.com/scikit-learn/scikit-learn", "label": "benign", "probability": 0.02},
            {"url": "http://dhl-parcel-tracking.icu/track?id=829331", "label": "phishing", "probability": 0.98},
        ]
    return jsonify({"ok": True, "examples": items[:6]})


@app.get("/favicon.ico")
def favicon():
    from flask import send_from_directory

    return send_from_directory(BASE_DIR / "static", "favicon.svg", mimetype="image/svg+xml")


if __name__ == "__main__":
    host = os.environ.get("PHISHGUARD_HOST", "127.0.0.1")
    port = int(os.environ.get("PHISHGUARD_PORT", "5000"))
    debug = os.environ.get("PHISHGUARD_DEBUG", "0") == "1"
    metadata = _metadata()
    if metadata:
        print(f"[app] Model: {metadata.get('best_model_name')} | http://{host}:{port}")
    else:
        print("[app] WARNING: no trained models found. Run `python -m ml.train` first.")
    app.run(host=host, port=port, debug=debug, use_reloader=False)
