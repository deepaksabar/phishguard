"""Inference service for PhishGuard."""
from __future__ import annotations

import json
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np

from config import MAX_BATCH_SIZE, METADATA_PATH, MODELS_PATH
from ml.explain import build_signals, recommendations_for
from ml.features import FEATURE_META, FEATURE_NAMES, URLValidationError, extract_features, normalize_url, url_info
from ml.registry import MODEL_SPECS, spec_for

FLAG_FEATURES = {
    "is_ip",
    "has_fragment",
    "has_port",
    "suspicious_tld",
    "common_tld",
    "has_www",
    "has_punycode",
    "has_at_symbol",
    "double_slash_path",
    "is_shortener",
    "brand_impersonation",
    "suspicious_extension",
    "has_hex_encoding",
    "official_brand_domain",
    "brand_keyword_combo",
    "brand_in_path",
}

RATIO_FEATURES = {"digit_ratio", "letter_ratio", "special_ratio"}
DECIMAL_FEATURES = {"url_entropy", "hostname_entropy", "path_avg_word_length"}


class ModelNotReadyError(RuntimeError):
    """Raised when artifacts have not been trained yet."""


def _format_value(name: str, value: float) -> str:
    if name in FLAG_FEATURES:
        return "Yes" if value >= 0.5 else "No"
    if name in RATIO_FEATURES:
        return f"{value * 100:.1f}%"
    if name in DECIMAL_FEATURES:
        return f"{value:.2f}"
    if float(value).is_integer():
        return f"{int(value):,}"
    return f"{value:g}"


def _confidence_label(probability: float) -> str:
    confidence = max(probability, 1 - probability)
    if confidence >= 0.95:
        return "Very high"
    if confidence >= 0.85:
        return "High"
    if confidence >= 0.7:
        return "Moderate"
    return "Low"


def _risk_level(probability: float) -> str:
    if probability >= 0.85:
        return "critical"
    if probability >= 0.65:
        return "high"
    if probability >= 0.5:
        return "moderate"
    if probability >= 0.3:
        return "low"
    return "minimal"


def _assessment(probability: float) -> tuple[str, str]:
    if probability >= 0.5:
        return "phishing", "Phishing detected"
    if probability >= 0.35:
        return "suspicious", "Suspicious URL"
    return "safe", "Likely safe"


class Predictor:
    def __init__(self, models_path: Path = MODELS_PATH, metadata_path: Path = METADATA_PATH) -> None:
        self.models_path = models_path
        self.metadata_path = metadata_path
        self._lock = threading.Lock()
        self.models: dict[str, Any] = {}
        self.metadata: dict[str, Any] = {}
        self.best_key = ""
        self.feature_stats: dict[str, Any] = {}
        self.importance: dict[str, float] = {}
        self.loaded = False

    def ensure_loaded(self) -> None:
        if self.loaded:
            return
        with self._lock:
            if self.loaded:
                return
            if not self.models_path.exists() or not self.metadata_path.exists():
                raise ModelNotReadyError(
                    "Model artifacts are missing. Run `python -m ml.train` before starting the app."
                )
            bundle = joblib.load(self.models_path)
            metadata = json.loads(self.metadata_path.read_text(encoding="utf-8"))
            models = bundle.get("models", {})
            if not models:
                raise ModelNotReadyError("The model bundle is empty. Re-run `python -m ml.train`.")
            best_key = bundle.get("best_model") or metadata.get("best_model")
            if best_key not in models:
                best_key = next(iter(models))
            self.models = models
            self.metadata = metadata
            self.best_key = best_key
            self.feature_stats = metadata.get("feature_stats", {})
            self.importance = {
                item["feature"]: float(item.get("importance", 0.0))
                for item in metadata.get("feature_importance", [])
            }
            for model in models.values():
                self._set_inference_mode(model)
            self.loaded = True

    @staticmethod
    def _set_inference_mode(model: Any) -> None:
        """Avoid thread-pool overhead when scoring a single URL."""
        targets = [model]
        steps = getattr(model, "steps", None)
        if steps:
            targets.extend(step for _, step in steps)
        for target in targets:
            if hasattr(target, "n_jobs"):
                try:
                    target.n_jobs = 1
                except (AttributeError, ValueError):
                    pass

    @property
    def best_spec(self):
        return spec_for(self.best_key)

    def public_metadata(self) -> dict[str, Any]:
        return self.metadata

    def _build_profile(self, features: dict[str, float]) -> list[dict[str, Any]]:
        profile = []
        for name in FEATURE_NAMES:
            stats = self.feature_stats.get(name, {})
            benign_mean = float(stats.get("benign_mean", 0.0))
            phishing_mean = float(stats.get("phishing_mean", 0.0))
            value = float(features.get(name, 0.0))
            importance = float(self.importance.get(name, 0.0))
            scale = phishing_mean - benign_mean
            direction = 0.0 if abs(scale) < 1e-9 else (value - benign_mean) / scale
            direction = max(-2.0, min(2.0, direction))
            alignment = "phishing" if direction > 0.25 else "benign" if direction < -0.25 else "neutral"
            meta = FEATURE_META[name]
            profile.append(
                {
                    "feature": name,
                    "label": meta["label"],
                    "description": meta["description"],
                    "group": meta["group"],
                    "value": round(value, 4),
                    "display_value": _format_value(name, value),
                    "benign_mean": round(benign_mean, 4),
                    "phishing_mean": round(phishing_mean, 4),
                    "benign_display": _format_value(name, benign_mean),
                    "phishing_display": _format_value(name, phishing_mean),
                    "importance": round(importance, 5),
                    "direction": round(direction, 3),
                    "alignment": alignment,
                }
            )
        profile.sort(key=lambda item: item["importance"], reverse=True)
        return profile

    def _signals(self, features: dict[str, float], info: dict[str, Any]) -> list[dict[str, Any]]:
        return build_signals(features, info)

    def predict_many(self, raw_urls: list[str]) -> dict[str, Any]:
        try:
            self.ensure_loaded()
        except ModelNotReadyError:
            raise
        if len(raw_urls) > MAX_BATCH_SIZE:
            raise ValueError(f"Batch size exceeds the limit of {MAX_BATCH_SIZE} URLs.")

        normalized: list[str] = []
        infos: list[dict[str, Any]] = []
        features_list: list[dict[str, float]] = []
        errors: list[dict[str, Any]] = []
        slots: list[int] = []

        for index, raw in enumerate(raw_urls):
            try:
                url = normalize_url(raw)
            except (URLValidationError, ValueError) as exc:
                errors.append({"index": index, "url": raw, "error": str(exc)})
                continue
            info = url_info(url)
            normalized.append(url)
            infos.append(info)
            features_list.append(extract_features(url))
            slots.append(index)

        if not normalized:
            return {"results": [None] * len(raw_urls), "errors": errors, "meta": {"processed": 0}}

        X = np.asarray(
            [[features[name] for name in FEATURE_NAMES] for features in features_list],
            dtype=np.float64,
        )
        all_probabilities, model_latencies, total_ms = self._model_probabilities_batch(X)

        results: list[dict[str, Any] | None] = [None] * len(raw_urls)
        for position, original_index in enumerate(slots):
            probabilities = {key: float(values[position]) for key, values in all_probabilities.items()}
            results[original_index] = self._build_result(
                url=normalized[position],
                info=infos[position],
                features=features_list[position],
                probabilities=probabilities,
                model_latencies=model_latencies,
                total_ms=total_ms / max(len(normalized), 1),
            )
        return {
            "results": results,
            "errors": errors,
            "meta": {
                "processed": len(normalized),
                "rejected": len(errors),
                "elapsed_ms": round(total_ms, 2),
            },
        }

    def _model_probabilities_batch(self, X: np.ndarray) -> tuple[dict[str, list[float]], dict[str, float], float]:
        probabilities: dict[str, list[float]] = {}
        latencies: dict[str, float] = {}
        started = time.perf_counter()
        for spec in MODEL_SPECS:
            model = self.models.get(spec.key)
            if model is None:
                continue
            model_started = time.perf_counter()
            raw = model.predict_proba(X)
            latencies[spec.key] = round((time.perf_counter() - model_started) * 1000 / max(len(X), 1), 4)
            classes = list(getattr(model, "classes_", [0, 1]))
            positive_index = classes.index(1) if 1 in classes else 1
            probabilities[spec.key] = [float(value) for value in np.asarray(raw)[:, positive_index]]
        return probabilities, latencies, (time.perf_counter() - started) * 1000

    def _build_result(
        self,
        url: str,
        info: dict[str, Any],
        features: dict[str, float],
        probabilities: dict[str, float],
        model_latencies: dict[str, float],
        total_ms: float,
    ) -> dict[str, Any]:
        best_probability = float(probabilities.get(self.best_key, 0.5))
        final_is_phishing = best_probability >= 0.5
        final_class = "phishing" if final_is_phishing else "benign"
        assessment, headline = _assessment(best_probability)
        risk_level = _risk_level(best_probability)

        breakdown = []
        for spec in MODEL_SPECS:
            if spec.key not in probabilities:
                continue
            probability = float(probabilities[spec.key])
            vote = "phishing" if probability >= 0.5 else "benign"
            breakdown.append(
                {
                    "key": spec.key,
                    "name": spec.name,
                    "short": spec.short,
                    "color": spec.color,
                    "probability": round(probability, 4),
                    "confidence": round(max(probability, 1 - probability), 4),
                    "vote": vote,
                    "agrees": vote == final_class,
                    "latency_ms": model_latencies.get(spec.key, 0.0),
                    "is_best": spec.key == self.best_key,
                }
            )
        agreeing = sum(1 for item in breakdown if item["agrees"])
        phishing_votes = sum(1 for item in breakdown if item["vote"] == "phishing")
        total_models = len(breakdown)
        agreement_percent = round(agreeing / total_models * 100) if total_models else 0
        if agreement_percent >= 89:
            consensus_label = "Strong consensus"
        elif agreement_percent >= 55:
            consensus_label = "Majority agreement"
        else:
            consensus_label = "Split decision"

        profile = self._build_profile(features)
        drivers = sorted(
            [item for item in profile if item["importance"] > 0],
            key=lambda item: item["importance"] * abs(item["direction"]),
            reverse=True,
        )[:8]

        signals = self._signals(features, info)
        recommendations = recommendations_for(best_probability, features)
        spec = self.best_spec
        return {
            "url": url,
            "info": info,
            "assessment": assessment,
            "headline": headline,
            "risk_level": risk_level,
            "risk_score": round(best_probability * 100, 1),
            "probability": round(best_probability, 4),
            "threshold": 0.5,
            "is_phishing": final_is_phishing,
            "confidence": round(max(best_probability, 1 - best_probability), 4),
            "confidence_label": _confidence_label(best_probability),
            "model": {
                "key": spec.key,
                "name": spec.name,
                "short": spec.short,
                "color": spec.color,
            },
            "consensus": {
                "agreeing": agreeing,
                "total": total_models,
                "percent": agreement_percent,
                "label": consensus_label,
                "phishing_votes": phishing_votes,
                "summary": (
                    f"{agreeing} of {total_models} models agree this URL is "
                    f"{'phishing' if final_is_phishing else 'benign'}."
                ),
            },
            "models": breakdown,
            "signals": signals,
            "top_drivers": drivers,
            "feature_profile": profile,
            "recommendations": recommendations,
            "timing": {
                "total_ms": round(total_ms, 2),
                "per_model_ms": model_latencies,
            },
            "scanned_at": datetime.now(timezone.utc).isoformat(),
        }

    def predict_url(self, raw_url: str) -> dict[str, Any]:
        response = self.predict_many([raw_url])
        if response["errors"]:
            raise URLValidationError(response["errors"][0]["error"])
        result = response["results"][0]
        if result is None:
            raise URLValidationError("The URL could not be analysed.")
        return result
