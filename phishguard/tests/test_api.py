"""End-to-end API tests using Flask's test client.

The suite is skipped automatically when the trained artifacts are missing.
Run the pipeline first:

    python -m data.prepare_dataset
    python -m ml.train
    python -m unittest discover -s tests -t .
"""
from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest import mock

from config import MAX_BATCH_SIZE, METADATA_PATH, MODELS_PATH
from scan_store import ScanStore

import app as app_module

ARTIFACTS_READY = MODELS_PATH.exists() and METADATA_PATH.exists()


@unittest.skipUnless(ARTIFACTS_READY, "trained model artifacts are not available")
class ApiTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls._tmp = tempfile.TemporaryDirectory()
        cls._original_store = app_module.store
        app_module.store = ScanStore(Path(cls._tmp.name) / "history.jsonl", limit=100)
        app_module.app.config.update(TESTING=True)
        cls.client = app_module.app.test_client()

    @classmethod
    def tearDownClass(cls) -> None:
        app_module.store = cls._original_store
        cls._tmp.cleanup()

    # ------------------------------------------------------------------ #
    # Pages and headers
    # ------------------------------------------------------------------ #

    def test_health(self):
        response = self.client.get("/api/health")
        self.assertEqual(response.status_code, 200)
        payload = response.get_json()
        self.assertTrue(payload["ok"])
        self.assertEqual(payload["status"], "ready")
        self.assertEqual(payload["models"], 9)
        self.assertEqual(payload["features"], 48)

    def test_scanner_page(self):
        response = self.client.get("/")
        self.assertEqual(response.status_code, 200)
        self.assertIn(b"PhishGuard", response.data)
        self.assertIn(b"scanner.js", response.data)

    def test_analytics_page(self):
        response = self.client.get("/analytics")
        self.assertEqual(response.status_code, 200)
        self.assertIn(b"analytics.js", response.data)

    def test_security_headers(self):
        response = self.client.get("/")
        self.assertEqual(response.headers["X-Content-Type-Options"], "nosniff")
        self.assertEqual(response.headers["X-Frame-Options"], "DENY")
        self.assertEqual(response.headers["Referrer-Policy"], "strict-origin-when-cross-origin")
        csp = response.headers["Content-Security-Policy"]
        self.assertIn("script-src 'self'", csp)
        self.assertIn("style-src 'self' 'unsafe-inline'", csp)
        self.assertIn("frame-ancestors 'none'", csp)

    def test_html_404(self):
        response = self.client.get("/this-page-does-not-exist")
        self.assertEqual(response.status_code, 404)
        self.assertIn(b"404", response.data)
        self.assertIn("text/html", response.content_type)

    def test_api_404_is_json(self):
        response = self.client.get("/api/this-does-not-exist")
        self.assertEqual(response.status_code, 404)
        self.assertEqual(response.get_json()["ok"], False)

    def test_method_not_allowed_is_json(self):
        response = self.client.get("/api/predict")
        self.assertEqual(response.status_code, 405)
        self.assertEqual(response.get_json()["ok"], False)

    def test_favicon(self):
        response = self.client.get("/favicon.ico")
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.mimetype, "image/svg+xml")
        response.close()

    # ------------------------------------------------------------------ #
    # Prediction
    # ------------------------------------------------------------------ #

    def test_predict_requires_json(self):
        response = self.client.post("/api/predict", data="not json", content_type="text/plain")
        self.assertEqual(response.status_code, 400)
        self.assertIn("JSON body", response.get_json()["error"])

    def test_predict_requires_url(self):
        response = self.client.post("/api/predict", json={})
        self.assertEqual(response.status_code, 400)
        self.assertEqual(response.get_json()["ok"], False)

    def test_predict_official_login_is_low_risk(self):
        response = self.client.post("/api/predict", json={"url": "https://accounts.google.com/signin"})
        self.assertEqual(response.status_code, 200)
        payload = response.get_json()
        result = payload["result"]

        self.assertTrue(payload["ok"])
        self.assertEqual(result["assessment"], "safe")
        self.assertFalse(result["is_phishing"])
        self.assertLess(result["risk_score"], 50)
        self.assertEqual(len(result["models"]), 9)
        self.assertEqual(len(result["feature_profile"]), 48)
        self.assertEqual(result["consensus"]["total"], 9)
        self.assertGreaterEqual(result["timing"]["total_ms"], 0)
        self.assertTrue(result["info"]["registrable_domain"] == "google.com")

    def test_predict_phishing_url(self):
        response = self.client.post(
            "/api/predict",
            json={"url": "http://paypal.com.secure-login.xyz/verify/account"},
        )
        self.assertEqual(response.status_code, 200)
        result = response.get_json()["result"]

        self.assertTrue(result["is_phishing"])
        self.assertEqual(result["assessment"], "phishing")
        self.assertGreaterEqual(result["risk_score"], 50)
        self.assertEqual(len(result["models"]), 9)
        self.assertEqual(result["consensus"]["phishing_votes"], sum(
            1 for model in result["models"] if model["vote"] == "phishing"
        ))
        self.assertTrue(result["signals"])
        self.assertTrue(result["top_drivers"])

    def test_predict_bare_domain_is_normalised(self):
        response = self.client.post("/api/predict", json={"url": "example.com"})
        self.assertEqual(response.status_code, 200)
        result = response.get_json()["result"]
        self.assertEqual(result["url"], "https://example.com")
        self.assertEqual(result["info"]["scheme"], "https")

    def test_predict_rejects_invalid_url(self):
        response = self.client.post("/api/predict", json={"url": "not a url"})
        self.assertEqual(response.status_code, 400)
        self.assertIn("spaces", response.get_json()["error"].lower())

    def test_prediction_never_opens_the_url(self):
        with mock.patch("requests.get", side_effect=AssertionError("network access attempted")):
            response = self.client.post("/api/predict", json={"url": "https://example.com/never-fetched"})
        self.assertEqual(response.status_code, 200)
        self.assertTrue(response.get_json()["ok"])

    def test_scan_is_recorded_in_live_stats(self):
        before = self.client.get("/api/stats").get_json()["total_scans"]
        self.client.post("/api/predict", json={"url": "https://github.com/scikit-learn/scikit-learn"})
        after = self.client.get("/api/stats").get_json()["total_scans"]
        self.assertEqual(after, before + 1)

    # ------------------------------------------------------------------ #
    # Batch
    # ------------------------------------------------------------------ #

    def test_batch_mixes_valid_and_invalid_urls(self):
        response = self.client.post(
            "/api/batch",
            json={
                "urls": [
                    "https://www.paypal.com/signin",
                    "http://dhl-parcel-tracking.icu/track?id=829331",
                    "not a url",
                ]
            },
        )
        self.assertEqual(response.status_code, 200)
        payload = response.get_json()
        self.assertTrue(payload["ok"])
        self.assertEqual(payload["meta"]["processed"], 2)
        self.assertEqual(payload["meta"]["rejected"], 1)
        self.assertEqual(len(payload["results"]), 3)
        self.assertIsNone(payload["results"][2])
        self.assertEqual(payload["errors"][0]["index"], 2)

    def test_batch_rejects_non_array(self):
        response = self.client.post("/api/batch", json={"urls": "https://example.com"})
        self.assertEqual(response.status_code, 400)

    def test_batch_rejects_empty_array(self):
        response = self.client.post("/api/batch", json={"urls": []})
        self.assertEqual(response.status_code, 400)

    def test_batch_rejects_oversized_payload(self):
        urls = [f"https://example.com/{index}" for index in range(MAX_BATCH_SIZE + 1)]
        response = self.client.post("/api/batch", json={"urls": urls})
        self.assertEqual(response.status_code, 400)
        self.assertIn(str(MAX_BATCH_SIZE), response.get_json()["error"])

    # ------------------------------------------------------------------ #
    # Metadata and analytics
    # ------------------------------------------------------------------ #

    def test_models_endpoint(self):
        response = self.client.get("/api/models")
        self.assertEqual(response.status_code, 200)
        payload = response.get_json()
        self.assertEqual(len(payload["models"]), 9)
        self.assertIn(payload["best_model"], {model["key"] for model in payload["models"]})
        self.assertGreater(payload["dataset"]["rows"], 0)
        self.assertIn("accuracy", payload["robustness"])

    def test_analytics_endpoint(self):
        response = self.client.get("/api/analytics")
        self.assertEqual(response.status_code, 200)
        payload = response.get_json()
        self.assertEqual(len(payload["metadata"]["models"]), 9)
        self.assertEqual(len(payload["model_catalogue"]), 9)
        self.assertIn("total_scans", payload["live"])

    def test_stats_shape(self):
        payload = self.client.get("/api/stats").get_json()
        for key in ("total_scans", "phishing_scans", "suspicious_scans", "safe_scans", "avg_risk", "trend"):
            self.assertIn(key, payload)
        self.assertEqual(len(payload["trend"]), 7)

    def test_examples_endpoint(self):
        response = self.client.get("/api/examples")
        self.assertEqual(response.status_code, 200)
        examples = response.get_json()["examples"]
        self.assertGreaterEqual(len(examples), 4)
        self.assertLessEqual(len(examples), 6)
        for example in examples:
            self.assertTrue(example["url"].startswith("http"))


if __name__ == "__main__":
    unittest.main()
