"""Unit tests for URL validation and feature extraction."""
from __future__ import annotations

import math
import unittest

from ml.features import (
    FEATURE_NAMES,
    URLValidationError,
    extract_features,
    normalize_url,
    url_info,
)


class NormalizeUrlTests(unittest.TestCase):
    def test_bare_domain_is_upgraded_to_https(self):
        self.assertEqual(normalize_url("example.com"), "https://example.com")

    def test_surrounding_whitespace_is_stripped(self):
        self.assertEqual(normalize_url("  https://example.com/a  "), "https://example.com/a")

    def test_http_is_allowed(self):
        self.assertEqual(normalize_url("http://example.com"), "http://example.com")

    def test_empty_url_is_rejected(self):
        with self.assertRaises(URLValidationError):
            normalize_url("   ")

    def test_non_http_scheme_is_rejected(self):
        with self.assertRaises(URLValidationError):
            normalize_url("ftp://example.com/file.txt")

    def test_spaces_are_rejected(self):
        with self.assertRaises(URLValidationError):
            normalize_url("https://exa mple.com")

    def test_hostname_without_dot_is_rejected(self):
        with self.assertRaises(URLValidationError):
            normalize_url("https://intranet")

    def test_overlong_url_is_rejected(self):
        with self.assertRaises(URLValidationError):
            normalize_url("https://example.com/" + "a" * 3000)

    def test_malformed_port_is_rejected(self):
        with self.assertRaises(URLValidationError):
            normalize_url("http://example.com:notaport/")

    def test_non_string_is_rejected(self):
        with self.assertRaises(URLValidationError):
            normalize_url(None)  # type: ignore[arg-type]


class FeatureExtractionTests(unittest.TestCase):
    def test_feature_contract(self):
        self.assertEqual(len(FEATURE_NAMES), 48)
        self.assertEqual(len(set(FEATURE_NAMES)), 48)
        features = extract_features(normalize_url("https://example.com/path?q=1"))
        self.assertEqual(list(features), FEATURE_NAMES)

    def test_all_features_are_finite_non_negative_numbers(self):
        urls = [
            "https://accounts.google.com/signin",
            "http://paypal.com.secure-login.xyz/verify/account?session=91823",
            "https://github.com/scikit-learn/scikit-learn",
            "http://192.168.1.10:8080/admin/login.php",
            "https://bit.ly/3xYzAbC",
        ]
        for url in urls:
            features = extract_features(normalize_url(url))
            for name, value in features.items():
                self.assertIsInstance(value, (int, float), name)
                self.assertTrue(math.isfinite(value), name)
                self.assertGreaterEqual(value, 0, name)

    def test_structural_counts(self):
        features = extract_features(normalize_url("https://example.com/a/b?x=1&y=2"))
        self.assertEqual(features["path_depth"], 2)
        self.assertEqual(features["num_params"], 2)
        self.assertEqual(features["has_at_symbol"], 0)
        self.assertEqual(features["has_port"], 0)

    def test_suspicious_tld_and_brand_impersonation(self):
        features = extract_features(normalize_url("http://paypal.com.secure-login.xyz/verify/account"))
        self.assertEqual(features["brand_impersonation"], 1)
        self.assertEqual(features["official_brand_domain"], 0)
        self.assertEqual(features["brand_keyword_combo"], 1)
        self.assertEqual(features["suspicious_tld"], 1)
        self.assertNotIn("is_https", features)

    def test_official_brand_is_not_impersonation(self):
        features = extract_features(normalize_url("https://accounts.google.com/signin"))
        self.assertEqual(features["brand_impersonation"], 0)
        self.assertEqual(features["official_brand_domain"], 1)

    def test_ip_address_host(self):
        features = extract_features(normalize_url("http://192.168.1.10:8080/admin"))
        self.assertEqual(features["is_ip"], 1)
        self.assertEqual(features["has_port"], 1)

    def test_shortener_detection(self):
        self.assertEqual(extract_features(normalize_url("https://bit.ly/abc123"))["is_shortener"], 1)
        self.assertEqual(extract_features(normalize_url("https://example.com/abc123"))["is_shortener"], 0)

    def test_executable_extension(self):
        features = extract_features(normalize_url("https://example.com/downloads/invoice.exe"))
        self.assertEqual(features["suspicious_extension"], 1)

    def test_brand_in_path(self):
        features = extract_features(normalize_url("https://github.com/paypal/checkout-sdk"))
        self.assertEqual(features["brand_in_path"], 1)

    def test_punycode_detection(self):
        features = extract_features(normalize_url("https://xn--pypal-4ve.com/login"))
        self.assertEqual(features["has_punycode"], 1)

    def test_percent_encoding_detection(self):
        features = extract_features(normalize_url("https://example.com/%70%61%79%70%61%6c"))
        self.assertEqual(features["has_hex_encoding"], 1)


class UrlInfoTests(unittest.TestCase):
    def test_registrable_domain(self):
        info = url_info(normalize_url("https://accounts.google.com/signin?q=1"))
        self.assertEqual(info["registrable_domain"], "google.com")
        self.assertEqual(info["tld"], "com")
        self.assertEqual(info["scheme"], "https")
        self.assertEqual(info["hostname"], "accounts.google.com")

    def test_multi_part_suffix(self):
        info = url_info(normalize_url("https://www.bbc.co.uk/news"))
        self.assertEqual(info["registrable_domain"], "bbc.co.uk")
        self.assertEqual(info["tld"], "uk")

    def test_port_is_exposed(self):
        info = url_info(normalize_url("http://example.com:8080/path"))
        self.assertEqual(info["port"], 8080)


if __name__ == "__main__":
    unittest.main()
