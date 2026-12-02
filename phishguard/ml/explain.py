"""Rule-based supporting signals for a URL scan.

The ML model produces the verdict. These signals add human-readable context
and are deliberately NOT used to compute the probability, so the explanation
and the prediction stay independent.
"""
from __future__ import annotations

from typing import Any

from ml.features import SUSPICIOUS_TLDS


def _signal(
    key: str,
    label: str,
    detail: str,
    severity: str,
    points: int,
    kind: str = "risk",
) -> dict[str, Any]:
    return {
        "id": key,
        "label": label,
        "detail": detail,
        "severity": severity,
        "points": points,
        "kind": kind,
    }


def build_signals(features: dict[str, float], info: dict[str, Any]) -> list[dict[str, Any]]:
    signals: list[dict[str, Any]] = []
    registrable = info.get("registrable_domain") or info.get("hostname") or "this domain"
    tld = info.get("tld") or ""

    if features["brand_impersonation"]:
        signals.append(
            _signal(
                "brand_impersonation",
                "Brand impersonation",
                f"A well-known brand appears in the hostname, but the registered domain is {registrable}.",
                "critical",
                38,
            )
        )
    if features["is_ip"]:
        signals.append(
            _signal(
                "ip_host",
                "Raw IP address",
                "Phishing pages often use bare IP addresses instead of a domain name.",
                "high",
                30,
            )
        )
    if features["has_punycode"]:
        signals.append(
            _signal(
                "punycode",
                "Punycode / lookalike host",
                "The hostname uses internationalized punycode, which can imitate a trusted brand.",
                "high",
                28,
            )
        )
    if features["has_at_symbol"]:
        signals.append(
            _signal(
                "at_symbol",
                "Destination-hiding @ symbol",
                "Everything before @ is ignored by browsers, so the visible domain may be misleading.",
                "high",
                26,
            )
        )
    if features["suspicious_extension"]:
        signals.append(
            _signal(
                "dangerous_extension",
                "Executable download",
                "The URL points to an executable or archive file type commonly used for malware.",
                "high",
                24,
            )
        )
    if features["embedded_url_count"]:
        signals.append(
            _signal(
                "embedded_url",
                "Embedded destination",
                "Another http(s) URL is nested inside the path or query, a common redirect trick.",
                "high",
                20,
            )
        )
    if features["suspicious_tld"] and tld:
        signals.append(
            _signal(
                "suspicious_tld",
                f"High-risk TLD .{tld}",
                f".{tld} is frequently abused for low-cost phishing campaigns.",
                "medium",
                18,
            )
        )
    if features["is_shortener"]:
        signals.append(
            _signal(
                "shortener",
                "URL shortener",
                "The real destination is hidden behind a shortening service.",
                "medium",
                16,
            )
        )
    if features["has_port"]:
        signals.append(
            _signal(
                "port",
                "Non-standard port",
                "An explicit port is unusual for consumer login pages.",
                "medium",
                10,
            )
        )
    if features["num_subdomains"] >= 3:
        signals.append(
            _signal(
                "subdomains",
                "Deep subdomain chain",
                f"The hostname contains {int(features['num_subdomains'])} subdomains, often used to bury the real domain.",
                "medium",
                12,
            )
        )
    if features["hostname_hyphen_count"] >= 2:
        signals.append(
            _signal(
                "hyphens",
                "Hyphenated hostname",
                f"The hostname contains {int(features['hostname_hyphen_count'])} hyphens, typical of lookalike domains.",
                "medium",
                8,
            )
        )
    if features["hostname_digit_count"] >= 3:
        signals.append(
            _signal(
                "host_digits",
                "Digits in hostname",
                f"The hostname contains {int(features['hostname_digit_count'])} digits, which is uncommon for brands.",
                "low",
                6,
            )
        )
    if features["keyword_count"] >= 2 and not features["official_brand_domain"]:
        signals.append(
            _signal(
                "keywords",
                "Credential keywords",
                "The URL contains login, verification, account or urgency terms.",
                "medium",
                min(7 + int(features["keyword_count"]), 14),
            )
        )
    if features["double_slash_path"]:
        signals.append(
            _signal(
                "double_slash",
                "Double slash in path",
                "A // inside the path can signal an open redirect or obfuscated destination.",
                "low",
                7,
            )
        )
    if features["num_percent_encoded"] >= 3:
        signals.append(
            _signal(
                "encoding",
                "Heavy percent-encoding",
                "Several escaped characters can be used to hide the real URL structure.",
                "low",
                6,
            )
        )
    if not info.get("scheme") == "https":
        signals.append(
            _signal(
                "no_https",
                "No HTTPS",
                "This link is not encrypted. Modern phishing also uses HTTPS, but plain HTTP is still a warning sign.",
                "low",
                5,
            )
        )
    if features["url_length"] >= 110:
        signals.append(
            _signal(
                "length",
                "Unusually long URL",
                "Long URLs are often used to push the real domain out of view.",
                "low",
                4,
            )
        )
    if features["brand_in_path"] and not features["official_brand_domain"]:
        signals.append(
            _signal(
                "brand_in_path",
                "Brand name in path",
                "A brand name appears in the path while the hostname belongs to another domain.",
                "low",
                6,
            )
        )

    if features["official_brand_domain"]:
        signals.insert(
            0,
            _signal(
                "official_domain",
                "Official brand domain",
                f"{registrable} is the verified domain of a recognized brand.",
                "good",
                -30,
                kind="trust",
            ),
        )
    if info.get("scheme") == "https":
        signals.append(
            _signal(
                "https",
                "Encrypted connection",
                "The URL uses HTTPS. Encryption alone does not prove a site is safe.",
                "good",
                -4,
                kind="trust",
            )
        )

    if not any(item["kind"] == "risk" for item in signals):
        signals.append(
            _signal(
                "clean",
                "No suspicious patterns",
                "The lexical profile does not contain the usual phishing signals.",
                "good",
                0,
                kind="trust",
            )
        )

    signals.sort(key=lambda item: (item["kind"] == "risk", abs(item["points"])), reverse=True)
    return signals[:10]


def recommendations_for(probability: float, features: dict[str, float]) -> list[str]:
    if probability >= 0.5:
        items = [
            "Do not enter passwords, card numbers, or one-time codes on this page.",
            "Close the tab and reach the organization through its official app or a bookmark.",
            "Report the link to the impersonated brand or your IT/security team.",
        ]
        if features.get("suspicious_extension"):
            items.insert(1, "Do not download or open any file linked from this URL.")
        return items
    if probability >= 0.3:
        return [
            "Proceed carefully: a few signals are unusual for this URL.",
            "Check the domain letter by letter and confirm it matches the official site.",
            "Prefer opening the service directly instead of following this link.",
        ]
    return [
        "The lexical profile looks benign, but no scanner is perfect.",
        "Confirm the domain and the context (email, message, ad) before signing in.",
        "Use multi-factor authentication to reduce the impact of a stolen password.",
    ]
