"""Lexical URL feature engineering for phishing detection.

Every feature is derived from the URL string itself. No network requests are
made, so scanning is fast, private and cannot be abused for SSRF.
"""
from __future__ import annotations

import ipaddress
import math
import re
from collections import Counter
from dataclasses import dataclass
from typing import Any
from urllib.parse import urlparse

MAX_URL_LENGTH = 2048

# --------------------------------------------------------------------------- #
# Feature specification (order matters: models are trained on this order)
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class FeatureSpec:
    name: str
    label: str
    description: str
    group: str


FEATURE_SPECS: list[FeatureSpec] = [
    FeatureSpec("url_length", "URL length", "Total number of characters in the URL.", "Structure"),
    FeatureSpec("hostname_length", "Hostname length", "Characters in the hostname (domain + subdomains).", "Structure"),
    FeatureSpec("path_length", "Path length", "Characters in the URL path.", "Structure"),
    FeatureSpec("query_length", "Query length", "Characters in the query string.", "Structure"),
    FeatureSpec("num_dots", "Dot count", "Number of dots in the URL.", "Structure"),
    FeatureSpec("num_hyphens", "Hyphen count", "Number of hyphens in the URL.", "Structure"),
    FeatureSpec("num_underscores", "Underscore count", "Number of underscores in the URL.", "Structure"),
    FeatureSpec("num_slashes", "Slash count", "Number of forward slashes in the URL.", "Structure"),
    FeatureSpec("num_digits", "Digit count", "Number of digit characters in the URL.", "Structure"),
    FeatureSpec("num_letters", "Letter count", "Number of alphabetic characters in the URL.", "Structure"),
    FeatureSpec("num_special_chars", "Special characters", "Count of @ ? = & % # + ~ ! $ * ( ) ; , ' characters.", "Structure"),
    FeatureSpec("num_params", "Query parameters", "Number of parameters in the query string.", "Structure"),
    FeatureSpec("has_fragment", "Fragment present", "Whether the URL contains a # fragment.", "Structure"),
    FeatureSpec("digit_ratio", "Digit ratio", "Digits divided by total URL length.", "Structure"),
    FeatureSpec("letter_ratio", "Letter ratio", "Letters divided by total URL length.", "Structure"),
    FeatureSpec("special_ratio", "Special char ratio", "Special characters divided by total URL length.", "Structure"),
    FeatureSpec("url_entropy", "URL entropy", "Shannon entropy of the full URL (higher = more random).", "Structure"),
    FeatureSpec("hostname_entropy", "Hostname entropy", "Shannon entropy of the hostname.", "Host"),
    FeatureSpec("longest_token", "Longest token", "Length of the longest uninterrupted alphanumeric run.", "Structure"),
    FeatureSpec("num_percent_encoded", "Percent-encoded chars", "Number of %XX escape sequences in the URL.", "Obfuscation"),
    FeatureSpec("path_depth", "Path depth", "Number of non-empty path segments.", "Structure"),
    FeatureSpec("is_ip", "IP-address host", "Hostname is a raw IPv4/IPv6 address instead of a domain.", "Host"),
    FeatureSpec("has_port", "Explicit port", "URL specifies a non-default network port.", "Host"),
    FeatureSpec("num_subdomains", "Subdomain depth", "Number of subdomain labels before the registrable domain.", "Host"),
    FeatureSpec("tld_length", "TLD length", "Character length of the top-level domain.", "Host"),
    FeatureSpec("suspicious_tld", "Suspicious TLD", "TLD is frequently abused for phishing (e.g. .tk, .xyz, .top).", "Host"),
    FeatureSpec("common_tld", "Common TLD", "TLD is in the widely trusted common set (com, org, edu, gov, etc.).", "Host"),
    FeatureSpec("hostname_digit_count", "Digits in hostname", "Number of digits in the hostname.", "Host"),
    FeatureSpec("hostname_hyphen_count", "Hyphens in hostname", "Number of hyphens in the hostname.", "Host"),
    FeatureSpec("has_www", "WWW prefix", "Hostname begins with the www subdomain.", "Host"),
    FeatureSpec("has_punycode", "Punycode / IDN", "Hostname contains punycode (xn--), often used for homograph attacks.", "Obfuscation"),
    FeatureSpec("has_at_symbol", "@ in URL", "URL contains an @ character, which can hide the real destination.", "Obfuscation"),
    FeatureSpec("double_slash_path", "Double slash in path", "Path contains //, a common redirect/obfuscation trick.", "Obfuscation"),
    FeatureSpec("is_shortener", "URL shortener", "Hostname belongs to a known URL-shortening service.", "Host"),
    FeatureSpec("keyword_count", "Suspicious keywords", "Count of credential/urgency keywords such as login, verify, secure.", "Content"),
    FeatureSpec("brand_impersonation", "Brand impersonation", "A well-known brand appears in the hostname but not on its official domain.", "Content"),
    FeatureSpec("suspicious_extension", "Dangerous extension", "Path ends in an executable or archive extension (exe, apk, zip, ...).", "Content"),
    FeatureSpec("has_hex_encoding", "Hex obfuscation", "URL contains three or more percent-encoded characters.", "Obfuscation"),
    FeatureSpec("hostname_token_count", "Hostname tokens", "Number of hyphen/dot separated tokens in the hostname.", "Host"),
    FeatureSpec("path_keyword_count", "Path keywords", "Suspicious keywords found specifically in the path.", "Content"),
    FeatureSpec("official_brand_domain", "Official brand domain", "Hostname belongs to the verified domain of a well-known brand.", "Reputation"),
    FeatureSpec("brand_keyword_combo", "Brand + keyword combo", "Brand impersonation appears together with credential keywords.", "Content"),
    FeatureSpec("hostname_consonant_run", "Consonant run", "Longest consonant run in the hostname (random domains score high).", "Host"),
    FeatureSpec("digit_letter_transitions", "Digit/letter switches", "Count of digit-to-letter transitions, typical of random tokens.", "Obfuscation"),
    FeatureSpec("embedded_url_count", "Embedded URLs", "Number of http(s) fragments hidden in the path or query.", "Obfuscation"),
    FeatureSpec("path_word_count", "Path word count", "Number of alphabetic words (3+ letters) in the path.", "Content"),
    FeatureSpec("path_avg_word_length", "Path word length", "Average length of alphabetic words in the path.", "Content"),
    FeatureSpec("brand_in_path", "Brand in path", "A well-known brand name appears in the URL path.", "Content"),
]

FEATURE_NAMES: list[str] = [spec.name for spec in FEATURE_SPECS]
FEATURE_META: dict[str, dict[str, str]] = {
    spec.name: {"label": spec.label, "description": spec.description, "group": spec.group}
    for spec in FEATURE_SPECS
}

# --------------------------------------------------------------------------- #
# Reference lists
# --------------------------------------------------------------------------- #

SUSPICIOUS_TLDS = {
    "tk", "ml", "ga", "cf", "gq", "xyz", "top", "club", "work", "click", "link",
    "live", "icu", "buzz", "cam", "rest", "monster", "sbs", "cfd", "quest", "cyou",
    "bar", "lol", "best", "loan", "men", "review", "country", "stream", "download",
    "racing", "online", "site", "space", "website", "pw", "cc", "zip", "mov", "su",
    "ru", "cn", "biz", "info", "pro", "name", "mobi", "vip", "fun", "store", "shop",
}

COMMON_TLDS = {
    "com", "org", "net", "edu", "gov", "mil", "int", "io", "co", "de", "uk", "fr",
    "ca", "au", "jp", "ch", "nl", "se", "no", "fi", "dk", "it", "es", "br", "in",
    "us", "eu", "nz", "ie", "be", "at", "pl", "cz", "pt", "gr", "il", "mx", "za",
    "ar", "cl", "sg", "hk", "kr", "tw", "tr", "ae", "sa", "id", "my", "ph", "th",
    "vn", "edu", "gov", "ac", "app", "dev", "tech", "ai",
}

MULTI_PART_SUFFIXES = {
    "co.uk", "org.uk", "ac.uk", "gov.uk", "me.uk", "ltd.uk", "plc.uk",
    "com.au", "net.au", "org.au", "edu.au", "gov.au", "id.au",
    "co.jp", "ne.jp", "or.jp", "ac.jp", "go.jp",
    "co.in", "net.in", "org.in", "gen.in", "firm.in", "ind.in", "ac.in", "gov.in",
    "com.br", "net.br", "org.br", "gov.br", "edu.br",
    "com.mx", "org.mx", "net.mx", "gob.mx", "edu.mx",
    "com.ar", "net.ar", "org.ar", "gob.ar",
    "com.cn", "net.cn", "org.cn", "gov.cn", "edu.cn",
    "com.tw", "net.tw", "org.tw", "gov.tw", "edu.tw",
    "co.nz", "net.nz", "org.nz", "govt.nz", "ac.nz",
    "co.za", "net.za", "org.za", "gov.za", "ac.za",
    "com.sg", "net.sg", "org.sg", "gov.sg", "edu.sg",
    "com.my", "net.my", "org.my", "gov.my", "edu.my",
    "co.id", "net.id", "org.id", "go.id", "ac.id",
    "com.tr", "net.tr", "org.tr", "gov.tr", "edu.tr",
    "com.pk", "net.pk", "org.pk", "gov.pk", "edu.pk",
    "com.ng", "net.ng", "org.ng", "gov.ng", "edu.ng",
    "co.ke", "org.ke", "go.ke", "ac.ke",
    "com.hk", "net.hk", "org.hk", "gov.hk", "edu.hk",
    "co.kr", "or.kr", "go.kr", "ac.kr",
    "com.sa", "net.sa", "org.sa", "gov.sa", "edu.sa",
    "com.eg", "net.eg", "org.eg", "gov.eg", "edu.eg",
}

SHORTENERS = {
    "bit.ly", "goo.gl", "tinyurl.com", "t.co", "ow.ly", "is.gd", "buff.ly",
    "cutt.ly", "rb.gy", "tiny.cc", "lnkd.in", "s.id", "t.ly", "shorturl.at",
    "rebrand.ly", "bit.do", "qr.ae", "v.gd", "shorte.st", "adf.ly", "bl.ink",
    "soo.gd", "clck.ru", "u.to", "x.co", "me2.do", "trib.al",
}

SUSPICIOUS_EXTENSIONS = {
    "exe", "scr", "apk", "bat", "cmd", "msi", "zip", "rar", "7z", "js", "vbs",
    "jar", "ps1", "dll", "docm", "xlsm", "pptm", "hta", "lnk", "iso", "img",
    "bin", "com", "pif", "reg", "wsf", "cpl", "hta",
}

SUSPICIOUS_KEYWORDS = (
    "login", "signin", "sign-in", "verify", "verification", "secure", "account",
    "update", "confirm", "password", "passwd", "bank", "banking", "wallet",
    "billing", "invoice", "payment", "recover", "unlock", "suspend", "alert",
    "support", "auth", "credential", "validation", "webscr", "cmd", "session",
    "unusual", "limited", "expire", "reset",
)

PATH_KEYWORDS = (
    "login", "signin", "verify", "secure", "account", "update", "confirm",
    "password", "bank", "wallet", "billing", "invoice", "payment", "recover",
    "unlock", "auth", "webscr", "reset", "session",
)

BRANDS: dict[str, tuple[str, ...]] = {
    "paypal": ("paypal.com",),
    "apple": ("apple.com", "icloud.com"),
    "microsoft": ("microsoft.com", "live.com", "office.com", "outlook.com"),
    "google": ("google.com", "gmail.com", "youtube.com"),
    "amazon": ("amazon.com", "amazon.co.uk", "amazon.de", "amazon.in"),
    "facebook": ("facebook.com", "fb.com"),
    "instagram": ("instagram.com",),
    "netflix": ("netflix.com",),
    "whatsapp": ("whatsapp.com",),
    "linkedin": ("linkedin.com",),
    "dropbox": ("dropbox.com",),
    "adobe": ("adobe.com",),
    "chase": ("chase.com",),
    "wellsfargo": ("wellsfargo.com",),
    "bankofamerica": ("bankofamerica.com",),
    "coinbase": ("coinbase.com",),
    "binance": ("binance.com",),
    "metamask": ("metamask.io",),
    "dhl": ("dhl.com",),
    "fedex": ("fedex.com",),
    "usps": ("usps.com",),
    "steam": ("steampowered.com", "steamcommunity.com"),
    "roblox": ("roblox.com",),
    "discord": ("discord.com",),
    "spotify": ("spotify.com",),
    "tiktok": ("tiktok.com",),
    "twitter": ("twitter.com", "x.com"),
    "yahoo": ("yahoo.com",),
    "outlook": ("outlook.com", "live.com"),
    "docusign": ("docusign.com", "docusign.net"),
    "ebay": ("ebay.com", "ebay.co.uk", "ebay.de"),
    "walmart": ("walmart.com",),
    "booking": ("booking.com",),
    "airbnb": ("airbnb.com",),
    "uber": ("uber.com",),
    "slack": ("slack.com",),
    "zoom": ("zoom.us", "zoom.com"),
    "wise": ("wise.com",),
    "revolut": ("revolut.com",),
    "visa": ("visa.com",),
    "mastercard": ("mastercard.com", "mastercard.us"),
    "payoneer": ("payoneer.com",),
    "shopify": ("shopify.com",),
    "stripe": ("stripe.com",),
    "openai": ("openai.com",),
}

SPECIAL_CHARS = set("@?=&%#+~!$*();,'")

_PERCENT_RE = re.compile(r"%[0-9A-Fa-f]{2}")
_TOKEN_RE = re.compile(r"[A-Za-z0-9]+")


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #


class URLValidationError(ValueError):
    """Raised when a user-supplied URL cannot be analysed."""


def normalize_url(raw: str) -> str:
    """Validate and normalise a user-supplied URL.

    Bare hostnames such as ``example.com`` are upgraded to HTTPS, which is a
    safer assumption than treating them as insecure HTTP URLs.
    """
    if not isinstance(raw, str):
        raise URLValidationError("URL must be a string.")
    url = raw.strip()
    if not url:
        raise URLValidationError("Please enter a URL to scan.")
    if len(url) > MAX_URL_LENGTH:
        raise URLValidationError(f"URL is too long (maximum {MAX_URL_LENGTH} characters).")
    if any(ch.isspace() for ch in url):
        raise URLValidationError("URL cannot contain spaces.")
    if "://" not in url:
        url = "https://" + url
    try:
        parsed = urlparse(url)
    except ValueError as exc:
        raise URLValidationError("This does not look like a valid URL.") from exc
    if parsed.scheme.lower() not in {"http", "https"}:
        raise URLValidationError("Only http:// and https:// URLs can be scanned.")
    host = parsed.hostname
    if not host:
        raise URLValidationError("URL must include a valid hostname.")
    host = host.rstrip(".")
    if "." not in host and not _is_ip(host) and host.lower() != "localhost":
        raise URLValidationError("Hostname must contain a dot (for example, example.com).")
    # Accessing .port raises for malformed ports
    try:
        _ = parsed.port
    except ValueError as exc:
        raise URLValidationError("URL contains an invalid port.") from exc
    return url


def _is_ip(host: str) -> bool:
    try:
        ipaddress.ip_address(host.strip("[]"))
        return True
    except ValueError:
        return False


def _entropy(value: str) -> float:
    if not value:
        return 0.0
    counts = Counter(value)
    length = len(value)
    return round(-sum((count / length) * math.log2(count / length) for count in counts.values()), 4)


def _split_host(host: str) -> tuple[list[str], str, str]:
    """Return (labels, suffix, registrable_domain)."""
    labels = [label for label in host.lower().rstrip(".").split(".") if label]
    if not labels:
        return [], "", ""
    if len(labels) == 1:
        return labels, "", labels[0]
    if len(labels) >= 3 and ".".join(labels[-2:]) in MULTI_PART_SUFFIXES:
        suffix = ".".join(labels[-2:])
        registrable = ".".join(labels[-3:])
        return labels, suffix, registrable
    suffix = labels[-1]
    registrable = ".".join(labels[-2:])
    return labels, suffix, registrable


def _safe_port(parsed: Any) -> int | None:
    try:
        return parsed.port
    except ValueError:
        return None


def _brand_impersonation(hostname: str, registrable: str) -> int:
    host = hostname.lower()
    registrable = registrable.lower()
    for brand, official_domains in BRANDS.items():
        # Match brand as a complete token inside the hostname
        if not re.search(rf"(^|[.\-_]){re.escape(brand)}([.\-_]|$)", host):
            continue
        if any(registrable == domain or registrable.endswith("." + domain) for domain in official_domains):
            return 0
        # Also allow the official domain when the brand appears elsewhere in a
        # trusted hostname (e.g. accounts.google.com used for OAuth flows).
        if any(host == domain or host.endswith("." + domain) for domain in official_domains):
            return 0
        return 1
    return 0


def _count_keywords(haystack: str, keywords: tuple[str, ...]) -> int:
    total = 0
    for keyword in keywords:
        total += haystack.count(keyword)
    return min(total, 20)


OFFICIAL_DOMAINS = {domain for domains in BRANDS.values() for domain in domains}


def _official_brand_domain(registrable: str) -> int:
    return int(registrable.lower() in OFFICIAL_DOMAINS)


def _brand_in_path(path: str) -> int:
    haystack = path.lower()
    for brand in BRANDS:
        if re.search(rf"(^|[/\-_.]){re.escape(brand)}([/\-_.]|$)", haystack):
            return 1
    return 0


# --------------------------------------------------------------------------- #
# Public API
# --------------------------------------------------------------------------- #


def extract_features(url: str) -> dict[str, float]:
    """Extract all model features from a URL.

    The URL is expected to be normalised (call :func:`normalize_url` first).
    """
    parsed = urlparse(url)
    hostname = (parsed.hostname or "").lower().rstrip(".")
    path = parsed.path or ""
    query = parsed.query or ""
    full = url.lower()

    host_labels, suffix, registrable = _split_host(hostname)
    is_ip = _is_ip(hostname)
    url_length = len(url)

    num_percent_encoded = len(_PERCENT_RE.findall(url))
    special_count = sum(full.count(ch) for ch in SPECIAL_CHARS)
    keyword_count = _count_keywords(full, SUSPICIOUS_KEYWORDS)
    path_keyword_count = _count_keywords(path.lower(), PATH_KEYWORDS)
    brand_impersonation = _brand_impersonation(hostname, registrable)
    brand_in_path = _brand_in_path(path)
    official_brand_domain = _official_brand_domain(registrable)
    is_shortener = int(
        bool(registrable) and any(registrable == short or registrable.endswith("." + short) for short in SHORTENERS)
    )
    path_segments = [segment for segment in path.split("/") if segment]
    extension = path_segments[-1].rsplit(".", 1)[-1].lower() if path_segments and "." in path_segments[-1] else ""

    path_tokens = [token.lower() for token in _TOKEN_RE.findall(f"{path} {query}") if token.isalpha()]
    path_words = [token for token in path_tokens if len(token) >= 3]
    path_word_count = len(path_words)
    path_avg_word_length = round(sum(len(token) for token in path_words) / path_word_count, 3) if path_word_count else 0.0

    transitions = 0
    for left, right in zip(url, url[1:]):
        if left.isdigit() != right.isdigit() and (left.isalnum() and right.isalnum()):
            transitions += 1

    hostname_letters = re.sub(r"[^a-z]", "", hostname)
    consonant_runs = re.findall(r"[bcdfghjklmnpqrstvwxyz]+", hostname_letters)
    hostname_consonant_run = max((len(run) for run in consonant_runs), default=0)
    embedded_url_count = min((path + " " + query).lower().count("http"), 5)

    features: dict[str, float] = {
        "url_length": url_length,
        "hostname_length": len(hostname),
        "path_length": len(path),
        "query_length": len(query),
        "num_dots": full.count("."),
        "num_hyphens": full.count("-"),
        "num_underscores": full.count("_"),
        "num_slashes": full.count("/"),
        "num_digits": sum(ch.isdigit() for ch in url),
        "num_letters": sum(ch.isalpha() for ch in url),
        "num_special_chars": special_count,
        "num_params": (query.count("&") + 1) if query else 0,
        "has_fragment": int(bool(parsed.fragment)),
        "digit_ratio": round(sum(ch.isdigit() for ch in url) / url_length, 4) if url_length else 0.0,
        "letter_ratio": round(sum(ch.isalpha() for ch in url) / url_length, 4) if url_length else 0.0,
        "special_ratio": round(special_count / url_length, 4) if url_length else 0.0,
        "url_entropy": _entropy(url),
        "hostname_entropy": _entropy(hostname),
        "longest_token": max((len(token) for token in _TOKEN_RE.findall(url)), default=0),
        "num_percent_encoded": num_percent_encoded,
        "path_depth": len(path_segments),
        "is_ip": int(is_ip),
        "has_port": int(_safe_port(parsed) is not None),
        "num_subdomains": 0 if is_ip else max(len(host_labels) - len(suffix.split(".")) - 1, 0) if suffix else 0,
        "tld_length": len(suffix.split(".")[-1]) if suffix else 0,
        "suspicious_tld": int(suffix.split(".")[-1] in SUSPICIOUS_TLDS) if suffix else 0,
        "common_tld": int(suffix.split(".")[-1] in COMMON_TLDS) if suffix else 0,
        "hostname_digit_count": sum(ch.isdigit() for ch in hostname),
        "hostname_hyphen_count": hostname.count("-"),
        "has_www": int(hostname == "www" or hostname.startswith("www.")),
        "has_punycode": int("xn--" in hostname),
        "has_at_symbol": int("@" in url),
        "double_slash_path": int("//" in path),
        "is_shortener": is_shortener,
        "keyword_count": keyword_count,
        "brand_impersonation": brand_impersonation,
        "suspicious_extension": int(extension in SUSPICIOUS_EXTENSIONS),
        "has_hex_encoding": int(num_percent_encoded >= 3),
        "hostname_token_count": len([token for token in re.split(r"[.\-_]", hostname) if token]),
        "path_keyword_count": path_keyword_count,
        "official_brand_domain": official_brand_domain,
        "brand_keyword_combo": int(bool(brand_impersonation and keyword_count)),
        "hostname_consonant_run": hostname_consonant_run,
        "digit_letter_transitions": transitions,
        "embedded_url_count": embedded_url_count,
        "path_word_count": path_word_count,
        "path_avg_word_length": path_avg_word_length,
        "brand_in_path": brand_in_path,
    }
    return features


def url_info(url: str) -> dict[str, Any]:
    """Return display metadata for a normalised URL."""
    parsed = urlparse(url)
    hostname = (parsed.hostname or "").lower().rstrip(".")
    _, suffix, registrable = _split_host(hostname)
    return {
        "url": url,
        "scheme": parsed.scheme.lower(),
        "hostname": hostname,
        "path": parsed.path or "/",
        "query": parsed.query,
        "tld": suffix.split(".")[-1] if suffix else "",
        "registrable_domain": registrable,
        "is_ip": _is_ip(hostname),
        "port": _safe_port(parsed),
    }
