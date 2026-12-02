"""Collect modern benign URLs from public sitemaps.

Uses the Majestic Million domain ranking as a seed list, reads each domain's
robots.txt / sitemap index, and samples real internal page URLs. Only public
sitemap data is used; no page scraping or authentication.

The generated CSV is committed with the project, so this script is only needed
to refresh the corpus.

Usage:
    python -m data.collect_modern_benign --domains 250 --per-domain 60
"""
from __future__ import annotations

import argparse
import csv
import random
import re
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from urllib.parse import urlparse

import requests

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from config import RAW_DIR  # noqa: E402

USER_AGENT = "PhishGuardDatasetBot/1.0 (+academic URL detection project; sitemap only)"
ASSET_EXTENSIONS = {
    "jpg", "jpeg", "png", "gif", "svg", "webp", "ico", "css", "js", "json",
    "xml", "txt", "pdf", "zip", "gz", "rar", "7z", "mp4", "mp3", "wav", "avi",
    "mov", "woff", "woff2", "ttf", "eot", "doc", "docx", "xls", "xlsx", "ppt",
    "pptx", "apk", "exe", "dmg", "iso", "bin", "csv", "rss", "atom", "map",
}
LOC_RE = re.compile(r"<loc>\s*(.*?)\s*</loc>", re.IGNORECASE | re.DOTALL)
SITEMAP_RE = re.compile(r"(?im)^sitemap:\s*(\S+)")
MAX_XML_BYTES = 3_000_000
HEADERS = {"User-Agent": USER_AGENT, "Accept": "text/xml,application/xml,text/plain,*/*"}


def load_domains(limit: int, seed: int) -> list[str]:
    path = RAW_DIR / "majestic_million.csv"
    if not path.exists():
        raise SystemExit(
            "Missing data/raw/majestic_million.csv. Download it from "
            "https://downloads.majestic.com/majestic_million.csv"
        )
    with path.open("r", encoding="utf-8", errors="ignore") as handle:
        reader = csv.DictReader(handle)
        domains = [row["Domain"].strip().lower() for row in reader if row.get("Domain")]
    if not domains:
        raise SystemExit("Majestic Million file is empty.")

    rng = random.Random(seed)
    head = domains[: min(120, limit)]
    rest = domains[120 : min(6000, len(domains))]
    tail = rng.sample(rest, k=max(0, limit - len(head)))
    return head + tail


def fetch_text(url: str, timeout: float = 8.0) -> str:
    try:
        response = requests.get(url, headers=HEADERS, timeout=timeout, stream=True)
        if not response.ok:
            return ""
        content_type = response.headers.get("content-type", "").lower()
        if "html" in content_type and "xml" not in content_type:
            return ""
        chunks: list[bytes] = []
        total = 0
        for chunk in response.iter_content(chunk_size=65536):
            chunks.append(chunk)
            total += len(chunk)
            if total >= MAX_XML_BYTES:
                break
        return b"".join(chunks).decode("utf-8", errors="ignore")
    except requests.RequestException:
        return ""


def find_sitemaps(domain: str) -> list[str]:
    sitemaps: list[str] = []
    for scheme in ("https", "http"):
        text = fetch_text(f"{scheme}://{domain}/robots.txt", timeout=6)
        if text:
            sitemaps = [url for url in SITEMAP_RE.findall(text) if url.startswith("http")]
            if sitemaps:
                break
    if not sitemaps:
        sitemaps = [f"https://{domain}/sitemap.xml"]
    # Prefer indexes and English/global sitemaps, avoid language-specific noise.
    unique = list(dict.fromkeys(sitemaps))
    unique.sort(key=lambda value: ("index" not in value.lower(), "en" not in value.lower()))
    return unique[:3]


def is_page_url(url: str, domain: str) -> bool:
    try:
        parsed = urlparse(url)
    except ValueError:
        return False
    if parsed.scheme not in {"http", "https"} or not parsed.hostname:
        return False
    host = parsed.hostname.lower()
    if not (host == domain or host.endswith("." + domain)):
        return False
    path = parsed.path or "/"
    if path in {"", "/"} and not parsed.query:
        return False
    extension = path.rsplit(".", 1)[-1].lower() if "." in path.rsplit("/", 1)[-1] else ""
    if extension in ASSET_EXTENSIONS:
        return False
    if "sitemap" in url.lower():
        return False
    if len(url) < 20 or len(url) > 260:
        return False
    return True


def diversify(urls: list[str], cap: int, rng: random.Random) -> list[str]:
    """Round-robin across first path segments so one template cannot dominate."""
    buckets: dict[str, list[str]] = {}
    for url in urls:
        path = urlparse(url).path.strip("/")
        key = path.split("/", 1)[0].lower() or "_root"
        buckets.setdefault(key, []).append(url)
    for bucket in buckets.values():
        rng.shuffle(bucket)
    keys = list(buckets)
    rng.shuffle(keys)
    selected: list[str] = []
    while len(selected) < cap and any(buckets.values()):
        for key in keys:
            if buckets[key]:
                selected.append(buckets[key].pop())
                if len(selected) >= cap:
                    break
    return selected


def collect_domain(domain: str, cap: int, rng: random.Random) -> list[str]:
    found: set[str] = set()
    sitemaps = find_sitemaps(domain)
    for sitemap in sitemaps[:2]:
        text = fetch_text(sitemap, timeout=10)
        if not text:
            continue
        locations = LOC_RE.findall(text)
        if not locations:
            continue
        children = [url for url in locations if url.lower().endswith((".xml", ".xml.gz")) or "sitemap" in url.lower()]
        is_index = len(children) > max(5, len(locations) // 2)
        if is_index:
            for child in children[:2]:
                child_text = fetch_text(child, timeout=10)
                for url in LOC_RE.findall(child_text):
                    if is_page_url(url, domain):
                        found.add(url)
        for url in locations:
            if is_page_url(url, domain):
                found.add(url)
    if len(found) < 10:
        # Sitemaps are sparse; Common Crawl's URL prefix index is a good fallback.
        found.update(_common_crawl_urls(domain, 2))
    return diversify(sorted(found), cap, rng)


def _common_crawl_urls(domain: str, cap: int) -> list[str]:
    index = "https://index.commoncrawl.org/CC-MAIN-2026-47-index"
    prefixes = ["blog/", "news/", "en/", "about/", "products/"]
    found: list[str] = []
    for prefix in prefixes:
        params = {
            "url": f"{domain}/{prefix}*",
            "output": "json",
            "limit": "8",
            "filter": "status:200",
            "fl": "url",
        }
        try:
            response = requests.get(index, params=params, headers=HEADERS, timeout=12)
            if not response.ok:
                continue
            for line in response.text.splitlines():
                line = line.strip()
                if line.startswith("{"):
                    try:
                        url = __import__("json").loads(line).get("url", "")
                    except ValueError:
                        continue
                    if is_page_url(url, domain):
                        found.append(url)
        except requests.RequestException:
            continue
        if len(found) >= cap:
            break
    return found[:cap]


def main() -> int:
    parser = argparse.ArgumentParser(description="Collect modern benign URLs from sitemaps.")
    parser.add_argument("--domains", type=int, default=250, help="Number of seed domains.")
    parser.add_argument("--per-domain", type=int, default=60, help="Maximum URLs per domain.")
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--output", default=str(RAW_DIR / "modern_benign.csv"))
    args = parser.parse_args()

    domains = load_domains(args.domains, seed=2026)
    rng = random.Random(2026)
    results: list[str] = []
    started_domains = 0
    print(f"[collect] Fetching sitemaps for {len(domains)} domains ...")
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(collect_domain, domain, args.per_domain, rng): domain for domain in domains}
        for future in as_completed(futures):
            domain = futures[future]
            try:
                urls = future.result()
            except Exception as exc:  # noqa: BLE001 - one domain must not stop the crawl
                print(f"[collect] {domain}: {exc}")
                continue
            started_domains += 1
            if urls:
                results.extend(urls)
                print(f"[collect] {domain}: {len(urls)} URLs")
            if started_domains % 25 == 0:
                print(f"[collect] Progress: {started_domains}/{len(domains)} domains, {len(results)} URLs")

    seen: set[str] = set()
    unique_urls = []
    for url in results:
        if url not in seen:
            seen.add(url)
            unique_urls.append(url)
    if not unique_urls:
        print("[collect] No URLs collected.", file=sys.stderr)
        return 1

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["url", "label"])
        for url in unique_urls:
            writer.writerow([url, 0])
    print(f"[collect] Wrote {len(unique_urls):,} modern benign URLs to {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
