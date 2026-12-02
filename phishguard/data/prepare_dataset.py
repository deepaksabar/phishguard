"""Prepare the phishing URL dataset.

Builds a balanced, de-duplicated URL corpus from four public sources:

1. PhiUSIIL Phishing URL Dataset (UCI) - modern phishing + trusted home pages.
2. Phishing URLs and Benign URLs (Hugging Face, Mitake) - real benign deep links.
3. Modern benign URLs collected from public sitemaps (Majestic Million seeds).
4. Phishing.Database active feed (GitHub) - current, community-verified phishing.
5. A small curated set of official login/account pages for major brands.

Only URL strings and labels are retained. All model features are engineered
locally from the URL, so no page content or third-party tracker leaks in.

Usage:
    python -m data.prepare_dataset                 # full corpus
    python -m data.prepare_dataset --source phiusiil
"""
from __future__ import annotations

import argparse
import json
import random
import sys
import time
import zipfile
from pathlib import Path

import pandas as pd
import requests

# Allow running as a standalone script (python data/prepare_dataset.py)
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from config import (  # noqa: E402
    PROCESSED_DATASET,
    PROCESSED_DIR,
    RAW_DIR,
    RANDOM_STATE,
)
from ml.features import (  # noqa: E402
    FEATURE_META,
    FEATURE_NAMES,
    URLValidationError,
    extract_features,
    normalize_url,
    url_info,
)

PHIUSIIL_FILE = "PhiUSIIL_Phishing_URL_Dataset.csv"
PHIUSIIL_ZIP_URL = "https://archive.ics.uci.edu/static/public/967/phiusiil+phishing+url+dataset.zip"
MITAKE_FILE = "PhishBenignDataset.csv"
MITAKE_URL = "https://huggingface.co/datasets/Mitake/PhishingURLsANDBenignURLs/resolve/main/PhishBenignDataset.csv"
PHISHDB_FILE = "phishing-links-ACTIVE.txt"
PHISHDB_URL = "https://raw.githubusercontent.com/Phishing-Database/Phishing.Database/master/phishing-links-ACTIVE.txt"
MODERN_FILE = "modern_benign.csv"
CURATED_FILE = "trusted_login_urls.csv"

CAPS = {
    "mitake_benign": 55_000,
    "phiusiil_benign": 15_000,
    "phiusiil_phishing": 50_000,
    "phishdb_phishing": 45_000,
}

SOURCES = {
    "phiusiil": {
        "name": "PhiUSIIL Phishing URL Dataset",
        "url": "https://archive.ics.uci.edu/dataset/967/phiusiil+phishing+url+dataset",
        "license": "CC BY 4.0",
    },
    "mitake": {
        "name": "Phishing URLs and Benign URLs",
        "url": "https://huggingface.co/datasets/Mitake/PhishingURLsANDBenignURLs",
        "license": "CC BY-SA 4.0",
    },
    "modern": {
        "name": "Modern benign URLs from public sitemaps",
        "url": "Majestic Million seeds + site sitemaps",
        "license": "Majestic Million (CC BY 3.0) seeds; public sitemap URLs",
    },
    "phishdb": {
        "name": "Phishing.Database active links",
        "url": "https://github.com/Phishing-Database/Phishing.Database",
        "license": "MIT",
    },
    "curated": {
        "name": "Curated official brand login pages",
        "url": "Official brand websites",
        "license": "URLs only",
    },
}


def _download(url: str, target: Path, label: str = "") -> Path:
    print(f"[data] Downloading {label or url} ...")
    response = requests.get(url, timeout=600, stream=True)
    response.raise_for_status()
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("wb") as handle:
        for chunk in response.iter_content(chunk_size=1 << 20):
            handle.write(chunk)
    print(f"[data] Saved {target.name} ({target.stat().st_size / (1 << 20):.1f} MB)")
    return target


def ensure_phiusiil() -> Path:
    path = RAW_DIR / PHIUSIIL_FILE
    if path.exists():
        return path
    zip_path = RAW_DIR / "phiusiil.zip"
    if not zip_path.exists():
        _download(PHIUSIIL_ZIP_URL, zip_path, "PhiUSIIL dataset")
    print("[data] Extracting PhiUSIIL archive ...")
    with zipfile.ZipFile(zip_path) as archive:
        members = [name for name in archive.namelist() if name.lower().endswith(".csv")]
        if not members:
            raise RuntimeError("No CSV found inside the PhiUSIIL archive.")
        member = max(members, key=lambda name: archive.getinfo(name).file_size)
        with archive.open(member) as source, path.open("wb") as destination:
            destination.write(source.read())
    return path


def ensure_mitake() -> Path:
    path = RAW_DIR / MITAKE_FILE
    if path.exists():
        return path
    return _download(MITAKE_URL, path, "Mitake dataset")


def ensure_phishdb() -> Path:
    path = RAW_DIR / PHISHDB_FILE
    if path.exists():
        return path
    return _download(PHISHDB_URL, path, "Phishing.Database feed")


def load_phiusiil() -> pd.DataFrame:
    path = ensure_phiusiil()
    print("[data] Loading PhiUSIIL ...")
    df = pd.read_csv(path, usecols=["URL", "label"], dtype={"URL": str})
    df = df.rename(columns={"URL": "url"}).dropna(subset=["url", "label"])
    df["url"] = df["url"].astype(str).str.strip()
    df = df[df["url"].str.len() > 0]
    df["is_phishing"] = 1 - df["label"].astype(int)  # PhiUSIIL: 1 = legitimate
    benign = df[df["is_phishing"] == 0].sample(
        n=min(20_000, int((df["is_phishing"] == 0).sum())), random_state=RANDOM_STATE
    )
    phishing = df[df["is_phishing"] == 1].sample(
        n=min(55_000, int((df["is_phishing"] == 1).sum())), random_state=RANDOM_STATE + 1
    )
    return pd.concat([benign, phishing]).assign(source="phiusiil")


def load_mitake() -> pd.DataFrame:
    path = ensure_mitake()
    print("[data] Loading Mitake benign corpus ...")
    df = pd.read_csv(path, dtype={"url": str, "label": str}).dropna(subset=["url", "label"])
    df = df[df["label"].astype(int) == 0]
    df["url"] = df["url"].astype(str).str.strip()
    df = df[df["url"].str.len() > 0]
    benign = df.sample(n=min(70_000, len(df)), random_state=RANDOM_STATE)
    return benign.assign(is_phishing=0, source="mitake")[["url", "is_phishing", "source"]]


def load_modern_benign() -> pd.DataFrame:
    path = RAW_DIR / MODERN_FILE
    if not path.exists():
        print("[data] No modern_benign.csv; run data.collect_modern_benign to add modern URLs.")
        return pd.DataFrame(columns=["url", "is_phishing", "source"])
    df = pd.read_csv(path, dtype={"url": str}).dropna(subset=["url"])
    df["url"] = df["url"].astype(str).str.strip()
    df = df[df["url"].str.len() > 0]
    print(f"[data] Loaded {len(df):,} modern benign URLs.")
    return df.assign(is_phishing=0, source="modern")[["url", "is_phishing", "source"]]


def load_curated() -> pd.DataFrame:
    path = RAW_DIR / CURATED_FILE
    if not path.exists():
        return pd.DataFrame(columns=["url", "is_phishing", "source"])
    df = pd.read_csv(path, dtype={"url": str}).dropna(subset=["url"])
    df["url"] = df["url"].astype(str).str.strip()
    print(f"[data] Loaded {len(df):,} curated official URLs.")
    return df.assign(is_phishing=0, source="curated")[["url", "is_phishing", "source"]]


def load_phishdb() -> pd.DataFrame:
    path = ensure_phishdb()
    print("[data] Loading Phishing.Database feed ...")
    with path.open("r", encoding="utf-8", errors="ignore") as handle:
        lines = [line.strip() for line in handle if line.strip()]
    lines = [line for line in lines if line.lower().startswith(("http://", "https://"))]
    rng = random.Random(RANDOM_STATE)
    rng.shuffle(lines)
    # Extra headroom because some feed URLs fail validation.
    selected = lines[: 80_000]
    return pd.DataFrame({"url": selected, "is_phishing": 1, "source": "phishdb"})


def load_dataset() -> pd.DataFrame:
    """Load all raw URL rows before feature extraction."""
    frames = [load_mitake(), load_phiusiil(), load_modern_benign(), load_curated(), load_phishdb()]
    df = pd.concat([frame for frame in frames if not frame.empty], ignore_index=True)
    df["url"] = df["url"].str.strip()
    df = df.drop_duplicates(subset=["url"]).reset_index(drop=True)
    print(f"[data] Loaded {len(df):,} raw URLs ({df['source'].nunique()} sources).")
    return df


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    print(f"[data] Extracting {len(FEATURE_NAMES)} features for {len(df):,} URLs ...")
    rows: list[dict[str, object]] = []
    features: list[dict[str, float]] = []
    started = time.perf_counter()
    for position, row in enumerate(df.itertuples(index=False), start=1):
        try:
            url = normalize_url(row.url)
        except (URLValidationError, ValueError, UnicodeError):
            continue
        info = url_info(url)
        rows.append(
            {
                "url": url,
                "domain": info["registrable_domain"],
                "is_phishing": int(row.is_phishing),
                "source": row.source,
            }
        )
        features.append(extract_features(url))
        if position % 25_000 == 0:
            elapsed = time.perf_counter() - started
            print(f"[data]   {position:,} processed ({position / elapsed:,.0f} URLs/s)")

    frame = pd.concat([pd.DataFrame(rows), pd.DataFrame(features, columns=FEATURE_NAMES)], axis=1)
    frame = frame.drop_duplicates(subset=["url"]).reset_index(drop=True)
    print(f"[data] Valid feature matrix: {frame.shape[0]:,} x {len(FEATURE_NAMES)}")
    return frame


def finalize(frame: pd.DataFrame) -> pd.DataFrame:
    """Apply source caps, remove ambiguous domains and balance the classes."""
    kept = []
    # Keep all curated rows (small, high-value) and cap the rest per source/class.
    caps = {
        ("mitake", 0): CAPS["mitake_benign"],
        ("phiusiil", 0): CAPS["phiusiil_benign"],
        ("phiusiil", 1): CAPS["phiusiil_phishing"],
        ("phishdb", 1): CAPS["phishdb_phishing"],
    }
    for (source, label), cap in caps.items():
        subset = frame[(frame["source"] == source) & (frame["is_phishing"] == label)]
        if len(subset) > cap:
            subset = subset.sample(n=cap, random_state=RANDOM_STATE + len(kept))
        kept.append(subset)
    for source in ("modern", "curated"):
        kept.append(frame[frame["source"] == source])
    result = pd.concat(kept).drop_duplicates(subset=["url"])

    # Remove domains that appear with both labels (compromised hosts / label noise).
    conflicts = result.groupby("domain")["is_phishing"].nunique()
    ambiguous = set(conflicts[conflicts > 1].index)
    removed = int(result["domain"].isin(ambiguous).sum())
    if removed:
        print(f"[data] Dropping {removed:,} rows on {len(ambiguous):,} ambiguous domains.")
        result = result[~result["domain"].isin(ambiguous)]

    # Trim the larger class so the benchmark is balanced.
    benign = result[result["is_phishing"] == 0]
    phishing = result[result["is_phishing"] == 1]
    target = min(len(benign), len(phishing))
    if target and abs(len(benign) - len(phishing)) > 500:
        benign = benign.sample(n=target, random_state=RANDOM_STATE + 10)
        phishing = phishing.sample(n=target, random_state=RANDOM_STATE + 11)
    result = pd.concat([benign, phishing]).sample(frac=1, random_state=RANDOM_STATE).reset_index(drop=True)
    print(f"[data] Final corpus: {len(result):,} rows ({result['is_phishing'].sum():,} phishing).")
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description="Prepare the PhishGuard training dataset.")
    parser.add_argument("--source", choices=["all"], default="all")
    args = parser.parse_args()

    raw = load_dataset()
    frame = build_features(raw)
    if frame.empty:
        print("[data] No valid URLs were found.", file=sys.stderr)
        return 1
    frame = finalize(frame)
    frame.to_csv(PROCESSED_DATASET, index=False)

    source_counts = (
        frame.groupby(["source", "is_phishing"]).size().unstack(fill_value=0).to_dict(orient="index")
    )
    summary = {
        "dataset": "PhishGuard URL corpus",
        "sources": SOURCES,
        "license": "CC BY 4.0 / CC BY-SA 4.0 / public feeds",
        "raw_rows": int(len(raw)),
        "processed_rows": int(len(frame)),
        "feature_count": len(FEATURE_NAMES),
        "label_meaning": {"0": "benign", "1": "phishing"},
        "class_counts": {
            "benign": int((frame["is_phishing"] == 0).sum()),
            "phishing": int((frame["is_phishing"] == 1).sum()),
        },
        "domain_count": int(frame["domain"].nunique()),
        "source_counts": {
            source: {"benign": int(counts.get(0, 0)), "phishing": int(counts.get(1, 0))}
            for source, counts in source_counts.items()
        },
        "features": FEATURE_META,
    }
    (PROCESSED_DIR / "dataset_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[data] Wrote {PROCESSED_DATASET}")
    print(f"[data] Class counts: {summary['class_counts']}")
    print(f"[data] Source counts: {summary['source_counts']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
