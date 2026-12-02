"""Central configuration for PhishGuard."""
from __future__ import annotations

from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
ARTIFACT_DIR = DATA_DIR / "artifacts"

PROCESSED_DATASET = PROCESSED_DIR / "urls.csv"
MODELS_PATH = ARTIFACT_DIR / "models.joblib"
METADATA_PATH = ARTIFACT_DIR / "metadata.json"
SCAN_LOG_PATH = DATA_DIR / "scan_history.jsonl"

RANDOM_STATE = 42
TEST_SIZE = 0.2
MAX_URL_LENGTH = 2048
MAX_BATCH_SIZE = 50
SCAN_LOG_LIMIT = 500

DATASET_NAME = "PhiUSIIL Phishing URL Dataset"
DATASET_URL = "https://archive.ics.uci.edu/dataset/967/phiusiil+phishing+url+dataset"
DATASET_LICENSE = "CC BY 4.0"

for directory in (DATA_DIR, RAW_DIR, PROCESSED_DIR, ARTIFACT_DIR):
    directory.mkdir(parents=True, exist_ok=True)
