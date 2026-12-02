"""Small, thread-safe scan history used by the live analytics panel."""
from __future__ import annotations

import json
import threading
from collections import Counter, deque
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from config import SCAN_LOG_LIMIT, SCAN_LOG_PATH
from ml.registry import MODEL_SPECS


class ScanStore:
    def __init__(self, path: Path = SCAN_LOG_PATH, limit: int = SCAN_LOG_LIMIT) -> None:
        self.path = path
        self.limit = limit
        self._entries: deque[dict[str, Any]] = deque(maxlen=limit)
        self._lock = threading.Lock()
        self._load()

    def _load(self) -> None:
        if not self.path.exists():
            return
        try:
            lines = self.path.read_text(encoding="utf-8", errors="ignore").splitlines()
        except OSError:
            return
        for line in lines[-self.limit :]:
            try:
                entry = json.loads(line)
                if isinstance(entry, dict) and entry.get("timestamp"):
                    self._entries.append(entry)
            except ValueError:
                continue

    def record(self, result: dict[str, Any]) -> None:
        entry = {
            "timestamp": result.get("scanned_at") or datetime.now(timezone.utc).isoformat(),
            "url": result.get("url", ""),
            "domain": (result.get("info") or {}).get("registrable_domain", ""),
            "assessment": result.get("assessment", "safe"),
            "risk_level": result.get("risk_level", "minimal"),
            "risk_score": result.get("risk_score", 0.0),
            "probability": result.get("probability", 0.0),
            "is_phishing": bool(result.get("is_phishing")),
            "model": (result.get("model") or {}).get("short", ""),
            "model_probs": {
                item["key"]: item.get("probability", 0.0)
                for item in result.get("models", [])
                if item.get("key")
            },
        }
        with self._lock:
            self._entries.append(entry)
            try:
                self.path.parent.mkdir(parents=True, exist_ok=True)
                with self.path.open("a", encoding="utf-8") as handle:
                    handle.write(json.dumps(entry, ensure_ascii=False) + "\n")
                if self.path.stat().st_size > 2_500_000:
                    self._rewrite()
            except OSError:
                pass

    def _rewrite(self) -> None:
        try:
            with self.path.open("w", encoding="utf-8") as handle:
                for entry in self._entries:
                    handle.write(json.dumps(entry, ensure_ascii=False) + "\n")
        except OSError:
            pass

    def stats(self) -> dict[str, Any]:
        with self._lock:
            entries = list(self._entries)
        total = len(entries)
        counts = Counter(entry.get("assessment", "safe") for entry in entries)
        avg_risk = round(sum(float(entry.get("risk_score", 0)) for entry in entries) / total, 1) if total else 0.0
        avg_consensus = 0.0
        if total:
            agreements = []
            for entry in entries:
                probabilities = entry.get("model_probs") or {}
                if not probabilities:
                    continue
                agreeing = sum(
                    1
                    for probability in probabilities.values()
                    if (float(probability) >= 0.5) == bool(entry.get("is_phishing"))
                )
                agreements.append(agreeing / len(probabilities) * 100)
            avg_consensus = round(sum(agreements) / len(agreements), 1) if agreements else 0.0

        model_stats = []
        for spec in MODEL_SPECS:
            observed = [
                float(entry["model_probs"][spec.key])
                for entry in entries
                if (entry.get("model_probs") or {}).get(spec.key) is not None
            ]
            if observed:
                agreement = sum(
                    1
                    for entry in entries
                    if (entry.get("model_probs") or {}).get(spec.key) is not None
                    and (float(entry["model_probs"][spec.key]) >= 0.5) == bool(entry.get("is_phishing"))
                ) / len(observed) * 100
                model_stats.append(
                    {
                        "key": spec.key,
                        "name": spec.name,
                        "short": spec.short,
                        "color": spec.color,
                        "scans": len(observed),
                        "agreement_rate": round(agreement, 1),
                        "avg_probability": round(sum(observed) / len(observed) * 100, 1),
                        "phishing_calls": sum(1 for probability in observed if probability >= 0.5),
                    }
                )
            else:
                model_stats.append(
                    {
                        "key": spec.key,
                        "name": spec.name,
                        "short": spec.short,
                        "color": spec.color,
                        "scans": 0,
                        "agreement_rate": 0.0,
                        "avg_probability": 0.0,
                        "phishing_calls": 0,
                    }
                )

        now = datetime.now(timezone.utc)
        day_keys = [(now.date() - timedelta(days=offset)) for offset in range(6, -1, -1)]
        trend_counts = Counter()
        for entry in entries:
            try:
                date = datetime.fromisoformat(entry["timestamp"]).astimezone(timezone.utc).date()
            except (ValueError, TypeError):
                continue
            if date in day_keys:
                trend_counts[date] += 1
        trend = [{"date": date.isoformat(), "label": date.strftime("%a"), "count": trend_counts[date]} for date in day_keys]

        recent = []
        for entry in reversed(entries[-12:]):
            recent.append(
                {
                    "timestamp": entry.get("timestamp"),
                    "url": entry.get("url"),
                    "domain": entry.get("domain"),
                    "assessment": entry.get("assessment"),
                    "risk_level": entry.get("risk_level"),
                    "risk_score": entry.get("risk_score"),
                    "model": entry.get("model"),
                }
            )

        return {
            "total_scans": total,
            "phishing_scans": counts.get("phishing", 0),
            "suspicious_scans": counts.get("suspicious", 0),
            "safe_scans": counts.get("safe", 0),
            "avg_risk": avg_risk,
            "avg_consensus": avg_consensus,
            "model_stats": model_stats,
            "recent": recent,
            "trend": trend,
        }
