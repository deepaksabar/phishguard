"""Train and evaluate nine phishing-detection models.

Usage:
    python -m ml.train                # full evaluation
    python -m ml.train --quick        # smaller sample / fewer trees

Artifacts:
    data/artifacts/models.joblib      all fitted models (compressed)
    data/artifacts/metadata.json      metrics, feature importance, dataset stats
    data/artifacts/examples.json      demo URLs drawn from the evaluation set
    data/artifacts/metrics.csv        leaderboard as CSV
"""
from __future__ import annotations

import argparse
import json
import math
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import AdaBoostClassifier, ExtraTreesClassifier, HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    matthews_corrcoef,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import GroupShuffleSplit, train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from config import (  # noqa: E402
    ARTIFACT_DIR,
    METADATA_PATH,
    MODELS_PATH,
    PROCESSED_DATASET,
    PROCESSED_DIR,
    RANDOM_STATE,
    TEST_SIZE,
)
from ml.features import FEATURE_META, FEATURE_NAMES  # noqa: E402
from ml.registry import MODEL_SPECS, spec_for  # noqa: E402

QUICK = False


def make_models() -> dict[str, Any]:
    trees = 120 if QUICK else 220
    return {
        "logistic_regression": Pipeline(
            [
                ("scale", StandardScaler()),
                ("clf", LogisticRegression(max_iter=2000, C=1.0, solver="lbfgs", random_state=RANDOM_STATE)),
            ]
        ),
        "svm": Pipeline(
            [
                ("scale", StandardScaler()),
                (
                    "clf",
                    CalibratedClassifierCV(
                        LinearSVC(C=0.5, max_iter=6000, dual="auto", random_state=RANDOM_STATE),
                        method="sigmoid",
                        cv=3,
                    ),
                ),
            ]
        ),
        "decision_tree": DecisionTreeClassifier(
            max_depth=22,
            min_samples_leaf=5,
            random_state=RANDOM_STATE,
        ),
        "random_forest": RandomForestClassifier(
            n_estimators=trees,
            max_depth=20,
            min_samples_leaf=4,
            max_features="sqrt",
            n_jobs=-1,
            random_state=RANDOM_STATE,
        ),
        "extra_trees": ExtraTreesClassifier(
            n_estimators=trees,
            max_depth=20,
            min_samples_leaf=4,
            max_features="sqrt",
            n_jobs=-1,
            random_state=RANDOM_STATE,
        ),
        "gradient_boosting": HistGradientBoostingClassifier(
            max_iter=120 if QUICK else 350,
            learning_rate=0.08,
            max_leaf_nodes=63,
            l2_regularization=1.0,
            early_stopping=True,
            validation_fraction=0.1,
            n_iter_no_change=20,
            random_state=RANDOM_STATE,
        ),
        "adaboost": AdaBoostClassifier(
            estimator=DecisionTreeClassifier(max_depth=5, min_samples_leaf=5, random_state=RANDOM_STATE),
            n_estimators=80 if QUICK else 140,
            learning_rate=0.8,
            random_state=RANDOM_STATE,
        ),
        "xgboost": XGBClassifier(
            n_estimators=200 if QUICK else 500,
            max_depth=8,
            learning_rate=0.06,
            subsample=0.9,
            colsample_bytree=0.9,
            reg_lambda=1.0,
            tree_method="hist",
            eval_metric="logloss",
            early_stopping_rounds=40 if not QUICK else 20,
            n_jobs=-1,
            random_state=RANDOM_STATE,
        ),
        "mlp": Pipeline(
            [
                ("scale", StandardScaler()),
                (
                    "clf",
                    MLPClassifier(
                        hidden_layer_sizes=(128, 64),
                        activation="relu",
                        solver="adam",
                        alpha=1e-4,
                        batch_size=512,
                        learning_rate_init=1e-3,
                        max_iter=100,
                        early_stopping=True,
                        n_iter_no_change=8,
                        validation_fraction=0.1,
                        random_state=RANDOM_STATE,
                    ),
                ),
            ]
        ),
    }


def fit_model(model: Any, X: Any, y: Any, eval_set: tuple[Any, Any] | None = None) -> Any:
    if isinstance(model, XGBClassifier):
        model.fit(X, y, eval_set=[eval_set] if eval_set else None, verbose=False)
    else:
        model.fit(X, y)
    return model


def set_inference_mode(model: Any) -> None:
    """Use one thread for single-row prediction.

    Parallel forests and XGBoost are faster to train with all cores, but
    spawning worker threads for a 1×48 input costs far more than the work
    itself. The saved inference models therefore run single-threaded.
    """
    targets = [model]
    if isinstance(model, Pipeline):
        targets.extend(step for _, step in model.steps)
    for target in targets:
        if hasattr(target, "n_jobs"):
            try:
                target.n_jobs = 1
            except (AttributeError, ValueError):
                pass


def measure_single_latency(model: Any, sample: np.ndarray, repeats: int = 9) -> float:
    """Median wall-clock time for one URL through one fitted model."""
    model.predict_proba(sample)  # warm caches / thread pools
    timings = []
    for _ in range(repeats):
        started = time.perf_counter()
        model.predict_proba(sample)
        timings.append((time.perf_counter() - started) * 1000)
    return float(np.median(timings))


def curve_points(y_true: pd.Series, scores: np.ndarray, count: int = 55) -> dict[str, list[float]]:
    fpr, tpr, _ = roc_curve(y_true, scores)
    idx = np.linspace(0, len(fpr) - 1, min(count, len(fpr))).astype(int)
    return {"fpr": [round(float(fpr[i]), 4) for i in idx], "tpr": [round(float(tpr[i]), 4) for i in idx]}


def get_importance(model: Any) -> np.ndarray | None:
    estimator = model
    if isinstance(estimator, Pipeline):
        estimator = estimator.steps[-1][1]
    if isinstance(estimator, CalibratedClassifierCV):
        calibrated = getattr(estimator, "calibrated_classifiers_", [])
        if calibrated:
            estimator = getattr(calibrated[0], "estimator", None) or getattr(calibrated[0], "base_estimator", None)
    if estimator is None:
        return None
    if hasattr(estimator, "feature_importances_"):
        values = np.asarray(estimator.feature_importances_, dtype=float)
    elif hasattr(estimator, "coef_"):
        values = np.abs(np.asarray(estimator.coef_, dtype=float)).ravel()
    else:
        return None
    total = values.sum()
    return values / total if total else values


def evaluate_model(
    model: Any,
    X_test: np.ndarray,
    y_test: pd.Series,
    train_seconds: float,
    test_frame: pd.DataFrame,
) -> dict[str, Any]:
    started = time.perf_counter()
    probabilities = model.predict_proba(X_test)[:, 1]
    batch_latency = (time.perf_counter() - started) * 1000 / max(len(X_test), 1)

    predictions = (probabilities >= 0.5).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_test, predictions, labels=[0, 1]).ravel()
    metrics = {
        "accuracy": float(accuracy_score(y_test, predictions)),
        "balanced_accuracy": float(balanced_accuracy_score(y_test, predictions)),
        "precision": float(precision_score(y_test, predictions, zero_division=0)),
        "recall": float(recall_score(y_test, predictions, zero_division=0)),
        "f1": float(f1_score(y_test, predictions, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_test, probabilities)),
        "mcc": float(matthews_corrcoef(y_test, predictions)),
        "specificity": float(tn / (tn + fp)) if (tn + fp) else 0.0,
        "false_positive_rate": float(fp / (tn + fp)) if (tn + fp) else 0.0,
        "train_seconds": round(train_seconds, 2),
        "batch_latency_ms": round(batch_latency, 4),
        "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
        "roc": curve_points(y_test, probabilities),
    }

    # Per-source accuracy shows where a model struggles (old vs modern data).
    by_source: dict[str, dict[str, float]] = {}
    for source, indexes in test_frame.groupby("source").groups.items():
        positions = test_frame.index.get_indexer(indexes)
        if len(positions) == 0:
            continue
        source_pred = predictions[positions]
        source_true = y_test.iloc[positions]
        by_source[str(source)] = {
            "n": int(len(positions)),
            "accuracy": round(float(accuracy_score(source_true, source_pred)), 4),
        }
    metrics["by_source"] = by_source

    # Real single-URL cost, measured on the fitted model in inference mode.
    set_inference_mode(model)
    metrics["latency_ms"] = round(measure_single_latency(model, X_test[:1]), 3)
    return metrics


def main() -> int:
    global QUICK
    parser = argparse.ArgumentParser(description="Train PhishGuard models.")
    parser.add_argument("--quick", action="store_true", help="Use a smaller sample and fewer trees.")
    args = parser.parse_args()
    QUICK = args.quick

    if not PROCESSED_DATASET.exists():
        raise SystemExit("Missing training data. Run: python -m data.prepare_dataset")

    print(f"[train] Loading {PROCESSED_DATASET} ...")
    frame = pd.read_csv(PROCESSED_DATASET)
    missing = [feature for feature in FEATURE_NAMES if feature not in frame.columns]
    if missing:
        raise SystemExit(f"Dataset is missing features: {missing}. Re-run data preparation.")
    if QUICK:
        frame = frame.groupby("is_phishing", group_keys=False).sample(frac=0.35, random_state=RANDOM_STATE)
        print(f"[train] Quick mode: using {len(frame):,} rows.")
    frame = frame.reset_index(drop=True)
    X_frame = frame[FEATURE_NAMES]
    X_all = X_frame.to_numpy(dtype=np.float64)
    y = frame["is_phishing"].astype(int)

    X_train_frame, X_test_frame, y_train, y_test = train_test_split(
        X_frame, y, test_size=TEST_SIZE, stratify=y, random_state=RANDOM_STATE
    )
    # Early stopping needs a validation split that is *not* the held-out test set.
    X_fit_frame, X_val_frame, y_fit, y_val = train_test_split(
        X_train_frame, y_train, test_size=0.1, stratify=y_train, random_state=RANDOM_STATE + 7
    )
    test_frame = frame.loc[X_test_frame.index].reset_index(drop=True)
    X_fit = X_fit_frame.to_numpy(dtype=np.float64)
    X_val = X_val_frame.to_numpy(dtype=np.float64)
    X_test = X_test_frame.to_numpy(dtype=np.float64)
    y_train = y_train.reset_index(drop=True)
    y_test = y_test.reset_index(drop=True)

    print(f"[train] Train {len(X_train_frame):,} | Test {len(X_test):,} | Features {len(FEATURE_NAMES)}")
    print(f"[train] Train class balance: {y_train.value_counts().to_dict()}")

    models = make_models()
    results: dict[str, Any] = {}
    fitted: dict[str, Any] = {}

    for spec in MODEL_SPECS:
        model = models[spec.key]
        print(f"\n[train] === {spec.name} ===")
        started = time.perf_counter()
        fit_model(model, X_fit, y_fit, eval_set=(X_val, y_val))
        seconds = time.perf_counter() - started
        print(f"[train] Fitted in {seconds:.1f}s; evaluating ...")
        metrics = evaluate_model(model, X_test, y_test, seconds, test_frame)
        metrics["model"] = spec.name
        metrics["key"] = spec.key
        metrics["short"] = spec.short
        metrics["color"] = spec.color
        results[spec.key] = metrics
        fitted[spec.key] = model
        print(
            f"[train] accuracy={metrics['accuracy']:.4f} f1={metrics['f1']:.4f} "
            f"auc={metrics['roc_auc']:.4f} latency={metrics['latency_ms']:.4f}ms"
        )

    best_key = max(results, key=lambda key: (results[key]["f1"], results[key]["accuracy"]))
    best = spec_for(best_key)
    inference_ms = round(sum(float(results[spec.key]["latency_ms"]) for spec in MODEL_SPECS), 2)
    print(f"\n[train] Best model: {best.name} (F1={results[best_key]['f1']:.4f})")
    print(f"[train] Sum of per-model single-URL medians: {inference_ms:.1f} ms")

    # Domain-disjoint robustness check for the winning model.
    print("[train] Running domain-disjoint robustness check ...")
    robustness: dict[str, Any] = {}
    try:
        splitter = GroupShuffleSplit(n_splits=1, test_size=TEST_SIZE, random_state=RANDOM_STATE)
        grouped_train, grouped_test = next(splitter.split(X_all, y, groups=frame["domain"].fillna("")))
        grouped_model = clone(fitted[best_key])
        grouped_fit, grouped_val = train_test_split(
            grouped_train,
            test_size=0.1,
            stratify=y.iloc[grouped_train],
            random_state=RANDOM_STATE + 9,
        )
        started = time.perf_counter()
        fit_model(
            grouped_model,
            X_all[grouped_fit],
            y.iloc[grouped_fit],
            eval_set=(X_all[grouped_val], y.iloc[grouped_val]),
        )
        grouped_seconds = time.perf_counter() - started
        grouped_probs = grouped_model.predict_proba(X_all[grouped_test])[:, 1]
        grouped_pred = (grouped_probs >= 0.5).astype(int)
        robustness = {
            "model": best.name,
            "strategy": "Domain-disjoint GroupShuffleSplit (80/20)",
            "train_size": int(len(grouped_train)),
            "test_size": int(len(grouped_test)),
            "accuracy": round(float(accuracy_score(y.iloc[grouped_test], grouped_pred)), 4),
            "f1": round(float(f1_score(y.iloc[grouped_test], grouped_pred)), 4),
            "roc_auc": round(float(roc_auc_score(y.iloc[grouped_test], grouped_probs)), 4),
            "train_seconds": round(grouped_seconds, 2),
        }
        print(f"[train] Domain-disjoint: {robustness}")
    except Exception as exc:  # noqa: BLE001 - diagnosis should not block artifacts
        print(f"[train] Robustness check skipped: {exc}")
        robustness = {"error": str(exc)}

    # Feature importance uses XGBoost because it offers stable native importances.
    importance_values = get_importance(fitted["xgboost"])
    feature_importance = []
    if importance_values is not None:
        for feature, value in sorted(zip(FEATURE_NAMES, importance_values), key=lambda item: item[1], reverse=True):
            feature_importance.append(
                {
                    "feature": feature,
                    "label": FEATURE_META[feature]["label"],
                    "group": FEATURE_META[feature]["group"],
                    "importance": round(float(value), 5),
                }
            )

    benign_frame = frame[frame["is_phishing"] == 0]
    phishing_frame = frame[frame["is_phishing"] == 1]
    feature_stats = {
        name: {
            "benign_mean": round(float(benign_frame[name].mean()), 4),
            "phishing_mean": round(float(phishing_frame[name].mean()), 4),
            "mean": round(float(frame[name].mean()), 4),
            "std": round(float(frame[name].std(ddof=0)), 4),
            "label": FEATURE_META[name]["label"],
            "description": FEATURE_META[name]["description"],
            "group": FEATURE_META[name]["group"],
        }
        for name in FEATURE_NAMES
    }

    generated_at = datetime.now(timezone.utc).isoformat()
    summary_path = PROCESSED_DIR / "dataset_summary.json"
    source_counts: dict[str, Any] = {}
    source_meta: dict[str, Any] = {}
    license_text = "CC BY 4.0 / CC BY-SA 4.0 / MIT"
    if summary_path.exists():
        try:
            summary = json.loads(summary_path.read_text(encoding="utf-8"))
            source_counts = summary.get("source_counts", {})
            source_meta = summary.get("sources", {})
            license_text = summary.get("license", license_text)
        except (OSError, ValueError):
            pass

    metadata = {
        "generated_at": generated_at,
        "dataset": {
            "rows": int(len(frame)),
            "train_rows": int(len(X_train_frame)),
            "test_rows": int(len(X_test)),
            "domains": int(frame["domain"].nunique()),
            "feature_count": len(FEATURE_NAMES),
            "positive_class": "phishing",
            "class_counts": {
                "benign": int((frame["is_phishing"] == 0).sum()),
                "phishing": int((frame["is_phishing"] == 1).sum()),
            },
            "source_counts": source_counts,
            "sources": source_meta,
            "license": license_text,
        },
        "split": {
            "strategy": "Stratified 80/20 holdout",
            "test_size": TEST_SIZE,
            "random_state": RANDOM_STATE,
        },
        "best_model": best.key,
        "best_model_name": best.name,
        "inference_ms": inference_ms,
        "inference_note": "Sum of per-model single-URL medians; excludes feature extraction and JSON overhead.",
        "models": [results[spec.key] for spec in MODEL_SPECS],
        "robustness": robustness,
        "feature_importance": feature_importance,
        "feature_stats": feature_stats,
        "features": FEATURE_META,
    }

    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
    payload = {
        "models": fitted,
        "feature_names": FEATURE_NAMES,
        "best_model": best_key,
        "trained_at": generated_at,
    }
    print("[train] Saving compressed model bundle ...")
    joblib.dump(payload, MODELS_PATH, compress=("lzma", 9))
    size_mb = MODELS_PATH.stat().st_size / (1 << 20)
    metadata["bundle_size_mb"] = round(size_mb, 1)
    print(f"[train] Model bundle: {MODELS_PATH} ({size_mb:.1f} MB)")

    for entry in metadata["models"]:
        size_path = ARTIFACT_DIR / f".size-{entry['key']}.joblib"
        joblib.dump(fitted[entry["key"]], size_path, compress=3)
        entry["size_mb"] = round(size_path.stat().st_size / (1 << 20), 2)
        size_path.unlink(missing_ok=True)

    METADATA_PATH.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    pd.DataFrame(metadata["models"]).drop(columns=["roc", "by_source", "confusion_matrix"], errors="ignore").to_csv(
        ARTIFACT_DIR / "metrics.csv", index=False
    )
    print(f"[train] Metadata: {METADATA_PATH}")

    # Demo examples drawn from the holdout set.
    probabilities = fitted[best_key].predict_proba(X_test)[:, 1]
    choices = []
    benign_indexes = np.where((y_test.to_numpy() == 0) & (probabilities < 0.08))[0]
    phishing_indexes = np.where((y_test.to_numpy() == 1) & (probabilities > 0.92))[0]
    for indexes, label in ((benign_indexes, "benign"), (phishing_indexes, "phishing")):
        for index in indexes[:3]:
            row = test_frame.iloc[int(index)]
            choices.append(
                {
                    "url": str(row["url"]),
                    "label": label,
                    "probability": round(float(probabilities[int(index)]), 4),
                    "source": str(row["source"]),
                }
            )
    (ARTIFACT_DIR / "examples.json").write_text(json.dumps(choices, indent=2), encoding="utf-8")
    print(f"[train] Wrote {len(choices)} demo examples.")
    print("[train] Done.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
