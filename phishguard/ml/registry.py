"""Shared model catalogue used by training, inference and the UI."""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class ModelSpec:
    key: str
    name: str
    short: str
    color: str
    description: str


MODEL_SPECS: list[ModelSpec] = [
    ModelSpec(
        "logistic_regression",
        "Logistic Regression",
        "LR",
        "#22d3ee",
        "Linear baseline with calibrated probabilities and standardized features.",
    ),
    ModelSpec(
        "svm",
        "Support Vector Machine",
        "SVM",
        "#38bdf8",
        "Linear maximum-margin classifier with Platt probability calibration.",
    ),
    ModelSpec(
        "decision_tree",
        "Decision Tree",
        "DT",
        "#a78bfa",
        "Interpretable non-linear baseline with depth and leaf limits.",
    ),
    ModelSpec(
        "random_forest",
        "Random Forest",
        "RF",
        "#34d399",
        "Bagged decision trees with feature subsampling and balanced depth.",
    ),
    ModelSpec(
        "extra_trees",
        "Extra Trees",
        "ET",
        "#4ade80",
        "Extremely randomized trees; fast, high-variance ensemble.",
    ),
    ModelSpec(
        "gradient_boosting",
        "Gradient Boosting",
        "GB",
        "#fbbf24",
        "Histogram gradient boosting with early stopping.",
    ),
    ModelSpec(
        "adaboost",
        "AdaBoost",
        "AB",
        "#fb923c",
        "Adaptive boosting over shallow decision trees.",
    ),
    ModelSpec(
        "xgboost",
        "XGBoost",
        "XGB",
        "#fb7185",
        "Regularized gradient-boosted trees tuned for tabular URL features.",
    ),
    ModelSpec(
        "mlp",
        "MLP Classifier",
        "MLP",
        "#c084fc",
        "Two-hidden-layer neural network on standardized URL features.",
    ),
]

MODEL_BY_KEY: dict[str, ModelSpec] = {spec.key: spec for spec in MODEL_SPECS}


def spec_for(key: str) -> ModelSpec:
    return MODEL_BY_KEY.get(key, ModelSpec(key, key.replace("_", " ").title(), key[:3].upper(), "#94a3b8", ""))
