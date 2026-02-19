"""Evaluation metrics for speech emotion recognition."""

import json
from pathlib import Path
from typing import Dict, List

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)


EMOTION_NAMES = ["angry", "disgust", "fear", "happy", "neutral", "sad"]


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict:
    """Compute comprehensive classification metrics."""
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "weighted_f1": float(f1_score(y_true, y_pred, average="weighted", zero_division=0)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "weighted_precision": float(precision_score(y_true, y_pred, average="weighted", zero_division=0)),
        "weighted_recall": float(recall_score(y_true, y_pred, average="weighted", zero_division=0)),
        "per_class_f1": {
            name: float(f)
            for name, f in zip(
                EMOTION_NAMES,
                f1_score(y_true, y_pred, average=None, labels=range(len(EMOTION_NAMES)), zero_division=0),
            )
        },
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=range(len(EMOTION_NAMES))).tolist(),
        "classification_report": classification_report(
            y_true, y_pred, target_names=EMOTION_NAMES, zero_division=0
        ),
    }


def aggregate_fold_results(fold_results: List[Dict]) -> Dict:
    """Aggregate metrics across cross-validation folds."""
    metrics_to_aggregate = ["accuracy", "weighted_f1", "macro_f1", "weighted_precision", "weighted_recall"]

    summary = {}
    for metric in metrics_to_aggregate:
        values = [r[metric] for r in fold_results]
        summary[metric] = {
            "mean": float(np.mean(values)),
            "std": float(np.std(values)),
            "min": float(np.min(values)),
            "max": float(np.max(values)),
            "per_fold": values,
        }

    # Aggregate per-class F1
    per_class = {}
    for emotion in EMOTION_NAMES:
        values = [r["per_class_f1"][emotion] for r in fold_results]
        per_class[emotion] = {
            "mean": float(np.mean(values)),
            "std": float(np.std(values)),
        }
    summary["per_class_f1"] = per_class

    return summary


def save_results(results: Dict, output_path: str):
    """Save results to JSON."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"Results saved to {output_path}")
