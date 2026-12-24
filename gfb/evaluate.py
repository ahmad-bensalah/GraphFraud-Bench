"""Metrics. AUROC, AUPRC and Recall@K as in GADBench, plus the F1 of the illicit class."""

from __future__ import annotations

import numpy as np
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    precision_recall_curve,
    roc_auc_score,
)

METRICS = ("auroc", "auprc", "recall_at_k", "f1")
REVIEW_BUDGET = 500
# Weber et al. place the closure of a dark market at step 43. The cut comes from the paper.
PERIODS = {"before": (35, 42), "after": (43, 49)}


def hits_at(y: np.ndarray, scores: np.ndarray, k: int) -> int:
    """How many illicit nodes sit in the k highest scores."""
    top = np.argsort(-scores, kind="stable")[:k]
    return int(y[top].sum())


def best_threshold(y: np.ndarray, scores: np.ndarray) -> float:
    """The threshold with the best illicit F1. Call it on validation data only."""
    precision, recall, thresholds = precision_recall_curve(y, scores)
    f1 = 2 * precision * recall / np.maximum(precision + recall, 1e-12)
    return float(thresholds[np.argmax(f1[:-1])])


def evaluate(y: np.ndarray, scores: np.ndarray, threshold: float) -> dict[str, float]:
    k = int(y.sum())  # K = number of illicit nodes, so Recall@K = Precision@K
    return {
        "auroc": float(roc_auc_score(y, scores)),
        "auprc": float(average_precision_score(y, scores)),
        "recall_at_k": hits_at(y, scores, k) / k,
        "f1": float(f1_score(y, scores >= threshold)),
        f"hits_at_{REVIEW_BUDGET}": hits_at(y, scores, REVIEW_BUDGET),
    }


def per_step(y: np.ndarray, scores: np.ndarray, time: np.ndarray, threshold: float) -> list[dict]:
    """AUPRC, AUROC and F1 inside each time step. None where a class is missing."""
    rows = []
    for t in np.unique(time):
        m = time == t
        both = 0 < y[m].sum() < m.sum()
        rows.append(
            {
                "time_step": int(t),
                "labelled": int(m.sum()),
                "illicit": int(y[m].sum()),
                "auprc": float(average_precision_score(y[m], scores[m])) if both else None,
                "auroc": float(roc_auc_score(y[m], scores[m])) if both else None,
                "f1": float(f1_score(y[m], scores[m] >= threshold)) if both else None,
            }
        )
    return rows


def per_period(y: np.ndarray, scores: np.ndarray, time: np.ndarray) -> dict[str, float]:
    """AUPRC over all test nodes before step 43, and over all from step 43 on."""
    out = {}
    for name, (first, last) in PERIODS.items():
        m = (time >= first) & (time <= last)
        out[f"auprc_{name}"] = float(average_precision_score(y[m], scores[m]))
    return out


def mean_std(values: list[float]) -> dict[str, float]:
    """Mean and sample standard deviation over the seeds."""
    std = float(np.std(values, ddof=1)) if len(values) > 1 else 0.0
    return {"mean": float(np.mean(values)), "std": std}
