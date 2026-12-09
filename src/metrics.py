"""Evaluation metrics chosen for an imbalanced, cost-sensitive problem.

Accuracy is not used: always predicting "clean" would score ~70%.
"""
import numpy as np
from sklearn.metrics import (average_precision_score, brier_score_loss, f1_score,
                             matthews_corrcoef, precision_score, recall_score, roc_auc_score)


def effort_aware_recall(y_true, proba, churn, budget: float = 0.2) -> float:
    """Share of buggy commits caught when reviewers inspect the riskiest commits
    until they have read `budget` (20%) of all changed lines. Reflects real
    review effort better than plain recall (a standard JIT defect metric)."""
    order = np.argsort(-np.asarray(proba))
    effort = np.cumsum(np.asarray(churn, dtype=float)[order])
    inspected = effort <= budget * effort[-1]
    y = np.asarray(y_true)[order]
    return float(y[inspected].sum() / max(y.sum(), 1))


def tune_threshold(y_true, proba) -> float:
    """Pick the probability cut-off that maximises F1 on validation data."""
    grid = np.linspace(0.05, 0.95, 91)
    scores = [f1_score(y_true, (proba >= t).astype(int), zero_division=0) for t in grid]
    return float(grid[int(np.argmax(scores))])


def compute(y_true, proba, threshold: float, churn=None) -> dict:
    pred = (np.asarray(proba) >= threshold).astype(int)
    out = {
        "roc_auc": roc_auc_score(y_true, proba),
        "pr_auc": average_precision_score(y_true, proba),
        "precision": precision_score(y_true, pred, zero_division=0),
        "recall": recall_score(y_true, pred, zero_division=0),
        "f1": f1_score(y_true, pred, zero_division=0),
        "mcc": matthews_corrcoef(y_true, pred),
        "brier": brier_score_loss(y_true, proba),
        "positive_rate_predicted": float(pred.mean()),
    }
    if churn is not None:
        out["effort_recall_20"] = effort_aware_recall(y_true, proba, churn)
    return {k: round(float(v), 4) for k, v in out.items()}
