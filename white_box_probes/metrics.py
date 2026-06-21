from __future__ import annotations

import numpy as np
from sklearn.metrics import roc_auc_score


def g_mean_squared(y_true: np.ndarray, y_score: np.ndarray, threshold: float) -> float:
    y_true = np.asarray(y_true).astype(int)
    y_pred = (np.asarray(y_score) >= threshold).astype(int)
    positives = y_true == 1
    negatives = y_true == 0
    tpr = float((y_pred[positives] == 1).mean()) if positives.any() else 0.0
    tnr = float((y_pred[negatives] == 0).mean()) if negatives.any() else 0.0
    return tpr * tnr


def auc_score(y_true: np.ndarray, y_score: np.ndarray) -> float:
    if len(set(np.asarray(y_true).tolist())) < 2:
        return float("nan")
    return float(roc_auc_score(y_true, y_score))


def tune_threshold(y_true: np.ndarray, y_score: np.ndarray) -> tuple[float, float]:
    thresholds = np.linspace(0.01, 0.99, 99)
    scored = [(threshold, g_mean_squared(y_true, y_score, float(threshold))) for threshold in thresholds]
    return max(scored, key=lambda pair: pair[1])

