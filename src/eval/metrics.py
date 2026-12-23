"""Metrics used in every experiment (SETUP_PLAN.md section 5).

Main: minority-class F1 and PR-AUC. ROC-AUC is a side note.

Threshold: IBM's GNNs predict with argmax (= threshold 0.5). For models whose
scores are not calibrated to that (XGBoost with class weights), we choose the
threshold that maximises F1 on validation and apply it unchanged to test.
Never tune on test.
"""
from __future__ import annotations

import numpy as np
from sklearn.metrics import average_precision_score, f1_score, precision_recall_curve, roc_auc_score


def best_f1_threshold(y_true: np.ndarray, score: np.ndarray) -> float:
    prec, rec, thr = precision_recall_curve(y_true, score)
    f1 = 2 * prec * rec / np.clip(prec + rec, 1e-12, None)
    return float(thr[np.argmax(f1[:-1])])  # last PR point has no threshold


def scores(y_true: np.ndarray, score: np.ndarray, threshold: float) -> dict:
    pred = (score >= threshold).astype(int)
    return {
        "f1": f1_score(y_true, pred, zero_division=0),
        "pr_auc": average_precision_score(y_true, score),
        "roc_auc": roc_auc_score(y_true, score),
        "precision": float((pred & y_true).sum() / max(pred.sum(), 1)),
        "recall": float((pred & y_true).sum() / max(y_true.sum(), 1)),
        "threshold": threshold,
    }
