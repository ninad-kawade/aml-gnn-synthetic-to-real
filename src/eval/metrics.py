"""Metrics used in every experiment (SETUP_PLAN.md section 5).

Main: minority-class F1 and PR-AUC. ROC-AUC is a side note.

Threshold: IBM's GNNs predict with argmax (= threshold 0.5). For models whose
scores are not calibrated to that (XGBoost with class weights), we choose the
threshold that maximises F1 on validation and apply it unchanged to test.
Never tune on test.

Threshold-free extras (LITERATURE_REVIEW.md section 3, Exp 1 item 5):
    pr_auc_lift   PR-AUC / prevalence (Uddin 2026). 1.0 = random ranking.
                  Needed because segments with different laundering rates
                  (core days ~0.1%, tail days ~59%) have very different chance levels.
    p_at_rXX      precision at recall XX% (DNB, Johannessen & Jullum 2023):
                  the best precision among thresholds that catch at least XX%
                  of laundering. This is how a bank reads a model: "if we want
                  to catch 10%, how many alerts are real?"
"""
from __future__ import annotations

import numpy as np
from sklearn.metrics import average_precision_score, f1_score, precision_recall_curve, roc_auc_score

RECALL_LEVELS = (0.01, 0.05, 0.10, 0.25, 0.50)


def best_f1_threshold(y_true: np.ndarray, score: np.ndarray) -> float:
    prec, rec, thr = precision_recall_curve(y_true, score)
    f1 = 2 * prec * rec / np.clip(prec + rec, 1e-12, None)
    return float(thr[np.argmax(f1[:-1])])  # last PR point has no threshold


def precision_at_recall(y_true: np.ndarray, score: np.ndarray, levels=RECALL_LEVELS) -> dict:
    """Highest precision reachable while keeping recall >= each level."""
    prec, rec, _ = precision_recall_curve(y_true, score)
    return {f"p_at_r{round(100 * r):02d}": float(prec[rec >= r].max()) for r in levels}


def scores(y_true: np.ndarray, score: np.ndarray, threshold: float) -> dict:
    y_true = np.asarray(y_true).astype(int)
    pred = (score >= threshold).astype(int)
    both_classes = 0 < y_true.sum() < len(y_true)
    prevalence = float(y_true.mean())
    pr_auc = average_precision_score(y_true, score) if both_classes else np.nan
    out = {
        "f1": f1_score(y_true, pred, zero_division=0),
        "pr_auc": pr_auc,
        "roc_auc": roc_auc_score(y_true, score) if both_classes else np.nan,
        "precision": float((pred & y_true).sum() / max(pred.sum(), 1)),
        "recall": float((pred & y_true).sum() / max(y_true.sum(), 1)),
        "prevalence": prevalence,
        "pr_auc_lift": pr_auc / prevalence if both_classes else np.nan,
        "n_rows": len(y_true),
        "n_pos": int(y_true.sum()),
        "n_flagged": int(pred.sum()),
        "threshold": threshold,
    }
    if both_classes:
        out.update(precision_at_recall(y_true, score))
    return out
