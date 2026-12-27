"""Evaluation metrics, calibration, and paired significance tests for HAGF v2."""

from __future__ import annotations

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    f1_score,
    log_loss,
    roc_auc_score,
    roc_curve,
    top_k_accuracy_score,
)


def sensitivity_at_specificity(
    labels: np.ndarray,
    scores: np.ndarray,
    target_specificity: float,
) -> float:
    """Maximum TPR among ROC operating points with specificity >= target."""
    fpr, tpr, _ = roc_curve(labels, scores)
    spec = 1.0 - fpr
    valid = spec >= (target_specificity - 1e-12)
    if not np.any(valid):
        return 0.0
    return float(np.max(tpr[valid]))


def expected_calibration_error(
    labels: np.ndarray,
    probs: np.ndarray,
    n_bins: int = 10,
) -> float:
    """Binary ECE (probs = P(y=1)) or multiclass top-confidence ECE."""
    labels = np.asarray(labels, dtype=int)
    probs = np.asarray(probs, dtype=float)
    if probs.ndim == 2:
        confidences = probs.max(axis=1)
        correct = (probs.argmax(axis=1) == labels).astype(float)
    else:
        confidences = np.where(probs >= 0.5, probs, 1.0 - probs)
        correct = ((probs >= 0.5).astype(int) == labels).astype(float)

    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(labels)
    for lo, hi in zip(bins[:-1], bins[1:]):
        mask = (confidences > lo) & (confidences <= hi) if lo > 0 else (confidences >= lo) & (confidences <= hi)
        if np.any(mask):
            ece += (np.sum(mask) / n) * abs(float(np.mean(correct[mask])) - float(np.mean(confidences[mask])))
    return float(ece)


def binary_metrics(labels: np.ndarray, probs: np.ndarray) -> dict[str, float]:
    labels = np.asarray(labels, dtype=int)
    scores = np.asarray(probs[:, 1] if probs.ndim == 2 else probs, dtype=float)
    scores_clip = np.clip(scores, 1e-7, 1.0 - 1e-7)
    return {
        "auc": float(roc_auc_score(labels, scores)),
        "auprc": float(average_precision_score(labels, scores)),
        "sens_90": sensitivity_at_specificity(labels, scores, 0.90),
        "sens_95": sensitivity_at_specificity(labels, scores, 0.95),
        "sens_98": sensitivity_at_specificity(labels, scores, 0.98),
        "brier": float(brier_score_loss(labels, scores_clip)),
        "ece": expected_calibration_error(labels, scores_clip),
        "log_loss": float(log_loss(labels, scores_clip, labels=[0, 1])),
    }


def multiclass_metrics(labels: np.ndarray, probs: np.ndarray) -> dict[str, float]:
    labels = np.asarray(labels, dtype=int)
    probs = np.asarray(probs, dtype=float)
    num_classes = probs.shape[1]
    preds = probs.argmax(axis=1)
    top2_hits = np.any(np.argsort(-probs, axis=1)[:, :2] == labels[:, None], axis=1)

    per_class_top1 = []
    per_class_top2 = []
    per_class_ovr_auc = []
    for c in range(num_classes):
        mask = labels == c
        if np.any(mask):
            per_class_top1.append(float(np.mean(preds[mask] == c)))
            per_class_top2.append(float(np.mean(top2_hits[mask])))
            if np.any(~mask):
                per_class_ovr_auc.append(float(roc_auc_score((labels == c).astype(int), probs[:, c])))

    probs_clip = np.clip(probs, 1e-7, 1.0)
    probs_clip = probs_clip / probs_clip.sum(axis=1, keepdims=True)

    return {
        "top1_accuracy": float(accuracy_score(labels, preds)),
        "top2_accuracy": float(
            top_k_accuracy_score(labels, probs, k=2, labels=np.arange(num_classes))
        ),
        "macro_top1_accuracy": float(np.mean(per_class_top1)),
        "macro_top2_accuracy": float(np.mean(per_class_top2)),
        "macro_f1": float(f1_score(labels, preds, average="macro", zero_division=0)),
        "macro_ovr_auc": float(np.mean(per_class_ovr_auc)) if per_class_ovr_auc else float("nan"),
        "ece": expected_calibration_error(labels, probs),
        "log_loss": float(log_loss(labels, probs_clip, labels=list(range(num_classes)))),
    }


def _compute_midrank(x: np.ndarray) -> np.ndarray:
    order = np.argsort(x)
    sorted_x = x[order]
    n = len(x)
    midranks = np.empty(n, dtype=float)
    i = 0
    while i < n:
        j = i
        while j < n and sorted_x[j] == sorted_x[i]:
            j += 1
        midranks[i:j] = 0.5 * (i + j - 1) + 1.0
        i = j
    result = np.empty(n, dtype=float)
    result[order] = midranks
    return result


def delong_roc_test(
    labels: np.ndarray,
    scores_a: np.ndarray,
    scores_b: np.ndarray,
) -> dict[str, float]:
    """Exact paired two-sided DeLong test (Sun & Xu 2014) for AUC(A) - AUC(B)."""
    from scipy.stats import norm

    labels = np.asarray(labels, dtype=int)
    pos = labels == 1
    neg = labels == 0
    m = int(pos.sum())
    n = int(neg.sum())
    preds = np.vstack([np.asarray(scores_a, dtype=float), np.asarray(scores_b, dtype=float)])
    pos_preds = preds[:, pos]
    neg_preds = preds[:, neg]

    k = preds.shape[0]
    tx = np.empty([k, m], dtype=float)
    ty = np.empty([k, n], dtype=float)
    tz = np.empty([k, m + n], dtype=float)
    for r in range(k):
        tx[r] = _compute_midrank(pos_preds[r])
        ty[r] = _compute_midrank(neg_preds[r])
        tz[r] = _compute_midrank(np.concatenate([pos_preds[r], neg_preds[r]]))

    aucs = (tz[:, :m].sum(axis=1) / m - (m + 1.0) / 2.0) / n
    v01 = (tz[:, :m] - tx) / n
    v10 = 1.0 - (tz[:, m:] - ty) / m
    sx = np.cov(v01)
    sy = np.cov(v10)
    cov = sx / m + sy / n
    diff = float(aucs[0] - aucs[1])
    var = float(cov[0, 0] + cov[1, 1] - 2.0 * cov[0, 1])
    if var <= 1e-15:
        return {"auc_a": float(aucs[0]), "auc_b": float(aucs[1]), "delta": diff, "z": 0.0, "p_value": 1.0}
    z = diff / np.sqrt(var)
    p = float(2.0 * norm.sf(abs(z)))
    return {"auc_a": float(aucs[0]), "auc_b": float(aucs[1]), "delta": diff, "z": float(z), "p_value": p}


def stratified_bootstrap_ci(
    labels: np.ndarray,
    scores: np.ndarray,
    metric_fn,
    iterations: int = 2000,
    seed: int = 20261208,
) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    labels = np.asarray(labels, dtype=int)
    classes = np.unique(labels)
    class_indices = [np.flatnonzero(labels == c) for c in classes]
    vals = np.empty(iterations, dtype=float)
    for i in range(iterations):
        idx = np.concatenate([rng.choice(ci, size=len(ci), replace=True) for ci in class_indices])
        vals[i] = metric_fn(labels[idx], scores[idx])
    lo, hi = np.percentile(vals, [2.5, 97.5])
    return float(lo), float(hi)


def paired_bootstrap_test(
    labels: np.ndarray,
    scores_a: np.ndarray,
    scores_b: np.ndarray,
    metric_fn,
    iterations: int = 5000,
    seed: int = 20261208,
) -> dict[str, float]:
    """Paired stratified bootstrap for delta = metric(A) - metric(B)."""
    rng = np.random.default_rng(seed)
    labels = np.asarray(labels, dtype=int)
    classes = np.unique(labels)
    class_indices = [np.flatnonzero(labels == c) for c in classes]
    obs = float(metric_fn(labels, scores_a) - metric_fn(labels, scores_b))
    deltas = np.empty(iterations, dtype=float)
    for i in range(iterations):
        idx = np.concatenate([rng.choice(ci, size=len(ci), replace=True) for ci in class_indices])
        deltas[i] = metric_fn(labels[idx], scores_a[idx]) - metric_fn(labels[idx], scores_b[idx])
    lo, hi = np.percentile(deltas, [2.5, 97.5])
    # Two-sided bootstrap p-value under shift-to-null
    p_pos = float(np.mean(deltas <= 0.0))
    p_neg = float(np.mean(deltas >= 0.0))
    p_two = min(1.0, 2.0 * min(p_pos, p_neg))
    return {
        "delta": obs,
        "ci_lower": float(lo),
        "ci_upper": float(hi),
        "p_value_two_sided": p_two,
    }
