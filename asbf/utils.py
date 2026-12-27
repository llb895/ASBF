"""Core training utilities for ASBF (reproducibility, class weighting, MAP temperature scaling)."""

from __future__ import annotations

import math
import os
import random

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def seed_everything(seed: int) -> None:
    """Set deterministic random seeds across Python, NumPy, and PyTorch."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def compute_class_weights(labels: np.ndarray, num_classes: int, device: torch.device) -> torch.Tensor:
    """Inverse square-root class weights normalized to unit mean."""
    counts = np.bincount(labels, minlength=num_classes).astype(np.float64)
    counts = np.maximum(counts, 1.0)
    weights = np.sqrt(len(labels) / (num_classes * counts))
    weights = weights / weights.mean()
    return torch.as_tensor(weights, dtype=torch.float32, device=device)


def fit_temperature_logits(
    val_logits_np: np.ndarray,
    y_val_np: np.ndarray,
    prior_strength: float = 4.0,
    t_min: float = 0.5,
    t_max: float = 5.0,
) -> tuple[float, float]:
    """MAP-regularized 1-parameter temperature scaling on CPU (<1 ms).

    Gaussian prior on log(T) prevents small-sample validation variance explosion.
    Returns (best_temperature, calibrated_val_cross_entropy).
    """
    logits_t = torch.from_numpy(np.asarray(val_logits_np, dtype=np.float32))
    labels_t = torch.from_numpy(np.asarray(y_val_np, dtype=np.int64))
    n_val = max(1, len(y_val_np))
    reg_coeff = float(prior_strength) / float(n_val)

    log_temp = nn.Parameter(torch.zeros(1))
    opt = torch.optim.LBFGS([log_temp], lr=0.25, max_iter=35)
    lo_log, hi_log = math.log(t_min), math.log(t_max)

    def closure():
        opt.zero_grad()
        lt = log_temp.clamp(lo_log, hi_log)
        temp = torch.exp(lt)
        loss = F.cross_entropy(logits_t / temp, labels_t) + reg_coeff * (lt * lt)
        loss.backward()
        return loss

    opt.step(closure)
    best_t = float(torch.exp(log_temp.detach().clamp(lo_log, hi_log)).item())
    with torch.no_grad():
        cal_ce = float(F.cross_entropy(logits_t / best_t, labels_t).item())
    return best_t, cal_ce


def _null_prior_cross_entropy(y_train_np: np.ndarray, y_val_np: np.ndarray, num_classes: int) -> float:
    """Laplace-smoothed empirical prior cross-entropy baseline for McFadden pseudo-R^2."""
    counts = np.bincount(y_train_np, minlength=num_classes).astype(np.float64) + 1.0
    priors = counts / counts.sum()
    log_priors = np.log(np.clip(priors, 1e-8, 1.0))
    return float(-np.mean(log_priors[y_val_np]))