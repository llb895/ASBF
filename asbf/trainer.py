"""Nested Inner-CV Cross-Fitted Trainer for HAGF (Information Fusion Edition).

Outer-fold evaluation protocol:
- Uses 100% of each outer training fold (`train_val`) strictly via M_inner=5 stratified
  inner cross-fitting (never touching outer test or prespecified independent cohorts).
- Stage 1 trains Pillar-1 DualGeometryEvidenceEncoders asynchronously under muP width
  scaling, collecting OOF representations for MAP temperature
  T_m and McFadden pseudo-R^2 reliability r_m.
- Stage 2 trains Pillar-2/3 EvidentialConflictSynergyFusion heads on
  OOF representations with Drop-1 & Drop-2 Privileged Cross-Modal Evidential-LLR
  Distillation, logging exact three-way uncertainty (intra-modal aleatoric, intra-modal
  BALD epistemic, inter-modal JS conflict C_JS) and pairwise synergy attention weights.
- Also provides the exact `joint_clock_e2e` ablation mode (Theorem 1 verification:
  identical encoders + fusion head trained end-to-end under a single shared clock).
"""

from __future__ import annotations

import hashlib
import json
import math
import time
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.model_selection import StratifiedKFold

from .metrics import binary_metrics, multiclass_metrics, stratified_bootstrap_ci
from .utils import (
    _null_prior_cross_entropy,
    compute_class_weights,
    fit_temperature_logits,
    seed_everything,
)
from .data import LoadedCohort, validate_matching_schema
from .preprocessing import CleanModalityScaler, ModalityScalerState, compute_unsupervised_sample_geometry

from .model import (
    DualGeometryEvidenceEncoder,
    EvidentialConflictSynergyFusion,
    HAGFAblation,
    ablation_for_variant,
)


@dataclass
class TrainConfigHAGF:
    d_model: int = 64
    num_submodels: int = 4
    num_layers: int = 2
    num_experts: int = 4
    num_heads: int = 4
    inner_folds: int = 5
    dropout: float = 0.30
    feature_dropout: float = 0.15
    fusion_dropout: float = 0.25
    modality_dropout: float = 0.25
    drop2_prob: float = 0.15
    mixup_alpha: float = 0.25
    logit_adj_tau: float = 0.30
    use_class_weights: bool = False
    learning_rate: float = 1.5e-3
    weight_decay: float = 5e-2
    wide_weight_decay: float = 0.15
    div_loss_weight: float = 0.015
    label_smoothing: float = 0.025
    batch_size: int = 64
    fusion_batch_size: int = 64
    min_epochs: int = 12
    max_epochs: int = 95
    patience: int = 15
    fusion_min_epochs: int = 25
    fusion_epochs: int = 95
    fusion_patience: int = 18
    fusion_lr: float = 2.5e-3
    fusion_weight_decay: float = 5e-2
    clip_value: float = 6.0
    soft_clip: bool = True
    temp_prior_strength: float = 4.0
    grad_clip_norm: float = 2.0
    # Defaults preserve the original IF checkpoints and training protocol.
    rank_blend: float = 0.0
    scale_by_width: bool = True
    class_evidence: str = "scalar"
    evidence_l2: float = 0.002
    calibrate_missing: bool = False
    select_completion: bool = False
    isolate_masked: bool = False
    stop_fraction: float = 0.0

    def __post_init__(self):
        if self.select_completion and not self.calibrate_missing:
            raise ValueError("select_completion requires paired missing-input calibration")
        if not 0 <= self.rank_blend <= 1 or not 0 <= self.stop_fraction < 0.5:
            raise ValueError("rank_blend must be in [0,1] and stop_fraction in [0,0.5)")
        if self.class_evidence not in ("scalar", "diagonal", "matrix") or self.evidence_l2 < 0:
            raise ValueError("Invalid class evidence mode or regularization")

    def fusion_options(self):
        return dict(class_evidence=self.class_evidence, evidence_l2=self.evidence_l2,
                    calibrate_missing=self.calibrate_missing, isolate_masked=self.isolate_masked)


def _fit_stop_split(indices, labels, fraction, seed):
    """Reserve early stopping rows inside the training partition, keeping rare classes."""
    rng = np.random.default_rng(seed)
    stop = []
    for c in np.unique(labels[indices]):
        rows = indices[labels[indices] == c]
        if len(rows) > 1:
            stop.extend(rng.permutation(rows)[:max(1, round(len(rows) * fraction))])
    if not stop:
        raise ValueError("Not enough rows to hold out an early stopping split")
    stop = np.sort(np.asarray(stop, dtype=np.int64))
    return indices[~np.isin(indices, stop)], stop


@torch.no_grad()
def _effective_width(x: torch.Tensor, seed: int) -> float:
    """Participation ratio with finite-sample correction, using only training rows.

    Using a small Gram matrix avoids a D x D covariance allocation for wide views.
    Subtract the independent-row sampling floor from the inverse participation
    ratio. This estimates a population width, not the exact sample matrix rank.
    """
    if len(x) > 512:
        idx = np.random.default_rng(seed).choice(len(x), 512, replace=False)
        x = x[torch.as_tensor(idx, device=x.device)]
    if len(x) < 4:
        return float(x.shape[1])
    x = x.float() - x.float().mean(dim=0)
    gram = x @ x.T if x.shape[0] <= x.shape[1] else x.T @ x
    trace = float(gram.trace())
    if trace <= 1e-12:
        return 1.0
    inv_rank = float(gram.square().sum()) / trace**2
    n = len(x) - 1
    corrected = (n * inv_rank - 1.0) / (n + 1.0)
    return max(1.0, 1.0 / max(1.0 / x.shape[1], corrected))


def _branch_param_groups(branch: nn.Module, input_size: float, cfg: TrainConfigHAGF) -> list[dict]:
    """muP width-scaled AdamW parameter groups (Theorem 1)."""
    width_scale = math.sqrt(max(64.0, float(input_size)) / 64.0)
    in_lr = cfg.learning_rate / width_scale
    in_wd = cfg.weight_decay * width_scale

    input_touching, wide_decay, hidden_decay, mask_params, adapter_params, no_decay = (
        [], [], [], [], [], []
    )
    for name, p in branch.named_parameters():
        if not p.requires_grad:
            continue
        lname = name.lower()
        if "mask_logits" in lname:
            mask_params.append(p)
        elif "freq_amp" in lname:
            input_touching.append(p)
        elif any(k in lname for k in ("col_gate", "shape_gate", "feat_scale", "freq_w", "freq_b", "tabm_r_k", "wide_scale_k", "layer_s_k")):
            adapter_params.append(p)
        elif "wide_head.weight" in lname or "wide_shape_head.weight" in lname:
            wide_decay.append(p)
        elif "in_proj.weight" in lname or "recon_proj.weight" in lname or "fidelity_proj.0.weight" in lname:
            input_touching.append(p)
        elif p.ndim <= 1 or "norm" in lname or "bias" in lname or "alpha" in lname:
            no_decay.append(p)
        else:
            hidden_decay.append(p)

    groups = []
    if input_touching:
        groups.append({"params": input_touching, "lr": in_lr, "weight_decay": in_wd})
    if wide_decay:
        groups.append({"params": wide_decay, "lr": in_lr, "weight_decay": cfg.wide_weight_decay * width_scale})
    if hidden_decay:
        groups.append({"params": hidden_decay, "lr": cfg.learning_rate, "weight_decay": cfg.weight_decay})
    if adapter_params:
        groups.append({"params": adapter_params, "lr": cfg.learning_rate, "weight_decay": 1e-2})
    if mask_params:
        groups.append({"params": mask_params, "lr": cfg.learning_rate, "weight_decay": 1e-3})
    if no_decay:
        groups.append({"params": no_decay, "lr": cfg.learning_rate, "weight_decay": 0.0})
    return groups


def _compute_logit_prior_adjustment(y: np.ndarray, num_classes: int, tau: float, device: torch.device) -> torch.Tensor | None:
    if num_classes <= 2 or tau <= 0.0:
        return None
    counts = np.bincount(y, minlength=num_classes).astype(np.float64)
    priors = np.maximum(counts / max(counts.sum(), 1.0), 1e-6)
    adj = tau * np.log(priors)
    return torch.tensor(adj, dtype=torch.float32, device=device)


def _train_single_branch(
    branch: DualGeometryEvidenceEncoder,
    xc_tr: torch.Tensor,
    xs_tr: torch.Tensor,
    xq_tr: torch.Tensor,
    y_tr: torch.Tensor,
    av_tr: torch.Tensor,
    xc_va: torch.Tensor,
    xs_va: torch.Tensor,
    xq_va: torch.Tensor,
    y_va: torch.Tensor,
    av_va: torch.Tensor,
    num_classes: int,
    seed: int,
    device: torch.device,
    cfg: TrainConfigHAGF,
    class_weights: torch.Tensor | None,
    logit_adj: torch.Tensor | None,
) -> DualGeometryEvidenceEncoder:
    ok_tr = torch.nonzero(av_tr, as_tuple=False).squeeze(-1)
    ok_va = torch.nonzero(av_va, as_tuple=False).squeeze(-1)
    if cfg.stop_fraction and (ok_tr.numel() < 2 or not ok_va.numel()):
        raise ValueError("Insufficient observed samples for branch training or early stopping")
    if ok_tr.numel() < 8 and not cfg.stop_fraction:
        ok_tr = torch.arange(xc_tr.shape[0], device=device)
    if ok_va.numel() < 2 and not cfg.stop_fraction:
        ok_va = torch.arange(xc_va.shape[0], device=device)

    xc_t, xs_t, xq_t, yt = xc_tr[ok_tr], xs_tr[ok_tr], xq_tr[ok_tr], y_tr[ok_tr]
    xc_v, xs_v, xq_v, yv = xc_va[ok_va], xs_va[ok_va], xq_va[ok_va], y_va[ok_va]

    crit = nn.CrossEntropyLoss(weight=class_weights, label_smoothing=cfg.label_smoothing)
    eval_crit = nn.CrossEntropyLoss(weight=class_weights)
    width = float(branch.input_size)
    effective = _effective_width(xc_t, seed) if cfg.rank_blend else width
    width *= (effective / width) ** cfg.rank_blend
    if not cfg.scale_by_width:
        width = 64.0
    branch.width_stats = (effective, max(64.0, width))
    groups = _branch_param_groups(branch, width, cfg)
    params = list(branch.parameters())
    opt = torch.optim.AdamW(groups, lr=cfg.learning_rate, fused=(device.type == "cuda"))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=cfg.max_epochs, eta_min=cfg.learning_rate * 0.05)

    n_t = int(yt.shape[0])
    bs = min(cfg.batch_size, n_t)
    gen = torch.Generator(device="cpu").manual_seed(seed)
    np_rng = np.random.default_rng(seed)

    best_vl = float("inf")
    best_st = {k: v.detach().clone() for k, v in branch.state_dict().items()}
    bad = 0

    for ep in range(1, cfg.max_epochs + 1):
        branch.train()
        perm = torch.randperm(n_t, generator=gen).to(device)
        for s in range(0, n_t, bs):
            bi = perm[s : s + bs]
            xbc, xbs, xbq, yb = xc_t[bi], xs_t[bi], xq_t[bi], yt[bi]
            opt.zero_grad(set_to_none=True)

            use_mix = (cfg.mixup_alpha > 0.0) and (xbc.shape[0] >= 8) and (np_rng.random() < 0.5)
            if use_mix:
                lam = float(np_rng.beta(cfg.mixup_alpha, cfg.mixup_alpha))
                lam = max(lam, 1.0 - lam)
                mperm = torch.randperm(xbc.shape[0], device=device)
                xbc_m = lam * xbc + (1.0 - lam) * xbc[mperm]
                xbs_m = lam * xbs + (1.0 - lam) * xbs[mperm]
                xbq_m = lam * xbq + (1.0 - lam) * xbq[mperm]
                _, sub_l, reg_l, _ = branch(xbc_m, xbs_m, xbq_m)
                if logit_adj is not None:
                    sub_l = sub_l + logit_adj.view(1, 1, -1)
                K = sub_l.shape[1]
                flat_l = sub_l.reshape(-1, num_classes)
                y1 = yb.unsqueeze(1).expand(-1, K).reshape(-1)
                y2 = yb[mperm].unsqueeze(1).expand(-1, K).reshape(-1)
                loss = lam * crit(flat_l, y1) + (1.0 - lam) * crit(flat_l, y2)
            else:
                _, sub_l, reg_l, _ = branch(xbc, xbs, xbq)
                if logit_adj is not None:
                    sub_l = sub_l + logit_adj.view(1, 1, -1)
                K = sub_l.shape[1]
                loss = crit(sub_l.reshape(-1, num_classes), yb.unsqueeze(1).expand(-1, K).reshape(-1))

            if cfg.div_loss_weight > 0.0:
                loss = loss + cfg.div_loss_weight * reg_l
            loss.backward()
            if cfg.grad_clip_norm > 0:
                nn.utils.clip_grad_norm_(params, cfg.grad_clip_norm)
            opt.step()
        sched.step()

        branch.eval()
        with torch.no_grad():
            _, sub_v, _, _ = branch(xc_v, xs_v, xq_v)
            if logit_adj is not None:
                sub_v = sub_v + logit_adj.view(1, 1, -1)
            vl = float(eval_crit(sub_v.mean(dim=1), yv).item())
        if vl < best_vl - 1e-5:
            best_vl = vl
            best_st = {k: v.detach().clone() for k, v in branch.state_dict().items()}
            bad = 0
        elif ep >= cfg.min_epochs:
            bad += 1
            if bad >= cfg.patience:
                break

    branch.load_state_dict(best_st)
    branch.eval()
    return branch


def _init_additive_gains_from_reliability(fusion: EvidentialConflictSynergyFusion, reliabilities: list[float]) -> None:
    """Correlation-discounted Bayes-LLR gain init via Kish effective modality count (Theorem 2)."""
    rs = [max(0.0, float(r)) for r in reliabilities]
    s1 = sum(rs)
    s2 = sum(r * r for r in rs)
    if s1 <= 1e-6:
        targets = [1.0 / max(len(rs), 1)] * len(rs)
    else:
        m_eff = (s1 * s1) / max(s2, 1e-8)
        total_gain = math.sqrt(m_eff)
        targets = [max(0.03, min(1.15, (r / s1) * total_gain)) for r in rs]
    with torch.no_grad():
        for m, target in enumerate(targets):
            raw = math.log(max(math.exp(target) - 1.0, 1e-4))
            fusion.modality_gain_raw[m] = raw


def _train_single_fusion_head(
    fusion: EvidentialConflictSynergyFusion,
    emb_tr: torch.Tensor,
    sub_tr: torch.Tensor,
    av_tr: torch.Tensor,
    y_tr: torch.Tensor,
    emb_va: torch.Tensor,
    sub_va: torch.Tensor,
    av_va: torch.Tensor,
    y_va: torch.Tensor,
    seed: int,
    device: torch.device,
    cfg: TrainConfigHAGF,
    class_weights: torch.Tensor | None,
) -> EvidentialConflictSynergyFusion:
    f_dec, f_gain, f_nodec = [], [], []
    for name, p in fusion.named_parameters():
        if not p.requires_grad:
            continue
        if name.startswith("class_map."):
            # Explicit diagonal/off-diagonal shrinkage in the forward loss.
            f_nodec.append(p)
        elif "modality_gain_raw" in name:
            f_gain.append(p)
        elif p.ndim <= 1 or "norm" in name.lower() or "bias" in name.lower():
            f_nodec.append(p)
        else:
            f_dec.append(p)

    groups = []
    if f_dec:
        groups.append({"params": f_dec, "lr": cfg.fusion_lr, "weight_decay": cfg.fusion_weight_decay})
    if f_gain:
        groups.append({"params": f_gain, "lr": cfg.fusion_lr * 0.5, "weight_decay": 0.0})
    if f_nodec:
        groups.append({"params": f_nodec, "lr": cfg.fusion_lr, "weight_decay": 0.0})

    f_params = [p for g in groups for p in g["params"]]
    crit = nn.CrossEntropyLoss(weight=class_weights, label_smoothing=cfg.label_smoothing)
    eval_crit = nn.CrossEntropyLoss(weight=class_weights)
    opt = torch.optim.AdamW(groups, lr=cfg.fusion_lr, fused=(device.type == "cuda"))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=cfg.fusion_epochs, eta_min=cfg.fusion_lr * 0.05)

    # Identify strongest modality on validation for joint complete + missing-assay early stopping
    top_m = int(torch.argmax(fusion.val_reliability).item())
    av_va_drop = av_va.clone()
    if fusion.num_modalities >= 2 and (av_va.sum(dim=1) >= 2).any():
        av_va_drop[:, top_m] = False
        has_drop_va = bool(av_va_drop.any(dim=1).all().item())
    else:
        has_drop_va = False

    def _eval_val_loss() -> float:
        vl_full = float(eval_crit(fusion(emb_va, sub_va, av_va)["logits"], y_va).item())
        if fusion.ablation.use_evidential_imp and has_drop_va:
            vl_drop = float(eval_crit(fusion(emb_va, sub_va, av_va_drop)["logits"], y_va).item())
            return 0.80 * vl_full + 0.20 * vl_drop
        return vl_full

    fusion.eval()
    with torch.no_grad():
        best_vl = _eval_val_loss()
    best_st = {k: v.detach().clone() for k, v in fusion.state_dict().items()}

    n_tr = int(y_tr.shape[0])
    bs = min(cfg.fusion_batch_size, n_tr)
    gen = torch.Generator(device="cpu").manual_seed(seed + 777)
    bad = 0

    for ep in range(1, cfg.fusion_epochs + 1):
        fusion.train()
        perm = torch.randperm(n_tr, generator=gen).to(device)
        for s in range(0, n_tr, bs):
            bi = perm[s : s + bs]
            eb = emb_tr[bi] + 0.08 * torch.randn_like(emb_tr[bi])
            sb = sub_tr[bi]
            ab = av_tr[bi]
            yb = y_tr[bi]
            opt.zero_grad(set_to_none=True)
            out = fusion(eb, sb, ab, y=yb)
            loss = crit(out["logits"], yb) + out["aux_fusion_loss"]
            loss.backward()
            if cfg.grad_clip_norm > 0:
                nn.utils.clip_grad_norm_(f_params, cfg.grad_clip_norm)
            opt.step()
        sched.step()

        fusion.eval()
        if ep <= 15 or ep % 2 == 0 or ep == cfg.fusion_epochs:
            with torch.no_grad():
                vl = _eval_val_loss()
            if vl < best_vl - 1e-5:
                best_vl = vl
                best_st = {k: v.detach().clone() for k, v in fusion.state_dict().items()}
                bad = 0
            elif ep >= cfg.fusion_min_epochs:
                bad += 2 if ep > 15 else 1
                if bad >= cfg.fusion_patience:
                    break

    fusion.load_state_dict(best_st)
    fusion.eval()
    return fusion


def _prepare_modality_views(
    raw_matrices: list[np.ndarray],
    modality_names: list[str],
    feature_names: list[list[str]],
) -> tuple[list[np.ndarray], list[np.ndarray]]:
    shapes, quals = [], []
    for mat, mname, fnames in zip(raw_matrices, modality_names, feature_names):
        sh, ql = compute_unsupervised_sample_geometry(mat, mname, fnames)
        shapes.append(sh)
        quals.append(ql)
    return shapes, quals


def _fit_predict_joint_clock_e2e(
    raw_matrices: list[np.ndarray],
    shape_matrices: list[np.ndarray],
    qual_matrices: list[np.ndarray],
    avail_all: np.ndarray,
    labels: np.ndarray,
    modality_names: list[str],
    input_sizes: list[int],
    num_classes: int,
    sp: dict,
    cfg: TrainConfigHAGF,
    ablation: HAGFAblation,
    device: torch.device,
    ind_raw: list[np.ndarray] | None = None,
    ind_shape: list[np.ndarray] | None = None,
    ind_qual: list[np.ndarray] | None = None,
    ind_avail: np.ndarray | None = None,
    stage1_cache_path: Path | None = None,
    save_stage1_cache: Path | None = None,
) -> dict:
    """Theorem 1 Verification Ablation: identical HAGF encoders + fusion head trained
    jointly end-to-end under a single shared learning rate & clock (no async muP cross-fitting).
    """
    seed = int(sp["split_seed"])
    seed_everything(seed)
    tr_idx = sp["train_idx"]
    va_idx = sp["val_idx"]
    te_idx = sp["test_idx"]
    M = len(input_sizes)
    K = cfg.num_submodels if ablation.use_tabm_ensemble else 1

    sc_col = CleanModalityScaler(cfg.clip_value, cfg.soft_clip)
    sc_shp = CleanModalityScaler(cfg.clip_value, cfg.soft_clip)
    sc_qul = CleanModalityScaler(6.0, True)
    xc_tr, xc_va, xc_te, xc_in = sc_col.fit_transform_splits(raw_matrices, tr_idx, va_idx, te_idx, ind_raw, avail_all, ind_avail)
    xs_tr, xs_va, xs_te, xs_in = sc_shp.fit_transform_splits(shape_matrices, tr_idx, va_idx, te_idx, ind_shape, avail_all, ind_avail)
    xq_tr, xq_va, xq_te, xq_in = sc_qul.fit_transform_splits(qual_matrices, tr_idx, va_idx, te_idx, ind_qual, avail_all, ind_avail)

    branches = nn.ModuleList(
        [
            DualGeometryEvidenceEncoder(
                input_size=input_sizes[m],
                output_size=num_classes,
                modality_name=modality_names[m],
                quality_dim=qual_matrices[m].shape[1],
                d_model=cfg.d_model,
                num_submodels=cfg.num_submodels,
                num_layers=cfg.num_layers,
                dropout=cfg.dropout,
                feature_dropout=cfg.feature_dropout,
                ablation=ablation,
            )
            for m in range(M)
        ]
    ).to(device)
    fusion = EvidentialConflictSynergyFusion(
        num_modalities=M,
        output_size=num_classes,
        d_model=cfg.d_model,
        num_experts=cfg.num_experts,
        num_heads=cfg.num_heads,
        dropout=cfg.fusion_dropout,
        modality_dropout=cfg.modality_dropout,
        drop2_prob=cfg.drop2_prob,
        ablation=ablation,
        **cfg.fusion_options(),
    ).to(device)
    counts_tr = np.bincount(labels[tr_idx], minlength=num_classes).astype(np.float64)
    log_prior = np.log(np.maximum(counts_tr / max(counts_tr.sum(), 1.0), 1e-6))
    fusion.log_prior.copy_(torch.tensor(log_prior, dtype=torch.float32, device=device))
    fusion.val_reliability.fill_(0.5)  # uniform prior under joint clock (no OOF McFadden)

    all_params = list(branches.parameters()) + list(fusion.parameters())
    # Single shared clock & uniform LR/WD (exact joint-clock regime of Theorem 1)
    opt = torch.optim.AdamW(all_params, lr=cfg.learning_rate, weight_decay=cfg.weight_decay, fused=(device.type == "cuda"))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=cfg.max_epochs, eta_min=cfg.learning_rate * 0.05)
    crit = nn.CrossEntropyLoss(label_smoothing=cfg.label_smoothing)
    eval_crit = nn.CrossEntropyLoss()

    xc_t = [torch.from_numpy(a).to(device) for a in xc_tr]
    xs_t = [torch.from_numpy(a).to(device) for a in xs_tr]
    xq_t = [torch.from_numpy(a).to(device) for a in xq_tr]
    xc_v = [torch.from_numpy(a).to(device) for a in xc_va]
    xs_v = [torch.from_numpy(a).to(device) for a in xs_va]
    xq_v = [torch.from_numpy(a).to(device) for a in xq_va]
    y_t = torch.from_numpy(labels[tr_idx]).to(device=device, dtype=torch.long)
    y_v = torch.from_numpy(labels[va_idx]).to(device=device, dtype=torch.long)
    av_t = torch.from_numpy(avail_all[tr_idx]).to(device=device, dtype=torch.bool)
    av_v = torch.from_numpy(avail_all[va_idx]).to(device=device, dtype=torch.bool)

    n_t = int(y_t.shape[0])
    bs = min(cfg.batch_size, n_t)
    gen = torch.Generator(device="cpu").manual_seed(seed)
    best_vl = float("inf")
    best_b = {k: v.detach().clone() for k, v in branches.state_dict().items()}
    best_f = {k: v.detach().clone() for k, v in fusion.state_dict().items()}
    bad = 0

    def _joint_fwd(xc_list, xs_list, xq_list, av_mat, idx=None, y_b=None):
        embs, subs, reg_sum = [], [], None
        for m in range(M):
            c_in = xc_list[m][idx] if idx is not None else xc_list[m]
            s_in = xs_list[m][idx] if idx is not None else xs_list[m]
            q_in = xq_list[m][idx] if idx is not None else xq_list[m]
            em, sl, rg, _ = branches[m](c_in, s_in, q_in)
            embs.append(em)
            subs.append(sl)
            reg_sum = rg if reg_sum is None else (reg_sum + rg)
        emb_st = torch.stack(embs, dim=1)
        sub_st = torch.stack(subs, dim=1)
        out = fusion(emb_st, sub_st, av_mat[idx] if idx is not None else av_mat, y=y_b)
        return out, sub_st, reg_sum / float(M)

    for ep in range(1, cfg.max_epochs + 1):
        branches.train()
        fusion.train()
        perm = torch.randperm(n_t, generator=gen).to(device)
        for s in range(0, n_t, bs):
            bi = perm[s : s + bs]
            yb = y_t[bi]
            opt.zero_grad(set_to_none=True)
            out, sub_st, reg_m = _joint_fwd(xc_t, xs_t, xq_t, av_t, bi, yb)
            # Standard joint multi-task loss (fused CE + auxiliary unimodal CE)
            aux_ce = sum(crit(sub_st[:, m].mean(dim=1), yb) for m in range(M)) / float(M)
            loss = crit(out["logits"], yb) + 0.3 * aux_ce + out["aux_fusion_loss"] + cfg.div_loss_weight * reg_m
            loss.backward()
            if cfg.grad_clip_norm > 0:
                nn.utils.clip_grad_norm_(all_params, cfg.grad_clip_norm)
            opt.step()
        sched.step()

        branches.eval()
        fusion.eval()
        with torch.no_grad():
            vo, _, _ = _joint_fwd(xc_v, xs_v, xq_v, av_v)
            vl = float(eval_crit(vo["logits"], y_v).item())
        if vl < best_vl - 1e-5:
            best_vl = vl
            best_b = {k: v.detach().clone() for k, v in branches.state_dict().items()}
            best_f = {k: v.detach().clone() for k, v in fusion.state_dict().items()}
            bad = 0
        elif ep >= cfg.min_epochs:
            bad += 1
            if bad >= cfg.patience:
                break

    branches.load_state_dict(best_b)
    fusion.load_state_dict(best_f)
    branches.eval()
    fusion.eval()

    with torch.no_grad():
        xc_te_g = [torch.from_numpy(a).to(device) for a in xc_te]
        xs_te_g = [torch.from_numpy(a).to(device) for a in xs_te]
        xq_te_g = [torch.from_numpy(a).to(device) for a in xq_te]
        av_te_g = torch.from_numpy(avail_all[te_idx]).to(device=device, dtype=torch.bool)
        te_out, _, _ = _joint_fwd(xc_te_g, xs_te_g, xq_te_g, av_te_g)
        p_te = torch.softmax(te_out["logits"], dim=-1).cpu().numpy()
        w_te = te_out["modality_weights"].cpu().numpy()
        alea_te = te_out["aleatoric_uncertainty"].cpu().numpy()
        epi_te = te_out["epistemic_uncertainty"].cpu().numpy()
        conf_te = te_out["inter_modal_conflict"].cpu().numpy()
        tot_te = te_out["total_uncertainty"].cpu().numpy()
        pair_te = te_out["pair_synergy_weights"].cpu().numpy()

        p_in = w_in = alea_in = epi_in = conf_in = tot_in = pair_in = None
        if ind_raw is not None and xc_in is not None and xs_in is not None and xq_in is not None and ind_avail is not None:
            xc_in_g = [torch.from_numpy(a).to(device) for a in xc_in]
            xs_in_g = [torch.from_numpy(a).to(device) for a in xs_in]
            xq_in_g = [torch.from_numpy(a).to(device) for a in xq_in]
            av_in_g = torch.from_numpy(ind_avail).to(device=device, dtype=torch.bool)
            in_out, _, _ = _joint_fwd(xc_in_g, xs_in_g, xq_in_g, av_in_g)
            p_in = torch.softmax(in_out["logits"], dim=-1).cpu().numpy()
            w_in = in_out["modality_weights"].cpu().numpy()
            alea_in = in_out["aleatoric_uncertainty"].cpu().numpy()
            epi_in = in_out["epistemic_uncertainty"].cpu().numpy()
            conf_in = in_out["inter_modal_conflict"].cpu().numpy()
            tot_in = in_out["total_uncertainty"].cpu().numpy()
            pair_in = in_out["pair_synergy_weights"].cpu().numpy()

    return {
        "p_test": p_te,
        "w_test": w_te,
        "alea_test": alea_te,
        "epi_test": epi_te,
        "conf_test": conf_te,
        "tot_test": tot_te,
        "pair_test": pair_te,
        "p_ind": p_in,
        "w_ind": w_in,
        "alea_ind": alea_in,
        "epi_ind": epi_in,
        "conf_ind": conf_in,
        "tot_ind": tot_in,
        "pair_ind": pair_in,
        "reliabilities": [0.5] * M,
        "temperatures": [1.0] * M,
        "final_temp": 1.0,
        "masks": [branches[m].sparse_gates()[0].detach().cpu().numpy() for m in range(M)],
        "stage1": [],
        "stage2": [],
    }


def _branch_cache_keys(cfg, ablation, sp, labels, names, matrices, avail, independent, ind_avail):
    """One key per modality so that LOMO can reuse a verified subset."""
    branch_cfg = {k: v for k, v in asdict(cfg).items()
                  if not k.startswith("fusion_") and k not in cfg.fusion_options()
                  and k not in ("modality_dropout", "drop2_prob", "select_completion")}
    opts = (ablation.use_nested_oof, ablation.use_tabm_ensemble,
            ablation.use_dual_geometry, ablation.use_wide_fidelity)
    keys = []
    for m, name in enumerate(names):
        h = hashlib.sha256(json.dumps([branch_cfg, opts, int(sp["split_seed"]), name],
                                      sort_keys=True).encode())
        arrays = [sp["train_val_idx"], sp["test_idx"], labels[sp["train_val_idx"]],
                  avail[:, m], *(view[m] for view in matrices)]
        if not ablation.use_nested_oof:
            arrays.extend([sp["train_idx"], sp["val_idx"]])
        if independent[0] is not None:
            arrays.extend([ind_avail[:, m], *(view[m] for view in independent)])
        for arr in arrays:
            x = np.ascontiguousarray(arr)
            h.update(str((x.shape, x.dtype)).encode())
            h.update(x.view(np.uint8))
        keys.append(h.hexdigest())
    return keys


@torch.no_grad()
def _missing_calibration_rows(head, emb, sub, avail, labels, seed):
    """One random pattern per complete OOF patient per count, paired across modes."""
    rows = avail.all(dim=1)
    if not rows.any():
        return []
    emb, sub, labels = emb[rows], sub[rows], labels[rows]
    mask = avail[rows].clone()
    order = np.random.default_rng(seed).random(tuple(mask.shape)).argsort(axis=1)
    original = head.ablation
    samples = []
    try:
        for count in range(1, min(3, head.num_modalities)):
            mask[torch.arange(len(mask), device=mask.device), order[:, count - 1]] = False
            for enabled in ([False, True] if original.use_evidential_imp else [False]):
                head.ablation = replace(original, use_evidential_imp=enabled)
                logits = head(emb, sub, mask)["logits"]
                samples.append((int(enabled), count, logits.cpu().numpy(), labels.cpu().numpy()))
    finally:
        head.ablation = original
    return samples


def _select_completion(rows, scales, final_temp):
    """One fold-level coefficient for paired, temperature-matched OOF predictions."""
    correct = {}
    for enabled, count, z, y in rows:
        p = torch.softmax(torch.from_numpy(z) * float(scales[enabled, count]) / final_temp, dim=1)
        correct.setdefault((enabled, count), []).append(p[np.arange(len(y)), y].double().numpy())
    pairs = []
    for k in (1, 2):
        if (0, k) in correct and (1, k) in correct:
            pairs.append([np.concatenate(correct[e, k]) for e in (0, 1)])
    if not pairs or len(pairs[0][0]) < 10 or len(np.unique(np.concatenate([r[3] for r in rows]))) < 2:
        return 0.0
    mask, completed = np.stack(pairs, axis=1)
    grid = np.linspace(0.0, 1.0, 5)
    # Every complete patient contributes one pattern per count. Ties favor masking.
    loss = [-np.log(np.maximum((1 - r) * mask + r * completed, 1e-12)).mean() for r in grid]
    return float(grid[np.argmin(loss)])


@torch.no_grad()
def _mix_completion(probs, heads, emb, sub, avail, temp, rho):
    """Mix calibrated ensemble probabilities, including all indirect completion paths."""
    if rho >= 1 or not heads[0].ablation.use_evidential_imp:
        return probs
    missing = ~avail.all(dim=1)
    if not missing.any():
        return probs
    masked = []
    for head in heads:
        original = head.ablation
        try:
            head.ablation = replace(original, use_evidential_imp=False)
            masked.append(head(emb, sub, avail)["logits"].cpu().numpy())
        finally:
            head.ablation = original
    p_mask = torch.softmax(torch.from_numpy(np.mean(masked, axis=0)) / temp, dim=1).numpy()
    idx = missing.cpu().numpy()
    result = probs.copy()
    result[idx] = (1 - rho) * p_mask[idx] + rho * probs[idx]
    return result


def fit_predict_outer_fold_hagf(
    raw_matrices: list[np.ndarray],
    shape_matrices: list[np.ndarray],
    qual_matrices: list[np.ndarray],
    avail_all: np.ndarray,
    labels: np.ndarray,
    modality_names: list[str],
    input_sizes: list[int],
    num_classes: int,
    sp: dict,
    cfg: TrainConfigHAGF,
    ablation: HAGFAblation,
    device: torch.device,
    ind_raw: list[np.ndarray] | None = None,
    ind_shape: list[np.ndarray] | None = None,
    ind_qual: list[np.ndarray] | None = None,
    ind_avail: np.ndarray | None = None,
    stage1_cache_path: Path | None = None,
    save_stage1_cache: Path | None = None,
    stage1_modality_indices: list[int] | None = None,
) -> dict:
    """Nested inner-CV cross-fitted Stage 1 -> Stage 2 strictly inside outer `train_val`."""
    if cfg.isolate_masked:
        for av in (avail_all, ind_avail):
            if av is not None and not av.any(axis=1).all():
                raise ValueError("At least one observed modality is required per sample")
    if not ablation.use_async_mup:
        return _fit_predict_joint_clock_e2e(
            raw_matrices, shape_matrices, qual_matrices, avail_all, labels,
            modality_names, input_sizes, num_classes, sp, cfg, ablation, device,
            ind_raw, ind_shape, ind_qual, ind_avail,
        )

    seed = int(sp["split_seed"])
    seed_everything(seed)
    tv_idx = sp["train_val_idx"]
    te_idx = sp["test_idx"]
    y_tv = labels[tv_idx]
    av_tv = avail_all[tv_idx]
    av_te = avail_all[te_idx]
    n_tv = len(tv_idx)
    n_te = len(te_idx)
    n_in = len(ind_raw[0]) if ind_raw is not None else 0
    M = len(input_sizes)
    K = cfg.num_submodels if ablation.use_tabm_ensemble else 1

    if ablation.use_nested_oof:
        min_cls = int(np.bincount(y_tv, minlength=num_classes).min())
        n_inner = min(cfg.inner_folds, max(2, min_cls))
        skf = StratifiedKFold(n_splits=n_inner, shuffle=True, random_state=seed)
        inner_splits = list(skf.split(np.zeros(n_tv), y_tv))
    else:
        n_tr = len(sp["train_idx"])
        inner_splits = [(np.arange(n_tr), np.arange(n_tr, n_tv))]
        n_inner = 1

    oof_emb = np.zeros((n_tv, M, cfg.d_model), dtype=np.float32)
    oof_sub = np.zeros((n_tv, M, K, num_classes), dtype=np.float32)

    te_emb_folds = np.zeros((n_inner, n_te, M, cfg.d_model), dtype=np.float32)
    te_sub_folds = np.zeros((n_inner, n_te, M, K, num_classes), dtype=np.float32)
    in_emb_folds = np.zeros((n_inner, n_in, M, cfg.d_model), dtype=np.float32) if n_in > 0 else None
    in_sub_folds = np.zeros((n_inner, n_in, M, K, num_classes), dtype=np.float32) if n_in > 0 else None

    fold_masks = [np.zeros((K, d), dtype=np.float32) for d in input_sizes]
    saved_stage1: list[dict] = []

    cache_keys = None
    if stage1_cache_path is not None or save_stage1_cache is not None:
        cache_keys = _branch_cache_keys(cfg, ablation, sp, labels, modality_names,
                                        (raw_matrices, shape_matrices, qual_matrices), avail_all,
                                        (ind_raw, ind_shape, ind_qual), ind_avail)
    if stage1_cache_path is not None and stage1_cache_path.exists():
        npz = np.load(stage1_cache_path)
        idx_m = stage1_modality_indices if stage1_modality_indices is not None else list(range(M))
        if "branch_keys" in npz:
            if npz["branch_keys"][idx_m].tolist() != cache_keys:
                npz.close()
                raise ValueError("Stage 1 cache does not match training config, split or inputs")
        elif cfg.rank_blend or cfg.stop_fraction or cfg.class_evidence != "scalar" or cfg.calibrate_missing:
            npz.close()
            raise ValueError("Legacy Stage 1 cache has no provenance. Use a new output directory.")
        oof_emb = npz["oof_emb"][:, idx_m, :].astype(np.float32)
        oof_sub = npz["oof_sub"][:, idx_m, :, :].astype(np.float32)
        te_emb_ens = torch.from_numpy(npz["te_emb_ens"][:, idx_m, :].astype(np.float32)).to(device)
        te_sub_ens = torch.from_numpy(npz["te_sub_ens"][:, idx_m, :, :].astype(np.float32)).to(device)
        if n_in > 0 and "in_emb_ens" in npz:
            in_emb_ens = torch.from_numpy(npz["in_emb_ens"][:, idx_m, :].astype(np.float32)).to(device)
            in_sub_ens = torch.from_numpy(npz["in_sub_ens"][:, idx_m, :, :].astype(np.float32)).to(device)
        else:
            in_emb_ens, in_sub_ens = None, None
        aux_temps = [float(npz["aux_temps"][i]) for i in idx_m]
        reliabilities = [float(npz["reliabilities"][i]) for i in idx_m]
        npz.close()
        eval_rel_idx = np.arange(n_tv) if ablation.use_nested_oof else inner_splits[0][1]
    else:
        # STAGE 1: Asynchronous Nested Inner-CV DualGeometryEvidenceEncoders
        for fi, (itr_rel, iva_rel) in enumerate(inner_splits):
            itr = tv_idx[itr_rel]
            iva = tv_idx[iva_rel]
            if cfg.stop_fraction:
                itr, stop = _fit_stop_split(itr, labels, cfg.stop_fraction, seed + fi)
            else:
                stop = iva

            sc_col = CleanModalityScaler(clip_value=cfg.clip_value, soft_clip=cfg.soft_clip)
            sc_shp = CleanModalityScaler(clip_value=cfg.clip_value, soft_clip=cfg.soft_clip)
            sc_qul = CleanModalityScaler(clip_value=6.0, soft_clip=True)

            xc_tr, xc_va, xc_te, xc_in = sc_col.fit_transform_splits(raw_matrices, itr, iva, te_idx, ind_raw, avail_all, ind_avail)
            xs_tr, xs_va, xs_te, xs_in = sc_shp.fit_transform_splits(shape_matrices, itr, iva, te_idx, ind_shape, avail_all, ind_avail)
            xq_tr, xq_va, xq_te, xq_in = sc_qul.fit_transform_splits(qual_matrices, itr, iva, te_idx, ind_qual, avail_all, ind_avail)

            xc_stop, xs_stop, xq_stop = xc_va, xs_va, xq_va
            if cfg.stop_fraction:
                xc_stop = sc_col.transform([x[stop] for x in raw_matrices], avail_all[stop])
                xs_stop = sc_shp.transform([x[stop] for x in shape_matrices], avail_all[stop])
                xq_stop = sc_qul.transform([x[stop] for x in qual_matrices], avail_all[stop])
            y_tr_g = torch.from_numpy(labels[itr]).to(device=device, dtype=torch.long)
            y_va_g = torch.from_numpy(labels[stop]).to(device=device, dtype=torch.long)
            av_tr_g = torch.from_numpy(avail_all[itr]).to(device=device, dtype=torch.bool)
            av_va_g = torch.from_numpy(avail_all[stop]).to(device=device, dtype=torch.bool)

            cw = compute_class_weights(labels[itr], num_classes, device) if (cfg.use_class_weights and num_classes > 2) else None
            ladj = _compute_logit_prior_adjustment(labels[itr], num_classes, cfg.logit_adj_tau, device)

            inner_branches = []
            for m in range(M):
                seed_everything(seed + 101 * fi + 31 * (m + 1))
                br = DualGeometryEvidenceEncoder(
                    input_size=input_sizes[m],
                    output_size=num_classes,
                    modality_name=modality_names[m],
                    quality_dim=qual_matrices[m].shape[1],
                    d_model=cfg.d_model,
                    num_submodels=cfg.num_submodels,
                    num_layers=cfg.num_layers,
                    dropout=cfg.dropout,
                    feature_dropout=cfg.feature_dropout,
                    ablation=ablation,
                ).to(device)
                br = _train_single_branch(
                    br,
                    torch.from_numpy(xc_tr[m]).to(device),
                    torch.from_numpy(xs_tr[m]).to(device),
                    torch.from_numpy(xq_tr[m]).to(device),
                    y_tr_g,
                    av_tr_g[:, m],
                    torch.from_numpy(xc_stop[m]).to(device),
                    torch.from_numpy(xs_stop[m]).to(device),
                    torch.from_numpy(xq_stop[m]).to(device),
                    y_va_g,
                    av_va_g[:, m],
                    num_classes=num_classes,
                    seed=seed + 101 * fi + 31 * (m + 1),
                    device=device,
                    cfg=cfg,
                    class_weights=cw,
                    logit_adj=ladj,
                )
                with torch.no_grad():
                    ev, slv, _, _ = br(
                        torch.from_numpy(xc_va[m]).to(device),
                        torch.from_numpy(xs_va[m]).to(device),
                        torch.from_numpy(xq_va[m]).to(device),
                    )
                    if ladj is not None:
                        slv = slv + ladj.view(1, 1, -1)
                    oof_emb[iva_rel, m] = ev.cpu().numpy()
                    oof_sub[iva_rel, m] = slv.cpu().numpy()

                    if not ablation.use_nested_oof:
                        etr, sltr, _, _ = br(
                            torch.from_numpy(np.concatenate([xc_tr[m], xc_stop[m]]) if cfg.stop_fraction else xc_tr[m]).to(device),
                            torch.from_numpy(np.concatenate([xs_tr[m], xs_stop[m]]) if cfg.stop_fraction else xs_tr[m]).to(device),
                            torch.from_numpy(np.concatenate([xq_tr[m], xq_stop[m]]) if cfg.stop_fraction else xq_tr[m]).to(device),
                        )
                        if ladj is not None:
                            sltr = sltr + ladj.view(1, 1, -1)
                        order = itr_rel
                        if cfg.stop_fraction:
                            rel = {idx: j for j, idx in enumerate(tv_idx)}
                            order = [rel[idx] for idx in np.concatenate([itr, stop])]
                        oof_emb[order, m] = etr.cpu().numpy()
                        oof_sub[order, m] = sltr.cpu().numpy()

                    ete, slte, _, _ = br(
                        torch.from_numpy(xc_te[m]).to(device),
                        torch.from_numpy(xs_te[m]).to(device),
                        torch.from_numpy(xq_te[m]).to(device),
                    )
                    if ladj is not None:
                        slte = slte + ladj.view(1, 1, -1)
                    te_emb_folds[fi, :, m] = ete.cpu().numpy()
                    te_sub_folds[fi, :, m] = slte.cpu().numpy()

                    if n_in > 0 and xc_in is not None and xs_in is not None and xq_in is not None:
                        ein, slin, _, _ = br(
                            torch.from_numpy(xc_in[m]).to(device),
                            torch.from_numpy(xs_in[m]).to(device),
                            torch.from_numpy(xq_in[m]).to(device),
                        )
                        if ladj is not None:
                            slin = slin + ladj.view(1, 1, -1)
                        assert in_emb_folds is not None and in_sub_folds is not None
                        in_emb_folds[fi, :, m] = ein.cpu().numpy()
                        in_sub_folds[fi, :, m] = slin.cpu().numpy()

                    fold_masks[m] += br.sparse_gates()[0].detach().cpu().numpy() / float(n_inner)
                inner_branches.append(br)
            saved_stage1.append(
                {
                    "branches": inner_branches,
                    "sc_col": sc_col,
                    "sc_shp": sc_shp,
                    "sc_qul": sc_qul,
                    "logit_adj": ladj.detach().cpu().numpy() if ladj is not None else None,
                }
            )

        # Full-OOF MAP Temperature & McFadden Reliability
        eval_rel_idx = np.arange(n_tv) if ablation.use_nested_oof else inner_splits[0][1]
        aux_temps, reliabilities = [], []
        for m in range(M):
            ok_m = eval_rel_idx[av_tv[eval_rel_idx, m]]
            if len(ok_m) < 5:
                ok_m = eval_rel_idx
            mean_l = oof_sub[ok_m, m].mean(axis=1)
            tm, cal_ce = fit_temperature_logits(
                mean_l, y_tv[ok_m], prior_strength=cfg.temp_prior_strength, t_min=0.5, t_max=5.0
            )
            null_ce = _null_prior_cross_entropy(y_tv[ok_m], y_tv[ok_m], num_classes)
            rel_m = max(0.0, 1.0 - cal_ce / max(null_ce, 1e-6))
            aux_temps.append(float(tm))
            reliabilities.append(float(rel_m))

        te_emb_np = te_emb_folds.mean(axis=0)
        te_sub_np = np.transpose(te_sub_folds, (1, 2, 0, 3, 4)).reshape(n_te, M, n_inner * K, num_classes)
        te_emb_ens = torch.from_numpy(te_emb_np).to(device)
        te_sub_ens = torch.from_numpy(te_sub_np).to(device)
        if n_in > 0 and in_emb_folds is not None and in_sub_folds is not None:
            in_emb_np = in_emb_folds.mean(axis=0)
            in_sub_np = np.transpose(in_sub_folds, (1, 2, 0, 3, 4)).reshape(n_in, M, n_inner * K, num_classes)
            in_emb_ens = torch.from_numpy(in_emb_np).to(device)
            in_sub_ens = torch.from_numpy(in_sub_np).to(device)
        else:
            in_emb_np = in_sub_np = None
            in_emb_ens, in_sub_ens = None, None

        if save_stage1_cache is not None:
            save_stage1_cache.parent.mkdir(parents=True, exist_ok=True)
            save_kw = {
                "branch_keys": np.asarray(cache_keys),
                "oof_emb": oof_emb,
                "oof_sub": oof_sub,
                "te_emb_ens": te_emb_np,
                "te_sub_ens": te_sub_np,
                "aux_temps": np.asarray(aux_temps, dtype=np.float32),
                "reliabilities": np.asarray(reliabilities, dtype=np.float32),
            }
            if in_emb_np is not None and in_sub_np is not None:
                save_kw["in_emb_ens"] = in_emb_np
                save_kw["in_sub_ens"] = in_sub_np
            np.savez_compressed(save_stage1_cache, **save_kw)

    if M == 1:
        t0 = max(aux_temps[0], 0.25)
        te_logits = te_sub_ens[:, 0].mean(dim=1) / t0
        p_te = torch.softmax(te_logits, dim=-1).cpu().numpy()
        av_one_te = torch.ones((n_te, 1), dtype=torch.bool, device=device)
        rel_one = torch.tensor([1.0], device=device)
        u_te = EvidentialConflictSynergyFusion.three_way_uncertainty(te_sub_ens / t0, av_one_te, rel_one, num_classes)
        alea_te = u_te["alea_unc"].squeeze(-1).cpu().numpy()
        epi_te = u_te["epi_unc"].squeeze(-1).cpu().numpy()
        tot_te = u_te["total_unc"].squeeze(-1).cpu().numpy()
        w_te = np.ones((n_te, 1), dtype=np.float32)
        p_in = w_in = alea_in = epi_in = conf_in = tot_in = pair_in = None
        if in_sub_ens is not None:
            p_in = torch.softmax(in_sub_ens[:, 0].mean(dim=1) / t0, dim=-1).cpu().numpy()
            av_one_in = torch.ones((n_in, 1), dtype=torch.bool, device=device)
            u_in = EvidentialConflictSynergyFusion.three_way_uncertainty(in_sub_ens / t0, av_one_in, rel_one, num_classes)
            alea_in = u_in["alea_unc"].squeeze(-1).cpu().numpy()
            epi_in = u_in["epi_unc"].squeeze(-1).cpu().numpy()
            w_in = np.ones((n_in, 1), dtype=np.float32)
            conf_in = np.zeros(n_in, dtype=np.float32)
            tot_in = u_in["total_unc"].squeeze(-1).cpu().numpy()
            pair_in = np.ones((n_in, 1), dtype=np.float32)
        return {
            "p_test": p_te,
            "w_test": w_te,
            "alea_test": alea_te,
            "epi_test": epi_te,
            "conf_test": np.zeros(n_te, dtype=np.float32),
            "tot_test": tot_te,
            "pair_test": np.ones((n_te, 1), dtype=np.float32),
            "p_ind": p_in,
            "w_ind": w_in,
            "alea_ind": alea_in,
            "epi_ind": epi_in,
            "conf_ind": conf_in,
            "tot_ind": tot_in,
            "pair_ind": pair_in,
            "reliabilities": reliabilities,
            "temperatures": aux_temps,
            "final_temp": t0,
            "masks": fold_masks,
            "stage1": saved_stage1,
            "stage2": [],
        }

    # STAGE 2: Cross-Fitted EvidentialConflictSynergyFusion Heads
    oof_emb_g = torch.from_numpy(oof_emb).to(device)
    oof_sub_g = torch.from_numpy(oof_sub).to(device)
    av_tv_g = torch.from_numpy(av_tv).to(device=device, dtype=torch.bool)
    av_te_g = torch.from_numpy(av_te).to(device=device, dtype=torch.bool)
    av_in_g = torch.from_numpy(ind_avail).to(device=device, dtype=torch.bool) if ind_avail is not None else None
    y_tv_g = torch.from_numpy(y_tv).to(device=device, dtype=torch.long)

    s2_oof_logits = np.zeros((n_tv, num_classes), dtype=np.float32)
    calibration_rows = []
    te_logits_l, te_w_l, te_alea_l, te_epi_l, te_conf_l, te_tot_l, te_pair_l = [], [], [], [], [], [], []
    in_logits_l, in_w_l, in_alea_l, in_epi_l, in_conf_l, in_tot_l, in_pair_l = [], [], [], [], [], [], []
    saved_stage2: list[EvidentialConflictSynergyFusion] = []

    counts_tv = np.bincount(y_tv, minlength=num_classes).astype(np.float64)
    log_prior_tv = np.log(np.maximum(counts_tv / max(counts_tv.sum(), 1.0), 1e-6))

    for fi, (itr_rel, iva_rel) in enumerate(inner_splits):
        seed_everything(seed + 503 * fi + 19)
        fusion = EvidentialConflictSynergyFusion(
            num_modalities=M,
            output_size=num_classes,
            d_model=cfg.d_model,
            num_experts=cfg.num_experts,
            num_heads=cfg.num_heads,
            dropout=cfg.fusion_dropout,
            modality_dropout=cfg.modality_dropout,
            drop2_prob=cfg.drop2_prob,
            ablation=ablation,
            **cfg.fusion_options(),
        ).to(device)
        fusion.aux_temperatures.copy_(torch.tensor(aux_temps, dtype=torch.float32, device=device))
        fusion.val_reliability.copy_(torch.tensor(reliabilities, dtype=torch.float32, device=device))
        fusion.log_prior.copy_(torch.tensor(log_prior_tv, dtype=torch.float32, device=device))
        if ablation.use_bayes_llr:
            _init_additive_gains_from_reliability(fusion, reliabilities)

        stop_rel = iva_rel
        if cfg.stop_fraction:
            itr_rel, stop_rel = _fit_stop_split(itr_rel, y_tv, cfg.stop_fraction, seed + 503 * fi + 19)
        cw2 = compute_class_weights(y_tv[itr_rel], num_classes, device) if (cfg.use_class_weights and num_classes > 2) else None
        fusion = _train_single_fusion_head(
            fusion,
            oof_emb_g[itr_rel],
            oof_sub_g[itr_rel],
            av_tv_g[itr_rel],
            y_tv_g[itr_rel],
            oof_emb_g[stop_rel],
            oof_sub_g[stop_rel],
            av_tv_g[stop_rel],
            y_tv_g[stop_rel],
            seed=seed + 503 * fi + 19,
            device=device,
            cfg=cfg,
            class_weights=cw2,
        )
        with torch.no_grad():
            s2_oof_logits[iva_rel] = fusion(oof_emb_g[iva_rel], oof_sub_g[iva_rel], av_tv_g[iva_rel])["logits"].cpu().numpy()
            if cfg.calibrate_missing:
                calibration_rows.extend(_missing_calibration_rows(
                    fusion, oof_emb_g[iva_rel], oof_sub_g[iva_rel], av_tv_g[iva_rel],
                    y_tv_g[iva_rel], seed + fi + 3011))
            te_out = fusion(te_emb_ens, te_sub_ens, av_te_g)
            te_logits_l.append(te_out["logits"].cpu().numpy())
            te_w_l.append(te_out["modality_weights"].cpu().numpy())
            te_alea_l.append(te_out["aleatoric_uncertainty"].cpu().numpy())
            te_epi_l.append(te_out["epistemic_uncertainty"].cpu().numpy())
            te_conf_l.append(te_out["inter_modal_conflict"].cpu().numpy())
            te_tot_l.append(te_out["total_uncertainty"].cpu().numpy())
            te_pair_l.append(te_out["pair_synergy_weights"].cpu().numpy())

            if in_emb_ens is not None and in_sub_ens is not None:
                in_out = fusion(in_emb_ens, in_sub_ens, av_in_g)
                in_logits_l.append(in_out["logits"].cpu().numpy())
                in_w_l.append(in_out["modality_weights"].cpu().numpy())
                in_alea_l.append(in_out["aleatoric_uncertainty"].cpu().numpy())
                in_epi_l.append(in_out["epistemic_uncertainty"].cpu().numpy())
                in_conf_l.append(in_out["inter_modal_conflict"].cpu().numpy())
                in_tot_l.append(in_out["total_uncertainty"].cpu().numpy())
                in_pair_l.append(in_out["pair_synergy_weights"].cpu().numpy())
        saved_stage2.append(fusion)

    final_temp, _ = fit_temperature_logits(
        s2_oof_logits[eval_rel_idx], y_tv[eval_rel_idx], prior_strength=cfg.temp_prior_strength, t_min=0.5, t_max=5.0
    )
    for f_head in saved_stage2:
        f_head.temperature.fill_(final_temp)

    if cfg.calibrate_missing:
        for enabled, count in sorted({(v[0], v[1]) for v in calibration_rows}):
            pairs = [(z, y) for e, k, z, y in calibration_rows if (e, k) == (enabled, count)]
            z, y = (np.concatenate(col) for col in zip(*pairs))
            if len(y) < 10 or len(np.unique(y)) < 2:
                continue
            temp, _ = fit_temperature_logits(z, y, prior_strength=cfg.temp_prior_strength)
            for f_head in saved_stage2:
                f_head.missing_scale[enabled, count] = final_temp / temp
        # The outer predictions were collected before calibration. Match reloaded inference.
        scales = saved_stage2[0].missing_scale[int(ablation.use_evidential_imp)].cpu().numpy()
        for logits_list, observed in ((te_logits_l, av_te), (in_logits_l, ind_avail)):
            if logits_list:
                count = (~observed).sum(axis=1)
                factor = np.where(count <= 2, scales[count.clip(max=2)], 1.0)
                for logits in logits_list:
                    logits *= factor[:, None]

    rho = 1.0
    if cfg.select_completion and ablation.use_evidential_imp:
        rho = _select_completion(calibration_rows, saved_stage2[0].missing_scale.cpu().numpy(), final_temp)
    te_logits_mean = np.mean(te_logits_l, axis=0)
    p_te = torch.softmax(torch.from_numpy(te_logits_mean) / max(final_temp, 0.25), dim=-1).numpy()
    p_te = _mix_completion(p_te, saved_stage2, te_emb_ens, te_sub_ens, av_te_g, final_temp, rho)

    p_in = w_in = alea_in = epi_in = conf_in = tot_in = pair_in = None
    if in_logits_l:
        in_logits_mean = np.mean(in_logits_l, axis=0)
        p_in = torch.softmax(torch.from_numpy(in_logits_mean) / max(final_temp, 0.25), dim=-1).numpy()
        p_in = _mix_completion(p_in, saved_stage2, in_emb_ens, in_sub_ens, av_in_g, final_temp, rho)
        w_in = np.mean(in_w_l, axis=0)
        alea_in = np.mean(in_alea_l, axis=0)
        epi_in = np.mean(in_epi_l, axis=0)
        conf_in = np.mean(in_conf_l, axis=0)
        tot_in = np.mean(in_tot_l, axis=0)
        pair_in = np.mean(in_pair_l, axis=0)

    return {
        "p_test": p_te,
        "w_test": np.mean(te_w_l, axis=0),
        "completion_mix": rho,
        "alea_test": np.mean(te_alea_l, axis=0),
        "epi_test": np.mean(te_epi_l, axis=0),
        "conf_test": np.mean(te_conf_l, axis=0),
        "tot_test": np.mean(te_tot_l, axis=0),
        "pair_test": np.mean(te_pair_l, axis=0),
        "p_ind": p_in,
        "w_ind": w_in,
        "alea_ind": alea_in,
        "epi_ind": epi_in,
        "conf_ind": conf_in,
        "tot_ind": tot_in,
        "pair_ind": pair_in,
        "reliabilities": reliabilities,
        "temperatures": aux_temps,
        "final_temp": float(final_temp),
        "masks": fold_masks,
        "stage1": saved_stage1,
        "stage2": saved_stage2,
    }


def run_hagf_experiment(
    cohort: LoadedCohort,
    splits: list[dict],
    output_dir: Path,
    cfg: TrainConfigHAGF,
    variant: str = "full",
    device_str: str = "cuda:0",
    independent: LoadedCohort | None = None,
    max_repeats: int | None = None,
    save_checkpoints: bool = False,
    save_checkpoints_max_repeat: int = 3,
    save_masks: bool = False,
    stage1_cache_dir: Path | None = None,
    save_stage1_cache: bool = False,
    stage1_modality_indices: list[int] | None = None,
) -> dict:
    """Run complete leakage-free 5x10-fold CV (+ prespecified independent validation)."""
    ablation = ablation_for_variant(variant)
    if independent is not None:
        validate_matching_schema(cohort, independent)

    device = torch.device(device_str if torch.cuda.is_available() else "cpu")
    output_dir.mkdir(parents=True, exist_ok=True)

    raw_matrices = [cohort.features[m] for m in cohort.modality_names]
    feat_names = [cohort.feature_names[m] for m in cohort.modality_names]
    shape_matrices, qual_matrices = _prepare_modality_views(raw_matrices, cohort.modality_names, feat_names)
    avail_all = cohort.availability_matrix()

    if independent is not None:
        ind_raw = [independent.features[m] for m in independent.modality_names]
        ind_shape, ind_qual = _prepare_modality_views(ind_raw, independent.modality_names, feat_names)
        ind_avail = independent.availability_matrix()
    else:
        ind_raw, ind_shape, ind_qual, ind_avail = None, None, None, None

    num_classes = cohort.num_classes
    is_binary = num_classes == 2
    selected_splits = [sp for sp in splits if (max_repeats is None or sp["repeat"] <= max_repeats)]
    repeats_present = sorted({sp["repeat"] for sp in selected_splits})
    M = len(cohort.modality_names)
    pair_names = [
        f"{cohort.modality_names[i]}x{cohort.modality_names[j]}"
        for i in range(M)
        for j in range(i + 1, M)
    ]

    all_oof_frames, all_weight_frames, all_unc_frames, fold_logs = [], [], [], []
    ind_probs_by_rep: dict[int, list[np.ndarray]] = {r: [] for r in repeats_present}
    ind_w_by_rep: dict[int, list[np.ndarray]] = {r: [] for r in repeats_present}
    ind_alea_by_rep: dict[int, list[np.ndarray]] = {r: [] for r in repeats_present}
    ind_epi_by_rep: dict[int, list[np.ndarray]] = {r: [] for r in repeats_present}
    ind_conf_by_rep: dict[int, list[np.ndarray]] = {r: [] for r in repeats_present}
    ind_tot_by_rep: dict[int, list[np.ndarray]] = {r: [] for r in repeats_present}
    ind_pair_by_rep: dict[int, list[np.ndarray]] = {r: [] for r in repeats_present}
    t0_all = time.perf_counter()

    for sp in selected_splits:
        rep, fold = sp["repeat"], sp["fold"]
        te_idx = sp["test_idx"]
        t0 = time.perf_counter()
        s1_load = (stage1_cache_dir / f"repeat_{rep}" / f"fold_{fold}" / "oof_stage1.npz") if stage1_cache_dir is not None else None
        s1_save = (output_dir / f"repeat_{rep}" / f"fold_{fold}" / "oof_stage1.npz") if save_stage1_cache else None
        res = fit_predict_outer_fold_hagf(
            raw_matrices=raw_matrices,
            shape_matrices=shape_matrices,
            qual_matrices=qual_matrices,
            avail_all=avail_all,
            labels=cohort.labels,
            modality_names=cohort.modality_names,
            input_sizes=cohort.input_sizes,
            num_classes=num_classes,
            sp=sp,
            cfg=cfg,
            ablation=ablation,
            device=device,
            ind_raw=ind_raw,
            ind_shape=ind_shape,
            ind_qual=ind_qual,
            ind_avail=ind_avail,
            stage1_cache_path=s1_load,
            save_stage1_cache=s1_save,
            stage1_modality_indices=stage1_modality_indices,
        )
        fold_time = time.perf_counter() - t0
        y_te = cohort.labels[te_idx]
        p_te, w_te = res["p_test"], res["w_test"]
        alea_te, epi_te, conf_te, tot_te, pair_te = res["alea_test"], res["epi_test"], res["conf_test"], res["tot_test"], res["pair_test"]

        all_oof_frames.append(
            pd.DataFrame(
                {
                    "repeat": rep,
                    "fold": fold,
                    "ID": cohort.ids[te_idx],
                    "Label": y_te,
                    **{f"Prob_{c}": p_te[:, c] for c in range(num_classes)},
                }
            )
        )
        all_weight_frames.append(
            pd.DataFrame(
                {
                    "repeat": rep,
                    "fold": fold,
                    "ID": cohort.ids[te_idx],
                    "Label": y_te,
                    **{f"Gate_{m}": w_te[:, i] for i, m in enumerate(cohort.modality_names)},
                    **({f"Pair_{pn}": pair_te[:, i] for i, pn in enumerate(pair_names)} if pair_names and pair_te.shape[1] == len(pair_names) else {}),
                }
            )
        )
        all_unc_frames.append(
            pd.DataFrame(
                {
                    "repeat": rep,
                    "fold": fold,
                    "ID": cohort.ids[te_idx],
                    "Label": y_te,
                    "Aleatoric_Uncertainty": alea_te,
                    **{f"Epi_{m}": epi_te[:, i] for i, m in enumerate(cohort.modality_names)},
                    "InterModal_Conflict": conf_te,
                    "Total_Uncertainty": tot_te,
                }
            )
        )
        rec = {"repeat": rep, "fold": fold, "final_temp": res["final_temp"], "runtime_sec": fold_time}
        if cfg.select_completion and "completion_mix" in res:
            rec["completion_mix"] = res["completion_mix"]
        if cfg.rank_blend and res["stage1"] and ablation.use_async_mup:
            for i, name in enumerate(cohort.modality_names):
                widths = [s["branches"][i].width_stats for s in res["stage1"]]
                rec[f"effective_{name}"], rec[f"optimizer_width_{name}"] = np.mean(widths, axis=0)
        if cfg.calibrate_missing and res["stage2"]:
            for e, mode in enumerate(("mask", "completion")):
                for k in (1, 2):
                    rec[f"T_{mode}_{k}"] = res["final_temp"] / float(res["stage2"][0].missing_scale[e, k])
        for m, rv in zip(cohort.modality_names, res["reliabilities"]):
            rec[f"rel_{m}"] = round(rv, 4)
        if is_binary:
            rec["fold_auc"] = binary_metrics(y_te, p_te)["auc"]
        else:
            mc = multiclass_metrics(y_te, p_te)
            rec["fold_top1"] = mc["top1_accuracy"]
            rec["fold_top2"] = mc["top2_accuracy"]
        fold_logs.append(rec)

        if res["p_ind"] is not None:
            ind_probs_by_rep[rep].append(res["p_ind"])
            ind_w_by_rep[rep].append(res["w_ind"])
            ind_alea_by_rep[rep].append(res["alea_ind"])
            ind_epi_by_rep[rep].append(res["epi_ind"])
            ind_conf_by_rep[rep].append(res["conf_ind"])
            ind_tot_by_rep[rep].append(res["tot_ind"])
            ind_pair_by_rep[rep].append(res["pair_ind"])

        if (save_masks or save_checkpoints) and res["stage1"]:
            fold_dir = output_dir / f"repeat_{rep}" / f"fold_{fold}"
            fold_dir.mkdir(parents=True, exist_ok=True)
            if save_masks:
                np.savez_compressed(
                    fold_dir / "first_layer_masks.npz",
                    **{f"mask_{m}": w for m, w in zip(cohort.modality_names, res["masks"])},
                )
            if save_checkpoints and rep <= save_checkpoints_max_repeat:
                torch.save(
                    {
                        "stage1": [
                            {
                                "branches": [b.state_dict() for b in item["branches"]],
                                "sc_col": [asdict(s) for s in item["sc_col"].states],
                                "sc_shp": [asdict(s) for s in item["sc_shp"].states],
                                "sc_qul": [asdict(s) for s in item["sc_qul"].states],
                                "logit_adj": item.get("logit_adj"),
                            }
                            for item in res["stage1"]
                        ],
                        "stage2": [f.state_dict() for f in res["stage2"]],
                        "reliabilities": res["reliabilities"],
                        "temperatures": res["temperatures"],
                        "final_temp": res["final_temp"],
                        "completion_mix": res.get("completion_mix", 1.0),
                        "modalities": cohort.modality_names,
                        "input_sizes": cohort.input_sizes,
                        "num_classes": num_classes,
                        "config": asdict(cfg),
                        "variant": variant,
                    },
                    fold_dir / "checkpoint.pt",
                )

    total_time = time.perf_counter() - t0_all
    oof_all = pd.concat(all_oof_frames, ignore_index=True)
    oof_all.to_csv(output_dir / "oof_predictions.csv", index=False)
    pd.concat(all_weight_frames, ignore_index=True).to_csv(output_dir / "oof_modality_gates.csv", index=False)
    pd.concat(all_unc_frames, ignore_index=True).to_csv(output_dir / "oof_epistemic_uncertainty.csv", index=False)
    pd.DataFrame(fold_logs).to_csv(output_dir / "fold_logs.csv", index=False)

    prob_cols = [f"Prob_{c}" for c in range(num_classes)]
    rep_rows = []
    for rep in repeats_present:
        sub = oof_all[oof_all["repeat"] == rep]
        m = (
            binary_metrics(sub["Label"].to_numpy(int), sub[prob_cols].to_numpy(float))
            if is_binary
            else multiclass_metrics(sub["Label"].to_numpy(int), sub[prob_cols].to_numpy(float))
        )
        rep_rows.append({"repeat": rep, **m})
    rep_df = pd.DataFrame(rep_rows)
    rep_df.to_csv(output_dir / "cv_repeat_metrics.csv", index=False)

    samp_avg = oof_all.groupby("ID", sort=False).agg({"Label": "first", **{c: "mean" for c in prob_cols}}).reset_index()
    samp_avg.to_csv(output_dir / "cv_sample_averaged_predictions.csv", index=False)

    cv_pooled = (
        binary_metrics(oof_all["Label"].to_numpy(int), oof_all[prob_cols].to_numpy(float))
        if is_binary
        else multiclass_metrics(oof_all["Label"].to_numpy(int), oof_all[prob_cols].to_numpy(float))
    )
    cv_samp = (
        binary_metrics(samp_avg["Label"].to_numpy(int), samp_avg[prob_cols].to_numpy(float))
        if is_binary
        else multiclass_metrics(samp_avg["Label"].to_numpy(int), samp_avg[prob_cols].to_numpy(float))
    )
    primary_key = "auc" if is_binary else "macro_top1_accuracy"
    rep_vals = rep_df[primary_key].to_numpy(float)

    cv_summary = {
        "repeat_primary_mean": float(np.mean(rep_vals)),
        "repeat_primary_sd": float(np.std(rep_vals, ddof=1)) if len(rep_vals) > 1 else 0.0,
        "repeat_means": {k: float(rep_df[k].mean()) for k in rep_df.columns if k != "repeat"},
        "repeat_sds": {k: (float(rep_df[k].std(ddof=1)) if len(rep_vals) > 1 else 0.0) for k in rep_df.columns if k != "repeat"},
        "pooled_metrics": cv_pooled,
        "sample_averaged_metrics": cv_samp,
    }
    if is_binary:
        lo, hi = stratified_bootstrap_ci(
            samp_avg["Label"].to_numpy(int),
            samp_avg["Prob_1"].to_numpy(float),
            lambda y, s: binary_metrics(y, s)["auc"],
            iterations=2000,
        )
        cv_summary["sample_averaged_auc_95ci"] = [lo, hi]

    ind_summary = None
    if independent is not None:
        ind_rep_rows, rep_probs, rep_ws, rep_aleas, rep_epis, rep_confs, rep_tots, rep_pairs = [], [], [], [], [], [], [], []
        for rep in repeats_present:
            p_r = np.mean(ind_probs_by_rep[rep], axis=0)
            rep_probs.append(p_r)
            rep_ws.append(np.mean(ind_w_by_rep[rep], axis=0))
            rep_aleas.append(np.mean(ind_alea_by_rep[rep], axis=0))
            rep_epis.append(np.mean(ind_epi_by_rep[rep], axis=0))
            rep_confs.append(np.mean(ind_conf_by_rep[rep], axis=0))
            rep_tots.append(np.mean(ind_tot_by_rep[rep], axis=0))
            rep_pairs.append(np.mean(ind_pair_by_rep[rep], axis=0))
            m_r = (
                binary_metrics(independent.labels, p_r)
                if is_binary
                else multiclass_metrics(independent.labels, p_r)
            )
            ind_rep_rows.append({"repeat": rep, **m_r})
        ind_rep_df = pd.DataFrame(ind_rep_rows)
        ind_rep_df.to_csv(output_dir / "independent_repeat_metrics.csv", index=False)

        p_ens = np.mean(rep_probs, axis=0)
        w_ens = np.mean(rep_ws, axis=0)
        a_ens = np.mean(rep_aleas, axis=0)
        e_ens = np.mean(rep_epis, axis=0)
        c_ens = np.mean(rep_confs, axis=0)
        t_ens = np.mean(rep_tots, axis=0)
        pr_ens = np.mean(rep_pairs, axis=0)
        pd.DataFrame(
            {"ID": independent.ids, "Label": independent.labels, **{f"Prob_{c}": p_ens[:, c] for c in range(num_classes)}}
        ).to_csv(output_dir / "independent_ensemble_predictions.csv", index=False)
        pd.DataFrame(
            {
                "ID": independent.ids,
                "Label": independent.labels,
                **{f"Gate_{m}": w_ens[:, i] for i, m in enumerate(cohort.modality_names)},
                "Aleatoric_Uncertainty": a_ens,
                **{f"Epi_{m}": e_ens[:, i] for i, m in enumerate(cohort.modality_names)},
                "InterModal_Conflict": c_ens,
                "Total_Uncertainty": t_ens,
                **({f"Pair_{pn}": pr_ens[:, i] for i, pn in enumerate(pair_names)} if pair_names and pr_ens.shape[1] == len(pair_names) else {}),
            }
        ).to_csv(output_dir / "independent_modality_gates.csv", index=False)

        ind_all_m = (
            binary_metrics(independent.labels, p_ens)
            if is_binary
            else multiclass_metrics(independent.labels, p_ens)
        )
        ind_vals = ind_rep_df[primary_key].to_numpy(float)
        ind_summary = {
            "repeat_ensemble_primary_mean": float(np.mean(ind_vals)),
            "repeat_ensemble_primary_sd": float(np.std(ind_vals, ddof=1)) if len(ind_vals) > 1 else 0.0,
            "repeat_means": {k: float(ind_rep_df[k].mean()) for k in ind_rep_df.columns if k != "repeat"},
            "repeat_sds": {k: (float(ind_rep_df[k].std(ddof=1)) if len(ind_vals) > 1 else 0.0) for k in ind_rep_df.columns if k != "repeat"},
            "all_ensemble_metrics": ind_all_m,
        }
        if is_binary:
            lo, hi = stratified_bootstrap_ci(
                independent.labels, p_ens[:, 1], lambda y, s: binary_metrics(y, s)["auc"], iterations=2000
            )
            ind_summary["all_ensemble_auc_95ci"] = [lo, hi]

    summary = {
        "cohort": cohort.cohort,
        "task": cohort.task,
        "variant": variant,
        "modalities": cohort.modality_names,
        "input_sizes": cohort.input_sizes,
        "sample_count": int(len(cohort.ids)),
        "independent_sample_count": int(len(independent.ids)) if independent is not None else 0,
        "repeats_run": len(repeats_present),
        "total_runtime_sec": float(total_time),
        "config": asdict(cfg),
        "ablation": asdict(ablation),
        "cv": cv_summary,
        "independent": ind_summary,
    }
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def load_checkpoint_bundle_hagf(ckpt_path: Path, device: torch.device) -> dict:
    """Load a saved nested outer-fold HAGF checkpoint into eval-mode PyTorch modules."""
    ck = torch.load(ckpt_path, map_location=device, weights_only=False)
    cfg = TrainConfigHAGF(**ck["config"])
    ablation = ablation_for_variant(ck["variant"])
    modalities: list[str] = list(ck["modalities"])
    input_sizes: list[int] = [int(d) for d in ck["input_sizes"]]
    num_classes = int(ck.get("num_classes", ck["stage2"][0]["class_bias"].shape[0] if ck["stage2"] else 2))

    stage1_loaded = []
    for item in ck["stage1"]:
        branches = []
        for m, st in enumerate(item["branches"]):
            br = DualGeometryEvidenceEncoder(
                input_size=input_sizes[m],
                output_size=num_classes,
                modality_name=modalities[m],
                quality_dim=len(item["sc_qul"][m]["mean"]),
                d_model=cfg.d_model,
                num_submodels=cfg.num_submodels,
                num_layers=cfg.num_layers,
                dropout=cfg.dropout,
                feature_dropout=cfg.feature_dropout,
                ablation=ablation,
            ).to(device)
            br.load_state_dict(st)
            br.eval()
            branches.append(br)
        sc_col = CleanModalityScaler(cfg.clip_value, cfg.soft_clip)
        sc_col.states = [ModalityScalerState(**s) for s in item["sc_col"]]
        sc_shp = CleanModalityScaler(cfg.clip_value, cfg.soft_clip)
        sc_shp.states = [ModalityScalerState(**s) for s in item["sc_shp"]]
        sc_qul = CleanModalityScaler(6.0, True)
        sc_qul.states = [ModalityScalerState(**s) for s in item["sc_qul"]]
        ladj_np = item.get("logit_adj")
        ladj = torch.tensor(ladj_np, dtype=torch.float32, device=device) if ladj_np is not None else None
        stage1_loaded.append({"branches": branches, "sc_col": sc_col, "sc_shp": sc_shp, "sc_qul": sc_qul, "logit_adj": ladj})

    stage2_loaded = []
    for st in ck["stage2"]:
        fh = EvidentialConflictSynergyFusion(
            num_modalities=len(modalities),
            output_size=num_classes,
            d_model=cfg.d_model,
            num_experts=cfg.num_experts,
            num_heads=cfg.num_heads,
            dropout=cfg.fusion_dropout,
            modality_dropout=cfg.modality_dropout,
            drop2_prob=cfg.drop2_prob,
            ablation=ablation,
            **cfg.fusion_options(),
        ).to(device)
        fh.load_state_dict(st)
        fh.eval()
        stage2_loaded.append(fh)

    return {
        "stage1": stage1_loaded,
        "stage2": stage2_loaded,
        "modalities": modalities,
        "input_sizes": input_sizes,
        "num_classes": num_classes,
        "final_temp": float(ck["final_temp"]),
        "completion_mix": float(ck.get("completion_mix", 1.0)),
        "aux_temps": [float(t) for t in ck["temperatures"]],
        "reliabilities": [float(r) for r in ck["reliabilities"]],
        "config": cfg,
        "ablation": ablation,
    }


def predict_bundle_hagf(
    bundle: dict,
    raw_matrices: list[np.ndarray],
    shape_matrices: list[np.ndarray],
    qual_matrices: list[np.ndarray],
    device: torch.device,
    sample_avail: np.ndarray | None = None,
    pattern_avail: list[bool] | None = None,
    zero_fill: bool = False,
    disable_imputation: bool = False,
    unsupervised_recenter: bool = False,
    apply_missing_calibration: bool = True,
    completion_mix: float | None = None,
) -> dict[str, np.ndarray]:
    """Zero-retraining inference from a loaded HAGF checkpoint bundle.

    Supports arbitrary modality occlusion patterns, Evidential-LLR Completion vs Mask-Only
    vs Naive Zero-Fill, and unsupervised target-domain recentering for cross-chemistry transfer.
    """
    M = len(bundle["modalities"])
    n = raw_matrices[0].shape[0]
    C = bundle["num_classes"]
    n_inner = len(bundle["stage1"])
    K = bundle["config"].num_submodels if bundle["ablation"].use_tabm_ensemble else 1

    eff_avail = np.ones((n, M), dtype=bool) if sample_avail is None else sample_avail.astype(bool).copy()
    pat_bool = [True] * M if pattern_avail is None else [bool(b) for b in pattern_avail]
    if len(pat_bool) != M or eff_avail.shape != (n, M):
        raise ValueError("Availability must match the checkpoint modalities and sample count")
    for m in range(M):
        if not pat_bool[m]:
            eff_avail[:, m] = False
    if bundle["config"].isolate_masked and not eff_avail.any(axis=1).all():
        raise ValueError("At least one observed modality is required per sample")
    rho = bundle.get("completion_mix", 1.0) if completion_mix is None else completion_mix
    if not 0.0 <= rho <= 1.0:
        raise ValueError("completion_mix must be in [0,1]")
    if disable_imputation or not apply_missing_calibration or zero_fill:
        rho = 1.0

    if unsupervised_recenter:
        sc_c_u = CleanModalityScaler(bundle["config"].clip_value, bundle["config"].soft_clip).fit(raw_matrices, eff_avail)
        sc_s_u = CleanModalityScaler(bundle["config"].clip_value, bundle["config"].soft_clip).fit(shape_matrices, eff_avail)
        sc_q_u = CleanModalityScaler(6.0, True).fit(qual_matrices, eff_avail)
        xc_u = sc_c_u.transform(raw_matrices, eff_avail)
        xs_u = sc_s_u.transform(shape_matrices, eff_avail)
        xq_u = sc_q_u.transform(qual_matrices, eff_avail)
    else:
        xc_u, xs_u, xq_u = None, None, None

    emb_folds = np.zeros((n_inner, n, M, bundle["config"].d_model), dtype=np.float32)
    sub_folds = np.zeros((n_inner, n, M, K, C), dtype=np.float32)

    with torch.no_grad():
        for fi, item in enumerate(bundle["stage1"]):
            if unsupervised_recenter and xc_u is not None and xs_u is not None and xq_u is not None:
                xc, xs, xq = xc_u, xs_u, xq_u
            else:
                xc = item["sc_col"].transform(raw_matrices, eff_avail)
                xs = item["sc_shp"].transform(shape_matrices, eff_avail)
                xq = item["sc_qul"].transform(qual_matrices, eff_avail)
            ladj = item["logit_adj"]
            for m, br in enumerate(item["branches"]):
                if not pat_bool[m]:
                    c_in = torch.zeros((n, bundle["input_sizes"][m]), dtype=torch.float32, device=device)
                    s_in = torch.zeros_like(c_in)
                    q_in = torch.zeros((n, xq[m].shape[1]), dtype=torch.float32, device=device)
                else:
                    c_in = torch.from_numpy(xc[m]).to(device)
                    s_in = torch.from_numpy(xs[m]).to(device)
                    q_in = torch.from_numpy(xq[m]).to(device)
                em, sl, _, _ = br(c_in, s_in, q_in)
                if ladj is not None:
                    sl = sl + ladj.view(1, 1, -1)
                emb_folds[fi, :, m] = em.cpu().numpy()
                sub_folds[fi, :, m] = sl.cpu().numpy()

        emb_ens = torch.from_numpy(emb_folds.mean(axis=0)).to(device)
        sub_ens = torch.from_numpy(np.transpose(sub_folds, (1, 2, 0, 3, 4)).reshape(n, M, n_inner * K, C)).to(device)

        if M == 1 or not bundle["stage2"]:
            t0 = max(bundle["aux_temps"][0], 0.25)
            p = torch.softmax(sub_ens[:, 0].mean(dim=1) / t0, dim=-1).cpu().numpy()
            return {"probs": p, "weights": np.ones((n, 1), dtype=np.float32), "epistemic": np.zeros((n, 1), dtype=np.float32)}

        if zero_fill:
            av_mask = torch.ones((n, M), dtype=torch.bool, device=device)
        else:
            av_mask = torch.from_numpy(eff_avail).to(device=device, dtype=torch.bool)

        logits_l, w_l, epi_l, conf_l, tot_l, emb_l = [], [], [], [], [], []
        class_deltas = []
        for fh in bundle["stage2"]:
            orig_ab = fh.ablation
            if disable_imputation:
                fh.ablation = HAGFAblation(**{**asdict(orig_ab), "use_evidential_imp": False})
            try:
                out = fh(emb_ens, sub_ens, av_mask, apply_missing_calibration=apply_missing_calibration)
            finally:
                fh.ablation = orig_ab
            logits_l.append(out["logits"].cpu().numpy())
            if "class_evidence_delta" in out:
                class_deltas.append(out["class_evidence_delta"].cpu().numpy())
            w_l.append(out["modality_weights"].cpu().numpy())
            epi_l.append(out["epistemic_uncertainty"].cpu().numpy())
            conf_l.append(out["inter_modal_conflict"].cpu().numpy())
            tot_l.append(out["total_uncertainty"].cpu().numpy())
            emb_l.append(out["latent_embedding"].cpu().numpy())

        logits_mean = np.mean(logits_l, axis=0)
        p = torch.softmax(torch.from_numpy(logits_mean) / max(bundle["final_temp"], 0.25), dim=-1).numpy()
        if rho < 1 and not eff_avail.all() and bundle["ablation"].use_evidential_imp:
            p = _mix_completion(p, bundle["stage2"], emb_ens, sub_ens, av_mask, bundle["final_temp"], rho)
            idx = ~eff_avail.all(axis=1)
            # Equivalent logits for mixed rows. Diagnostics describe the completion branch.
            logits_mean[idx] = np.log(p[idx].clip(min=1e-38)) * bundle["final_temp"]
        return {
            "probs": p,
            "logits": logits_mean,
            **({"class_evidence_delta": np.mean(class_deltas, axis=0)} if class_deltas else {}),
            "weights": np.mean(w_l, axis=0),
            "epistemic": np.mean(epi_l, axis=0),
            "conflict": np.mean(conf_l, axis=0),
            "total_uncertainty": np.mean(tot_l, axis=0),
            "latent": np.mean(emb_l, axis=0),
        }
