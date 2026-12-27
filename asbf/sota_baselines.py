"""2021-2025 Frontier Multimodal SOTA Comparators on Identical Frozen 5x10 Splits.

Implements five high-impact deep multimodal / multi-omics comparators directly
relevant to HAGF v3:
1. TMC (Han et al., ICLR 2021 / IEEE TPAMI 2023): Trusted Multi-View Classification
   with Dirichlet evidence, Dempster-Shafer belief combination, and KL-annealed
   evidential loss.
2. QMF (Zhang et al., ICML 2023): Quality-Aware Multimodal Fusion with energy-based
   dynamic sample quality weighting and rank-calibrated confidence regularization.
3. MOGONET (Wang et al., Nature Communications 2021): Per-modality cosine-similarity
   patient-graph GCNs + View Correlation Discovery Network (VCDN), implemented in
   strictly leakage-free inductive form (held-out nodes connect only to training graph).
4. FlexMoE-Joint (Yun et al., NeurIPS 2024 Spotlight-inspired): Joint-clock
   multimodal Mixture-of-Experts Transformer without asynchronous muP or McFadden
   out-of-sample reliability calibration.
5. HAGF_v1 (APBC 2026 conference prototype): Joint-clock entmax15 grouped attention
   prototype quantifying the full evolutionary gain HAGF v1 -> v2 -> v3.
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

from .data import LoadedCohort, validate_matching_schema
from .metrics import binary_metrics, multiclass_metrics, stratified_bootstrap_ci
from .preprocessing import RobustModalityScaler
from .utils import compute_class_weights, seed_everything


# ---------------------------------------------------------------------------
# 1. TMC: Trusted Multi-View Classification (ICLR 2021 / TPAMI 2023)
# ---------------------------------------------------------------------------


def _ds_combine_two(alpha1: torch.Tensor, alpha2: torch.Tensor) -> torch.Tensor:
    """Exact Dempster-Shafer combination of two Dirichlet parameter vectors [B, C]."""
    num_classes = alpha1.shape[-1]
    S1 = alpha1.sum(dim=-1, keepdim=True)
    S2 = alpha2.sum(dim=-1, keepdim=True)
    b1 = (alpha1 - 1.0) / S1
    b2 = (alpha2 - 1.0) / S2
    u1 = num_classes / S1
    u2 = num_classes / S2

    # Conflict C = sum_{i != j} b1_i * b2_j = (b1.sum * b2.sum) - (b1 * b2).sum
    bb_mat = torch.bmm(b1.unsqueeze(2), b2.unsqueeze(1))  # [B, C, C]
    eye = torch.eye(num_classes, device=alpha1.device, dtype=alpha1.dtype).unsqueeze(0)
    conflict = (bb_mat * (1.0 - eye)).sum(dim=(1, 2), keepdim=False).unsqueeze(-1)
    denom = (1.0 - conflict).clamp_min(1e-6)

    b_new = (b1 * b2 + b1 * u2 + b2 * u1) / denom
    u_new = (u1 * u2) / denom
    S_new = num_classes / u_new.clamp_min(1e-6)
    e_new = b_new * S_new
    return e_new + 1.0


def _tmc_evidential_loss(
    alpha: torch.Tensor, y: torch.Tensor, num_classes: int, anneal_coef: float
) -> torch.Tensor:
    y_oh = F.one_hot(y, num_classes=num_classes).to(alpha.dtype)
    S = alpha.sum(dim=-1, keepdim=True)
    # Digamma expected cross-entropy
    ace = (y_oh * (torch.digamma(S) - torch.digamma(alpha))).sum(dim=-1)
    # KL divergence to uniform Dirichlet on non-target evidence
    alp_tilde = y_oh + (1.0 - y_oh) * alpha
    S_tilde = alp_tilde.sum(dim=-1, keepdim=True)
    kl = (
        torch.lgamma(S_tilde)
        - torch.lgamma(torch.tensor(float(num_classes), device=alpha.device))
        - torch.lgamma(alp_tilde).sum(dim=-1, keepdim=True)
        + ((alp_tilde - 1.0) * (torch.digamma(alp_tilde) - torch.digamma(S_tilde))).sum(dim=-1, keepdim=True)
    ).squeeze(-1)
    return (ace + anneal_coef * kl).mean()


class TMCNet(nn.Module):
    def __init__(self, input_sizes: list[int], num_classes: int, hidden: int = 128, dropout: float = 0.3):
        super().__init__()
        self.num_classes = num_classes
        self.encoders = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Dropout(0.15),
                    nn.Linear(d, hidden),
                    nn.LayerNorm(hidden),
                    nn.GELU(),
                    nn.Dropout(dropout),
                    nn.Linear(hidden, hidden // 2),
                    nn.LayerNorm(hidden // 2),
                    nn.GELU(),
                    nn.Linear(hidden // 2, num_classes),
                )
                for d in input_sizes
            ]
        )

    def forward_alphas(self, inputs: list[torch.Tensor]) -> tuple[torch.Tensor, list[torch.Tensor]]:
        alphas = [F.softplus(enc(x)) + 1.0 for enc, x in zip(self.encoders, inputs)]
        fused = alphas[0]
        for a in alphas[1:]:
            fused = _ds_combine_two(fused, a)
        return fused, alphas

    def predict_proba_tensor(self, inputs: list[torch.Tensor]) -> torch.Tensor:
        fused, _ = self.forward_alphas(inputs)
        return fused / fused.sum(dim=-1, keepdim=True)


# ---------------------------------------------------------------------------
# 2. QMF: Quality-Aware Multimodal Fusion (ICML 2023)
# ---------------------------------------------------------------------------


class QMFNet(nn.Module):
    def __init__(self, input_sizes: list[int], num_classes: int, hidden: int = 128, dropout: float = 0.3):
        super().__init__()
        self.num_classes = num_classes
        self.encoders = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Dropout(0.15),
                    nn.Linear(d, hidden),
                    nn.LayerNorm(hidden),
                    nn.GELU(),
                    nn.Dropout(dropout),
                    nn.Linear(hidden, hidden // 2),
                    nn.LayerNorm(hidden // 2),
                    nn.GELU(),
                )
                for d in input_sizes
            ]
        )
        self.heads = nn.ModuleList([nn.Linear(hidden // 2, num_classes) for _ in input_sizes])

    def forward_details(self, inputs: list[torch.Tensor]) -> tuple[torch.Tensor, list[torch.Tensor], list[torch.Tensor]]:
        logits_list, conf_list = [], []
        for enc, head, x in zip(self.encoders, self.heads, inputs):
            z = head(enc(x))  # [B, C]
            # Energy-based sample quality score (Zhang et al., ICML 2023)
            energy = torch.logsumexp(z, dim=-1, keepdim=True)  # [B, 1]
            conf = torch.sigmoid(energy)
            logits_list.append(z)
            conf_list.append(conf)
        conf_stack = torch.cat(conf_list, dim=-1)  # [B, M]
        weights = conf_stack / conf_stack.sum(dim=-1, keepdim=True).clamp_min(1e-6)
        z_stack = torch.stack(logits_list, dim=1)  # [B, M, C]
        fused = (z_stack * weights.unsqueeze(-1)).sum(dim=1)
        return fused, logits_list, conf_list

    def forward(self, inputs: list[torch.Tensor]) -> torch.Tensor:
        fused, _, _ = self.forward_details(inputs)
        return fused


# ---------------------------------------------------------------------------
# 3. MOGONET: Inductive Cosine Patient-Graph GCN + VCDN (Nat. Commun. 2021)
# ---------------------------------------------------------------------------


def _cosine_knn_adj(x_query: torch.Tensor, x_ref: torch.Tensor, k: int = 10) -> torch.Tensor:
    """Strictly inductive row-normalized cosine-similarity kNN adjacency [N_q, N_ref]."""
    q = F.normalize(x_query, dim=-1)
    r = F.normalize(x_ref, dim=-1)
    sim = torch.mm(q, r.t()).clamp_min(0.0)
    k_eff = min(k, x_ref.shape[0])
    vals, idx = torch.topk(sim, k=k_eff, dim=-1)
    adj = torch.zeros_like(sim)
    adj.scatter_(1, idx, vals)
    adj = adj / adj.sum(dim=-1, keepdim=True).clamp_min(1e-6)
    return adj


class InductiveGCNView(nn.Module):
    def __init__(self, in_dim: int, hidden: int, num_classes: int, dropout: float = 0.35):
        super().__init__()
        self.lin1 = nn.Linear(in_dim, hidden)
        self.norm1 = nn.LayerNorm(hidden)
        self.lin2 = nn.Linear(hidden, hidden // 2)
        self.norm2 = nn.LayerNorm(hidden // 2)
        self.head = nn.Linear(hidden // 2, num_classes)
        self.drop = nn.Dropout(dropout)

    def forward(self, x_tr: torch.Tensor, adj_tr: torch.Tensor, x_q: torch.Tensor | None = None, adj_q: torch.Tensor | None = None) -> torch.Tensor:
        h1_tr = F.leaky_relu(self.norm1(self.lin1(x_tr)), 0.25)
        h1_tr = self.drop(torch.mm(adj_tr, h1_tr) * 0.5 + h1_tr * 0.5)
        h2_tr = F.leaky_relu(self.norm2(self.lin2(h1_tr)), 0.25)
        if x_q is None or adj_q is None:
            return self.head(torch.mm(adj_tr, h2_tr) * 0.5 + h2_tr * 0.5)
        h1_q = F.leaky_relu(self.norm1(self.lin1(x_q)), 0.25)
        h1_q = torch.mm(adj_q, h1_tr) * 0.5 + h1_q * 0.5
        h2_q = F.leaky_relu(self.norm2(self.lin2(h1_q)), 0.25)
        h2_q = torch.mm(adj_q, h2_tr) * 0.5 + h2_q * 0.5
        return self.head(h2_q)


class MOGONETModel(nn.Module):
    """Inductive MOGONET with per-modality GCN + VCDN cross-view correlation head."""

    def __init__(self, input_sizes: list[int], num_classes: int, hidden: int = 96, dropout: float = 0.35):
        super().__init__()
        self.num_views = len(input_sizes)
        self.num_classes = num_classes
        self.views = nn.ModuleList([InductiveGCNView(d, hidden, num_classes, dropout) for d in input_sizes])
        # VCDN: pairwise outer-product cross-view correlations + concatenated view probs
        n_pairs = self.num_views * (self.num_views - 1) // 2
        vcdn_in = self.num_views * num_classes + n_pairs * (num_classes * num_classes)
        self.vcdn = nn.Sequential(
            nn.Linear(vcdn_in, 64),
            nn.LayerNorm(64),
            nn.LeakyReLU(0.25),
            nn.Dropout(dropout),
            nn.Linear(64, num_classes),
        )

    def vcdn_fuse(self, view_logits: list[torch.Tensor]) -> torch.Tensor:
        probs = [torch.softmax(z, dim=-1) for z in view_logits]
        feats = list(probs)
        for i in range(self.num_views):
            for j in range(i + 1, self.num_views):
                outer = torch.bmm(probs[i].unsqueeze(2), probs[j].unsqueeze(1)).flatten(1)
                feats.append(outer)
        return self.vcdn(torch.cat(feats, dim=-1))


# ---------------------------------------------------------------------------
# 4. FlexMoE-Joint: Joint-Clock Multimodal MoE Transformer (NeurIPS 2024 style)
# ---------------------------------------------------------------------------


class FlexMoEJointNet(nn.Module):
    def __init__(self, input_sizes: list[int], num_classes: int, d_model: int = 64, num_experts: int = 4, dropout: float = 0.3):
        super().__init__()
        self.encoders = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Dropout(0.15),
                    nn.Linear(d, d_model),
                    nn.LayerNorm(d_model),
                    nn.GELU(),
                    nn.Dropout(dropout),
                    nn.Linear(d_model, d_model),
                    nn.LayerNorm(d_model),
                )
                for d in input_sizes
            ]
        )
        self.mod_pos = nn.Parameter(torch.randn(1, len(input_sizes), d_model) * 0.02)
        self.attn = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=4, dim_feedforward=d_model * 2,
            dropout=dropout, batch_first=True, activation="gelu", norm_first=True,
        )
        flat_dim = d_model * len(input_sizes)
        self.router = nn.Linear(flat_dim, num_experts)
        self.experts = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Linear(flat_dim, d_model),
                    nn.LayerNorm(d_model),
                    nn.GELU(),
                    nn.Dropout(dropout),
                    nn.Linear(d_model, num_classes),
                )
                for _ in range(num_experts)
            ]
        )

    def forward(self, inputs: list[torch.Tensor]) -> torch.Tensor:
        toks = torch.stack([enc(x) for enc, x in zip(self.encoders, inputs)], dim=1) + self.mod_pos
        ctx = self.attn(toks).reshape(toks.shape[0], -1)
        w = torch.softmax(self.router(ctx), dim=-1)  # [B, E]
        exp_out = torch.stack([exp(ctx) for exp in self.experts], dim=1)  # [B, E, C]
        return (exp_out * w.unsqueeze(-1)).sum(dim=1)


# ---------------------------------------------------------------------------
# 5. HAGF_v1: APBC 2026 Conference Prototype (entmax15 + Joint-Clock Training)
# ---------------------------------------------------------------------------


def _entmax15(x: torch.Tensor, dim: int = -1, n_iter: int = 12) -> torch.Tensor:
    """Exact alpha=1.5 entmax via fast vectorized bisection."""
    x_shift = x - x.max(dim=dim, keepdim=True).values
    lo = x_shift.min(dim=dim, keepdim=True).values - 1.0
    hi = x_shift.max(dim=dim, keepdim=True).values
    for _ in range(n_iter):
        mid = 0.5 * (lo + hi)
        p = F.relu(x_shift - mid).pow(2)
        s = p.sum(dim=dim, keepdim=True)
        lo = torch.where(s > 1.0, mid, lo)
        hi = torch.where(s <= 1.0, mid, hi)
    p = F.relu(x_shift - 0.5 * (lo + hi)).pow(2)
    return p / p.sum(dim=dim, keepdim=True).clamp_min(1e-8)


class HAGFv1ProtoNet(nn.Module):
    """APBC 2026 conference prototype: entmax15 grouped encoders + joint-clock fusion."""

    def __init__(self, input_sizes: list[int], num_classes: int, d_model: int = 32, num_masks: int = 4, dropout: float = 0.3):
        super().__init__()
        self.num_masks = num_masks
        self.mask_logits = nn.ParameterList([nn.Parameter(torch.randn(num_masks, d) * 0.05) for d in input_sizes])
        self.projs = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Linear(d, d_model),
                    nn.LayerNorm(d_model),
                    nn.GELU(),
                    nn.Dropout(dropout),
                )
                for d in input_sizes
            ]
        )
        self.attn = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=4, dim_feedforward=d_model * 2,
            dropout=dropout, batch_first=True, activation="gelu", norm_first=True,
        )
        self.head = nn.Sequential(
            nn.LayerNorm(d_model * len(input_sizes)),
            nn.Dropout(dropout),
            nn.Linear(d_model * len(input_sizes), d_model),
            nn.GELU(),
            nn.Linear(d_model, num_classes),
        )

    def forward(self, inputs: list[torch.Tensor]) -> torch.Tensor:
        embs = []
        for ml, proj, x in zip(self.mask_logits, self.projs, inputs):
            w = _entmax15(ml, dim=-1) * float(x.shape[1])  # [K, D]
            xk = x.unsqueeze(1) * w.unsqueeze(0)           # [B, K, D]
            embs.append(proj(xk).mean(dim=1))              # [B, d]
        ctx = self.attn(torch.stack(embs, dim=1))
        return self.head(ctx.reshape(ctx.shape[0], -1))


# ---------------------------------------------------------------------------
# Unified Leakage-Free 5x10 Runner Matching Exact Output Schema
# ---------------------------------------------------------------------------


def _train_and_predict_sota(
    name: str,
    train_x: list[np.ndarray],
    y_train: np.ndarray,
    val_x: list[np.ndarray],
    y_val: np.ndarray,
    test_x: list[np.ndarray],
    ind_x: list[np.ndarray] | None,
    input_sizes: list[int],
    num_classes: int,
    seed: int,
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray | None]:
    seed_everything(seed)
    tr_g = [torch.from_numpy(x).to(device) for x in train_x]
    va_g = [torch.from_numpy(x).to(device) for x in val_x]
    te_g = [torch.from_numpy(x).to(device) for x in test_x]
    in_g = [torch.from_numpy(x).to(device) for x in ind_x] if ind_x is not None else None
    y_tr = torch.from_numpy(y_train).to(device=device, dtype=torch.long)
    y_va = torch.from_numpy(y_val).to(device=device, dtype=torch.long)
    cw = compute_class_weights(y_train, num_classes, device) if num_classes > 2 else None
    eff_bs = min(64, max(16, len(y_train) // 3))
    max_epochs, patience = 100, 15
    gen = torch.Generator(device="cpu").manual_seed(seed)

    if name == "TMC":
        model = TMCNet(input_sizes, num_classes).to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=2e-2, fused=(device.type == "cuda"))
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max_epochs, eta_min=5e-5)
        best_loss, bad = float("inf"), 0
        best_st = {k: v.detach().clone() for k, v in model.state_dict().items()}
        for ep in range(1, max_epochs + 1):
            anneal = min(1.0, ep / 15.0)
            model.train()
            perm = torch.randperm(len(y_train), generator=gen).to(device)
            for s in range(0, len(y_train), eff_bs):
                bi = perm[s : s + eff_bs]
                opt.zero_grad(set_to_none=True)
                fused_a, view_as = model.forward_alphas([x[bi] for x in tr_g])
                loss = _tmc_evidential_loss(fused_a, y_tr[bi], num_classes, anneal)
                for a in view_as:
                    loss = loss + 0.5 * _tmc_evidential_loss(a, y_tr[bi], num_classes, anneal)
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                opt.step()
            sched.step()
            model.eval()
            with torch.no_grad():
                p_va = model.predict_proba_tensor(va_g).clamp_min(1e-7)
                vloss = float(F.nll_loss(torch.log(p_va), y_va, weight=cw).item())
            if vloss < best_loss - 1e-5:
                best_loss, bad = vloss, 0
                best_st = {k: v.detach().clone() for k, v in model.state_dict().items()}
            else:
                bad += 1
                if bad >= patience:
                    break
        model.load_state_dict(best_st)
        model.eval()
        with torch.no_grad():
            p_te = model.predict_proba_tensor(te_g).cpu().numpy()
            p_in = model.predict_proba_tensor(in_g).cpu().numpy() if in_g is not None else None
        return p_te, p_in

    if name == "QMF":
        model = QMFNet(input_sizes, num_classes).to(device)
        crit = nn.CrossEntropyLoss(weight=cw, label_smoothing=0.03)
        eval_crit = nn.CrossEntropyLoss(weight=cw)
        opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=2e-2, fused=(device.type == "cuda"))
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max_epochs, eta_min=5e-5)
        best_loss, bad = float("inf"), 0
        best_st = {k: v.detach().clone() for k, v in model.state_dict().items()}
        for _ in range(max_epochs):
            model.train()
            perm = torch.randperm(len(y_train), generator=gen).to(device)
            for s in range(0, len(y_train), eff_bs):
                bi = perm[s : s + eff_bs]
                opt.zero_grad(set_to_none=True)
                fused, z_list, conf_list = model.forward_details([x[bi] for x in tr_g])
                loss = crit(fused, y_tr[bi])
                for z_m, c_m in zip(z_list, conf_list):
                    loss = loss + 0.5 * crit(z_m, y_tr[bi])
                    # Confidence-correctness alignment (QMF ICML 2023)
                    corr = (z_m.detach().argmax(dim=-1) == y_tr[bi]).to(c_m.dtype).unsqueeze(-1)
                    loss = loss + 0.2 * F.mse_loss(c_m, corr)
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                opt.step()
            sched.step()
            model.eval()
            with torch.no_grad():
                vloss = float(eval_crit(model(va_g), y_va).item())
            if vloss < best_loss - 1e-5:
                best_loss, bad = vloss, 0
                best_st = {k: v.detach().clone() for k, v in model.state_dict().items()}
            else:
                bad += 1
                if bad >= patience:
                    break
        model.load_state_dict(best_st)
        model.eval()
        with torch.no_grad():
            p_te = torch.softmax(model(te_g), dim=-1).cpu().numpy()
            p_in = torch.softmax(model(in_g), dim=-1).cpu().numpy() if in_g is not None else None
        return p_te, p_in

    if name == "MOGONET":
        model = MOGONETModel(input_sizes, num_classes).to(device)
        k_nn = min(10, max(3, len(y_train) // 8))
        adjs_tr = [_cosine_knn_adj(x, x, k=k_nn) for x in tr_g]
        adjs_va = [_cosine_knn_adj(xv, xt, k=k_nn) for xv, xt in zip(va_g, tr_g)]
        adjs_te = [_cosine_knn_adj(xq, xt, k=k_nn) for xq, xt in zip(te_g, tr_g)]
        adjs_in = [_cosine_knn_adj(xq, xt, k=k_nn) for xq, xt in zip(in_g, tr_g)] if in_g is not None else None

        crit = nn.CrossEntropyLoss(weight=cw, label_smoothing=0.03)
        eval_crit = nn.CrossEntropyLoss(weight=cw)
        opt = torch.optim.AdamW(model.parameters(), lr=1.5e-3, weight_decay=3e-2, fused=(device.type == "cuda"))
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=150, eta_min=5e-5)
        best_loss, bad = float("inf"), 0
        best_st = {k: v.detach().clone() for k, v in model.state_dict().items()}
        for _ in range(150):
            model.train()
            opt.zero_grad(set_to_none=True)
            v_logits = [v(xt, at) for v, xt, at in zip(model.views, tr_g, adjs_tr)]
            fused = model.vcdn_fuse(v_logits)
            loss = crit(fused, y_tr) + 0.5 * sum(crit(z, y_tr) for z in v_logits) / len(v_logits)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            sched.step()
            model.eval()
            with torch.no_grad():
                va_logits = [v(xt, at, xv, av) for v, xt, at, xv, av in zip(model.views, tr_g, adjs_tr, va_g, adjs_va)]
                vloss = float(eval_crit(model.vcdn_fuse(va_logits), y_va).item())
            if vloss < best_loss - 1e-5:
                best_loss, bad = vloss, 0
                best_st = {k: v.detach().clone() for k, v in model.state_dict().items()}
            else:
                bad += 1
                if bad >= 20:
                    break
        model.load_state_dict(best_st)
        model.eval()
        with torch.no_grad():
            te_logits = [v(xt, at, xq, aq) for v, xt, at, xq, aq in zip(model.views, tr_g, adjs_tr, te_g, adjs_te)]
            p_te = torch.softmax(model.vcdn_fuse(te_logits), dim=-1).cpu().numpy()
            if in_g is not None and adjs_in is not None:
                in_logits = [v(xt, at, xq, aq) for v, xt, at, xq, aq in zip(model.views, tr_g, adjs_tr, in_g, adjs_in)]
                p_in = torch.softmax(model.vcdn_fuse(in_logits), dim=-1).cpu().numpy()
            else:
                p_in = None
        return p_te, p_in

    # FlexMoE-Joint or HAGF_v1
    if name == "FlexMoE-Joint":
        model = FlexMoEJointNet(input_sizes, num_classes).to(device)
    elif name == "HAGF_v1":
        model = HAGFv1ProtoNet(input_sizes, num_classes).to(device)
    else:
        raise ValueError(f"Unknown SOTA comparator: {name}")

    crit = nn.CrossEntropyLoss(weight=cw, label_smoothing=0.03)
    eval_crit = nn.CrossEntropyLoss(weight=cw)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=2e-2, fused=(device.type == "cuda"))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max_epochs, eta_min=5e-5)
    best_loss, bad = float("inf"), 0
    best_st = {k: v.detach().clone() for k, v in model.state_dict().items()}
    for _ in range(max_epochs):
        model.train()
        perm = torch.randperm(len(y_train), generator=gen).to(device)
        for s in range(0, len(y_train), eff_bs):
            bi = perm[s : s + eff_bs]
            opt.zero_grad(set_to_none=True)
            loss = crit(model([x[bi] for x in tr_g]), y_tr[bi])
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
        sched.step()
        model.eval()
        with torch.no_grad():
            vloss = float(eval_crit(model(va_g), y_va).item())
        if vloss < best_loss - 1e-5:
            best_loss, bad = vloss, 0
            best_st = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= patience:
                break
    model.load_state_dict(best_st)
    model.eval()
    with torch.no_grad():
        p_te = torch.softmax(model(te_g), dim=-1).cpu().numpy()
        p_in = torch.softmax(model(in_g), dim=-1).cpu().numpy() if in_g is not None else None
    return p_te, p_in


def run_sota_baseline_experiment(
    name: str,
    cohort: LoadedCohort,
    splits: list[dict],
    output_dir: Path,
    device_str: str = "cuda:0",
    independent: LoadedCohort | None = None,
    max_repeats: int | None = None,
) -> dict:
    if independent is not None:
        validate_matching_schema(cohort, independent)
    device = torch.device(device_str if torch.cuda.is_available() else "cpu")
    output_dir.mkdir(parents=True, exist_ok=True)
    raw_matrices = [cohort.features[m] for m in cohort.modality_names]
    ind_raw = [independent.features[m] for m in independent.modality_names] if independent is not None else None
    num_classes = cohort.num_classes
    is_binary = cohort.task == "detection"

    selected_splits = [sp for sp in splits if (max_repeats is None or sp["repeat"] <= max_repeats)]
    repeats_present = sorted({sp["repeat"] for sp in selected_splits})
    all_oof = []
    ind_by_rep: dict[int, list[np.ndarray]] = {r: [] for r in repeats_present}
    t0 = time.perf_counter()

    for sp in selected_splits:
        rep, fold, seed = sp["repeat"], sp["fold"], sp["split_seed"]
        tr, va, te = sp["train_idx"], sp["val_idx"], sp["test_idx"]
        scaler = RobustModalityScaler(clip_value=6.0, soft_clip=True)
        train_x, val_x, test_x, ind_x = scaler.fit_transform_splits(raw_matrices, tr, va, te, ind_raw)
        p_te, p_in = _train_and_predict_sota(
            name, train_x, cohort.labels[tr], val_x, cohort.labels[va],
            test_x, ind_x, cohort.input_sizes, num_classes, seed, device,
        )
        all_oof.append(pd.DataFrame({
            "repeat": rep, "fold": fold, "ID": cohort.ids[te], "Label": cohort.labels[te],
            **{f"Prob_{c}": p_te[:, c] for c in range(num_classes)},
        }))
        if p_in is not None:
            ind_by_rep[rep].append(p_in)

    total_time = time.perf_counter() - t0
    oof_all = pd.concat(all_oof, ignore_index=True)
    oof_all.to_csv(output_dir / "oof_predictions.csv", index=False)

    prob_cols = [f"Prob_{c}" for c in range(num_classes)]
    rep_rows = []
    for rep in repeats_present:
        sub = oof_all[oof_all["repeat"] == rep]
        m = binary_metrics(sub["Label"].to_numpy(int), sub[prob_cols].to_numpy(float)) if is_binary else multiclass_metrics(sub["Label"].to_numpy(int), sub[prob_cols].to_numpy(float))
        rep_rows.append({"repeat": rep, **m})
    rep_df = pd.DataFrame(rep_rows)
    rep_df.to_csv(output_dir / "cv_repeat_metrics.csv", index=False)

    samp_avg = oof_all.groupby("ID", sort=False).agg({"Label": "first", **{c: "mean" for c in prob_cols}}).reset_index()
    samp_avg.to_csv(output_dir / "cv_sample_averaged_predictions.csv", index=False)

    cv_pooled = binary_metrics(oof_all["Label"].to_numpy(int), oof_all[prob_cols].to_numpy(float)) if is_binary else multiclass_metrics(oof_all["Label"].to_numpy(int), oof_all[prob_cols].to_numpy(float))
    cv_samp = binary_metrics(samp_avg["Label"].to_numpy(int), samp_avg[prob_cols].to_numpy(float)) if is_binary else multiclass_metrics(samp_avg["Label"].to_numpy(int), samp_avg[prob_cols].to_numpy(float))
    primary_key = "auc" if is_binary else "macro_top1_accuracy"
    rep_vals = rep_df[primary_key].to_numpy(float)

    cv_summary = {
        "repeat_primary_mean": float(np.mean(rep_vals)),
        "repeat_primary_sd": float(np.std(rep_vals, ddof=1)) if len(rep_vals) > 1 else 0.0,
        "repeat_means": {k: float(rep_df[k].mean()) for k in rep_df.columns if k != "repeat"},
        "repeat_sds": {k: (float(rep_df[k].std(ddof=1)) if len(rep_df) > 1 else 0.0) for k in rep_df.columns if k != "repeat"},
        "pooled_metrics": cv_pooled,
        "sample_averaged_metrics": cv_samp,
    }
    if is_binary:
        lo, hi = stratified_bootstrap_ci(samp_avg["Label"].to_numpy(int), samp_avg["Prob_1"].to_numpy(float), lambda y, s: binary_metrics(y, s)["auc"], iterations=2000)
        cv_summary["sample_averaged_auc_95ci"] = [lo, hi]

    ind_summary = None
    if independent is not None:
        ind_rep_rows, rep_ens_probs = [], []
        for rep in repeats_present:
            p_ens = np.mean(ind_by_rep[rep], axis=0)
            rep_ens_probs.append(p_ens)
            m_ind = binary_metrics(independent.labels, p_ens) if is_binary else multiclass_metrics(independent.labels, p_ens)
            ind_rep_rows.append({"repeat": rep, **m_ind})
        ind_rep_df = pd.DataFrame(ind_rep_rows)
        ind_rep_df.to_csv(output_dir / "independent_repeat_metrics.csv", index=False)

        p_all_ens = np.mean(rep_ens_probs, axis=0)
        pd.DataFrame({"ID": independent.ids, "Label": independent.labels, **{f"Prob_{c}": p_all_ens[:, c] for c in range(num_classes)}}).to_csv(output_dir / "independent_ensemble_predictions.csv", index=False)
        ind_all_m = binary_metrics(independent.labels, p_all_ens) if is_binary else multiclass_metrics(independent.labels, p_all_ens)
        ind_vals = ind_rep_df[primary_key].to_numpy(float)
        ind_summary = {
            "repeat_ensemble_primary_mean": float(np.mean(ind_vals)),
            "repeat_ensemble_primary_sd": float(np.std(ind_vals, ddof=1)) if len(ind_vals) > 1 else 0.0,
            "repeat_means": {k: float(ind_rep_df[k].mean()) for k in ind_rep_df.columns if k != "repeat"},
            "repeat_sds": {k: (float(ind_rep_df[k].std(ddof=1)) if len(ind_rep_df) > 1 else 0.0) for k in ind_rep_df.columns if k != "repeat"},
            "all_ensemble_metrics": ind_all_m,
        }
        if is_binary:
            lo, hi = stratified_bootstrap_ci(independent.labels, p_all_ens[:, 1], lambda y, s: binary_metrics(y, s)["auc"], iterations=2000)
            ind_summary["all_ensemble_auc_95ci"] = [lo, hi]

    summary = {
        "cohort": cohort.cohort, "task": cohort.task, "model": name,
        "modalities": cohort.modality_names, "repeats_run": len(repeats_present),
        "total_runtime_sec": float(total_time), "cv": cv_summary, "independent": ind_summary,
    }
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary
