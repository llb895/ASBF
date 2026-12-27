"""HAGF Architecture (Information Fusion Q1 Top Unified Formulation — Fully Vectorized).

Three mathematically coupled pillars derived from Theorems 1-3 (zero redundant bloat):
1. Pillar 1 — Asymmetric-Dimension Dual-Geometry Sparse-Evidence Encoder (Stage 1):
   Blends fold-standardized amplitude with per-sample robust compositional shape + 6-dim
   unsupervised sample-quality descriptors, applies smooth periodic conditioning, two
   full-width stretched hard-sigmoid sparse GLU denoising layers, a dual-view sparse wide
   fidelity skip, and K=4 rank-1 sub-model evidence heads trained asynchronously under
   nested 5-fold inner-CV muP width scaling (Theorem 1).
2. Pillar 2 — Exact Three-Way Uncertainty Decomposition & Conflict-Synergy Bayes-LLR
   Fusion (Stage 2, Theorems 2 & 3):
   Decomposes consensus predictive entropy exactly into Intra-Modal Aleatoric + Intra-Modal
   BALD Epistemic (20 sub-models) + Inter-Modal Evidential Conflict C_JS(x), accumulates
   Kish-initialized prior-subtracted Bayes-LLRs with epistemic & conflict modulation, and
   routes explicit pairwise bilinear specific-subspace synergy tokens (v_i * v_j) through
   a conflict-amplified Top-2 Synergy MoE.
3. Pillar 3 — Heteroscedastic Privileged Cross-Modal Evidential-LLR Completion:
   Trained via Drop-1 & Drop-2 privileged cross-modal distillation (KL + heteroscedastic
   Gaussian NLL on true LLR + latent MSE), reconstructing BOTH missing latent tokens and
   valid prior-subtracted imputed Bayes-LLRs weighted by inverse imputation variance
   1 / (1 + beta * sigma_m^2). Optional class-specific evidence corrections
   share a map across observed and inferred evidence, with separate confidence discounts.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


def hard_sigmoid_sparse_gate(logits: torch.Tensor) -> torch.Tensor:
    """Stretched hard-sigmoid gate in [0, 1] with exact 0.0 sparsity plateau."""
    return torch.clamp(1.2 * torch.sigmoid(logits) - 0.1, min=0.0, max=1.0)


class BatchedLinear(nn.Module):
    """Single-kernel batched linear across G parallel groups (modalities or experts)."""

    def __init__(self, groups: int, in_features: int, out_features: int, zero_init: bool = False) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.empty(groups, in_features, out_features))
        self.bias = nn.Parameter(torch.zeros(groups, out_features))
        if zero_init:
            nn.init.zeros_(self.weight)
        else:
            bound = 1.0 / math.sqrt(float(in_features))
            nn.init.uniform_(self.weight, -bound, bound)
            nn.init.uniform_(self.bias, -bound, bound)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim == 2:
            # Shared input [B, I] -> [B, G, O]
            return torch.einsum("bi,gio->bgo", x, self.weight) + self.bias.unsqueeze(0)
        # Per-group input [B, G, I] -> [B, G, O]
        return torch.einsum("bgi,gio->bgo", x, self.weight) + self.bias.unsqueeze(0)


@dataclass(frozen=True)
class HAGFAblation:
    """Clean, principled core ablation specification covering every major pillar."""

    use_async_mup: bool = True          # Pillar 1 / Thm 1: Async nested muP decoupling vs Joint-Clock E2E
    use_dual_geometry: bool = True      # Pillar 1: Amplitude + compositional shape + unsupervised quality
    use_wide_fidelity: bool = True      # Pillar 1: Gated fidelity path + dual-view sparse wide skip
    use_tabm_ensemble: bool = True      # Pillar 1: K=4 rank-1 evidence ensemble vs K=1
    use_nested_oof: bool = True         # Pillar 1: 5-fold inner OOF calibration vs single split
    use_bayes_llr: bool = True          # Pillar 2 / Thm 2: Prior-subtracted Kish Bayes-LLR vs convex avg
    use_conflict_synergy: bool = True   # Pillar 2 / Thm 3: Conflict-gated pairwise bilinear synergy MoE
    use_evidential_imp: bool = True     # Pillar 3 / Thm 3: Heteroscedastic privileged Evidential-LLR completion
    use_modality_dropout: bool = True   # Pillar 3: Drop-1 & Drop-2 Modality Dropout training


def ablation_for_variant(name: str) -> HAGFAblation:
    variants = {
        "full": HAGFAblation(),
        "joint_clock_e2e": HAGFAblation(use_async_mup=False, use_nested_oof=False),
        "no_dual_geometry": HAGFAblation(use_dual_geometry=False),
        "no_wide_fidelity": HAGFAblation(use_wide_fidelity=False),
        "no_tabm_ensemble": HAGFAblation(use_tabm_ensemble=False),
        "no_nested_oof": HAGFAblation(use_nested_oof=False),
        "no_bayes_llr": HAGFAblation(use_bayes_llr=False),
        "no_conflict_synergy": HAGFAblation(use_conflict_synergy=False),
        "no_evidential_imp": HAGFAblation(use_evidential_imp=False),
        "no_modality_dropout": HAGFAblation(use_modality_dropout=False),
    }
    if name not in variants:
        raise ValueError(f"Unsupported HAGF variant: {name}")
    return variants[name]


class FullWidthSparseDenoiseLayer(nn.Module):
    """Full-width K-mask hard-sigmoid Dual-LayerNorm GLU denoising layer."""

    def __init__(
        self,
        input_size: int,
        d_model: int = 64,
        num_masks: int = 4,
        dropout: float = 0.30,
        feature_dropout: float = 0.15,
        reconstruct: bool = True,
    ) -> None:
        super().__init__()
        self.input_size = input_size
        self.d_model = d_model
        self.num_masks = num_masks
        self.reconstruct = reconstruct

        mask_init = torch.full((num_masks, input_size), 1.0)
        if num_masks > 1 and input_size > 1:
            pos = torch.linspace(0.0, math.pi, input_size)
            for k in range(num_masks):
                mask_init[k] = 1.0 + 0.12 * torch.cos((k + 1) * pos + k * 0.7)
        self.mask_logits = nn.Parameter(mask_init)

        self.in_proj = nn.Linear(input_size, 2 * d_model)
        bound = 1.0 / math.sqrt(float(input_size))
        nn.init.uniform_(self.in_proj.weight, -bound, bound)
        nn.init.uniform_(self.in_proj.bias, -bound, bound)

        self.layer_s_k = nn.Parameter(torch.ones(num_masks, d_model))
        if num_masks > 1:
            with torch.no_grad():
                self.layer_s_k.add_(torch.randn_like(self.layer_s_k) * 0.08)

        self.gate_norm = nn.LayerNorm(d_model)
        self.value_norm = nn.LayerNorm(d_model)
        self.feat_drop = nn.Dropout(feature_dropout)
        self.token_norm = nn.LayerNorm(d_model)

        if reconstruct:
            self.recon_proj = nn.Linear(d_model, input_size)
            rb = 1.0 / math.sqrt(float(d_model))
            nn.init.uniform_(self.recon_proj.weight, -rb, rb)
            nn.init.uniform_(self.recon_proj.bias, -rb, rb)
            self.reconstruct_scale = nn.Parameter(torch.tensor(0.2))
            self.reconstruct_drop = nn.Dropout(dropout)
            self.reconstruct_norm = nn.LayerNorm(input_size)
        else:
            self.recon_proj = None

    def sparse_gates(self) -> tuple[torch.Tensor, torch.Tensor]:
        gates = hard_sigmoid_sparse_gate(self.mask_logits)
        dim_factor = min(1.5, 0.25 + 0.55 * math.log10(max(1.0, float(self.input_size) / 64.0)))
        return gates, dim_factor * gates.mean()

    def forward(
        self, x: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        gates, reg_loss = self.sparse_gates()
        x_in = self.feat_drop(x)
        pre = self.in_proj(x_in.unsqueeze(1) * gates.unsqueeze(0))
        g_raw, v_raw = pre.chunk(2, dim=-1)
        gate = torch.sigmoid(self.gate_norm(g_raw))
        val = self.value_norm(v_raw)
        h_k = F.gelu(gate * val) * self.layer_s_k.unsqueeze(0)
        h_mean = self.token_norm(h_k.mean(dim=1))

        if self.reconstruct and self.recon_proj is not None:
            recon = self.recon_proj(h_mean)
            x_next = self.reconstruct_norm(x + self.reconstruct_scale * self.reconstruct_drop(recon))
        else:
            x_next = x

        return h_k, h_mean, x_next, reg_loss, gates.mean(dim=0)


class DualGeometryEvidenceEncoder(nn.Module):
    """Pillar 1: Asymmetric-Dimension Dual-Geometry Sparse-Evidence Encoder (pruned of dead bloat)."""

    def __init__(
        self,
        input_size: int,
        output_size: int,
        modality_name: str = "Generic",
        quality_dim: int = 6,
        d_model: int = 64,
        num_submodels: int = 4,
        num_layers: int = 2,
        dropout: float = 0.30,
        feature_dropout: float = 0.15,
        ablation: HAGFAblation | None = None,
    ) -> None:
        super().__init__()
        self.input_size = input_size
        self.output_size = output_size
        self.modality_name = modality_name
        self.d_model = d_model
        self.ablation = ablation or HAGFAblation()
        self.num_submodels = num_submodels if self.ablation.use_tabm_ensemble else 1
        K = self.num_submodels

        self.col_gate = nn.Parameter(torch.full((input_size,), 1.0))
        self.shape_gate = nn.Parameter(torch.full((input_size,), 0.55))
        self.feat_scale = nn.Parameter(torch.ones(input_size))
        self.freq_amp = nn.Parameter(torch.zeros(input_size))
        self.freq_w = nn.Parameter(torch.ones(input_size))
        self.freq_b = nn.Parameter(torch.zeros(input_size))

        dim_extra = 0.16 * math.log10(max(1.0, float(input_size) / 64.0))
        eff_feat_drop = min(0.50, feature_dropout + dim_extra)

        self.layers = nn.ModuleList(
            [
                FullWidthSparseDenoiseLayer(
                    input_size=input_size,
                    d_model=d_model,
                    num_masks=K,
                    dropout=dropout,
                    feature_dropout=(eff_feat_drop if li == 0 else dropout * 0.5),
                    reconstruct=(li < num_layers - 1),
                )
                for li in range(num_layers)
            ]
        )

        self.qual_proj = nn.Sequential(
            nn.Linear(quality_dim, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
        )
        self.qual_alpha = nn.Parameter(torch.tensor(0.25))

        self.fidelity_drop = nn.Dropout(eff_feat_drop)
        self.fidelity_proj = nn.Sequential(
            nn.Linear(input_size, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.fidelity_gate = nn.Sequential(
            nn.Linear(2 * d_model, d_model),
            nn.Sigmoid(),
        )
        self.out_norm = nn.LayerNorm(d_model)

        self.tabm_r_k = nn.Parameter(torch.ones(K, d_model))
        self.tabm_b_k = nn.Parameter(torch.zeros(K, d_model))
        if K > 1:
            with torch.no_grad():
                self.tabm_r_k.add_(torch.randn_like(self.tabm_r_k) * 0.12)
                self.tabm_b_k.add_(torch.randn_like(self.tabm_b_k) * 0.02)

        self.head_weight_k = nn.Parameter(torch.empty(K, d_model, output_size))
        self.head_bias_k = nn.Parameter(torch.zeros(K, output_size))
        bound_h = 1.0 / math.sqrt(float(d_model))
        nn.init.uniform_(self.head_weight_k, -bound_h, bound_h)

        self.wide_drop = nn.Dropout(eff_feat_drop)
        self.wide_head = nn.Linear(input_size, output_size)
        self.wide_shape_head = nn.Linear(input_size, output_size, bias=False)
        self.wide_qual_head = nn.Linear(quality_dim, output_size, bias=False)
        w_std = 0.02 / math.sqrt(float(input_size))
        nn.init.normal_(self.wide_head.weight, mean=0.0, std=w_std)
        nn.init.zeros_(self.wide_head.bias)
        nn.init.normal_(self.wide_shape_head.weight, mean=0.0, std=w_std)
        nn.init.normal_(self.wide_qual_head.weight, mean=0.0, std=0.02)
        self.wide_scale_k = nn.Parameter(torch.ones(K, output_size))
        if K > 1:
            with torch.no_grad():
                self.wide_scale_k.add_(torch.randn_like(self.wide_scale_k) * 0.05)

    def sparse_gates(self) -> tuple[torch.Tensor, torch.Tensor]:
        return self.layers[0].sparse_gates()

    def forward(
        self,
        x_col: torch.Tensor,
        x_shape: torch.Tensor | None = None,
        x_qual: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        if self.ablation.use_dual_geometry and x_shape is not None:
            x_blend = (
                torch.sigmoid(self.col_gate).unsqueeze(0) * x_col
                + torch.tanh(self.shape_gate).unsqueeze(0) * x_shape
            )
        else:
            x_blend = x_col

        x_cond = (
            x_blend * self.feat_scale.unsqueeze(0)
            + self.freq_amp.unsqueeze(0) * torch.sin(x_blend * self.freq_w.unsqueeze(0) + self.freq_b.unsqueeze(0))
        )
        original = x_cond
        h_in = x_cond
        total_reg = x_col.new_zeros(())
        h_k = None
        h_mean = None
        first_gate = None
        for li, layer in enumerate(self.layers):
            h_k, h_mean, h_in, reg, mean_g = layer(h_in)
            if li == 0:
                first_gate = mean_g
            total_reg = total_reg + reg
        assert h_k is not None and h_mean is not None and first_gate is not None
        total_reg = total_reg / len(self.layers)

        if self.ablation.use_wide_fidelity:
            fid_in = self.fidelity_drop(original) * first_gate.unsqueeze(0)
            fid_emb = self.fidelity_proj(fid_in)
            blend = self.fidelity_gate(torch.cat([h_mean, fid_emb], dim=-1))
            emb_consensus = blend * h_mean + (1.0 - blend) * fid_emb
        else:
            emb_consensus = h_mean

        if self.ablation.use_dual_geometry and x_qual is not None:
            emb_consensus = emb_consensus + torch.tanh(self.qual_alpha) * self.qual_proj(x_qual)

        emb_consensus = self.out_norm(emb_consensus)

        if self.ablation.use_tabm_ensemble:
            h_dev = h_k - h_k.mean(dim=1, keepdim=True)
            e_k = (
                emb_consensus.unsqueeze(1) * self.tabm_r_k.unsqueeze(0)
                + self.tabm_b_k.unsqueeze(0)
                + 0.15 * h_dev
            )
        else:
            e_k = emb_consensus.unsqueeze(1)

        sub_logits = (
            torch.einsum("bkd,kdc->bkc", e_k, self.head_weight_k)
            + self.head_bias_k.unsqueeze(0)
        )

        if self.ablation.use_wide_fidelity:
            wide_base = self.wide_head(self.wide_drop(x_col) * first_gate.unsqueeze(0))
            if self.ablation.use_dual_geometry and x_shape is not None:
                wide_base = wide_base + self.wide_shape_head(self.wide_drop(x_shape) * first_gate.unsqueeze(0))
            if self.ablation.use_dual_geometry and x_qual is not None:
                wide_base = wide_base + self.wide_qual_head(x_qual)
            if self.ablation.use_tabm_ensemble:
                sub_logits = sub_logits + wide_base.unsqueeze(1) * self.wide_scale_k.unsqueeze(0)
            else:
                sub_logits = sub_logits + wide_base.unsqueeze(1)

        return emb_consensus, sub_logits, total_reg, first_gate


class ClassEvidence(nn.Module):
    """Residual map on prior-relative log probabilities, shared across masks.

    Each modality learns a diagonal correction and optionally a cross-class
    correction. Zero initialization recovers scalar fusion. No bias is added
    for absent modalities or a posterior equal to the prior.
    """

    def __init__(self, num_modalities: int, num_classes: int, mode: str) -> None:
        super().__init__()
        if mode not in ("diagonal", "matrix"):
            raise ValueError(f"Unknown class evidence mode: {mode}")
        self.diagonal = nn.Parameter(torch.zeros(num_modalities, num_classes))
        # A binary contrast has no remaining off-diagonal degree of freedom.
        self.cross = None
        if mode == "matrix" and num_classes > 2:
            self.cross = nn.Parameter(torch.zeros(num_modalities, num_classes, num_classes))
            self.register_buffer("off_mask", 1.0 - torch.eye(num_classes), persistent=False)

    def forward(self, evidence: torch.Tensor) -> torch.Tensor:
        delta = self.diagonal * evidence
        if self.cross is not None:
            # Each input redistributes evidence among *other* classes with zero sum.
            # This separates redistribution from the own-class diagonal contrast.
            off_diag = self.cross * self.off_mask
            other_mean = off_diag.sum(dim=-1, keepdim=True) / (evidence.size(-1) - 1)
            off_diag = (off_diag - other_mean) * self.off_mask
            delta = delta + torch.einsum("bmi,mic->bmc", evidence, off_diag)
        # A common logit shift carries no class information.
        return delta - delta.mean(dim=-1, keepdim=True)

    def penalty(self) -> torch.Tensor:
        cost = self.diagonal.square().sum()
        if self.cross is not None:
            cost = cost + 2.0 * self.cross.square().sum()
        return cost


class EvidentialConflictSynergyFusion(nn.Module):
    """Fully Vectorized Pillars 2 & 3: Three-Way Uncertainty Decomposition,
    Heteroscedastic Privileged Evidential-LLR Completion, Exact Bayes-LLR Accumulation,
    and Conflict-Gated Pairwise Bilinear Synergy MoE.
    """

    def __init__(
        self,
        num_modalities: int,
        output_size: int,
        d_model: int = 64,
        num_experts: int = 4,
        num_heads: int = 4,
        dropout: float = 0.25,
        modality_dropout: float = 0.25,
        drop2_prob: float = 0.15,
        ablation: HAGFAblation | None = None,
        class_evidence: str = "scalar",
        evidence_l2: float = 0.0,
        calibrate_missing: bool = False,
        isolate_masked: bool = False,
    ) -> None:
        super().__init__()
        self.num_modalities = num_modalities
        self.output_size = output_size
        self.d_model = d_model
        self.num_experts = num_experts
        self.modality_dropout = modality_dropout
        self.drop2_prob = drop2_prob
        self.ablation = ablation or HAGFAblation()
        self.evidence_l2 = evidence_l2
        self.isolate_masked = isolate_masked or class_evidence != "scalar" or calibrate_missing
        self.class_map = None
        if class_evidence != "scalar" and self.ablation.use_bayes_llr and num_modalities > 1:
            self.class_map = ClassEvidence(num_modalities, output_size, class_evidence)
        # Ratios to the complete-input temperature for drop-1 and drop-2.
        # A separate row calibrates the frozen mask-only comparison.
        self.register_buffer("missing_scale", torch.ones(2, 3) if calibrate_missing else None)

        d_half = max(16, d_model // 2)
        self.d_half = d_half
        pairs = [(i, j) for i in range(num_modalities) for j in range(i + 1, num_modalities)]
        self.num_pairs = len(pairs)
        self.register_buffer("pair_i", torch.tensor([p[0] for p in pairs], dtype=torch.long))
        self.register_buffer("pair_j", torch.tensor([p[1] for p in pairs], dtype=torch.long))
        self.register_buffer("eye_off", 1.0 - torch.eye(num_modalities, dtype=torch.float32))

        # 1. Vectorized PID Redundant (Shared) vs. Unique (Specific) Subspaces
        self.shared_proj = BatchedLinear(num_modalities, d_model, d_half)
        self.shared_norm = nn.LayerNorm(d_half)
        self.specific_proj = BatchedLinear(num_modalities, d_model, d_half)
        self.specific_norm = nn.LayerNorm(d_half)

        # 2. Pillar 3: Vectorized Heteroscedastic Privileged Evidential-LLR Completer
        obs_ctx_in = num_modalities * (d_model + output_size + 1)
        self.obs_context_enc = nn.Sequential(
            nn.LayerNorm(obs_ctx_in),
            nn.Dropout(dropout),
            nn.Linear(obs_ctx_in, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Dropout(dropout * 0.5),
            nn.Linear(d_model, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
        )
        comp_in = d_model + d_half
        self.emb_imp_1 = BatchedLinear(num_modalities, comp_in, d_model)
        self.emb_imp_norm = nn.LayerNorm(d_model)
        self.emb_imp_2 = BatchedLinear(num_modalities, d_model, d_model)

        self.evid_imp_1 = BatchedLinear(num_modalities, comp_in, d_half)
        self.evid_imp_norm = nn.LayerNorm(d_half)
        self.evid_imp_drop = nn.Dropout(dropout * 0.5)
        self.evid_imp_2 = BatchedLinear(num_modalities, d_half, output_size + 1)

        self.imp_strength_raw = nn.Parameter(torch.tensor(0.0))
        self.imp_var_scale_raw = nn.Parameter(torch.tensor(0.0))

        # 3. Pillar 2A: Cross-Modal Context + Conflict/Epistemic-Modulated Bayes-LLR
        self.modality_embeddings = nn.Parameter(torch.randn(1, num_modalities, d_model) * 0.02)

        if num_modalities > 1:
            self.cross_modal_attn = nn.TransformerEncoderLayer(
                d_model=d_model,
                nhead=num_heads,
                dim_feedforward=d_model * 2,
                dropout=dropout,
                batch_first=True,
                activation="gelu",
                norm_first=True,
            )
            self.uncertainty_gate = nn.Sequential(
                nn.Linear(d_model + 3, max(16, d_model // 2)),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(max(16, d_model // 2), 1),
            )
            self.modality_gain_raw = nn.Parameter(torch.zeros(num_modalities))
            self.epistemic_scale_raw = nn.Parameter(torch.tensor(-0.5))
            self.conflict_scale_raw = nn.Parameter(torch.tensor(-0.5))
            self.class_bias = nn.Parameter(torch.zeros(output_size))

            # 4. Pillar 2B: Vectorized Pairwise Bilinear Specific Synergy + Top-2 MoE
            self.syn_proj_a = nn.Linear(d_half, d_half)
            self.syn_proj_b = nn.Linear(d_half, d_half)
            self.syn_pair_norm = nn.LayerNorm(d_half)
            self.pair_embeddings = nn.Parameter(torch.randn(1, max(1, self.num_pairs), d_half) * 0.02)

            self.syn_query = nn.Sequential(
                nn.Linear(d_half + 2, d_half),
                nn.GELU(),
                nn.Linear(d_half, d_half),
            )

            syn_in = d_half + d_half + d_model + num_modalities + 1
            s_drop = min(0.35, dropout)
            self.syn_in_norm = nn.LayerNorm(syn_in)
            self.syn_drop = nn.Dropout(s_drop)
            self.general_synergy_expert = nn.Sequential(
                nn.Linear(syn_in, d_model),
                nn.GELU(),
                nn.Dropout(s_drop),
                nn.Linear(d_model, output_size),
            )
            nn.init.zeros_(self.general_synergy_expert[-1].weight)
            nn.init.zeros_(self.general_synergy_expert[-1].bias)

            self.spec_fc1 = BatchedLinear(num_experts, syn_in, d_half)
            self.spec_fc2 = BatchedLinear(num_experts, d_half, output_size, zero_init=True)

            router_in_dim = d_half + 3 * num_modalities + 1
            self.synergy_router = nn.Sequential(
                nn.Linear(router_in_dim, d_half),
                nn.GELU(),
                nn.Linear(d_half, num_experts),
            )
            self.synergy_scale_raw = nn.Parameter(torch.tensor(-0.4))
            self.conflict_amp_raw = nn.Parameter(torch.tensor(-0.3))
        else:
            self.cross_modal_attn = None
            self.uncertainty_gate = None
            self.general_synergy_expert = None
            self.synergy_router = None

        self.register_buffer("aux_temperatures", torch.ones(num_modalities))
        self.register_buffer("val_reliability", torch.full((num_modalities,), 1.0 / num_modalities))
        self.register_buffer("log_prior", torch.full((output_size,), -math.log(float(output_size))))
        self.register_buffer("temperature", torch.tensor(1.0))

    @staticmethod
    def three_way_uncertainty(
        cal_sub_logits: torch.Tensor,
        avail: torch.Tensor,
        val_reliability: torch.Tensor,
        num_classes: int,
        eye_off: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """Vectorized Theorem 3a Law of Total JS Entropy Decomposition (zero Python loops)."""
        probs_k = torch.softmax(cal_sub_logits, dim=-1)
        mean_probs = probs_k.mean(dim=2).clamp_min(1e-7)
        log_c = math.log(float(num_classes))

        h_mean = -(mean_probs * torch.log(mean_probs)).sum(dim=-1, keepdim=True)
        h_each = -(probs_k * torch.log(probs_k.clamp_min(1e-7))).sum(dim=-1)
        h_exp = h_each.mean(dim=-1, keepdim=True)

        alea_cert = (1.0 - h_mean / log_c).clamp(0.0, 1.0)
        epi_unc = ((h_mean - h_exp) / log_c).clamp(0.0, 1.0)
        cal_logp = torch.log(mean_probs)

        avail_f = avail.to(mean_probs.dtype)
        rw = val_reliability.clamp_min(0.05).view(1, -1) * avail_f
        w_norm = rw / rw.sum(dim=1, keepdim=True).clamp_min(1e-6)

        p_cons = (mean_probs * w_norm.unsqueeze(-1)).sum(dim=1).clamp_min(1e-7)
        h_cons = -(p_cons * torch.log(p_cons)).sum(dim=-1, keepdim=True)
        h_weighted = (h_mean.squeeze(-1) * w_norm).sum(dim=-1, keepdim=True)
        global_conflict = ((h_cons - h_weighted) / log_c).clamp(0.0, 1.0)

        M = mean_probs.shape[1]
        if M > 1:
            if eye_off is None:
                eye_off = 1.0 - torch.eye(M, device=mean_probs.device, dtype=mean_probs.dtype)
            # Vectorized leave-m-out consensus for all M modalities in 1 einsum!
            ow = rw.unsqueeze(1) * eye_off.unsqueeze(0)                                           # [B, M, M]
            ow_norm = ow / ow.sum(dim=-1, keepdim=True).clamp_min(1e-6)
            p_other = torch.einsum("bmj,bjc->bmc", ow_norm, mean_probs).clamp_min(1e-7)           # [B, M, C]
            p_mid = (0.5 * (mean_probs + p_other)).clamp_min(1e-7)
            h_mid = -(p_mid * torch.log(p_mid)).sum(dim=-1, keepdim=True)
            h_po = -(p_other * torch.log(p_other)).sum(dim=-1, keepdim=True)
            n_obs = avail_f.sum(dim=1, keepdim=True)
            valid_m = ((avail_f > 0.5) & (n_obs >= 2.0)).unsqueeze(-1).to(mean_probs.dtype)
            mod_conflict = (((h_mid - 0.5 * (h_mean + h_po)) / log_c).clamp(0.0, 1.0)) * valid_m
        else:
            mod_conflict = torch.zeros_like(epi_unc)

        alea_unc = ((h_exp.squeeze(-1) * w_norm).sum(dim=-1, keepdim=True) / log_c).clamp(0.0, 1.0)
        epi_weighted = (epi_unc.squeeze(-1) * w_norm).sum(dim=-1, keepdim=True)
        # Exact Law of Total JS Entropy identity: H(p_bar)/logC == alea_unc + epi_weighted + global_conflict
        total_unc = (h_cons / log_c).clamp(0.0, 1.0)

        return {
            "cal_logp": cal_logp,
            "mean_probs": mean_probs,
            "alea_cert": alea_cert,
            "alea_unc": alea_unc,
            "epi_unc": epi_unc,
            "mod_conflict": mod_conflict,
            "global_conflict": global_conflict,
            "total_unc": total_unc,
        }

    def _effective_mask(
        self,
        batch_size: int,
        device: torch.device,
        available_mask: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if available_mask is None:
            mask = torch.ones((batch_size, self.num_modalities), dtype=torch.bool, device=device)
        else:
            mask = available_mask.to(device=device, dtype=torch.bool)
            if mask.ndim == 1:
                mask = mask.unsqueeze(0).expand(batch_size, -1).clone()

        if self.num_modalities > 1:
            active_rel = (self.val_reliability > 0.015).unsqueeze(0).expand(batch_size, -1)
            eff = mask & active_rel
            has_any = eff.any(dim=1, keepdim=True)
            mask = torch.where(has_any, eff, mask)

        dropped = torch.zeros_like(mask)
        if (
            self.training
            and self.ablation.use_modality_dropout
            and self.modality_dropout > 0.0
            and self.num_modalities >= 3
        ):
            n_avail = mask.sum(dim=1)
            u = torch.rand(batch_size, device=device)
            drop1_ev = (u < self.modality_dropout) & (n_avail >= 3)
            drop2_ev = (u >= self.modality_dropout) & (u < self.modality_dropout + self.drop2_prob) & (n_avail >= 4)

            rand_scores = torch.rand((batch_size, self.num_modalities), device=device).masked_fill(~mask, -1.0)
            top2_idx = torch.topk(rand_scores, k=min(2, self.num_modalities), dim=1).indices
            d1 = F.one_hot(top2_idx[:, 0], num_classes=self.num_modalities).bool()
            d2 = d1 | F.one_hot(top2_idx[:, 1], num_classes=self.num_modalities).bool()

            dropped = (d1 & drop1_ev.unsqueeze(1)) | (d2 & drop2_ev.unsqueeze(1))
            mask = mask & (~dropped)

        return mask, dropped

    def _run_completer(
        self,
        emb_stack: torch.Tensor,
        mean_probs: torch.Tensor,
        avail: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Single-kernel vectorized shared/specific subspaces & heteroscedastic evidential completion."""
        bsz = emb_stack.shape[0]
        s_stack = self.shared_norm(self.shared_proj(emb_stack))
        v_stack = self.specific_norm(self.specific_proj(emb_stack))

        avail_f = avail.to(emb_stack.dtype)
        rel_w = self.val_reliability.clamp_min(0.05).view(1, self.num_modalities, 1) * avail_f.unsqueeze(-1)
        rel_w = rel_w / rel_w.sum(dim=1, keepdim=True).clamp_min(1e-6)
        s_consensus = (s_stack * rel_w).sum(dim=1)

        obs_emb = emb_stack * avail_f.unsqueeze(-1)
        obs_prob = mean_probs * avail_f.unsqueeze(-1)
        obs_flat = torch.cat([obs_emb, obs_prob, avail_f.unsqueeze(-1)], dim=-1).reshape(bsz, -1)
        z_obs = self.obs_context_enc(obs_flat)
        comp_feat = torch.cat([z_obs, s_consensus], dim=-1)

        imp_emb = self.emb_imp_2(F.gelu(self.emb_imp_norm(self.emb_imp_1(comp_feat))))
        evid_raw = self.evid_imp_2(self.evid_imp_drop(F.gelu(self.evid_imp_norm(self.evid_imp_1(comp_feat)))))
        imp_logp = F.log_softmax(evid_raw[:, :, : self.output_size], dim=-1)
        imp_var = F.softplus(evid_raw[:, :, self.output_size :].clamp(-4.0, 4.0))

        return s_stack, v_stack, s_consensus, imp_emb, imp_logp, imp_var

    def compute_privileged_distillation_loss(
        self,
        emb_stack: torch.Tensor,
        mean_probs: torch.Tensor,
        cal_logp: torch.Tensor,
        full_avail: torch.Tensor,
        y: torch.Tensor,
    ) -> torch.Tensor:
        """Single-pass vectorized Drop-1 & Drop-2 Privileged Evidential Distillation."""
        if not self.ablation.use_evidential_imp or self.num_modalities < 2:
            return emb_stack.new_zeros(())

        bsz = emb_stack.shape[0]
        device = emb_stack.device
        rel_active = (self.val_reliability > 0.015).unsqueeze(0).expand(bsz, -1)
        obs_active = full_avail & rel_active
        n_act = obs_active.sum(dim=1)

        # Sample mixed Drop-1 (60%) and Drop-2 (40% where >=3 active) in ONE vectorized tensor mask (zero CPU sync!)
        rand_s = torch.rand((bsz, self.num_modalities), device=device).masked_fill(~obs_active, -1.0)
        k_top = min(2, self.num_modalities)
        top_idx = torch.topk(rand_s, k=k_top, dim=1).indices
        d1 = F.one_hot(top_idx[:, 0], num_classes=self.num_modalities).bool()
        if k_top == 2:
            want2 = (torch.rand(bsz, device=device) < 0.40) & (n_act >= 3)
            d2 = d1 | F.one_hot(top_idx[:, 1], num_classes=self.num_modalities).bool()
            drop_mask = torch.where(want2.unsqueeze(1), d2, d1) & (n_act >= 2).unsqueeze(1)
        else:
            drop_mask = d1 & (n_act >= 2).unsqueeze(1)

        masked_avail = obs_active & (~drop_mask)
        true_llr = (cal_logp - self.log_prior.view(1, 1, -1)).detach()
        true_probs = mean_probs.detach()
        true_emb = emb_stack.detach()

        _, _, _, imp_emb, imp_logp, imp_var = self._run_completer(true_emb, true_probs, masked_avail)
        imp_llr = imp_logp - self.log_prior.view(1, 1, -1)

        dm_f = drop_mask.to(emb_stack.dtype)
        denom = dm_f.sum().clamp_min(1.0)

        kl_per = (true_probs * (torch.log(true_probs.clamp_min(1e-7)) - imp_logp)).sum(dim=-1)
        kl_loss = (kl_per * dm_f).sum() / denom

        sq_err = (imp_llr - true_llr).pow(2).mean(dim=-1)
        var_s = imp_var.squeeze(-1) + 0.05
        het_nll = (0.5 * (sq_err / var_s + torch.log(var_s)) * dm_f).sum() / denom

        mse_e = (F.mse_loss(imp_emb, true_emb, reduction="none").mean(dim=-1) * dm_f).sum() / denom

        ce_per = F.nll_loss(
            imp_logp.reshape(-1, self.output_size),
            y.unsqueeze(1).expand(-1, self.num_modalities).reshape(-1),
            reduction="none",
        ).reshape(bsz, self.num_modalities)
        ce_imp = (ce_per * dm_f).sum() / denom

        return 0.35 * kl_loss + 0.12 * het_nll + 0.15 * mse_e + 0.25 * ce_imp

    def forward(
        self,
        emb_stack: torch.Tensor,
        sub_logits_stack: torch.Tensor,
        available_mask: torch.Tensor | None = None,
        y: torch.Tensor | None = None,
        apply_missing_calibration: bool = True,
    ) -> dict[str, torch.Tensor]:
        bsz = emb_stack.shape[0]
        device = emb_stack.device
        zero = emb_stack.new_zeros(())

        if available_mask is None:
            raw_avail = torch.ones((bsz, self.num_modalities), dtype=torch.bool, device=device)
        else:
            raw_avail = available_mask.to(device=device, dtype=torch.bool)
            if raw_avail.ndim == 1:
                raw_avail = raw_avail.unsqueeze(0).expand(bsz, -1).clone()

        avail, _ = self._effective_mask(bsz, device, raw_avail)
        if self.isolate_masked:
            if not raw_avail.any(dim=1).all():
                raise ValueError("At least one observed modality is required per sample")
            # Never expose a naturally missing value, even to the auxiliary teacher.
            emb_stack = emb_stack.masked_fill(~raw_avail.unsqueeze(-1), 0.0)
            sub_logits_stack = sub_logits_stack.masked_fill(~raw_avail[:, :, None, None], 0.0)
        temps = self.aux_temperatures.view(1, self.num_modalities, 1, 1).clamp_min(0.25)
        cal_sub = sub_logits_stack / temps

        unc = self.three_way_uncertainty(
            cal_sub.detach(), avail, self.val_reliability, self.output_size, eye_off=self.eye_off
        )
        cal_logp = unc["cal_logp"]
        mean_probs = unc["mean_probs"]
        alea_cert = unc["alea_cert"]
        alea_unc = unc["alea_unc"]
        epi_unc = unc["epi_unc"]
        if self.isolate_masked:
            # The MoE router also reads the per-modality vector directly.
            epi_unc = epi_unc.masked_fill(~avail.unsqueeze(-1), 0.0)
            alea_cert = alea_cert.masked_fill(~avail.unsqueeze(-1), 0.0)
        mod_conflict = unc["mod_conflict"]
        global_conflict = unc["global_conflict"]
        total_unc = unc["total_unc"]

        if self.num_modalities == 1:
            w = torch.ones((bsz, 1), device=device, dtype=emb_stack.dtype)
            return {
                "logits": cal_logp[:, 0, :],
                "modality_weights": w,
                "additive_gains": w,
                "aleatoric_uncertainty": alea_unc.squeeze(-1),
                "epistemic_uncertainty": epi_unc.squeeze(-1),
                "inter_modal_conflict": global_conflict.squeeze(-1),
                "total_uncertainty": total_unc.squeeze(-1),
                "pair_synergy_weights": w,
                "moe_weights": w,
                "aux_fusion_loss": zero,
                "available_mask": avail,
                "latent_embedding": emb_stack[:, 0, :],
            }

        aux_fusion_loss = zero
        rel_active = (self.val_reliability > 0.015).unsqueeze(0).expand(bsz, -1)
        impute_mask = (~avail) & rel_active
        avail_f = avail.to(emb_stack.dtype)

        # 1. PID Decomposition & Heteroscedastic Evidential Completion
        s_stack, v_stack, s_consensus, imp_emb, imp_logp, imp_var = self._run_completer(
            emb_stack, mean_probs, avail
        )
        if self.training:
            s_norm = F.normalize(s_stack, dim=-1)
            sc_norm = F.normalize(s_consensus.detach(), dim=-1).unsqueeze(1)
            align_l = ((1.0 - (s_norm * sc_norm).sum(dim=-1)) * avail_f).sum() / avail_f.sum().clamp_min(1.0)
            v_norm = F.normalize(v_stack, dim=-1)
            ortho_l = ((s_norm * v_norm).sum(dim=-1).pow(2) * avail_f).sum() / avail_f.sum().clamp_min(1.0)
            aux_fusion_loss = aux_fusion_loss + 0.05 * align_l + 0.03 * ortho_l

            if self.ablation.use_evidential_imp and y is not None:
                aux_fusion_loss = aux_fusion_loss + self.compute_privileged_distillation_loss(
                    emb_stack, mean_probs, cal_logp, raw_avail, y
                )

        if self.ablation.use_evidential_imp:
            eff_tokens = torch.where(impute_mask.unsqueeze(-1), imp_emb, emb_stack)
            v_imp = self.specific_norm(self.specific_proj(imp_emb))
            var_disc = 1.0 / (1.0 + F.softplus(self.imp_var_scale_raw) * imp_var)
            eff_v = torch.where(impute_mask.unsqueeze(-1), v_imp * var_disc, v_stack)
            active_tok_mask = avail | impute_mask
            attn_pad = ~active_tok_mask
        else:
            eff_tokens = emb_stack
            eff_v = v_stack
            var_disc = torch.zeros_like(imp_var)
            active_tok_mask = avail
            attn_pad = ~avail

        # 2. Cross-Modal Context Attention
        assert self.cross_modal_attn is not None and self.uncertainty_gate is not None
        tokens = eff_tokens + self.modality_embeddings
        ctx_tokens = self.cross_modal_attn(tokens, src_key_padding_mask=attn_pad)

        # 3. Exact Prior-Subtracted Bayes-LLR Accumulation (Observed + Variance-Discounted Imputed)
        gate_in = torch.cat([ctx_tokens, alea_cert, epi_unc, mod_conflict], dim=-1)
        sample_delta = 0.8 * torch.tanh(self.uncertainty_gate(gate_in).squeeze(-1))
        epi_pen = -F.softplus(self.epistemic_scale_raw) * epi_unc.squeeze(-1)
        conf_pen = -F.softplus(self.conflict_scale_raw) * mod_conflict.squeeze(-1) if self.ablation.use_conflict_synergy else zero

        obs_llr = cal_logp - self.log_prior.view(1, 1, -1)
        imp_llr = imp_logp - self.log_prior.view(1, 1, -1)

        class_delta = None
        if self.ablation.use_bayes_llr:
            base_gain = F.softplus(self.modality_gain_raw).unsqueeze(0)
            patient_mod = torch.exp(0.35 * (sample_delta + epi_pen + conf_pen)).clamp(0.4, 2.0)
            obs_gains = base_gain * patient_mod * avail_f

            if self.ablation.use_evidential_imp:
                eta_imp = torch.sigmoid(self.imp_strength_raw)
                imp_gains = eta_imp * base_gain * var_disc.squeeze(-1) * impute_mask.to(emb_stack.dtype)
            else:
                imp_gains = torch.zeros_like(obs_gains)

            total_gains = obs_gains + imp_gains
            modality_weights = total_gains / total_gains.sum(dim=-1, keepdim=True).clamp_min(1e-6)
            evidence_logits = (
                self.log_prior.unsqueeze(0)
                + (obs_llr * obs_gains.unsqueeze(-1)).sum(dim=1)
                + (imp_llr * imp_gains.unsqueeze(-1)).sum(dim=1)
            )
            if self.class_map is not None:
                # Class-specific evidence can rescue a class overlooked by a
                # globally weak scalar gate. Keep uncertainty attenuation, but
                # do not shrink the correction by the global Kish gain twice.
                correction_input = obs_llr * (patient_mod * avail_f).unsqueeze(-1)
                if self.ablation.use_evidential_imp:
                    correction_input = correction_input + imp_llr * imp_gains.unsqueeze(-1)
                class_delta = self.class_map(correction_input)
                evidence_logits = evidence_logits + class_delta.sum(dim=1)
                if self.training:
                    aux_fusion_loss = aux_fusion_loss + self.evidence_l2 * self.class_map.penalty()
        else:
            rel_prior = self.val_reliability.unsqueeze(0)
            gate_scores = 4.0 * rel_prior + epi_pen + sample_delta + self.modality_gain_raw.unsqueeze(0)
            gate_scores = gate_scores.masked_fill(~avail, -1e9)
            modality_weights = torch.softmax(gate_scores, dim=-1)
            total_gains = modality_weights
            evidence_logits = self.log_prior.unsqueeze(0) + (obs_llr * modality_weights.unsqueeze(-1)).sum(dim=1)

        # 4. Vectorized Conflict-Gated Pairwise Bilinear Synergy MoE
        ctx_pool = (ctx_tokens * modality_weights.unsqueeze(-1)).sum(dim=1)
        if self.ablation.use_conflict_synergy and self.num_pairs > 0:
            assert self.general_synergy_expert is not None and self.synergy_router is not None
            va = self.syn_proj_a(eff_v)
            vb = self.syn_proj_b(eff_v)
            pair_stack = self.syn_pair_norm(va[:, self.pair_i] * vb[:, self.pair_j]) + self.pair_embeddings
            pair_mask = active_tok_mask[:, self.pair_i] & active_tok_mask[:, self.pair_j]

            epi_bar = (epi_unc.squeeze(-1) * modality_weights).sum(dim=-1, keepdim=True)
            q_syn = self.syn_query(torch.cat([s_consensus, global_conflict, epi_bar], dim=-1))
            attn_logits = (pair_stack * q_syn.unsqueeze(1)).sum(dim=-1) / math.sqrt(float(self.d_half))
            has_pair = pair_mask.any(dim=1, keepdim=True)
            safe_pmask = torch.where(has_pair, pair_mask, torch.ones_like(pair_mask))
            attn_logits = attn_logits.masked_fill(~safe_pmask, -1e9)
            pair_attn = torch.softmax(attn_logits, dim=-1) * has_pair.to(emb_stack.dtype)
            h_syn = (pair_stack * pair_attn.unsqueeze(-1)).sum(dim=1)

            syn_feat = self.syn_drop(
                self.syn_in_norm(torch.cat([h_syn, s_consensus, ctx_pool, mod_conflict.squeeze(-1), global_conflict], dim=-1))
            )
            gen_syn = self.general_synergy_expert(syn_feat)

            router_in = torch.cat(
                [s_consensus, avail_f, epi_unc.squeeze(-1), mod_conflict.squeeze(-1), global_conflict], dim=-1
            )
            raw_r = self.synergy_router(router_in)
            top2_vals, top2_idx = torch.topk(raw_r, k=min(2, self.num_experts), dim=-1)
            top2_w = torch.softmax(top2_vals, dim=-1)
            moe_weights = torch.zeros_like(raw_r).scatter_(1, top2_idx, top2_w)

            spec_h = self.syn_drop(F.gelu(self.spec_fc1(syn_feat)))
            spec_stack = self.spec_fc2(spec_h)
            spec_syn = (spec_stack * moe_weights.unsqueeze(-1)).sum(dim=1)

            synergy_logits = 0.5 * gen_syn + 0.5 * spec_syn
            conflict_amp = 1.0 + F.softplus(self.conflict_amp_raw) * global_conflict
            logits = (
                evidence_logits
                + F.softplus(self.synergy_scale_raw) * conflict_amp * synergy_logits
                + self.class_bias.unsqueeze(0)
            )

            if self.training:
                soft_r = torch.softmax(raw_r, dim=-1).mean(dim=0)
                target_u = 1.0 / float(self.num_experts)
                aux_fusion_loss = aux_fusion_loss + 0.04 * float(self.num_experts) * (soft_r - target_u).pow(2).sum()
        else:
            logits = evidence_logits + self.class_bias.unsqueeze(0)
            pair_attn = torch.zeros((bsz, max(1, self.num_pairs)), device=device, dtype=emb_stack.dtype)
            moe_weights = torch.ones((bsz, 1), device=device, dtype=emb_stack.dtype)

        if self.missing_scale is not None and not self.training and apply_missing_calibration:
            count = (~raw_avail).sum(dim=1)
            row = int(self.ablation.use_evidential_imp)
            scale = self.missing_scale[row, count.clamp_max(2)]
            logits = logits * torch.where(count <= 2, scale, 1.0).unsqueeze(-1)

        return {
            "logits": logits,
            **({"class_evidence_delta": class_delta} if class_delta is not None else {}),
            "modality_weights": modality_weights,
            "additive_gains": total_gains,
            "aleatoric_uncertainty": alea_unc.squeeze(-1),
            "epistemic_uncertainty": epi_unc.squeeze(-1),
            "inter_modal_conflict": global_conflict.squeeze(-1),
            "mod_conflict": mod_conflict.squeeze(-1),
            "total_uncertainty": total_unc.squeeze(-1),
            "pair_synergy_weights": pair_attn,
            "moe_weights": moe_weights,
            "aux_fusion_loss": aux_fusion_loss,
            "available_mask": avail,
            "latent_embedding": ctx_pool,
        }
