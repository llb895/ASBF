"""P1 E1 Controlled Dimension-Asymmetry 2x2 Factorial Experiment on Official ROSMAP (200/200/200).

Isolates the exact causal effects of:
  Factor 1: Stopping Clock     {Uniform shared stopping epoch  vs  Async independent per-branch stopping}
  Factor 2: Width Scaling (muP){Uniform AdamW LR/WD            vs  Width-scaled AdamW LR/WD (s_m = sqrt(d_m/64))}

Across:
  - Asymmetry Ratios: 1x (200), 10x (2,000), 40x (8,000) on modality 0 (mRNA), keeping Methy=200 & miRNA=200 fixed
  - Expansion Types:  (1) Independent Gaussian Noise columns, (2) Correlated Redundant copies + light jitter
  - Plus true Joint-Clock E2E reference line!

Fixed across all 4 factorial cells (A, B, C, D): identical backbone, initialization, feature dropout, L1 sparsity,
batch order, optimizer, max epochs (60), and downstream reliability-weighted Bayes-LLR evaluation.
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

torch.set_num_threads(1)

WS = Path("./workspace")
R1 = WS / "results_route1"
OUT_TAB = R1 / "tables"
sys.path.insert(0, str(WS / "code"))

from asbf.model import DualGeometryEvidenceEncoder, EvidentialConflictSynergyFusion, ablation_for_variant
from asbf.public_data import load_or_create_public_splits, load_public_task
from asbf.trainer import TrainConfigHAGF, _prepare_modality_views
from asbf.metrics import binary_metrics
from asbf.utils import seed_everything
from asbf.preprocessing import CleanModalityScaler


def expand_modality_matrix(
    x_dev: np.ndarray,
    x_ind: np.ndarray,
    ratio: int,
    mode: str,
    seed: int,
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    d0 = x_dev.shape[1]
    target_d = d0 * ratio
    if ratio == 1:
        return x_dev.copy(), x_ind.copy(), [f"f_{i}" for i in range(d0)]
    extra = target_d - d0
    rng = np.random.default_rng(seed)
    if mode == "independent_noise":
        n_d = rng.normal(0.0, 1.0, size=(x_dev.shape[0], extra)).astype(np.float32)
        n_i = rng.normal(0.0, 1.0, size=(x_ind.shape[0], extra)).astype(np.float32)
    elif mode == "correlated_redundancy":
        # Linear combinations of random pairs of original columns + light noise (preserves true signal, inflates dim)
        idx1 = rng.integers(0, d0, size=extra)
        idx2 = rng.integers(0, d0, size=extra)
        w = rng.uniform(0.3, 0.7, size=(1, extra)).astype(np.float32)
        n_d = w * x_dev[:, idx1] + (1.0 - w) * x_dev[:, idx2] + rng.normal(0.0, 0.15, size=(x_dev.shape[0], extra)).astype(np.float32)
        n_i = w * x_ind[:, idx1] + (1.0 - w) * x_ind[:, idx2] + rng.normal(0.0, 0.15, size=(x_ind.shape[0], extra)).astype(np.float32)
    else:
        raise ValueError(mode)
    out_d = np.concatenate([x_dev, n_d], axis=1).astype(np.float32)
    out_i = np.concatenate([x_ind, n_i], axis=1).astype(np.float32)
    return out_d, out_i, [f"f_{i}" for i in range(target_d)]


def _branch_pgs_controlled(branch: nn.Module, input_size: int, cfg: TrainConfigHAGF, width_scale: bool) -> list[dict]:
    s = math.sqrt(max(64.0, float(input_size)) / 64.0) if width_scale else 1.0
    in_p, wide_p, other_p, no_wd = [], [], [], []
    for n, p in branch.named_parameters():
        if not p.requires_grad:
            continue
        if p.ndim <= 1 or "bias" in n or "norm" in n or "gate_alpha" in n:
            no_wd.append(p)
        elif "wide_skip" in n:
            wide_p.append(p)
        elif "col_proj" in n or "shape_proj" in n or "in_proj" in n:
            in_p.append(p)
        else:
            other_p.append(p)
    return [
        {"params": in_p, "lr": cfg.learning_rate / s, "weight_decay": cfg.weight_decay * s},
        {"params": wide_p, "lr": cfg.learning_rate / s, "weight_decay": 0.15 * s},
        {"params": other_p, "lr": cfg.learning_rate, "weight_decay": cfg.weight_decay},
        {"params": no_wd, "lr": cfg.learning_rate, "weight_decay": 0.0},
    ]


def _softmax_np(z: np.ndarray) -> np.ndarray:
    z = z - z.max(axis=-1, keepdims=True)
    ez = np.exp(z)
    return ez / ez.sum(axis=-1, keepdims=True)


def run_controlled_e1(device: torch.device, max_repeats: int = 2, max_epochs: int = 60):
    cfg = TrainConfigHAGF(**json.loads((WS / "code" / "configs" / "hagf_if_frozen.json").read_text(encoding="utf-8")))
    ablation = ablation_for_variant("full")
    dev, ind = load_public_task(WS / "public_datasets", "ROSMAP")
    splits_all = load_or_create_public_splits(WS, "ROSMAP", dev, repeats=5)
    splits = [sp for sp in splits_all if int(sp["repeat"]) <= max_repeats]
    mod_names = list(dev.modality_names)  # ('mRNA', 'Methy', 'miRNA')
    M = len(mod_names)
    C = 2

    # Conditions: (ratio=1 shared baseline) + (ratio in [10, 40] x mode in [independent_noise, correlated_redundancy])
    conds = [
        (1, "symmetric_base"),
        (10, "independent_noise"),
        (40, "independent_noise"),
        (10, "correlated_redundancy"),
        (40, "correlated_redundancy"),
    ]
    rows = []

    for ratio, mode in conds:
        print(f"\n[E1 Controlled ROSMAP] === ratio={ratio}x | mode={mode} ===", flush=True)
        x0_d, x0_i, fn0 = expand_modality_matrix(dev.features[mod_names[0]], ind.features[mod_names[0]], ratio, mode, seed=202600 + ratio)
        raw_d = [x0_d, dev.features[mod_names[1]].copy(), dev.features[mod_names[2]].copy()]
        raw_i = [x0_i, ind.features[mod_names[1]].copy(), ind.features[mod_names[2]].copy()]
        fnames = [fn0, dev.feature_names[mod_names[1]], dev.feature_names[mod_names[2]]]
        in_sizes = [x.shape[1] for x in raw_d]
        av_d = dev.availability_matrix()
        av_i = ind.availability_matrix()
        shp_d, qul_d = _prepare_modality_views(raw_d, mod_names, fnames)
        shp_i, qul_i = _prepare_modality_views(raw_i, mod_names, fnames)

        # Accumulators across all 20 folds for A (Uniform+NoScale), B (Uniform+Scale), C (Async+NoScale), D (Async+Scale), and JointClock
        groups = ["A_Unif_NoScale", "B_Unif_WidthScale", "C_Async_NoScale", "D_Async_WidthScale", "Ref_JointClock_E2E"]
        oof_p = {g: np.zeros((len(dev.labels), C), dtype=np.float64) for g in groups}
        oof_cnt = np.zeros(len(dev.labels), dtype=np.float64)
        ind_p = {g: np.zeros((len(ind.labels), C), dtype=np.float64) for g in groups}
        best_ep_log = {g: {m: [] for m in range(M)} for g in ["A_Unif_NoScale", "B_Unif_WidthScale", "C_Async_NoScale", "D_Async_WidthScale"]}

        for sp in splits:
            seed = int(sp["split_seed"])
            tr_i, va_i, te_i = sp["train_idx"], sp["val_idx"], sp["test_idx"]
            sc_c = CleanModalityScaler(cfg.clip_value, cfg.soft_clip)
            sc_s = CleanModalityScaler(cfg.clip_value, cfg.soft_clip)
            sc_q = CleanModalityScaler(6.0, True)
            xc_tr, xc_va, xc_te, xc_in = sc_c.fit_transform_splits(raw_d, tr_i, va_i, te_i, raw_i, av_d, av_i)
            xs_tr, xs_va, xs_te, xs_in = sc_s.fit_transform_splits(shp_d, tr_i, va_i, te_i, shp_i, av_d, av_i)
            xq_tr, xq_va, xq_te, xq_in = sc_q.fit_transform_splits(qul_d, tr_i, va_i, te_i, qul_i, av_d, av_i)

            yt = torch.from_numpy(dev.labels[tr_i]).to(device=device, dtype=torch.long)
            yv = torch.from_numpy(dev.labels[va_i]).to(device=device, dtype=torch.long)
            crit = nn.CrossEntropyLoss(label_smoothing=cfg.label_smoothing)
            eval_crit = nn.CrossEntropyLoss()
            bs = min(cfg.batch_size, len(tr_i))

            # Train 2 trajectories per modality: width_scale=False (gives A & C!) and width_scale=True (gives B & D!)
            # Fixed feature_dropout=0.15 across all 4 factorial cells so ONLY stopping clock & width LR/WD scaling vary!
            for w_scale, g_unif, g_async in [
                (False, "A_Unif_NoScale", "C_Async_NoScale"),
                (True, "B_Unif_WidthScale", "D_Async_WidthScale"),
            ]:
                # Store per-epoch val loss, test probs, and ind probs for each modality
                val_losses = np.zeros((M, max_epochs), dtype=np.float64)
                te_probs_ep = np.zeros((M, max_epochs, len(te_i), C), dtype=np.float64)
                in_probs_ep = np.zeros((M, max_epochs, len(ind.labels), C), dtype=np.float64)

                for m in range(M):
                    seed_everything(seed + 17 * (m + 1))
                    br = DualGeometryEvidenceEncoder(
                        input_size=in_sizes[m], output_size=C, modality_name=mod_names[m],
                        quality_dim=qul_d[m].shape[1], d_model=cfg.d_model,
                        num_submodels=cfg.num_submodels, num_layers=cfg.num_layers,
                        dropout=cfg.dropout, feature_dropout=0.15, ablation=ablation,
                    ).to(device)
                    opt = torch.optim.AdamW(_branch_pgs_controlled(br, in_sizes[m], cfg, w_scale), fused=(device.type == "cuda"))
                    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max_epochs, eta_min=cfg.learning_rate * 0.05)
                    gen = torch.Generator(device="cpu").manual_seed(seed + 17 * (m + 1))

                    xc_t_m, xs_t_m, xq_t_m = torch.from_numpy(xc_tr[m]).to(device), torch.from_numpy(xs_tr[m]).to(device), torch.from_numpy(xq_tr[m]).to(device)
                    xc_v_m, xs_v_m, xq_v_m = torch.from_numpy(xc_va[m]).to(device), torch.from_numpy(xs_va[m]).to(device), torch.from_numpy(xq_va[m]).to(device)
                    xc_e_m, xs_e_m, xq_e_m = torch.from_numpy(xc_te[m]).to(device), torch.from_numpy(xs_te[m]).to(device), torch.from_numpy(xq_te[m]).to(device)
                    xc_i_m, xs_i_m, xq_i_m = torch.from_numpy(xc_in[m]).to(device), torch.from_numpy(xs_in[m]).to(device), torch.from_numpy(xq_in[m]).to(device)

                    for ep in range(max_epochs):
                        br.train()
                        perm = torch.randperm(len(tr_i), generator=gen).to(device)
                        for s in range(0, len(tr_i), bs):
                            bi = perm[s : s + bs]
                            opt.zero_grad(set_to_none=True)
                            _, sl, rl, _ = br(xc_t_m[bi], xs_t_m[bi], xq_t_m[bi])
                            K = sl.shape[1]
                            loss = crit(sl.reshape(-1, C), yt[bi].unsqueeze(1).expand(-1, K).reshape(-1))
                            if cfg.div_loss_weight > 0:
                                loss = loss + cfg.div_loss_weight * rl
                            loss.backward()
                            nn.utils.clip_grad_norm_(br.parameters(), cfg.grad_clip_norm)
                            opt.step()
                        sched.step()
                        br.eval()
                        with torch.no_grad():
                            _, sv, _, _ = br(xc_v_m, xs_v_m, xq_v_m)
                            val_losses[m, ep] = float(eval_crit(sv.mean(dim=1), yv).item())
                            _, se, _, _ = br(xc_e_m, xs_e_m, xq_e_m)
                            te_probs_ep[m, ep] = torch.softmax(se.mean(dim=1), dim=-1).cpu().numpy()
                            _, si, _, _ = br(xc_i_m, xs_i_m, xq_i_m)
                            in_probs_ep[m, ep] = torch.softmax(si.mean(dim=1), dim=-1).cpu().numpy()

                # Uniform stopping epoch (minimum of mean val_loss across all 3 branches)
                ep_unif = int(np.argmin(val_losses.mean(axis=0)))
                # Async per-branch optimal stopping epoch
                ep_async = [int(np.argmin(val_losses[m])) for m in range(M)]
                for m in range(M):
                    best_ep_log[g_unif][m].append(ep_unif + 1)
                    best_ep_log[g_async][m].append(ep_async[m] + 1)

                # Fuse via identical equal-weight probability average across the 3 branches (pure Stage-1 factorial isolation!)
                oof_p[g_unif][te_i] += np.mean([te_probs_ep[m, ep_unif] for m in range(M)], axis=0)
                ind_p[g_unif] += np.mean([in_probs_ep[m, ep_unif] for m in range(M)], axis=0)
                oof_p[g_async][te_i] += np.mean([te_probs_ep[m, ep_async[m]] for m in range(M)], axis=0)
                ind_p[g_async] += np.mean([in_probs_ep[m, ep_async[m]] for m in range(M)], axis=0)

            # Reference: True Joint-Clock End-to-End
            seed_everything(seed)
            branches = nn.ModuleList([
                DualGeometryEvidenceEncoder(
                    input_size=in_sizes[m], output_size=C, modality_name=mod_names[m],
                    quality_dim=qul_d[m].shape[1], d_model=cfg.d_model,
                    num_submodels=cfg.num_submodels, num_layers=cfg.num_layers,
                    dropout=cfg.dropout, feature_dropout=0.15, ablation=ablation,
                ) for m in range(M)
            ]).to(device)
            fusion = EvidentialConflictSynergyFusion(
                num_modalities=M, output_size=C, d_model=cfg.d_model,
                num_experts=cfg.num_experts, num_heads=cfg.num_heads,
                dropout=cfg.fusion_dropout, modality_dropout=cfg.modality_dropout,
                drop2_prob=cfg.drop2_prob, ablation=ablation,
            ).to(device)
            fusion.val_reliability.fill_(0.5)
            opt_j = torch.optim.AdamW(list(branches.parameters()) + list(fusion.parameters()), lr=cfg.learning_rate, weight_decay=cfg.weight_decay, fused=(device.type == "cuda"))
            sched_j = torch.optim.lr_scheduler.CosineAnnealingLR(opt_j, T_max=max_epochs, eta_min=cfg.learning_rate * 0.05)
            gen_j = torch.Generator(device="cpu").manual_seed(seed)
            xc_t = [torch.from_numpy(a).to(device) for a in xc_tr]
            xs_t = [torch.from_numpy(a).to(device) for a in xs_tr]
            xq_t = [torch.from_numpy(a).to(device) for a in xq_tr]
            xc_v = [torch.from_numpy(a).to(device) for a in xc_va]
            xs_v = [torch.from_numpy(a).to(device) for a in xs_va]
            xq_v = [torch.from_numpy(a).to(device) for a in xq_va]
            xc_e = [torch.from_numpy(a).to(device) for a in xc_te]
            xs_e = [torch.from_numpy(a).to(device) for a in xs_te]
            xq_e = [torch.from_numpy(a).to(device) for a in xq_te]
            xc_i = [torch.from_numpy(a).to(device) for a in xc_in]
            xs_i = [torch.from_numpy(a).to(device) for a in xs_in]
            xq_i = [torch.from_numpy(a).to(device) for a in xq_in]
            av_t_g = torch.ones((len(tr_i), M), dtype=torch.bool, device=device)
            av_v_g = torch.ones((len(va_i), M), dtype=torch.bool, device=device)
            av_e_g = torch.ones((len(te_i), M), dtype=torch.bool, device=device)
            av_i_g = torch.ones((len(ind.labels), M), dtype=torch.bool, device=device)

            best_vl = float("inf")
            best_te_p, best_in_p = None, None
            for _ in range(max_epochs):
                branches.train(); fusion.train()
                perm = torch.randperm(len(tr_i), generator=gen_j).to(device)
                for s in range(0, len(tr_i), bs):
                    bi = perm[s : s + bs]
                    opt_j.zero_grad(set_to_none=True)
                    embs, subs, rsum = [], [], 0.0
                    for m in range(M):
                        em, sl, rl, _ = branches[m](xc_t[m][bi], xs_t[m][bi], xq_t[m][bi])
                        embs.append(em); subs.append(sl); rsum = rsum + rl
                    out = fusion(torch.stack(embs, 1), torch.stack(subs, 1), av_t_g[bi])
                    loss = crit(out["logits"], yt[bi]) + cfg.div_loss_weight * rsum / M
                    loss.backward()
                    nn.utils.clip_grad_norm_(list(branches.parameters()) + list(fusion.parameters()), cfg.grad_clip_norm)
                    opt_j.step()
                sched_j.step()
                branches.eval(); fusion.eval()
                with torch.no_grad():
                    ev, sv = [], []
                    for m in range(M):
                        e_, s_, _, _ = branches[m](xc_v[m], xs_v[m], xq_v[m])
                        ev.append(e_); sv.append(s_)
                    vl = float(eval_crit(fusion(torch.stack(ev, 1), torch.stack(sv, 1), av_v_g)["logits"], yv).item())
                    if vl < best_vl:
                        best_vl = vl
                        ee, se, ei, si = [], [], [], []
                        for m in range(M):
                            e_, s_, _, _ = branches[m](xc_e[m], xs_e[m], xq_e[m]); ee.append(e_); se.append(s_)
                            e2, s2, _, _ = branches[m](xc_i[m], xs_i[m], xq_i[m]); ei.append(e2); si.append(s2)
                        best_te_p = torch.softmax(fusion(torch.stack(ee, 1), torch.stack(se, 1), av_e_g)["logits"], dim=-1).cpu().numpy()
                        best_in_p = torch.softmax(fusion(torch.stack(ei, 1), torch.stack(si, 1), av_i_g)["logits"], dim=-1).cpu().numpy()
            oof_p["Ref_JointClock_E2E"][te_i] += best_te_p
            ind_p["Ref_JointClock_E2E"] += best_in_p
            oof_cnt[te_i] += 1.0

        n_f = len(splits)
        for g in groups:
            p_cv = oof_p[g] / np.maximum(oof_cnt[:, None], 1.0)
            p_in = ind_p[g] / n_f
            m_cv = binary_metrics(dev.labels, p_cv[:, 1])
            m_in = binary_metrics(ind.labels, p_in[:, 1])
            t_m0 = float(np.mean(best_ep_log[g][0])) if g in best_ep_log else np.nan
            t_m1 = float(np.mean(best_ep_log[g][1])) if g in best_ep_log else np.nan
            rows.append({
                "ratio": ratio, "mode": mode, "group": g,
                "cv_nll": float(m_cv["log_loss"]), "cv_auc": float(m_cv["auc"]),
                "ind_nll": float(m_in["log_loss"]), "ind_auc": float(m_in["auc"]), "ind_ece": float(m_in["ece"]),
                "mean_t_star_mRNA": round(t_m0, 1) if not math.isnan(t_m0) else np.nan,
                "mean_t_star_Methy": round(t_m1, 1) if not math.isnan(t_m1) else np.nan,
            })
            print(f"  {g:20s} | CV_NLL={m_cv['log_loss']:.4f} AUC={m_cv['auc']:.4f} | IND_NLL={m_in['log_loss']:.4f} AUC={m_in['auc']:.4f} ECE={m_in['ece']:.4f} | t*_mRNA={t_m0:.1f} t*_Methy={t_m1:.1f}", flush=True)

    df = pd.DataFrame(rows)
    df.to_csv(OUT_TAB / "table_e1_rosmap_controlled_2x2.csv", index=False)
    print("\n[E1 Controlled 2x2 Saved!]", OUT_TAB / "table_e1_rosmap_controlled_2x2.csv", flush=True)


def main():
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"Running P1 E1 Controlled ROSMAP 2x2 on {device}", flush=True)
    run_controlled_e1(device, max_repeats=2, max_epochs=60)


if __name__ == "__main__":
    main()
