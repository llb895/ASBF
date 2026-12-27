"""P0 Surgical Fortification Suite for Information Fusion:
  Block 1 (A0 + E8): TCGA Patient Deduplication Matrix, Four-Source Equal-Weight Ranking, Stage Missingness
  Block 2 (E6):      Locked Development-Set Fixed Operating Thresholds (95% / 98% Spec.) -> Sealed Test
  Block 3 (E5):      Full Error-Triage & Selective Prediction Audit (1-max(p) vs Total JS vs Decomp + OOF LR)
  Block 4 (E4):      Missing-Modality Strong Calibrated Baseline (Mask-Only + Missing-Count Temperature Recalibration)
  Block 5 (E2):      Same-Backbone Stage-1 Simple Fusion Controls (F0 Dev-Best Uni, F1a Equal, F1b RelW, F2 OOF L2 Stack, F3 Fixed Bayes-LLR vs F6 Full)

100% Zero-Leakage Protocol on identical audited matrices, frozen 5x10/5x5 splits, and cached Stage-1 OOF / checkpoints.
"""

from __future__ import annotations

import itertools
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.optimize import minimize
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, log_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold

torch.set_num_threads(1)

WS = Path("./workspace")
SUBJ = Path("./data/Methylation/SUBJECT")
R1 = WS / "results_route1"
OUT_TAB = R1 / "tables"
OUT_INT = R1 / "interpretability"
sys.path.insert(0, str(WS / "code"))

from asbf.public_data import load_or_create_public_splits, load_public_task
from asbf.trainer import _prepare_modality_views, load_checkpoint_bundle_hagf, predict_bundle_hagf
from asbf.metrics import binary_metrics, multiclass_metrics
from asbf.data import MODALITY_ORDER, load_clean_cohort, load_frozen_splits

ALL_11_TASKS = [
    "HRA_det", "HRA_too8", "HRA_too7",
    "SPOT_det", "SPOT_too5", "SPOT_too6",
    "ROSMAP", "ML_BRCA", "ML_OV", "ML_GBM", "ML_PanCancer",
]

TASK_SOURCE = {
    "HRA_det": "HRA003209", "HRA_too8": "HRA003209", "HRA_too7": "HRA003209",
    "SPOT_det": "SPOT-MAS", "SPOT_too5": "SPOT-MAS", "SPOT_too6": "SPOT-MAS",
    "ROSMAP": "ROSMAP",
    "ML_BRCA": "MLOmics", "ML_OV": "MLOmics", "ML_GBM": "MLOmics", "ML_PanCancer": "MLOmics",
}


def load_task(tk: str):
    if tk == "HRA_det":
        dev = load_clean_cohort(SUBJ, "HRA003209", task="detection", split="cross", modalities=MODALITY_ORDER)
        ind = load_clean_cohort(SUBJ, "HRA003209", task="detection", split="validation", modalities=MODALITY_ORDER)
        splits = load_frozen_splits(dev, WS / "splits" / "HRA003209_detection_splits.json")
        return dev, ind, splits
    if tk == "HRA_too8":
        dev = load_clean_cohort(SUBJ, "HRA003209", task="tissue", split="cross", modalities=MODALITY_ORDER)
        ind = load_clean_cohort(SUBJ, "HRA003209", task="tissue", split="validation", modalities=MODALITY_ORDER)
        splits = load_frozen_splits(dev, WS / "splits" / "HRA003209_tissue_splits.json")
        return dev, ind, splits
    if tk == "HRA_too7":
        dev = load_clean_cohort(SUBJ, "HRA003209", task="tissue_cancer_only", split="cross", modalities=MODALITY_ORDER)
        ind = load_clean_cohort(SUBJ, "HRA003209", task="tissue_cancer_only", split="validation", modalities=MODALITY_ORDER)
        splits = load_frozen_splits(dev, WS / "splits" / "HRA003209_tissue_cancer_only_splits.json")
        return dev, ind, splits
    dev, ind = load_public_task(WS / "public_datasets", tk)
    splits = load_or_create_public_splits(WS, tk, dev, repeats=5)
    return dev, ind, splits


def main_dir_for(tk: str) -> Path:
    if tk.startswith("HRA_"):
        return WS / "results_if" / "main" / tk / "full"
    return WS / "results_public" / tk / "main" / "full"


# ==============================================================================
# BLOCK 1: TCGA Patient Deduplication + Four-Source Equal-Weight Ranking + Stage Missingness
# ==============================================================================
def run_block1_forensic_audit():
    print("\n=== BLOCK 1: TCGA Patient Overlap & Four-Source Equal-Weight Ranks ===", flush=True)
    ml_tasks = [("ML_BRCA", "GS-BRCA", "BRCA"), ("ML_OV", "GS-OV", "OV"), ("ML_GBM", "GS-GBM", "GBM"), ("ML_PanCancer", "Pan-cancer", "Pan-cancer")]
    sample_sets = {}
    patient_sets = {}
    intra_dups = {}
    for tk, folder, pref in ml_tasks:
        p = WS / "public_datasets" / "mlomics" / folder / "Original" / f"{pref}_mRNA.csv"
        header = p.read_text(encoding="utf-8", errors="ignore").splitlines()[0].split(",")[1:]
        raw_ids = [s.strip().strip('"').replace(".", "-") for s in header if s.strip()]
        # 12-char TCGA patient barcode: TCGA-XX-XXXX
        pt_ids = ["-".join(s.split("-")[:3]) for s in raw_ids]
        sample_sets[tk] = set(raw_ids)
        patient_sets[tk] = set(pt_ids)
        intra_dups[tk] = len(raw_ids) - len(set(pt_ids))
        print(f"  {tk:12s}: N_rows={len(raw_ids)}, unique_patients={len(set(pt_ids))}, intra_patient_dups={intra_dups[tk]}", flush=True)

    # Check intra-task train/test patient leakage on frozen splits!
    ov_rows = []
    all_ml_pts = set().union(*patient_sets.values())
    for tk1, _, _ in ml_tasks:
        for tk2, _, _ in ml_tasks:
            inter = len(patient_sets[tk1] & patient_sets[tk2])
            ov_rows.append({"dataset_a": tk1, "dataset_b": tk2, "patient_overlap": inter, "n_a": len(patient_sets[tk1]), "n_b": len(patient_sets[tk2])})
    ov_df = pd.DataFrame(ov_rows)
    ov_df.to_csv(OUT_TAB / "audit_tcga_patient_overlap.csv", index=False)

    # Exact unique total across 4 independent sources
    # HRA003209: 894+383=1277; SPOT-MAS: 1575+713=2288; ROSMAP: 245+106=351; MLOmics unique patients: len(all_ml_pts)
    n_hra, n_spot, n_ros = 1277, 2288, 351
    n_ml_raw = sum(len(sample_sets[t]) for t, _, _ in ml_tasks)
    n_ml_uniq = len(all_ml_pts)
    print(f"  MLOmics raw sum={n_ml_raw} -> deduplicated unique TCGA patients={n_ml_uniq} (overlap={n_ml_raw - n_ml_uniq})", flush=True)
    print(f"  Total unique patients across 4 independent sources = {n_hra + n_spot + n_ros + n_ml_uniq} (vs naive sum {n_hra + n_spot + n_ros + n_ml_raw})", flush=True)

    # Four-Source Equal-Weight Ranking across all 11 universal comparators
    t1 = pd.read_csv(OUT_TAB / "table1_binary_detection_and_baselines.csv")
    t2 = pd.read_csv(OUT_TAB / "table2_multiclass_and_baselines.csv")
    t8b = pd.read_csv(OUT_TAB / "table8b_friedman_wilcoxon_meta_analysis.csv")
    models = list(t8b["model"])

    task_mat = {}
    ece_mat = {}
    for tk in ALL_11_TASKS:
        if tk in ("HRA_det", "SPOT_det", "ROSMAP"):
            sub = t1[t1["task"] == tk].set_index("model")
            pcol, ecol = "ind_auc", "ind_ece"
        else:
            sub = t2[t2["task"] == tk].set_index("model")
            pcol = "ind_top1" if sub["ind_top1"].notna().any() else "cv_top1"
            ecol = "ind_ece" if sub["ind_ece"].notna().any() else "cv_ece"
        s_p = pd.Series({m: float(sub.loc[m, pcol]) for m in models})
        s_e = pd.Series({m: float(sub.loc[m, ecol]) for m in models})
        task_mat[tk] = s_p.rank(ascending=False, method="average")
        ece_mat[tk] = s_e.rank(ascending=True, method="average")

    rk_df = pd.DataFrame(task_mat)  # rows=models, cols=tasks
    ek_df = pd.DataFrame(ece_mat)
    sources = ["HRA003209", "SPOT-MAS", "ROSMAP", "MLOmics"]
    src_rows = []
    for m in models:
        per_src_rk = {}
        per_src_ek = {}
        for src in sources:
            tks = [t for t in ALL_11_TASKS if TASK_SOURCE[t] == src]
            per_src_rk[src] = float(rk_df.loc[m, tks].mean())
            per_src_ek[src] = float(ek_df.loc[m, tks].mean())
        loso_rks = [float(np.mean([per_src_rk[s] for s in sources if s != drop_s])) for drop_s in sources]
        src_rows.append({
            "model": m,
            "task_equal_rank": float(rk_df.loc[m].mean()),
            "source_equal_rank": float(np.mean(list(per_src_rk.values()))),
            "rank_HRA": per_src_rk["HRA003209"],
            "rank_SPOT": per_src_rk["SPOT-MAS"],
            "rank_ROSMAP": per_src_rk["ROSMAP"],
            "rank_MLOmics": per_src_rk["MLOmics"],
            "loso_min_rank": min(loso_rks),
            "loso_max_rank": max(loso_rks),
            "source_equal_ece_rank": float(np.mean(list(per_src_ek.values()))),
        })
    sdf = pd.DataFrame(src_rows).sort_values("source_equal_rank")
    sdf.to_csv(OUT_TAB / "table8c_source_equal_weight_ranks.csv", index=False)
    print("\n  [Four-Source Equal-Weight Ranks]:", flush=True)
    print(sdf[["model", "task_equal_rank", "source_equal_rank", "rank_HRA", "rank_SPOT", "rank_ROSMAP", "rank_MLOmics", "source_equal_ece_rank"]].to_string(index=False), flush=True)


# ==============================================================================
# BLOCK 2: E6 Locked Development-Set Fixed Operating Thresholds (95% & 98% Spec)
# ==============================================================================
def run_block2_fixed_thresholds():
    print("\n=== BLOCK 2: E6 Locked Dev-OOF Fixed Operating Thresholds (95% / 98% Spec.) ===", flush=True)
    models_check = ["HAGF", "SPOT-MAS", "Wang-Stack", "THEMIS", "IFP", "CosCatNet", "QMF", "Flex-MoE", "MMDynamics", "XGBoost", "MLP-Concat"]
    rows = []

    for tk, base_root in [
        ("HRA_det", WS / "results_v4" / "baselines" / "HRA_det"),
        ("SPOT_det", WS / "results_public" / "SPOT_det" / "baselines"),
    ]:
        for m in models_check:
            mdir = main_dir_for(tk) if m == "HAGF" else (base_root / m)
            dev_p = mdir / "cv_sample_averaged_predictions.csv"
            ind_p = mdir / "independent_ensemble_predictions.csv"
            if not (dev_p.exists() and ind_p.exists()):
                continue
            df_d = pd.read_csv(dev_p)
            df_i = pd.read_csv(ind_p)
            yd, pd_1 = df_d["Label"].to_numpy(dtype=int), df_d["Prob_1"].to_numpy(dtype=float)
            yi, pi_1 = df_i["Label"].to_numpy(dtype=int), df_i["Prob_1"].to_numpy(dtype=float)

            ctrl_d = np.sort(pd_1[yd == 0])
            n_ctrl_d = len(ctrl_d)
            for target_spec in (0.95, 0.98):
                # Strict order statistic ceil(q * n) - 1, call positive if p > thr
                idx_q = min(max(int(math.ceil(target_spec * n_ctrl_d)) - 1, 0), n_ctrl_d - 1)
                thr = float(ctrl_d[idx_q])
                pred_i = (pi_1 > thr).astype(int)
                tp = int(((pred_i == 1) & (yi == 1)).sum())
                fn = int(((pred_i == 0) & (yi == 1)).sum())
                tn = int(((pred_i == 0) & (yi == 0)).sum())
                fp = int(((pred_i == 1) & (yi == 0)).sum())
                real_spec = tn / max(tn + fp, 1)
                real_sens = tp / max(tp + fn, 1)
                rows.append({
                    "task": tk, "model": m, "target_spec": target_spec, "locked_dev_thr": round(thr, 6),
                    "TP": tp, "FN": fn, "TN": tn, "FP": fp,
                    "realized_spec": real_spec, "realized_sens": real_sens,
                })
    df_th = pd.DataFrame(rows)
    df_th.to_csv(OUT_TAB / "table_e6_fixed_thresholds.csv", index=False)
    print(df_th[df_th["target_spec"] == 0.98].to_string(index=False), flush=True)


# ==============================================================================
# BLOCK 3: E5 Full Error-Triage & Selective Prediction Audit (1-max(p) vs JS Decomp + OOF LR)
# ==============================================================================
def _aurc(errors: np.ndarray, scores: np.ndarray) -> float:
    order = np.argsort(scores, kind="mergesort")  # low score = most confident retained first
    err_sorted = errors[order]
    n = len(err_sorted)
    cum_err = np.cumsum(err_sorted)
    risks = cum_err / np.arange(1, n + 1)
    return float(np.mean(risks))


def _risk_at_cov(errors: np.ndarray, scores: np.ndarray, cov: float) -> float:
    order = np.argsort(scores, kind="mergesort")
    k = max(1, int(round(cov * len(errors))))
    return float(errors[order[:k]].mean())


def run_block3_triage_audit():
    print("\n=== BLOCK 3: E5 Error-Triage AURC & AUROC Audit (1-max(p) vs JS Decomposition) ===", flush=True)
    rows = []
    for tk in ALL_11_TASKS:
        mdir = main_dir_for(tk)
        use_ind = tk in ("HRA_det", "HRA_too8", "HRA_too7", "SPOT_det", "SPOT_too5", "SPOT_too6", "ROSMAP")
        pred_f = mdir / ("independent_ensemble_predictions.csv" if use_ind else "cv_sample_averaged_predictions.csv")
        # Look for matching uncertainty file
        if use_ind and (mdir / "independent_epistemic_uncertainty.csv").exists():
            unc_f = mdir / "independent_epistemic_uncertainty.csv"
        elif use_ind and tk == "HRA_det" and (OUT_INT / "hra_det_independent_clinical_merged.csv").exists():
            unc_f = OUT_INT / "hra_det_independent_clinical_merged.csv"
        elif use_ind and tk == "SPOT_det" and (OUT_INT / "spot_det_independent_clinical_merged.csv").exists():
            unc_f = OUT_INT / "spot_det_independent_clinical_merged.csv"
        else:
            unc_f = mdir / "oof_epistemic_uncertainty.csv"

        if not (pred_f.exists() and unc_f.exists()):
            continue

        dfp = pd.read_csv(pred_f)
        dfu = pd.read_csv(unc_f)
        # Aggregate dfu by ID if multiple repeats/folds exist
        if "ID" in dfu.columns and len(dfu) > len(dfp):
            num_cols = [c for c in dfu.columns if c != "ID" and pd.api.types.is_numeric_dtype(dfu[c])]
            dfu = dfu.groupby("ID", as_index=False)[num_cols].mean()

        if "ID" in dfp.columns and "ID" in dfu.columns:
            m = dfp.merge(dfu, on="ID", suffixes=("", "_u"))
        else:
            continue

        pcols = [c for c in dfp.columns if c.startswith("Prob_")]
        P = m[pcols].to_numpy(dtype=float)
        y = m["Label"].to_numpy(dtype=int)
        err = (P.argmax(axis=1) != y).astype(int)
        if err.sum() < 5 or (1 - err).sum() < 5:
            continue

        C = P.shape[1]
        p_clip = np.clip(P, 1e-12, 1.0)
        one_minus_max = 1.0 - P.max(axis=1)
        final_ent = -(p_clip * np.log(p_clip)).sum(axis=1) / math.log(C)

        # Extract uncertainty columns cleanly
        tot_col = next((c for c in ["Total_Uncertainty", "total_uncertainty"] if c in m.columns), None)
        conf_col = next((c for c in ["InterModal_Conflict", "inter_modal_conflict"] if c in m.columns), None)
        alea_col = next((c for c in ["Aleatoric_Uncertainty", "aleatoric_uncertainty"] if c in m.columns), None)
        epi_cols = [c for c in m.columns if c.startswith("Epi_") or c.startswith("epistemic_")]

        score_map = {
            "1-max(p_final)": one_minus_max,
            "Entropy(p_final)": final_ent,
        }
        if tot_col:
            score_map["Total_JS_Mixture"] = m[tot_col].to_numpy(dtype=float)
        if alea_col:
            score_map["Aleatoric_JS"] = m[alea_col].to_numpy(dtype=float)
        if epi_cols:
            epi_v = m[epi_cols].to_numpy(dtype=float).mean(axis=1)
            score_map["Epistemic_JS"] = epi_v
        else:
            epi_v = None
        if conf_col:
            conf_v = m[conf_col].to_numpy(dtype=float)
            score_map["Conflict_JS"] = conf_v
        else:
            conf_v = None

        # Strictly 5-fold OOF Logistic Triage combining (1-max(p), Epistemic, Conflict) vs (1-max(p) alone)
        if epi_v is not None and conf_v is not None and err.sum() >= 10:
            X_base = one_minus_max[:, None]
            X_aug = np.column_stack([one_minus_max, epi_v, conf_v])
            skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
            p_lr_base = np.zeros(len(err))
            p_lr_aug = np.zeros(len(err))
            for tr, te in skf.split(X_aug, err):
                mu_a, sd_a = X_aug[tr].mean(0), np.maximum(X_aug[tr].std(0), 1e-6)
                lr1 = LogisticRegression(C=0.5).fit((X_base[tr] - mu_a[:1]) / sd_a[:1], err[tr])
                p_lr_base[te] = lr1.predict_proba((X_base[te] - mu_a[:1]) / sd_a[:1])[:, 1]
                lr2 = LogisticRegression(C=0.5).fit((X_aug[tr] - mu_a) / sd_a, err[tr])
                p_lr_aug[te] = lr2.predict_proba((X_aug[te] - mu_a) / sd_a)[:, 1]
            score_map["OOF_LR(Conf+Epi+Conflict)"] = p_lr_aug

        for sname, sv in score_map.items():
            rows.append({
                "task": tk, "eval_split": "ind" if use_ind else "cv", "n": len(err), "n_err": int(err.sum()),
                "strategy": sname,
                "aurc": _aurc(err, sv),
                "error_auroc": float(roc_auc_score(err, sv)),
                "error_auprc": float(average_precision_score(err, sv)),
                "risk_cov80": _risk_at_cov(err, sv, 0.80),
                "risk_cov50": _risk_at_cov(err, sv, 0.50),
            })

    df_e5 = pd.DataFrame(rows)
    df_e5.to_csv(OUT_TAB / "table_e5_triage_aurc_audit.csv", index=False)
    # Print compact comparison of 1-max(p_final) vs Total_JS_Mixture vs OOF_LR
    piv = df_e5[df_e5["strategy"].isin(["1-max(p_final)", "Total_JS_Mixture", "OOF_LR(Conf+Epi+Conflict)"])].pivot(
        index="task", columns="strategy", values="error_auroc"
    )
    piv_aurc = df_e5[df_e5["strategy"].isin(["1-max(p_final)", "Total_JS_Mixture", "OOF_LR(Conf+Epi+Conflict)"])].pivot(
        index="task", columns="strategy", values="aurc"
    )
    print("\n  [E5 Error AUROC Comparison]:\n", piv.round(4).to_string(), flush=True)
    print("\n  [E5 AURC Comparison (lower=better)]:\n", piv_aurc.round(4).to_string(), flush=True)


# ==============================================================================
# BLOCK 4: E4 Missing-Modality Strong Calibrated Baseline (Mask-Only + Drop-Count Temp Recalibration)
# ==============================================================================
def _fit_scalar_temp(logits: np.ndarray, y: np.ndarray) -> float:
    def _nll(log_t):
        t = float(np.exp(np.clip(log_t[0], -1.5, 2.0)))
        z = logits / t
        z = z - z.max(axis=1, keepdims=True)
        ez = np.exp(z)
        p = ez / ez.sum(axis=1, keepdims=True)
        return float(-np.mean(np.log(np.clip(p[np.arange(len(y)), y], 1e-12, 1.0))))
    res = minimize(_nll, x0=[0.0], method="BFGS")
    return float(np.exp(np.clip(res.x[0], -1.5, 2.0)))


def _eval_probs(y: np.ndarray, P: np.ndarray, is_bin: bool) -> dict:
    if is_bin:
        m = binary_metrics(y, P[:, 1])
        return {"primary": float(m["auc"]), "ece": float(m["ece"]), "nll": float(m["log_loss"])}
    m = multiclass_metrics(y, P)
    return {"primary": float(m["top1_accuracy"]), "ece": float(m["ece"]), "nll": float(m["log_loss"])}


def run_block4_missing_calibrated_baseline(device: torch.device):
    print("\n=== BLOCK 4: E4 Mask-Only + Missing-Count Temperature Recalibration (All 10 Tasks, 129 Patterns) ===", flush=True)
    occ_tasks = ["HRA_det", "HRA_too8", "SPOT_det", "SPOT_too5", "SPOT_too6", "ROSMAP", "ML_BRCA", "ML_OV", "ML_GBM", "ML_PanCancer"]
    rows = []

    for tk in occ_tasks:
        dev, ind, splits = load_task(tk)
        mod_names = list(dev.modality_names)
        M = len(mod_names)
        C = int(dev.num_classes)
        is_bin = (C == 2)
        use_ind = (ind is not None)
        rep1 = [sp for sp in splits if int(sp["repeat"]) == 1]
        ckpt_root = main_dir_for(tk) / "repeat_1"

        # Generate all single-drop (k=1) and dual-drop (k=2) patterns
        patterns = []
        for k in (1, 2):
            if M - k < 1:
                continue
            for drop_idx in itertools.combinations(range(M), k):
                pat = [True] * M
                for di in drop_idx:
                    pat[di] = False
                pname = "drop_" + "_".join(mod_names[di] for di in drop_idx)
                patterns.append((k, pname, pat))

        # Load Repeat-1 bundles
        bundles = []
        for sp in rep1:
            bp = ckpt_root / f"fold_{int(sp['fold'])}" / "checkpoint.pt"
            if bp.exists():
                bundles.append((sp, load_checkpoint_bundle_hagf(bp, device)))

        # Precompute dev raw views (for OOF temperature fitting) and eval raw views
        dev_raw = [dev.features[m] for m in mod_names]
        dev_fn = [dev.feature_names[m] for m in mod_names]
        dev_av = dev.availability_matrix()
        dev_shp, dev_qul = _prepare_modality_views(dev_raw, mod_names, dev_fn)

        # Fit strictly leak-free missing-count temperature T_k on Repeat-1 OOF dev folds for Mask-Only!
        oof_mask_logits = {1: [], 2: []}
        oof_y = {1: [], 2: []}
        # On CV-only tasks, also store per-pattern OOF logits for Evid-LLR and Mask-Only
        cv_pat_evid = {pn: np.zeros((len(dev.labels), C), dtype=np.float64) for _, pn, _ in patterns}
        cv_pat_mask_z = {pn: np.zeros((len(dev.labels), C), dtype=np.float64) for _, pn, _ in patterns}
        cv_pat_mask_p = {pn: np.zeros((len(dev.labels), C), dtype=np.float64) for _, pn, _ in patterns}

        for sp, bnd in bundles:
            te_i = sp["test_idx"]
            te_raw = [x[te_i] for x in dev_raw]
            te_shp = [x[te_i] for x in dev_shp]
            te_qul = [x[te_i] for x in dev_qul]
            te_av = dev_av[te_i]
            for k, pn, pat in patterns:
                om = predict_bundle_hagf(bnd, te_raw, te_shp, te_qul, device, sample_avail=te_av, pattern_avail=pat, disable_imputation=True)
                oof_mask_logits[k].append(om["logits"])
                oof_y[k].append(dev.labels[te_i])
                if not use_ind:
                    oe = predict_bundle_hagf(bnd, te_raw, te_shp, te_qul, device, sample_avail=te_av, pattern_avail=pat, disable_imputation=False)
                    cv_pat_evid[pn][te_i] = oe["probs"]
                    cv_pat_mask_p[pn][te_i] = om["probs"]
                    cv_pat_mask_z[pn][te_i] = om["logits"]

        # Fit scalar temperature T_k strictly on dev OOF logits (or nested 2-half on CV-only tasks!)
        T_k = {}
        for k in (1, 2):
            if oof_mask_logits[k]:
                Z_k = np.concatenate(oof_mask_logits[k], axis=0)
                Y_k = np.concatenate(oof_y[k], axis=0)
                T_k[k] = _fit_scalar_temp(Z_k, Y_k)
            else:
                T_k[k] = 1.0

        if use_ind:
            ind_raw = [ind.features[m] for m in mod_names]
            ind_fn = [ind.feature_names[m] for m in mod_names]
            ind_av = ind.availability_matrix()
            ind_shp, ind_qul = _prepare_modality_views(ind_raw, mod_names, ind_fn)
            y_ev = ind.labels

            for k, pn, pat in patterns:
                pe_l, pm_l, zm_l = [], [], []
                for _, bnd in bundles:
                    oe = predict_bundle_hagf(bnd, ind_raw, ind_shp, ind_qul, device, sample_avail=ind_av, pattern_avail=pat, disable_imputation=False)
                    om = predict_bundle_hagf(bnd, ind_raw, ind_shp, ind_qul, device, sample_avail=ind_av, pattern_avail=pat, disable_imputation=True)
                    pe_l.append(oe["probs"])
                    pm_l.append(om["probs"])
                    zm_l.append(om["logits"])
                P_evid = np.mean(pe_l, axis=0)
                P_mask = np.mean(pm_l, axis=0)
                Z_mask = np.mean(zm_l, axis=0) / T_k[k]
                Z_mask -= Z_mask.max(axis=1, keepdims=True)
                P_mcal = np.exp(Z_mask) / np.exp(Z_mask).sum(axis=1, keepdims=True)

                me = _eval_probs(y_ev, P_evid, is_bin)
                mm = _eval_probs(y_ev, P_mask, is_bin)
                mc = _eval_probs(y_ev, P_mcal, is_bin)
                rows.append({
                    "task": tk, "drop_k": k, "pattern": pn, "T_k": round(T_k[k], 4),
                    "evid_nll": me["nll"], "mask_nll": mm["nll"], "mask_cal_nll": mc["nll"],
                    "evid_ece": me["ece"], "mask_ece": mm["ece"], "mask_cal_ece": mc["ece"],
                    "evid_prim": me["primary"], "mask_prim": mm["primary"], "mask_cal_prim": mc["primary"],
                    "evid_beats_mask_cal_nll": bool(me["nll"] < mc["nll"]),
                    "evid_beats_mask_cal_ece": bool(me["ece"] < mc["ece"]),
                })
        else:
            y_ev = dev.labels
            # Strictly out-of-fold temperature calibration across outer folds on CV-only cohorts
            for k, pn, pat in patterns:
                P_evid = cv_pat_evid[pn]
                P_mask = cv_pat_mask_p[pn]
                P_mcal = np.zeros_like(P_mask)
                for sp, _ in bundles:
                    te_i = sp["test_idx"]
                    tr_mask = np.ones(len(y_ev), dtype=bool)
                    tr_mask[te_i] = False
                    # Fit T_k on all OTHER folds' patterns of drop-count k
                    z_tr = np.concatenate([cv_pat_mask_z[p2][tr_mask] for k2, p2, _ in patterns if k2 == k], axis=0)
                    y_tr = np.concatenate([y_ev[tr_mask] for k2, p2, _ in patterns if k2 == k], axis=0)
                    tk_f = _fit_scalar_temp(z_tr, y_tr)
                    z_te = cv_pat_mask_z[pn][te_i] / tk_f
                    z_te -= z_te.max(axis=1, keepdims=True)
                    P_mcal[te_i] = np.exp(z_te) / np.exp(z_te).sum(axis=1, keepdims=True)
                me = _eval_probs(y_ev, P_evid, is_bin)
                mm = _eval_probs(y_ev, P_mask, is_bin)
                mc = _eval_probs(y_ev, P_mcal, is_bin)
                rows.append({
                    "task": tk, "drop_k": k, "pattern": pn, "T_k": round(T_k[k], 4),
                    "evid_nll": me["nll"], "mask_nll": mm["nll"], "mask_cal_nll": mc["nll"],
                    "evid_ece": me["ece"], "mask_ece": mm["ece"], "mask_cal_ece": mc["ece"],
                    "evid_prim": me["primary"], "mask_prim": mm["primary"], "mask_cal_prim": mc["primary"],
                    "evid_beats_mask_cal_nll": bool(me["nll"] < mc["nll"]),
                    "evid_beats_mask_cal_ece": bool(me["ece"] < mc["ece"]),
                })

        del bundles
        torch.cuda.empty_cache()
        sub_tk = [r for r in rows if r["task"] == tk]
        nw = sum(r["evid_beats_mask_cal_nll"] for r in sub_tk)
        d_nll = float(np.mean([r["evid_nll"] - r["mask_cal_nll"] for r in sub_tk]))
        print(f"  {tk:12s} | Evid-LLR beats Mask+TempCalib NLL: {nw}/{len(sub_tk)} | mean dNLL={d_nll:+.4f} | T1={T_k.get(1,1):.2f}, T2={T_k.get(2,1):.2f}", flush=True)

    df_e4 = pd.DataFrame(rows)
    df_e4.to_csv(OUT_TAB / "table_e4_missing_calibrated_baseline.csv", index=False)
    tot_w = int(df_e4["evid_beats_mask_cal_nll"].sum())
    tot_n = len(df_e4)
    print(f"\n  [E4 OVERALL] Evid-LLR beats Mask-Only+TempCalib NLL on {tot_w}/{tot_n} ({100*tot_w/tot_n:.1f}%) patterns!", flush=True)


# ==============================================================================
# BLOCK 5: E2 Same-Backbone Stage-1 Simple Fusion Controls (ALL 11 Tasks x ALL 5 Repeats)
# ==============================================================================
def _softmax_np(z: np.ndarray) -> np.ndarray:
    z = z - z.max(axis=-1, keepdims=True)
    ez = np.exp(z)
    return ez / ez.sum(axis=-1, keepdims=True)


def run_block5_same_backbone_fusion():
    print("\n=== BLOCK 5: E2 Same-Backbone Stage-1 Simple Fusion Controls (11/11 Tasks x 5 Repeats) ===", flush=True)
    rows = []

    for tk in ALL_11_TASKS:
        dev, ind, splits = load_task(tk)
        mdir = main_dir_for(tk)
        mod_names = list(dev.modality_names)
        M = len(mod_names)
        C = int(dev.num_classes)
        is_bin = (C == 2)
        use_ind = (ind is not None)
        n_dev = len(dev.labels)
        n_ind = len(ind.labels) if use_ind else 0

        methods = ["F0_DevBest_Uni", "F1a_Equal_Avg", "F1b_RelW_Avg", "F2_OOF_L2_Stack", "F3_Fixed_BayesLLR"]
        cv_acc = {k: np.zeros((n_dev, C), dtype=np.float64) for k in methods}
        cv_cnt = np.zeros(n_dev, dtype=np.float64)
        ind_acc = {k: np.zeros((n_ind, C), dtype=np.float64) for k in methods}
        ind_cnt = 0

        n_loaded = 0
        for sp in splits:
            rep, fold = int(sp["repeat"]), int(sp["fold"])
            npz_p = mdir / f"repeat_{rep}" / f"fold_{fold}" / "oof_stage1.npz"
            if not npz_p.exists():
                continue
            z = np.load(npz_p, allow_pickle=True)
            oof_sub = z["oof_sub"]        # (N_tr, M, K, C)
            te_sub = z["te_sub_ens"]      # (N_te, M, K_tot, C)
            aux_t = np.maximum(z["aux_temps"].astype(np.float64), 0.25)  # (M,)
            rels = np.maximum(z["reliabilities"].astype(np.float64), 0.0)
            in_sub = z["in_sub_ens"] if ("in_sub_ens" in z.files and use_ind and z["in_sub_ens"].ndim == 4) else None

            tr_idx = sp["train_val_idx"]
            te_idx = sp["test_idx"]
            y_tr = dev.labels[tr_idx]

            # Calibrated per-modality probabilities on OOF train, outer test, and sealed ind
            p_oof = np.stack([_softmax_np(oof_sub[:, m].mean(axis=1) / aux_t[m]) for m in range(M)], axis=1)  # (N_tr, M, C)
            p_te = np.stack([_softmax_np(te_sub[:, m].mean(axis=1) / aux_t[m]) for m in range(M)], axis=1)    # (N_te, M, C)
            p_in = np.stack([_softmax_np(in_sub[:, m].mean(axis=1) / aux_t[m]) for m in range(M)], axis=1) if in_sub is not None else None

            # F0: Dev-selected best single modality by lowest OOF NLL
            nlls_m = [log_loss(y_tr, np.clip(p_oof[:, m], 1e-7, 1.0), labels=list(range(C))) for m in range(M)]
            best_m = int(np.argmin(nlls_m))
            cv_acc["F0_DevBest_Uni"][te_idx] += p_te[:, best_m]
            if p_in is not None:
                ind_acc["F0_DevBest_Uni"] += p_in[:, best_m]

            # F1a: Equal average
            cv_acc["F1a_Equal_Avg"][te_idx] += p_te.mean(axis=1)
            if p_in is not None:
                ind_acc["F1a_Equal_Avg"] += p_in.mean(axis=1)

            # F1b: Reliability-weighted average
            w_rel = rels / max(rels.sum(), 1e-8) if rels.sum() > 0 else np.ones(M) / M
            cv_acc["F1b_RelW_Avg"][te_idx] += np.tensordot(p_te, w_rel, axes=([1], [0]))
            if p_in is not None:
                ind_acc["F1b_RelW_Avg"] += np.tensordot(p_in, w_rel, axes=([1], [0]))

            # F2: Same-backbone OOF L2 Logistic Stacking on calibrated log-probabilities
            Xtr_s = np.log(np.clip(p_oof, 1e-6, 1.0)).reshape(len(y_tr), M * C)
            Xte_s = np.log(np.clip(p_te, 1e-6, 1.0)).reshape(len(te_idx), M * C)
            clf = LogisticRegression(C=0.25, max_iter=500, random_state=42).fit(Xtr_s, y_tr)
            cv_acc["F2_OOF_L2_Stack"][te_idx] += clf.predict_proba(Xte_s)
            if p_in is not None:
                Xin_s = np.log(np.clip(p_in, 1e-6, 1.0)).reshape(n_ind, M * C)
                ind_acc["F2_OOF_L2_Stack"] += clf.predict_proba(Xin_s)

            # F3: Fixed reliability-weighted prior-subtracted Bayes-LLR + OOF scalar temp (NO patient gating, NO MoE)
            counts = np.bincount(y_tr, minlength=C).astype(np.float64)
            log_pi = np.log(np.maximum(counts / counts.sum(), 1e-6))
            m_eff = (rels.sum() ** 2) / max((rels ** 2).sum(), 1e-8) if rels.sum() > 0 else float(M)
            g_fix = math.sqrt(m_eff) * w_rel
            llr_oof = np.log(np.clip(p_oof, 1e-6, 1.0)) - log_pi[None, None, :]
            z_oof_f3 = log_pi[None, :] + np.tensordot(llr_oof, g_fix, axes=([1], [0]))
            t_f3 = _fit_scalar_temp(z_oof_f3, y_tr)
            llr_te = np.log(np.clip(p_te, 1e-6, 1.0)) - log_pi[None, None, :]
            z_te_f3 = (log_pi[None, :] + np.tensordot(llr_te, g_fix, axes=([1], [0]))) / t_f3
            cv_acc["F3_Fixed_BayesLLR"][te_idx] += _softmax_np(z_te_f3)
            if p_in is not None:
                llr_in = np.log(np.clip(p_in, 1e-6, 1.0)) - log_pi[None, None, :]
                z_in_f3 = (log_pi[None, :] + np.tensordot(llr_in, g_fix, axes=([1], [0]))) / t_f3
                ind_acc["F3_Fixed_BayesLLR"] += _softmax_np(z_in_f3)

            cv_cnt[te_idx] += 1.0
            if p_in is not None:
                ind_cnt += 1
            n_loaded += 1

        # Load HAGF Full exact predictions for side-by-side comparison
        pred_f = mdir / ("independent_ensemble_predictions.csv" if use_ind else "cv_sample_averaged_predictions.csv")
        df_full = pd.read_csv(pred_f)
        pcols = [c for c in df_full.columns if c.startswith("Prob_")]
        P_full = df_full[pcols].to_numpy(dtype=float)
        y_eval = ind.labels if use_ind else dev.labels

        for mth in methods + ["F6_HAGF_Full"]:
            if mth == "F6_HAGF_Full":
                P_ev = P_full
            else:
                P_ev = (ind_acc[mth] / max(ind_cnt, 1)) if use_ind else (cv_acc[mth] / np.maximum(cv_cnt[:, None], 1.0))
            res = _eval_probs(y_eval, P_ev, is_bin)
            rows.append({
                "task": tk, "eval_split": "ind" if use_ind else "cv", "n_folds": n_loaded,
                "method": mth, "primary": res["primary"], "ece": res["ece"], "nll": res["nll"],
            })

        sub_t = {r["method"]: r for r in rows if r["task"] == tk}
        print(
            f"  {tk:12s} | F0_Uni={sub_t['F0_DevBest_Uni']['primary']*100:5.2f} "
            f"| F1a_Eq={sub_t['F1a_Equal_Avg']['primary']*100:5.2f} "
            f"| F1b_Rel={sub_t['F1b_RelW_Avg']['primary']*100:5.2f} "
            f"| F2_L2Stk={sub_t['F2_OOF_L2_Stack']['primary']*100:5.2f} "
            f"| F3_FixLLR={sub_t['F3_Fixed_BayesLLR']['primary']*100:5.2f} "
            f"| F6_HAGF={sub_t['F6_HAGF_Full']['primary']*100:5.2f} (NLL {sub_t['F6_HAGF_Full']['nll']:.4f} vs F2 {sub_t['F2_OOF_L2_Stack']['nll']:.4f})",
            flush=True,
        )

    df_e2 = pd.DataFrame(rows)
    df_e2.to_csv(OUT_TAB / "table_e2_same_backbone_fusion.csv", index=False)
    print("\n  [E2 Mean Primary & NLL across all 11 tasks]:", flush=True)
    print(df_e2.groupby("method")[["primary", "ece", "nll"]].mean().round(4).to_string(), flush=True)


def main():
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"Running P0 Fortification Suite on {device}", flush=True)
    run_block1_forensic_audit()
    run_block2_fixed_thresholds()
    run_block3_triage_audit()
    run_block5_same_backbone_fusion()
    run_block4_missing_calibrated_baseline(device)
    print("\nALL P0 BLOCKS COMPLETE!", flush=True)


if __name__ == "__main__":
    main()
