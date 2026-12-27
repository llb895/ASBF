"""Comprehensive Route 1 Interpretability, Three-Way JS Entropy Uncertainty Audit (Thm 3a),
Selective Triage, Cross-Task Gate Routing, Pairwise Synergy, Clinical Stratification,
UMAP, and Biomarker Attribution Suite for HAGF (Information Fusion).

Covers ALL 11 open-access Route 1 benchmarks (HRA003209 + Official SPOT-MAS eLife 2023 +
ROSMAP + MLOmics ML_BRCA/ML_OV/ML_GBM/ML_PanCancer) with zero legacy CRA/PRJ dependencies.
"""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import umap
from scipy.stats import pearsonr, spearmanr
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from statsmodels.stats.multitest import multipletests

torch.set_num_threads(1)
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from asbf.public_data import (
    PUBLIC_TASK_SPECS,
    SPOT_CANCER_MAP,
    SPOT_CLASS6_MAP,
    _read_xlsx_first_sheet,
    load_or_create_public_splits,
    load_public_task,
)
from asbf.trainer import (
    _prepare_modality_views,
    load_checkpoint_bundle_hagf,
    predict_bundle_hagf,
)
from asbf.metrics import binary_metrics, multiclass_metrics, stratified_bootstrap_ci
from asbf.data import CANCER_ONLY_NAMES, MODALITY_ORDER, TISSUE_CLASS_NAMES, load_clean_cohort
from scripts.collect_master_tables_route1 import ROUTE1_TASKS, _task_paths
from scripts.run_interpretability import rank_biserial_with_ci


def _load_preds_and_gates(work_root: Path, tk: str) -> tuple[pd.DataFrame | None, pd.DataFrame | None, str]:
    spec = ROUTE1_TASKS[tk]
    mdir = _task_paths(work_root, tk)["main"]
    if spec["n_ind"] > 0 and (mdir / "independent_ensemble_predictions.csv").exists():
        split_tag = "independent"
        pdf = pd.read_csv(mdir / "independent_ensemble_predictions.csv")
        gp = mdir / "independent_modality_gates.csv"
    else:
        split_tag = "cv"
        pp = mdir / "cv_sample_averaged_predictions.csv"
        if not pp.exists():
            return None, None, split_tag
        pdf = pd.read_csv(pp)
        gp = mdir / "oof_modality_gates.csv"
    pdf["ID"] = pdf["ID"].astype(str)
    if not gp.exists():
        return pdf, None, split_tag
    gdf = pd.read_csv(gp)
    gdf["ID"] = gdf["ID"].astype(str)
    if split_tag == "cv":
        up = mdir / "oof_epistemic_uncertainty.csv"
        if up.exists():
            udf = pd.read_csv(up)
            udf["ID"] = udf["ID"].astype(str)
            ucols = [
                c for c in udf.columns
                if c.startswith("Epi_")
                or c in ("Aleatoric_Uncertainty", "InterModal_Conflict", "Total_Uncertainty")
            ]
            if "repeat" in udf.columns and "fold" in udf.columns and "repeat" in gdf.columns and "fold" in gdf.columns:
                gdf = gdf.merge(udf[["repeat", "fold", "ID"] + ucols], on=["repeat", "fold", "ID"], how="left")
            else:
                udf_g = udf.groupby("ID", sort=False)[ucols].mean().reset_index()
                gdf = gdf.merge(udf_g, on="ID", how="left")
    if "repeat" in gdf.columns:
        num_cols = [
            c for c in gdf.columns
            if c.startswith(("Gate_", "Epi_", "Pair_"))
            or c in ("Aleatoric_Uncertainty", "InterModal_Conflict", "Total_Uncertainty")
        ]
        gdf = gdf.groupby("ID", sort=False)[num_cols].mean().reset_index()
    return pdf, gdf, split_tag


def analyze_sparse_gate_stability_r1(work_root: Path, out_dir: Path) -> None:
    rows = []
    for tk, spec in ROUTE1_TASKS.items():
        main_dir = _task_paths(work_root, tk)["main"]
        if not main_dir.exists():
            continue
        rep_dirs = sorted(main_dir.glob("repeat_*"))
        if len(rep_dirs) < 2:
            continue
        # Discover modality keys dynamically from first available mask npz
        first_npz = next(main_dir.glob("repeat_*/fold_*/first_layer_masks.npz"), None)
        if first_npz is None:
            continue
        mods = [k.replace("mask_", "") for k in np.load(first_npz).files if k.startswith("mask_")]
        rep_vectors: dict[str, list[np.ndarray]] = {m: [] for m in mods}
        for rdir in rep_dirs:
            fold_files = sorted(rdir.glob("fold_*/first_layer_masks.npz"))
            if not fold_files:
                continue
            for m in mods:
                arrs = [np.load(ff)[f"mask_{m}"].mean(axis=0) for ff in fold_files]
                rep_vectors[m].append(np.mean(arrs, axis=0))
        for m in mods:
            vecs = rep_vectors[m]
            if len(vecs) < 2:
                continue
            sp_l, pe_l, j10_l, j20_l = [], [], [], []
            d = len(vecs[0])
            k10, k20 = max(1, int(round(0.10 * d))), max(1, int(round(0.20 * d)))
            for i in range(len(vecs)):
                for j in range(i + 1, len(vecs)):
                    sp = spearmanr(vecs[i], vecs[j]).statistic
                    pe = pearsonr(vecs[i], vecs[j]).statistic
                    sp_l.append(float(sp) if np.isfinite(sp) else 0.0)
                    pe_l.append(float(pe) if np.isfinite(pe) else 0.0)
                    t10i, t10j = set(np.argsort(-vecs[i])[:k10]), set(np.argsort(-vecs[j])[:k10])
                    t20i, t20j = set(np.argsort(-vecs[i])[:k20]), set(np.argsort(-vecs[j])[:k20])
                    j10_l.append(len(t10i & t10j) / max(1, len(t10i | t10j)))
                    j20_l.append(len(t20i & t20j) / max(1, len(t20i | t20j)))
            grand = np.mean(vecs, axis=0)
            rows.append({
                "task": tk,
                "regime": spec["regime"],
                "modality": m,
                "n_features": int(d),
                "n_repeats": len(vecs),
                "spearman_mean": float(np.mean(sp_l)),
                "spearman_sd": float(np.std(sp_l, ddof=1)) if len(sp_l) > 1 else 0.0,
                "pearson_mean": float(np.mean(pe_l)),
                "top10_jaccard_mean": float(np.mean(j10_l)),
                "top20_jaccard_mean": float(np.mean(j20_l)),
                "mean_gate": float(np.mean(grand)),
                "std_gate": float(np.std(grand)),
                "frac_exact_zero": float(np.mean(grand <= 1e-6)),
                "frac_below_0_5": float(np.mean(grand < 0.5)),
            })
    pd.DataFrame(rows).to_csv(out_dir / "sparse_gate_stability_route1.csv", index=False)
    print(f"[Stability-R1] Saved {len(rows)} rows", flush=True)


def analyze_threeway_uncertainty_and_synergy_r1(work_root: Path, out_dir: Path) -> None:
    unc_rows = []
    triage_rows = []
    pair_rows = []
    gate_summary_rows = []

    for tk, spec in ROUTE1_TASKS.items():
        pdf, gdf, split_tag = _load_preds_and_gates(work_root, tk)
        if pdf is None or gdf is None:
            continue
        m_df = pdf.merge(gdf.drop(columns=["Label"], errors="ignore"), on="ID", how="inner")
        pcols = [c for c in m_df.columns if c.startswith("Prob_")]
        ecols = [c for c in m_df.columns if c.startswith("Epi_")]
        gcols = [c for c in m_df.columns if c.startswith("Gate_")]
        prcols = [c for c in m_df.columns if c.startswith("Pair_")]
        if not pcols or not ecols:
            continue

        probs = m_df[pcols].to_numpy(float)
        y_true = m_df["Label"].to_numpy(int)
        y_pred = probs.argmax(axis=1)
        correct = y_pred == y_true

        mean_epi = m_df[ecols].mean(axis=1).to_numpy(float)
        alea = m_df["Aleatoric_Uncertainty"].to_numpy(float) if "Aleatoric_Uncertainty" in m_df.columns else np.zeros_like(mean_epi)
        conflict = m_df["InterModal_Conflict"].to_numpy(float) if "InterModal_Conflict" in m_df.columns else np.zeros_like(mean_epi)
        total_u = m_df["Total_Uncertainty"].to_numpy(float) if "Total_Uncertainty" in m_df.columns else (alea + conflict)

        # Theorem 3a error-triage separation
        row = {
            "task": tk,
            "regime": spec["regime"],
            "eval_split": split_tag,
            "n_total": int(len(y_true)),
            "n_correct": int(correct.sum()),
            "n_error": int((~correct).sum()),
            "error_rate": float(np.mean(~correct)),
        }
        for tag, arr in [("alea", alea), ("epi", mean_epi), ("conflict", conflict), ("total", total_u)]:
            if (~correct).sum() >= 2 and correct.sum() >= 2:
                p_u, r_u, _, _ = rank_biserial_with_ci(arr[~correct], arr[correct])
                err_auc = float(roc_auc_score((~correct).astype(int), arr))
            else:
                p_u, r_u, err_auc = float("nan"), float("nan"), float("nan")
            mc = float(arr[correct].mean()) if correct.any() else float("nan")
            me = float(arr[~correct].mean()) if (~correct).any() else float("nan")
            row[f"{tag}_mean_correct"] = mc
            row[f"{tag}_mean_error"] = me
            row[f"{tag}_fold_ratio"] = float(me / max(mc, 1e-8)) if (~correct).any() else float("nan")
            row[f"{tag}_rank_biserial_r"] = r_u
            row[f"{tag}_error_auroc"] = err_auc
            row[f"{tag}_p_raw"] = p_u
        unc_rows.append(row)

        # Selective risk-coverage curves (keep lowest-uncertainty fraction cov in [0.50 .. 1.00])
        neg_conf = 1.0 - probs.max(axis=1)
        rng = np.random.default_rng(42)
        rand_score = rng.random(len(y_true))
        for cov in (1.00, 0.95, 0.90, 0.85, 0.80, 0.75, 0.70, 0.60, 0.50):
            k_keep = max(5, int(round(cov * len(y_true))))
            for strat, score in [
                ("Total_JS_Uncertainty", total_u),
                ("InterModal_Conflict", conflict),
                ("Aleatoric_Entropy", alea),
                ("Epistemic_Spread", mean_epi),
                ("OneMinusMaxProb", neg_conf),
                ("Random", rand_score),
            ]:
                keep_idx = np.argsort(score)[:k_keep]
                acc_k = float(np.mean(correct[keep_idx]))
                err_k = 1.0 - acc_k
                triage_rows.append({
                    "task": tk,
                    "regime": spec["regime"],
                    "eval_split": split_tag,
                    "strategy": strat,
                    "coverage": cov,
                    "n_retained": k_keep,
                    "selective_accuracy": acc_k,
                    "selective_error_rate": err_k,
                })

        for gc in gcols:
            gate_summary_rows.append({
                "task": tk,
                "regime": spec["regime"],
                "eval_split": split_tag,
                "modality": gc.replace("Gate_", ""),
                "mean_gate": float(m_df[gc].mean()),
                "sd_gate": float(m_df[gc].std()),
                "median_gate": float(m_df[gc].median()),
            })
        for pc in prcols:
            pair_rows.append({
                "task": tk,
                "regime": spec["regime"],
                "eval_split": split_tag,
                "pair": pc.replace("Pair_", ""),
                "mean_attention": float(m_df[pc].mean()),
                "sd_attention": float(m_df[pc].std()),
            })

    if unc_rows:
        udf = pd.DataFrame(unc_rows)
        for tag in ("alea", "epi", "conflict", "total"):
            mask = udf[f"{tag}_p_raw"].notna()
            udf[f"{tag}_q_bh"] = np.nan
            if mask.any():
                udf.loc[mask, f"{tag}_q_bh"] = multipletests(udf.loc[mask, f"{tag}_p_raw"].to_numpy(float), method="fdr_bh")[1]
        udf.to_csv(out_dir / "threeway_uncertainty_audit_route1.csv", index=False)
    if triage_rows:
        pd.DataFrame(triage_rows).to_csv(out_dir / "risk_coverage_selective_triage_route1.csv", index=False)
    if gate_summary_rows:
        pd.DataFrame(gate_summary_rows).to_csv(out_dir / "modality_gate_summary_route1.csv", index=False)
    if pair_rows:
        pd.DataFrame(pair_rows).to_csv(out_dir / "pairwise_synergy_weights_route1.csv", index=False)
    print(f"[ThreeWayUncertainty+Synergy-R1] Audited {len(unc_rows)} tasks", flush=True)


def analyze_spotmas_clinical_and_gate_shifts(public_root: Path, work_root: Path, out_dir: Path) -> None:
    meta_path = public_root / "spotmas_elife" / "metadata.xlsx"
    if not meta_path.exists():
        return
    meta = _read_xlsx_first_sheet(meta_path)
    meta["SampleID"] = meta["SampleID"].astype(str).str.strip()
    meta["Group"] = meta["Group"].astype(str).str.strip()
    meta["Label"] = meta["Label"].astype(str).str.strip()
    stage_col = next((c for c in meta.columns if "stage" in c.lower()), None)
    age_col = next((c for c in meta.columns if "age" in c.lower()), None)
    sex_col = next((c for c in meta.columns if "sex" in c.lower() or "gender" in c.lower()), None)
    print(f"[SPOT-Meta] Columns={list(meta.columns)} | stage_col={stage_col}", flush=True)

    mods = list(PUBLIC_TASK_SPECS["SPOT_det"]["modalities"])
    gate_tests = []

    for split_tag, pred_fn, gate_fn in [
        ("independent", "independent_ensemble_predictions.csv", "independent_modality_gates.csv"),
        ("cv", "cv_sample_averaged_predictions.csv", "oof_modality_gates.csv"),
    ]:
        det_dir = work_root / "results_public" / "SPOT_det" / "main" / "full"
        too6_dir = work_root / "results_public" / "SPOT_too6" / "main" / "full"
        too5_dir = work_root / "results_public" / "SPOT_too5" / "main" / "full"
        if not (det_dir / pred_fn).exists():
            continue
        preds = pd.read_csv(det_dir / pred_fn)
        preds["ID"] = preds["ID"].astype(str).str.strip()
        gates = pd.read_csv(det_dir / gate_fn)
        gates["ID"] = gates["ID"].astype(str).str.strip()
        if "repeat" in gates.columns:
            gcols = [
                c for c in gates.columns
                if c.startswith(("Gate_", "Epi_", "Pair_"))
                or c in ("Aleatoric_Uncertainty", "InterModal_Conflict", "Total_Uncertainty")
            ]
            gates = gates.groupby("ID", sort=False)[gcols].mean().reset_index()

        keep_meta = ["SampleID", "Group", "Label"]
        for c in (stage_col, age_col, sex_col):
            if c and c not in keep_meta:
                keep_meta.append(c)
        sub_meta = meta[keep_meta].drop_duplicates("SampleID")
        merged = preds.merge(sub_meta, left_on="ID", right_on="SampleID", how="left").merge(
            gates.drop(columns=["Label"], errors="ignore"), on="ID", how="left"
        )
        merged.to_csv(out_dir / f"spot_det_{split_tag}_clinical_merged.csv", index=False)

        healthy = merged[merged["Label_x"] == 0] if "Label_x" in merged.columns else merged[merged["Label"] == 0]
        cancer = merged[merged["Label_x"] == 1] if "Label_x" in merged.columns else merged[merged["Label"] == 1]
        lbl_txt_col = "Label_y" if "Label_y" in merged.columns else "Label"

        strat_rows = []
        for ctype in sorted(SPOT_CANCER_MAP.keys()):
            sub_c = merged[merged[lbl_txt_col] == ctype]
            if len(sub_c) < 3:
                continue
            comb = pd.concat([healthy, sub_c], ignore_index=True)
            y = (comb[lbl_txt_col] != "Control").astype(int).to_numpy()
            s = comb["Prob_1"].to_numpy(float)
            m = binary_metrics(y, s)
            lo, hi = stratified_bootstrap_ci(y, s, lambda yy, ss: binary_metrics(yy, ss)["auc"], iterations=2000)
            strat_rows.append({
                "split": split_tag,
                "stratum_type": "cancer_type",
                "stratum": ctype,
                "n_cases": int(len(sub_c)),
                "n_controls": int(len(healthy)),
                "auc": m["auc"],
                "auc_ci_lo": lo,
                "auc_ci_hi": hi,
                "sens_90": m["sens_90"],
                "sens_95": m["sens_95"],
                "sens_98": m["sens_98"],
                "mean_score": float(sub_c["Prob_1"].mean()),
                **{f"mean_Gate_{mod}": float(sub_c[f"Gate_{mod}"].mean()) for mod in mods if f"Gate_{mod}" in sub_c.columns},
            })

        if stage_col and stage_col in merged.columns:
            def _norm_stg(v: object) -> str:
                t = str(v).strip().upper().replace("STAGE", "").strip()
                if t in ("1", "1.0", "I", "IA", "IB"):
                    return "I"
                if t in ("2", "2.0", "II", "IIA", "IIB"):
                    return "II"
                if t in ("3", "3.0", "III", "IIIA", "IIIB", "IIIC"):
                    return "III"
                if t in ("4", "4.0", "IV", "IVA", "IVB"):
                    return "IV"
                if t in ("I-II", "I/II", "EARLY"):
                    return "Early"
                return "Unknown"

            cancer_s = cancer.copy()
            cancer_s["NormStage"] = cancer_s[stage_col].map(_norm_stg)
            for st_lbl, st_vals in [
                ("Stage_I", ["I"]),
                ("Stage_II", ["II"]),
                ("Stage_III", ["III"]),
                ("Stage_IV", ["IV"]),
                ("Early_I_II", ["I", "II"]),
                ("Late_III_IV", ["III", "IV"]),
            ]:
                sub_s = cancer_s[cancer_s["NormStage"].isin(st_vals)]
                if len(sub_s) < 3:
                    continue
                comb = pd.concat([healthy, sub_s], ignore_index=True)
                y = (comb[lbl_txt_col] != "Control").astype(int).to_numpy()
                s = comb["Prob_1"].to_numpy(float)
                m = binary_metrics(y, s)
                lo, hi = stratified_bootstrap_ci(y, s, lambda yy, ss: binary_metrics(yy, ss)["auc"], iterations=2000)
                strat_rows.append({
                    "split": split_tag,
                    "stratum_type": "stage",
                    "stratum": st_lbl,
                    "n_cases": int(len(sub_s)),
                    "n_controls": int(len(healthy)),
                    "auc": m["auc"],
                    "auc_ci_lo": lo,
                    "auc_ci_hi": hi,
                    "sens_90": m["sens_90"],
                    "sens_95": m["sens_95"],
                    "sens_98": m["sens_98"],
                    "mean_score": float(sub_s["Prob_1"].mean()),
                    **{f"mean_Gate_{mod}": float(sub_s[f"Gate_{mod}"].mean()) for mod in mods if f"Gate_{mod}" in sub_s.columns},
                })
        if strat_rows:
            pd.DataFrame(strat_rows).to_csv(out_dir / f"spot_det_{split_tag}_stratified_metrics.csv", index=False)

        # Gate shifts: Cancer vs Healthy in SPOT_det
        for mod in mods:
            gc = f"Gate_{mod}"
            if gc in merged.columns:
                p, r, lo, hi = rank_biserial_with_ci(cancer[gc].to_numpy(), healthy[gc].to_numpy())
                gate_tests.append({
                    "study": "SPOT_MAS",
                    "split": split_tag,
                    "comparison": "SPOT_Det_Cancer_vs_Healthy",
                    "modality": mod,
                    "mean_a": float(cancer[gc].mean()),
                    "mean_b": float(healthy[gc].mean()),
                    "delta": float(cancer[gc].mean() - healthy[gc].mean()),
                    "rank_biserial_r": r,
                    "ci_lo": lo,
                    "ci_hi": hi,
                    "p_raw": p,
                })

        # Cross-task gate shifts: SPOT_too6 vs SPOT_det (all patients) & SPOT_too5 vs SPOT_det (cancer patients)
        for too_tag, too_dir in [("SPOT_TOO6_vs_Det", too6_dir), ("SPOT_TOO5_vs_Det", too5_dir)]:
            if (too_dir / gate_fn).exists():
                gt = pd.read_csv(too_dir / gate_fn)
                gt["ID"] = gt["ID"].astype(str).str.strip()
                if "repeat" in gt.columns:
                    gcols = [c for c in gt.columns if c.startswith("Gate_")]
                    gt = gt.groupby("ID", sort=False)[gcols].mean().reset_index()
                both = merged[["ID"] + [f"Gate_{m}" for m in mods]].merge(
                    gt[["ID"] + [f"Gate_{m}" for m in mods]], on="ID", suffixes=("_det", "_too")
                )
                for mod in mods:
                    a, b = both[f"Gate_{mod}_too"].to_numpy(), both[f"Gate_{mod}_det"].to_numpy()
                    p, r, lo, hi = rank_biserial_with_ci(a, b)
                    gate_tests.append({
                        "study": "SPOT_MAS",
                        "split": split_tag,
                        "comparison": too_tag,
                        "modality": mod,
                        "mean_a": float(np.mean(a)),
                        "mean_b": float(np.mean(b)),
                        "delta": float(np.mean(a) - np.mean(b)),
                        "rank_biserial_r": r,
                        "ci_lo": lo,
                        "ci_hi": hi,
                        "p_raw": p,
                    })

    if gate_tests:
        gt_df = pd.DataFrame(gate_tests)
        gt_df["p_fdr_bh"] = multipletests(gt_df["p_raw"].fillna(1.0), method="fdr_bh")[1]
        gt_df.to_csv(out_dir / "spot_gate_shift_fdr.csv", index=False)
    print("[SPOT-Clinical+GateShift] Complete", flush=True)


def analyze_per_class_metrics_r1(public_root: Path, work_root: Path, out_dir: Path) -> None:
    rows = []
    label_maps = {
        "HRA_too8": {i: n for i, n in enumerate(TISSUE_CLASS_NAMES)},
        "HRA_too7": {i: n for i, n in enumerate(CANCER_ONLY_NAMES)},
        "SPOT_too5": {v: k for k, v in SPOT_CANCER_MAP.items()},
        "SPOT_too6": {v: k for k, v in SPOT_CLASS6_MAP.items()},
    }
    for tk, spec in ROUTE1_TASKS.items():
        if spec["is_binary"]:
            continue
        pdf, _, split_tag = _load_preds_and_gates(work_root, tk)
        if pdf is None:
            continue
        pcols = [c for c in pdf.columns if c.startswith("Prob_")]
        probs = pdf[pcols].to_numpy(float)
        y_true = pdf["Label"].to_numpy(int)
        y_pred = probs.argmax(axis=1)
        top2_hits = np.any(np.argsort(-probs, axis=1)[:, :2] == y_true[:, None], axis=1)

        cmap = label_maps.get(tk)
        if cmap is None and spec["source_root"] == "public":
            dev, _ = load_public_task(public_root, tk)
            cmap = {}
            for c_idx in np.unique(dev.labels):
                raw_vals = dev.raw_labels[dev.labels == c_idx]
                cmap[int(c_idx)] = str(raw_vals[0]) if len(raw_vals) else f"Class_{c_idx}"

        for c in range(probs.shape[1]):
            mask = y_true == c
            if not np.any(mask):
                continue
            tp = int(np.sum((y_pred == c) & mask))
            fp = int(np.sum((y_pred == c) & (~mask)))
            fn = int(np.sum((y_pred != c) & mask))
            prec = tp / max(1, tp + fp)
            rec = tp / max(1, tp + fn)
            f1_c = 2.0 * prec * rec / max(1e-8, prec + rec)
            ovr = float(roc_auc_score(mask.astype(int), probs[:, c])) if np.any(~mask) else np.nan
            rows.append({
                "task": tk,
                "regime": spec["regime"],
                "eval_split": split_tag,
                "class_id": c,
                "class_name": cmap.get(c, f"Class_{c}") if cmap else f"Class_{c}",
                "n_samples": int(mask.sum()),
                "top1_recall": float(rec),
                "top2_recall": float(np.mean(top2_hits[mask])),
                "precision": float(prec),
                "f1": float(f1_c),
                "ovr_auc": ovr,
            })
    pd.DataFrame(rows).to_csv(out_dir / "per_class_metrics_route1.csv", index=False)
    print(f"[PerClass-R1] Saved {len(rows)} rows", flush=True)


def extract_umap_public_r1(public_root: Path, work_root: Path, out_dir: Path, device_str: str) -> None:
    device = torch.device(device_str if torch.cuda.is_available() else "cpu")
    rows = []

    # Independent UMAP on SPOT_too6 & SPOT_too5
    for tk in ("SPOT_too6", "SPOT_too5"):
        _, ind = load_public_task(public_root, tk)
        if ind is None:
            continue
        ckpts = sorted((work_root / "results_public" / tk / "main" / "full").glob("repeat_1/fold_*/checkpoint.pt"))
        if not ckpts:
            continue
        mods = ind.modality_names
        raw_ind = [ind.features[m] for m in mods]
        fnames = [ind.feature_names[m] for m in mods]
        shp_ind, qul_ind = _prepare_modality_views(raw_ind, mods, fnames)
        av_ind = ind.availability_matrix()
        reps = []
        for cp in ckpts:
            b = load_checkpoint_bundle_hagf(cp, device)
            out = predict_bundle_hagf(b, raw_ind, shp_ind, qul_ind, device=device, sample_avail=av_ind)
            lat = out["latent"]
            lat = lat / np.maximum(np.linalg.norm(lat, axis=1, keepdims=True), 1e-6)
            cal_z = out["logits"] / max(b["final_temp"], 0.25)
            reps.append(np.hstack([lat, 0.35 * cal_z]))
        rep_avg = np.mean(reps, axis=0)
        coords = umap.UMAP(n_neighbors=18, min_dist=0.25, metric="cosine", random_state=42).fit_transform(rep_avg)
        span = np.ptp(coords, axis=0)
        coords = (coords - coords.min(axis=0)) / np.where(span > 1e-8, span, 1.0)
        for i in range(len(ind.ids)):
            rows.append({
                "task": tk, "method": "HAGF", "ID": str(ind.ids[i]),
                "Label": int(ind.labels[i]), "raw_label": str(ind.raw_labels[i]),
                "umap1": float(coords[i, 0]), "umap2": float(coords[i, 1]),
            })
        print(f"[UMAP-R1] {tk} extracted ({len(ind.ids)} samples)", flush=True)

    # Strict OOF Repeat-1 UMAP on ML_BRCA
    for tk in ("ML_BRCA",):
        dev, _ = load_public_task(public_root, tk)
        splits = load_or_create_public_splits(work_root, tk, dev, repeats=5)
        rep1 = [sp for sp in splits if sp["repeat"] == 1]
        mods = dev.modality_names
        raw_all = [dev.features[m] for m in mods]
        fnames = [dev.feature_names[m] for m in mods]
        shp_all, qul_all = _prepare_modality_views(raw_all, mods, fnames)
        av_all = dev.availability_matrix()
        oof_rep = None
        ok = True
        for sp in rep1:
            cp = work_root / "results_public" / tk / "main" / "full" / "repeat_1" / f"fold_{sp['fold']}" / "checkpoint.pt"
            if not cp.exists():
                ok = False
                break
            b = load_checkpoint_bundle_hagf(cp, device)
            te = sp["test_idx"]
            out = predict_bundle_hagf(
                b,
                [raw_all[i][te] for i in range(len(mods))],
                [shp_all[i][te] for i in range(len(mods))],
                [qul_all[i][te] for i in range(len(mods))],
                device=device,
                sample_avail=av_all[te],
            )
            lat = out["latent"]
            lat = lat / np.maximum(np.linalg.norm(lat, axis=1, keepdims=True), 1e-6)
            cal_z = out["logits"] / max(b["final_temp"], 0.25)
            rep = np.hstack([lat, 0.35 * cal_z])
            if oof_rep is None:
                oof_rep = np.zeros((len(dev.ids), rep.shape[1]), dtype=np.float64)
            oof_rep[te] = rep
        if ok and oof_rep is not None:
            coords = umap.UMAP(n_neighbors=18, min_dist=0.25, metric="cosine", random_state=42).fit_transform(oof_rep)
            span = np.ptp(coords, axis=0)
            coords = (coords - coords.min(axis=0)) / np.where(span > 1e-8, span, 1.0)
            for i in range(len(dev.ids)):
                rows.append({
                    "task": tk, "method": "HAGF", "ID": str(dev.ids[i]),
                    "Label": int(dev.labels[i]), "raw_label": str(dev.raw_labels[i]),
                    "umap1": float(coords[i, 0]), "umap2": float(coords[i, 1]),
                })
            print(f"[UMAP-R1] {tk} OOF extracted ({len(dev.ids)} samples)", flush=True)

    pd.DataFrame(rows).to_csv(out_dir / "umap_public_route1.csv", index=False)


def compute_top_sparse_biomarkers_and_deletion_spot(
    public_root: Path, work_root: Path, out_dir: Path, device_str: str
) -> None:
    """Extract top sparse-gated biomarkers across SPOT_det, SPOT_too5, ML_BRCA, and ROSMAP,
    plus deletion fidelity on sealed SPOT_det and SPOT_too5."""
    device = torch.device(device_str if torch.cuda.is_available() else "cpu")

    # 1. Top sparse-gated features per modality for SPOT_det, SPOT_too5, ML_BRCA, ROSMAP
    bio_rows = []
    for tk in ("SPOT_det", "SPOT_too5", "ML_BRCA", "ROSMAP"):
        dev, _ = load_public_task(public_root, tk)
        main_dir = work_root / "results_public" / tk / "main" / "full"
        fold_files = sorted(main_dir.glob("repeat_*/fold_*/first_layer_masks.npz"))
        if not fold_files:
            continue
        for mod in dev.modality_names:
            arrs = [np.load(ff)[f"mask_{mod}"].mean(axis=0) for ff in fold_files]
            g_mean = np.mean(arrs, axis=0)
            g_sd = np.std(arrs, axis=0)
            fnames = dev.feature_names[mod]
            top_idx = np.argsort(-g_mean)[:50]
            for rk, j in enumerate(top_idx, 1):
                bio_rows.append({
                    "task": tk,
                    "modality": mod,
                    "rank": rk,
                    "feature": str(fnames[j]),
                    "mean_sparse_gate": float(g_mean[j]),
                    "sd_sparse_gate": float(g_sd[j]),
                    "modality_mean_gate": float(g_mean.mean()),
                })
    pd.DataFrame(bio_rows).to_csv(out_dir / "top_sparse_biomarkers_public.csv", index=False)

    # 2. SparseGate vs Random deletion fidelity on sealed SPOT_det and SPOT_too5
    del_rows = []
    for tk in ("SPOT_det", "SPOT_too5"):
        _, ind = load_public_task(public_root, tk)
        if ind is None:
            continue
        main_dir = work_root / "results_public" / tk / "main" / "full"
        ckpts = sorted(main_dir.glob("repeat_1/fold_*/checkpoint.pt"))
        if not ckpts:
            continue
        bundles = [load_checkpoint_bundle_hagf(cp, device) for cp in ckpts]
        mods = ind.modality_names
        M = len(mods)
        is_bin = ind.num_classes == 2
        raw_ind = [ind.features[m] for m in mods]
        fnames = [ind.feature_names[m] for m in mods]
        av_ind = ind.availability_matrix()
        col_means = [np.mean(arr, axis=0, keepdims=True) for arr in raw_ind]

        gate_sum = [np.zeros(sz, dtype=np.float64) for sz in ind.input_sizes]
        for b in bundles:
            n_in = len(b["stage1"])
            for item in b["stage1"]:
                for m_i, br in enumerate(item["branches"]):
                    gate_sum[m_i] += br.sparse_gates()[0].detach().cpu().numpy().mean(axis=0) / float(n_in)
        gt_rk = [np.argsort(-(gs / len(bundles))) for gs in gate_sum]

        for strat in ("SparseGate", "Random"):
            seeds = [11, 22, 33, 44, 55] if strat == "Random" else [0]
            for frac in (0.0, 0.02, 0.05, 0.10, 0.20, 0.30, 0.50):
                sc_list = []
                for sd in seeds:
                    rng = np.random.default_rng(sd + int(frac * 1000))
                    masked = []
                    for m_i, sz in enumerate(ind.input_sizes):
                        arr = raw_ind[m_i].copy()
                        kd = int(round(frac * sz))
                        if kd > 0:
                            di = gt_rk[m_i][:kd] if strat == "SparseGate" else rng.choice(sz, size=kd, replace=False)
                            arr[:, di] = col_means[m_i][:, di]
                        masked.append(arr)
                    m_shp, m_qul = _prepare_modality_views(masked, mods, fnames)
                    p_ens = np.mean(
                        [predict_bundle_hagf(b, masked, m_shp, m_qul, device=device, sample_avail=av_ind)["probs"] for b in bundles],
                        axis=0,
                    )
                    sc_list.append(binary_metrics(ind.labels, p_ens)["auc"] if is_bin else multiclass_metrics(ind.labels, p_ens)["top1_accuracy"])
                del_rows.append({
                    "task": tk,
                    "strategy": strat,
                    "deletion_fraction": frac,
                    "metric_name": "auc" if is_bin else "top1_accuracy",
                    "metric_mean": float(np.mean(sc_list)),
                    "metric_sd": float(np.std(sc_list, ddof=1)) if len(sc_list) > 1 else 0.0,
                })
    pd.DataFrame(del_rows).to_csv(out_dir / "deletion_fidelity_spot.csv", index=False)
    print(f"[Biomarkers+Deletion-SPOT] Saved {len(bio_rows)} biomarker rows, {len(del_rows)} deletion rows", flush=True)


def copy_preserved_hra_interpretability(work_root: Path, out_dir: Path) -> None:
    """Copy already-verified HRA003209 interpretability & biological attribution files cleanly."""
    src = work_root / "results_if" / "interpretability"
    if not src.exists():
        return
    keep_files = [
        "hra_det_independent_clinical_merged.csv",
        "hra_det_independent_stratified_metrics.csv",
        "hra_det_cv_stratified_metrics.csv",
        "hra_independent_gate_shift_fdr.csv",
        "hra_cv_gate_shift_fdr.csv",
        "ig_feature_attributions_HRA_det.csv",
        "ig_feature_attributions_HRA_too8.csv",
        "ig_class_full_HRA_too8.csv",
        "deletion_fidelity_HRA_det.csv",
        "deletion_fidelity_HRA_too8.csv",
        "biology_cnv_chromosomes_fdr.csv",
        "biology_edm_dnase1l3_fdr.csv",
        "biology_kegg_too8_fdr.csv",
        "umap_embeddings.csv",
        "umap_comparators_v4.csv",
    ]
    copied = 0
    for fn in keep_files:
        p = src / fn
        if p.exists():
            shutil.copy2(p, out_dir / fn)
            copied += 1
    print(f"[HRA-Preserved] Copied {copied} verified HRA003209 interpretability files", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--public-root", type=Path, required=True)
    ap.add_argument("--work-root", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--device", default="cuda:0")
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    copy_preserved_hra_interpretability(args.work_root, args.out_dir)
    analyze_sparse_gate_stability_r1(args.work_root, args.out_dir)
    analyze_threeway_uncertainty_and_synergy_r1(args.work_root, args.out_dir)
    analyze_spotmas_clinical_and_gate_shifts(args.public_root, args.work_root, args.out_dir)
    analyze_per_class_metrics_r1(args.public_root, args.work_root, args.out_dir)
    extract_umap_public_r1(args.public_root, args.work_root, args.out_dir, args.device)
    compute_top_sparse_biomarkers_and_deletion_spot(args.public_root, args.work_root, args.out_dir, args.device)
    print(f"INTERPRETABILITY_ROUTE1_COMPLETE -> {args.out_dir}", flush=True)


if __name__ == "__main__":
    main()
