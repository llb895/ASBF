"""Unified, Resumable 5x10-Fold Suite Runner for HAGF (Information Fusion Edition).

Stores all HAGF outputs cleanly under `<work-root>/results_if/` while reusing the
identical audited clean matrices (`hagf_v4.data.load_clean_cohort`), frozen canonical
5x10 splits, and 80/80 source-paper-faithful external comparator runs in `results_v4/baselines/`.
"""

from __future__ import annotations

import argparse
import dataclasses
import itertools
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

torch.set_num_threads(1)
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from asbf.trainer import (
    TrainConfigHAGF,
    _prepare_modality_views,
    load_checkpoint_bundle_hagf,
    predict_bundle_hagf,
    run_hagf_experiment,
)
from asbf.metrics import binary_metrics, multiclass_metrics
from asbf.data import (
    MODALITY_ORDER,
    SHARED_MODALITIES,
    load_clean_cohort,
    load_frozen_splits,
)

TASK_SPECS = {
    "CRA_det": {"cohort": "CRA001537", "task": "detection", "has_indep": False},
    "PRJ_det": {"cohort": "PRJNA929650", "task": "detection", "has_indep": True},
    "HRA_det": {"cohort": "HRA003209", "task": "detection", "has_indep": True},
    "HRA_too8": {"cohort": "HRA003209", "task": "tissue", "has_indep": True},
    "HRA_too7": {"cohort": "HRA003209", "task": "tissue_cancer_only", "has_indep": True},
}

CORE_ABLATIONS = [
    "joint_clock_e2e",
    "no_bayes_llr",
    "no_conflict_synergy",
    "no_dual_geometry",
    "no_wide_fidelity",
    "no_nested_oof",
    "no_tabm_ensemble",
    "no_evidential_imp",
]


def load_cfg(config_json: Path | None) -> TrainConfigHAGF:
    if config_json is not None and config_json.exists():
        return TrainConfigHAGF(**json.loads(config_json.read_text(encoding="utf-8")))
    return TrainConfigHAGF()


def _fmt_summary(tag: str, tk: str, res: dict) -> str:
    is_bin = res["task"] == "detection"
    cv_m = res["cv"]["sample_averaged_metrics"]
    ind = res.get("independent")
    if is_bin:
        s = f"[{tag}] {tk:8s} | CV_AUC={cv_m['auc']:.4f} AUPRC={cv_m['auprc']:.4f} S95={cv_m['sens_95']:.3f} ECE={cv_m['ece']:.4f}"
        if ind:
            im = ind["all_ensemble_metrics"]
            s += f" | IND_AUC={im['auc']:.4f} S95={im['sens_95']:.3f} S98={im['sens_98']:.3f} ECE={im['ece']:.4f}"
    else:
        s = f"[{tag}] {tk:8s} | CV_T1={cv_m['top1_accuracy']:.4f} T2={cv_m['top2_accuracy']:.4f} F1={cv_m['macro_f1']:.4f} OvR={cv_m['macro_ovr_auc']:.4f}"
        if ind:
            im = ind["all_ensemble_metrics"]
            s += f" | IND_T1={im['top1_accuracy']:.4f} T2={im['top2_accuracy']:.4f} F1={im['macro_f1']:.4f} OvR={im['macro_ovr_auc']:.4f}"
    return s + f" ({res['total_runtime_sec']:.1f}s)"


def run_occlusion_if(
    subject_root: Path,
    work_root: Path,
    task_key: str,
    device_str: str,
    max_repeats: int = 3,
) -> None:
    spec = TASK_SPECS[task_key]
    if not spec["has_indep"]:
        return
    device = torch.device(device_str if torch.cuda.is_available() else "cpu")
    ind = load_clean_cohort(subject_root, spec["cohort"], task=spec["task"], split="validation", modalities=MODALITY_ORDER)
    raw_ind = [ind.features[m] for m in MODALITY_ORDER]
    fnames = [ind.feature_names[m] for m in MODALITY_ORDER]
    shp_ind, qul_ind = _prepare_modality_views(raw_ind, list(MODALITY_ORDER), fnames)
    av_ind = ind.availability_matrix()
    is_bin = spec["task"] == "detection"

    res_root = work_root / "results_if"
    occ_dir = res_root / "occlusion" / task_key
    occ_dir.mkdir(parents=True, exist_ok=True)

    patterns: list[tuple[str, list[bool]]] = [("All_4", [True, True, True, True])]
    for i, m in enumerate(MODALITY_ORDER):
        mask = [True, True, True, True]
        mask[i] = False
        patterns.append((f"Drop_{m}", mask))
    for i, j in itertools.combinations(range(4), 2):
        mask = [True, True, True, True]
        mask[i] = False
        mask[j] = False
        patterns.append((f"Drop_{MODALITY_ORDER[i]}+{MODALITY_ORDER[j]}", mask))

    full_dir = res_root / "main" / task_key / "full"
    ckpts = [
        full_dir / f"repeat_{rep}" / f"fold_{fold}" / "checkpoint.pt"
        for rep in range(1, max_repeats + 1)
        for fold in range(1, 11)
        if (full_dir / f"repeat_{rep}" / f"fold_{fold}" / "checkpoint.pt").exists()
    ]
    if not ckpts:
        return
    bundles = [load_checkpoint_bundle_hagf(cp, device) for cp in ckpts]

    rows = []
    for mode_name, dis_imp, zero_fill in [
        ("HAGF_evidential_completion", False, False),
        ("HAGF_mask_no_imputation", True, False),
        ("HAGF_naive_zero_fill", False, True),
    ]:
        for pat_name, pat_bool in patterns:
            probs_list = [
                predict_bundle_hagf(
                    b,
                    raw_ind,
                    shp_ind,
                    qul_ind,
                    device=device,
                    sample_avail=av_ind,
                    pattern_avail=pat_bool,
                    zero_fill=zero_fill,
                    disable_imputation=dis_imp,
                )["probs"]
                for b in bundles
            ]
            p_ens = np.mean(probs_list, axis=0)
            met = binary_metrics(ind.labels, p_ens) if is_bin else multiclass_metrics(ind.labels, p_ens)
            rows.append({"task": task_key, "model": mode_name, "pattern": pat_name, **met})
    del bundles

    df = pd.DataFrame(rows)
    df.to_csv(occ_dir / "occlusion_summary.csv", index=False)
    print(f"[OCCLUSION-IF] {task_key}: saved {len(df)} rows -> {occ_dir / 'occlusion_summary.csv'}", flush=True)


def run_transfer_if(
    subject_root: Path,
    work_root: Path,
    device_str: str,
    max_repeats: int = 3,
) -> None:
    device = torch.device(device_str if torch.cuda.is_available() else "cpu")
    res_root = work_root / "results_if"
    out_dir = res_root / "cross_study"
    out_dir.mkdir(parents=True, exist_ok=True)

    bie_dev = load_clean_cohort(subject_root, "HRA003209", task="detection", split="cross")
    bie_val = load_clean_cohort(subject_root, "HRA003209", task="detection", split="validation")
    prj_dev = load_clean_cohort(subject_root, "PRJNA929650", task="detection", split="cross")
    prj_val = load_clean_cohort(subject_root, "PRJNA929650", task="detection", split="validation")
    cra_all = load_clean_cohort(subject_root, "CRA001537", task="detection", split="cross")

    pham_all_feats = [np.vstack([prj_dev.features[m], prj_val.features[m]]) for m in SHARED_MODALITIES]
    pham_all_y = np.concatenate([prj_dev.labels, prj_val.labels])
    shared_fnames = [bie_dev.feature_names[m] for m in SHARED_MODALITIES]

    transfer_specs = [
        ("HRA_det", "Bie_EMseq", bie_dev.features["Methylation"].shape[1], [
            ("Pham_All_516", pham_all_y, pham_all_feats),
            ("Pham_Indep_169", prj_val.labels, [prj_val.features[m] for m in SHARED_MODALITIES]),
            ("Zhang_HCC_60", cra_all.labels, [cra_all.features[m] for m in SHARED_MODALITIES]),
        ]),
        ("PRJ_det", "Pham_WGBS", prj_dev.features["Methylation"].shape[1], [
            ("Zhang_HCC_60", cra_all.labels, [cra_all.features[m] for m in SHARED_MODALITIES]),
            ("Bie_Indep_383", bie_val.labels, [bie_val.features[m] for m in SHARED_MODALITIES]),
        ]),
        ("CRA_det", "Zhang_WGBS", cra_all.features["Methylation"].shape[1], [
            ("Pham_Indep_169", prj_val.labels, [prj_val.features[m] for m in SHARED_MODALITIES]),
            ("Bie_Indep_383", bie_val.labels, [bie_val.features[m] for m in SHARED_MODALITIES]),
        ]),
    ]

    mask_patterns = [
        ("Shared_3_FSR_EDM_CNV", [True, True, True, False]),
        ("ChemInvariant_FSR_CNV", [True, False, True, False]),
        ("Single_CNV_only", [False, False, True, False]),
        ("Single_FSR_only", [True, False, False, False]),
        ("Single_EDM_only", [False, True, False, False]),
    ]

    rows = []
    for src_task, src_label, src_meth_dim, targets in transfer_specs:
        ckpt_dir = res_root / "main" / src_task / "full"
        ckpts = [
            ckpt_dir / f"repeat_{rep}" / f"fold_{fold}" / "checkpoint.pt"
            for rep in range(1, max_repeats + 1)
            for fold in range(1, 11)
            if (ckpt_dir / f"repeat_{rep}" / f"fold_{fold}" / "checkpoint.pt").exists()
        ]
        if not ckpts:
            continue
        bundles = [load_checkpoint_bundle_hagf(cp, device) for cp in ckpts]

        for tgt_name, tgt_y, tgt_raw_3 in targets:
            n_t = len(tgt_y)
            dummy_meth = np.zeros((n_t, src_meth_dim), dtype=np.float32)
            raw_4 = tgt_raw_3 + [dummy_meth]
            fnames_4 = shared_fnames + [["dummy"] * src_meth_dim]
            shp_4, qul_4 = _prepare_modality_views(raw_4, list(MODALITY_ORDER), fnames_4)
            av_4 = np.ones((n_t, 4), dtype=bool)
            av_4[:, 3] = False

            for proto, recenter in [
                ("zero_shot_source_scaler", False),
                ("unsupervised_target_aligned", True),
            ]:
                for mode_name, pat_bool in mask_patterns:
                    probs_all = [
                        predict_bundle_hagf(
                            b,
                            raw_4,
                            shp_4,
                            qul_4,
                            device=device,
                            sample_avail=av_4,
                            pattern_avail=pat_bool,
                            unsupervised_recenter=recenter,
                        )["probs"]
                        for b in bundles
                    ]
                    p_ens = np.mean(probs_all, axis=0)
                    met = binary_metrics(tgt_y, p_ens)
                    rows.append({
                        "source": src_label,
                        "target": tgt_name,
                        "protocol": proto,
                        "mask_mode": mode_name,
                        **met,
                    })
            print(f"[TRANSFER-IF] {src_label} -> {tgt_name} done", flush=True)
        del bundles

    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "cross_chemistry_mask_transfer_if.csv", index=False)
    print(f"CROSS_CHEMISTRY_IF_COMPLETE -> {out_dir / 'cross_chemistry_mask_transfer_if.csv'}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--subject-root", type=Path, required=True)
    parser.add_argument("--work-root", type=Path, required=True)
    parser.add_argument("--config-json", type=Path, default=None)
    parser.add_argument(
        "--mode",
        choices=["main", "unimodal", "ablations", "lomo", "sensitivity", "occlusion", "transfer"],
        required=True,
    )
    parser.add_argument("--tasks", nargs="+", default=list(TASK_SPECS.keys()))
    parser.add_argument("--items", nargs="+", default=None)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--max-repeats", type=int, default=5)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    split_dir = args.work_root / "splits"
    res_root = args.work_root / "results_if"
    cfg = load_cfg(args.config_json)

    if args.mode == "transfer":
        run_transfer_if(args.subject_root, args.work_root, args.device, max_repeats=min(args.max_repeats, 3))
        return

    for tk in args.tasks:
        spec = TASK_SPECS[tk]
        if args.mode == "occlusion":
            run_occlusion_if(args.subject_root, args.work_root, tk, args.device, max_repeats=min(args.max_repeats, 3))
            continue

        cohort = load_clean_cohort(args.subject_root, spec["cohort"], task=spec["task"], split="cross")
        ind = load_clean_cohort(args.subject_root, spec["cohort"], task=spec["task"], split="validation") if spec["has_indep"] else None
        sp_file = split_dir / f"{spec['cohort']}_{spec['task']}_splits.json"
        splits = load_frozen_splits(cohort, sp_file)

        if args.mode == "main":
            out_dir = res_root / "main" / tk / "full"
            if (out_dir / "summary.json").exists() and not args.overwrite:
                print(f"[SKIP] main/{tk}", flush=True)
                continue
            save_ck = tk in ("CRA_det", "PRJ_det", "HRA_det", "HRA_too8")
            res = run_hagf_experiment(
                cohort, splits, out_dir, cfg, variant="full",
                device_str=args.device, independent=ind, max_repeats=args.max_repeats,
                save_checkpoints=save_ck, save_checkpoints_max_repeat=3,
                save_masks=True, save_stage1_cache=True,
            )
            print(_fmt_summary("MAIN-IF", tk, res), flush=True)

        elif args.mode == "unimodal":
            mods = args.items if args.items else list(MODALITY_ORDER)
            s1_dir = res_root / "main" / tk / "full"
            for mod in mods:
                out_dir = res_root / "unimodal" / tk / mod
                if (out_dir / "summary.json").exists() and not args.overwrite:
                    continue
                c_sub = load_clean_cohort(args.subject_root, spec["cohort"], task=spec["task"], split="cross", modalities=[mod])
                i_sub = load_clean_cohort(args.subject_root, spec["cohort"], task=spec["task"], split="validation", modalities=[mod]) if spec["has_indep"] else None
                m_idx = [list(MODALITY_ORDER).index(mod)]
                res = run_hagf_experiment(
                    c_sub, splits, out_dir, cfg, variant="full",
                    device_str=args.device, independent=i_sub, max_repeats=args.max_repeats,
                    stage1_cache_dir=(s1_dir if s1_dir.exists() else None),
                    stage1_modality_indices=m_idx,
                )
                print(_fmt_summary(f"UNI:{mod}", tk, res), flush=True)

        elif args.mode == "ablations":
            ab_list = args.items if args.items else CORE_ABLATIONS
            s2_only_set = {"no_bayes_llr", "no_conflict_synergy", "no_evidential_imp", "no_modality_dropout"}
            s1_dir = res_root / "main" / tk / "full"
            for ab_name in ab_list:
                out_dir = res_root / "ablations" / tk / ab_name
                if (out_dir / "summary.json").exists() and not args.overwrite:
                    continue
                res = run_hagf_experiment(
                    cohort, splits, out_dir, cfg, variant=ab_name,
                    device_str=args.device, independent=ind, max_repeats=args.max_repeats,
                    stage1_cache_dir=(s1_dir if ab_name in s2_only_set else None),
                )
                print(_fmt_summary(f"ABL:{ab_name}", tk, res), flush=True)

        elif args.mode == "lomo":
            drops = args.items if args.items else list(MODALITY_ORDER)
            s1_dir = res_root / "main" / tk / "full"
            for drop_m in drops:
                keep = [m for m in MODALITY_ORDER if m != drop_m]
                keep_idx = [list(MODALITY_ORDER).index(m) for m in keep]
                out_dir = res_root / "lomo" / tk / f"drop_{drop_m}"
                if (out_dir / "summary.json").exists() and not args.overwrite:
                    continue
                c_sub = load_clean_cohort(args.subject_root, spec["cohort"], task=spec["task"], split="cross", modalities=keep)
                i_sub = load_clean_cohort(args.subject_root, spec["cohort"], task=spec["task"], split="validation", modalities=keep) if spec["has_indep"] else None
                res = run_hagf_experiment(
                    c_sub, splits, out_dir, cfg, variant="full",
                    device_str=args.device, independent=i_sub, max_repeats=args.max_repeats,
                    stage1_cache_dir=(s1_dir if s1_dir.exists() else None),
                    stage1_modality_indices=keep_idx,
                )
                print(_fmt_summary(f"LOMO:-{drop_m}", tk, res), flush=True)

        elif args.mode == "sensitivity":
            sweeps = [
                ("K_1", {"num_submodels": 1}), ("K_2", {"num_submodels": 2}),
                ("K_4", {"num_submodels": 4}), ("K_8", {"num_submodels": 8}),
                ("d_32", {"d_model": 32}), ("d_48", {"d_model": 48}),
                ("d_64", {"d_model": 64}), ("d_96", {"d_model": 96}),
                ("NE_2", {"num_experts": 2}), ("NE_4", {"num_experts": 4}), ("NE_6", {"num_experts": 6}),
                ("mdrop_0.0", {"modality_dropout": 0.0, "drop2_prob": 0.0}),
                ("mdrop_0.15", {"modality_dropout": 0.15, "drop2_prob": 0.10}),
                ("mdrop_0.25", {"modality_dropout": 0.25, "drop2_prob": 0.15}),
                ("mdrop_0.4", {"modality_dropout": 0.40, "drop2_prob": 0.20}),
            ]
            if args.items:
                sweeps = [s for s in sweeps if s[0] in set(args.items)]
            s1_dir = res_root / "main" / tk / "full"
            for sname, overrides in sweeps:
                out_dir = res_root / "sensitivity" / tk / sname
                if (out_dir / "summary.json").exists() and not args.overwrite:
                    continue
                scfg = dataclasses.replace(cfg, **overrides)
                is_s2_only = sname.startswith(("NE_", "mdrop_")) or sname in ("K_4", "d_64")
                res = run_hagf_experiment(
                    cohort, splits, out_dir, scfg, variant="full",
                    device_str=args.device, independent=ind, max_repeats=min(args.max_repeats, 3),
                    stage1_cache_dir=(s1_dir if is_s2_only else None),
                )
                print(_fmt_summary(f"SENS:{sname}", tk, res), flush=True)


if __name__ == "__main__":
    main()
