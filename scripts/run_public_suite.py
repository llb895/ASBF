"""Unified Resumable 5x10 / 5x5 Benchmark Suite Runner for Public Multi-Omics & Official cfDNA Cohorts.

Stores all outputs cleanly under `<work-root>/results_public/<task_key>/`:
  - main/full/               (HAGF full + Stage-1 OOF cache + Repeat-1 checkpoints + sparse masks)
  - baselines/<model>/       (11 universal comparators on multi-omics; 16 comparators on cfDNA)
  - unimodal/<mod>/          (Exact Stage-1-cached unimodal HAGF branches)
  - lomo/drop_<mod>/         (Exact Stage-1-cached leave-one-modality-out HAGF)
  - ablations/<variant>/     (Core pillar ablations incl. Theorem 1 joint_clock_e2e falsification)
  - occlusion/               (Theorem 3b frozen missing-modality stress test: Evid-LLR vs Mask-Only vs Zero-Fill)
"""

from __future__ import annotations

import argparse
import itertools
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

torch.set_num_threads(1)
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from asbf.public_data import PUBLIC_TASK_SPECS, load_or_create_public_splits, load_public_task
from asbf.trainer import (
    TrainConfigHAGF,
    _prepare_modality_views,
    load_checkpoint_bundle_hagf,
    predict_bundle_hagf,
    run_hagf_experiment,
)
from asbf.metrics import binary_metrics, multiclass_metrics
from asbf.faithful_baselines import (
    ALL_16_BASELINES,
    DEEP_BASELINES,
    MULTIOMICS_BASELINES,
    run_faithful_baseline,
)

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
STAGE2_ONLY_ABLATIONS = {"no_bayes_llr", "no_conflict_synergy", "no_evidential_imp"}


def load_cfg(config_json: Path | None) -> TrainConfigHAGF:
    if config_json is not None and config_json.exists():
        return TrainConfigHAGF(**json.loads(config_json.read_text(encoding="utf-8")))
    return TrainConfigHAGF()


def _fmt_summary(tag: str, tk: str, res: dict) -> str:
    cv_m = res["cv"]["sample_averaged_metrics"]
    ind = res.get("independent")
    is_bin = "auc" in cv_m
    if is_bin:
        s = f"[{tag}] {tk:12s} | CV_AUC={cv_m['auc']:.4f} AUPRC={cv_m['auprc']:.4f} ECE={cv_m['ece']:.4f}"
        if ind:
            im = ind["all_ensemble_metrics"]
            s += f" | IND_AUC={im['auc']:.4f} S95={im['sens_95']:.3f} ECE={im['ece']:.4f}"
    else:
        s = f"[{tag}] {tk:12s} | CV_T1={cv_m['top1_accuracy']:.4f} T2={cv_m['top2_accuracy']:.4f} F1={cv_m['macro_f1']:.4f} OvR={cv_m['macro_ovr_auc']:.4f} ECE={cv_m['ece']:.4f}"
        if ind:
            im = ind["all_ensemble_metrics"]
            s += f" | IND_T1={im['top1_accuracy']:.4f} T2={im['top2_accuracy']:.4f} F1={im['macro_f1']:.4f} OvR={im['macro_ovr_auc']:.4f} ECE={im['ece']:.4f}"
    return s + f" ({res.get('total_runtime_sec', 0.0):.1f}s)"


def run_occlusion_public(
    public_root: Path,
    work_root: Path,
    task_key: str,
    device_str: str,
    max_repeats: int = 1,
) -> None:
    """Frozen missing-modality stress test (Theorem 3b).

    - On tasks with a sealed independent cohort (SPOT_*, ROSMAP): evaluates the frozen
      ensemble on the sealed independent cohort.
    - On CV-only cohorts (ML_BRCA, ML_OV, ML_GBM): evaluates strictly out-of-fold on Repeat 1
      (every sample scored strictly by the fold checkpoint that never saw it in training).
    """
    dev, ind = load_public_task(public_root, task_key)
    splits = load_or_create_public_splits(work_root, task_key, dev, repeats=5)
    device = torch.device(device_str if torch.cuda.is_available() else "cpu")
    mods = dev.modality_names
    M = len(mods)
    is_bin = dev.num_classes == 2

    res_root = work_root / "results_public" / task_key
    full_dir = res_root / "main" / "full"
    occ_dir = res_root / "occlusion"
    occ_dir.mkdir(parents=True, exist_ok=True)
    out_csv = occ_dir / "frozen_occlusion_summary.csv"

    patterns: list[tuple[str, list[bool]]] = [(f"All_{M}", [True] * M)]
    for i, m in enumerate(mods):
        mask = [True] * M
        mask[i] = False
        patterns.append((f"Drop_{m}", mask))
    if M >= 3:
        for i, j in itertools.combinations(range(M), 2):
            mask = [True] * M
            mask[i] = False
            mask[j] = False
            patterns.append((f"Drop_{mods[i]}+{mods[j]}", mask))

    modes = [
        ("HAGF_evidential_completion", False, False),
        ("HAGF_mask_no_imputation", True, False),
        ("HAGF_naive_zero_fill", False, True),
    ]

    rows = []
    if ind is not None:
        ckpts = [
            full_dir / f"repeat_{rep}" / f"fold_{fold}" / "checkpoint.pt"
            for rep in range(1, max_repeats + 1)
            for fold in range(1, PUBLIC_TASK_SPECS[task_key]["n_splits"] + 1)
            if (full_dir / f"repeat_{rep}" / f"fold_{fold}" / "checkpoint.pt").exists()
        ]
        if not ckpts:
            print(f"[OCC-SKIP] {task_key}: no checkpoints found under {full_dir}", flush=True)
            return
        bundles = [load_checkpoint_bundle_hagf(p, device) for p in ckpts]
        raw_ev = [ind.features[m] for m in mods]
        fnames = [ind.feature_names[m] for m in mods]
        shp_ev, qul_ev = _prepare_modality_views(raw_ev, mods, fnames)
        av_ev = ind.availability_matrix()
        y_ev = ind.labels
        eval_split = "independent"

        for mode_name, disable_imp, naive_zero in modes:
            for pat_name, keep_vec in patterns:
                probs_list = [
                    predict_bundle_hagf(
                        b,
                        raw_ev,
                        shp_ev,
                        qul_ev,
                        device,
                        sample_avail=av_ev,
                        pattern_avail=keep_vec,
                        zero_fill=naive_zero,
                        disable_imputation=disable_imp,
                    )["probs"]
                    for b in bundles
                ]
                p_mean = np.mean(probs_list, axis=0)
                m_res = binary_metrics(y_ev, p_mean) if is_bin else multiclass_metrics(y_ev, p_mean)
                rows.append({"task": task_key, "eval_split": eval_split, "model": mode_name, "pattern": pat_name, **m_res})
    else:
        # Strict out-of-fold occlusion evaluation on Repeat 1
        rep1_splits = [sp for sp in splits if sp["repeat"] == 1]
        raw_all = [dev.features[m] for m in mods]
        fnames = [dev.feature_names[m] for m in mods]
        shp_all, qul_all = _prepare_modality_views(raw_all, mods, fnames)
        av_all = dev.availability_matrix()
        y_all = dev.labels
        eval_split = "oof_rep1"

        fold_bundles = []
        for sp in rep1_splits:
            cp = full_dir / f"repeat_1" / f"fold_{sp['fold']}" / "checkpoint.pt"
            if not cp.exists():
                print(f"[OCC-SKIP] {task_key}: missing {cp}", flush=True)
                return
            fold_bundles.append((sp["test_idx"], load_checkpoint_bundle_hagf(cp, device)))

        for mode_name, disable_imp, naive_zero in modes:
            for pat_name, keep_vec in patterns:
                oof_p = np.zeros((len(y_all), dev.num_classes), dtype=np.float64)
                for te_idx, b in fold_bundles:
                    r_te = [raw_all[i][te_idx] for i in range(M)]
                    s_te = [shp_all[i][te_idx] for i in range(M)]
                    q_te = [qul_all[i][te_idx] for i in range(M)]
                    a_te = av_all[te_idx]
                    oof_p[te_idx] = predict_bundle_hagf(
                        b,
                        r_te,
                        s_te,
                        q_te,
                        device,
                        sample_avail=a_te,
                        pattern_avail=keep_vec,
                        zero_fill=naive_zero,
                        disable_imputation=disable_imp,
                    )["probs"]
                m_res = binary_metrics(y_all, oof_p) if is_bin else multiclass_metrics(y_all, oof_p)
                rows.append({"task": task_key, "eval_split": eval_split, "model": mode_name, "pattern": pat_name, **m_res})

    df_out = pd.DataFrame(rows)
    df_out.to_csv(out_csv, index=False)
    print(f"[OCC-DONE] {task_key} ({eval_split}): saved {len(df_out)} rows -> {out_csv}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--public-root", type=Path, required=True)
    ap.add_argument("--work-root", type=Path, required=True)
    ap.add_argument("--config-json", type=Path, required=True)
    ap.add_argument("--mode", choices=["main", "baselines", "unimodal", "lomo", "ablations", "occlusion"], required=True)
    ap.add_argument("--tasks", nargs="+", required=True)
    ap.add_argument("--items", nargs="*", default=None)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--max-repeats", type=int, default=5)
    ap.add_argument("--cpu-workers", type=int, default=6)
    ap.add_argument("--save-ckpt-max-rep", type=int, default=1)
    args = ap.parse_args()

    cfg = load_cfg(args.config_json)

    for tk in args.tasks:
        spec = PUBLIC_TASK_SPECS[tk]
        dev, ind = load_public_task(args.public_root, tk)
        splits = load_or_create_public_splits(args.work_root, tk, dev, repeats=5)
        res_root = args.work_root / "results_public" / tk
        s1_cache = res_root / "main" / "full"

        if args.mode == "main":
            out_dir = res_root / "main" / "full"
            if (out_dir / "summary.json").exists():
                print(f"[SKIP] main/{tk}/full already done", flush=True)
                continue
            res = run_hagf_experiment(
                cohort=dev,
                splits=splits,
                output_dir=out_dir,
                cfg=cfg,
                variant="full",
                device_str=args.device,
                independent=ind,
                max_repeats=args.max_repeats,
                save_checkpoints=True,
                save_checkpoints_max_repeat=args.save_ckpt_max_rep,
                save_masks=True,
                save_stage1_cache=True,
            )
            print(_fmt_summary("MAIN", tk, res), flush=True)

        elif args.mode == "baselines":
            default_models = list(ALL_16_BASELINES) if spec["regime"] == "cfdna" else list(MULTIOMICS_BASELINES)
            models = args.items if args.items else default_models
            for mname in models:
                out_dir = res_root / "baselines" / mname
                if (out_dir / "summary.json").exists():
                    print(f"[SKIP] baselines/{tk}/{mname} already done", flush=True)
                    continue
                res = run_faithful_baseline(
                    name=mname,
                    cohort=dev,
                    splits=splits,
                    output_dir=out_dir,
                    device_str=args.device,
                    independent=ind,
                    max_repeats=args.max_repeats,
                    cpu_workers=args.cpu_workers,
                )
                print(_fmt_summary(f"BASE:{mname}", tk, res), flush=True)

        elif args.mode == "unimodal":
            mods = args.items if args.items else dev.modality_names
            for m in mods:
                m_idx = dev.modality_names.index(m)
                out_dir = res_root / "unimodal" / m
                if (out_dir / "summary.json").exists():
                    print(f"[SKIP] unimodal/{tk}/{m} already done", flush=True)
                    continue
                sub_dev = type(dev)(
                    cohort=dev.cohort,
                    task=dev.task,
                    split=dev.split,
                    ids=dev.ids,
                    labels=dev.labels,
                    raw_labels=dev.raw_labels,
                    features={m: dev.features[m]},
                    feature_names={m: dev.feature_names[m]},
                    sample_available={m: dev.sample_available[m]},
                    n_classes_override=dev.num_classes,
                )
                sub_ind = None
                if ind is not None:
                    sub_ind = type(ind)(
                        cohort=ind.cohort,
                        task=ind.task,
                        split=ind.split,
                        ids=ind.ids,
                        labels=ind.labels,
                        raw_labels=ind.raw_labels,
                        features={m: ind.features[m]},
                        feature_names={m: ind.feature_names[m]},
                        sample_available={m: ind.sample_available[m]},
                        n_classes_override=ind.num_classes,
                    )
                res = run_hagf_experiment(
                    cohort=sub_dev,
                    splits=splits,
                    output_dir=out_dir,
                    cfg=cfg,
                    variant="full",
                    device_str=args.device,
                    independent=sub_ind,
                    max_repeats=args.max_repeats,
                    stage1_cache_dir=s1_cache if (s1_cache / "summary.json").exists() else None,
                    stage1_modality_indices=[m_idx] if (s1_cache / "summary.json").exists() else None,
                )
                print(_fmt_summary(f"UNI:{m}", tk, res), flush=True)

        elif args.mode == "lomo":
            mods = args.items if args.items else dev.modality_names
            for drop_m in mods:
                keep = [m for m in dev.modality_names if m != drop_m]
                keep_idx = [dev.modality_names.index(m) for m in keep]
                out_dir = res_root / "lomo" / f"drop_{drop_m}"
                if (out_dir / "summary.json").exists():
                    print(f"[SKIP] lomo/{tk}/drop_{drop_m} already done", flush=True)
                    continue
                sub_dev = type(dev)(
                    cohort=dev.cohort,
                    task=dev.task,
                    split=dev.split,
                    ids=dev.ids,
                    labels=dev.labels,
                    raw_labels=dev.raw_labels,
                    features={m: dev.features[m] for m in keep},
                    feature_names={m: dev.feature_names[m] for m in keep},
                    sample_available={m: dev.sample_available[m] for m in keep},
                    n_classes_override=dev.num_classes,
                )
                sub_ind = None
                if ind is not None:
                    sub_ind = type(ind)(
                        cohort=ind.cohort,
                        task=ind.task,
                        split=ind.split,
                        ids=ind.ids,
                        labels=ind.labels,
                        raw_labels=ind.raw_labels,
                        features={m: ind.features[m] for m in keep},
                        feature_names={m: ind.feature_names[m] for m in keep},
                        sample_available={m: ind.sample_available[m] for m in keep},
                        n_classes_override=ind.num_classes,
                    )
                res = run_hagf_experiment(
                    cohort=sub_dev,
                    splits=splits,
                    output_dir=out_dir,
                    cfg=cfg,
                    variant="full",
                    device_str=args.device,
                    independent=sub_ind,
                    max_repeats=args.max_repeats,
                    stage1_cache_dir=s1_cache if (s1_cache / "summary.json").exists() else None,
                    stage1_modality_indices=keep_idx if (s1_cache / "summary.json").exists() else None,
                )
                print(_fmt_summary(f"LOMO:-{drop_m}", tk, res), flush=True)

        elif args.mode == "ablations":
            abls = args.items if args.items else CORE_ABLATIONS
            for var in abls:
                out_dir = res_root / "ablations" / var
                if (out_dir / "summary.json").exists():
                    print(f"[SKIP] ablations/{tk}/{var} already done", flush=True)
                    continue
                use_cache = (var in STAGE2_ONLY_ABLATIONS) and (s1_cache / "summary.json").exists()
                res = run_hagf_experiment(
                    cohort=dev,
                    splits=splits,
                    output_dir=out_dir,
                    cfg=cfg,
                    variant=var,
                    device_str=args.device,
                    independent=ind,
                    max_repeats=args.max_repeats,
                    stage1_cache_dir=s1_cache if use_cache else None,
                )
                print(_fmt_summary(f"ABL:{var}", tk, res), flush=True)

        elif args.mode == "occlusion":
            run_occlusion_public(
                public_root=args.public_root,
                work_root=args.work_root,
                task_key=tk,
                device_str=args.device,
                max_repeats=args.save_ckpt_max_rep,
            )


if __name__ == "__main__":
    main()
