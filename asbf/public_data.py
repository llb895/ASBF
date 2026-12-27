"""Clean, Leakage-Free Public Multi-Omics & Official cfDNA Benchmark Loaders (Route 1).

Covers two complementary biomedical regimes on 100% open, forensically audited cohorts:
1. Official Open-Access Multi-Omics Benchmarks:
   - MLOmics (Nature Scientific Data 2025, AIBIC/MLOmics, Original 4-modality raw asymmetry):
       * ML_BRCA     (N=671,  C=5 PAM50 subtypes, 345..19,533 dims -> 56.6x asymmetry)
       * ML_OV       (N=284,  C=4 subtypes,       244..19,528 dims -> 80.0x asymmetry)
       * ML_GBM      (N=244,  C=5 subtypes,       308..19,539 dims -> 63.4x asymmetry)
       * ML_PanCancer(N=8314, C=32 cancer types,  383..3,217 dims  ->  8.4x asymmetry)
   - MOGONET Official ROSMAP (Alzheimer's Disease, txWang/MOGONET):
       * ROSMAP      (N=245 Dev + 106 Official Sealed Test, C=2, 3 views: mRNA/Methy/miRNA)
2. Official Author-Released Public Pan-Cancer cfDNA Liquid Biopsy (eLife 2023 SPOT-MAS):
   - GS-ECD-Research (Nguyen et al., eLife 2023, 6 official modalities: 151..2,734 -> 18.1x):
       * SPOT_det    (1,575 Discovery + 713 Sealed Validation, C=2 MCED)
       * SPOT_too6   (1,575 Discovery + 713 Sealed Validation, C=6 Healthy + 5 Cancers)
       * SPOT_too5   (499 Discovery + 239 Sealed Validation, C=5 Cancers official eLife TOO)
"""

from __future__ import annotations

import json
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold, train_test_split

from .data import LoadedCohort

PUBLIC_TASK_SPECS: dict[str, dict] = {
    "ROSMAP": {
        "regime": "multiomics",
        "source": "mogonet",
        "cohort": "ROSMAP",
        "task": "detection",
        "num_classes": 2,
        "has_indep": True,
        "n_splits": 10,
        "seed": 202611,
        "modalities": ("mRNA", "Methy", "miRNA"),
    },
    "ML_BRCA": {
        "regime": "multiomics",
        "source": "mlomics",
        "mlomics_dir": "GS-BRCA",
        "mlomics_prefix": "BRCA",
        "cohort": "ML_BRCA",
        "task": "subtype_5",
        "num_classes": 5,
        "has_indep": False,
        "n_splits": 10,
        "seed": 202612,
        "modalities": ("miRNA", "mRNA", "Methy", "CNV"),
    },
    "ML_OV": {
        "regime": "multiomics",
        "source": "mlomics",
        "mlomics_dir": "GS-OV",
        "mlomics_prefix": "OV",
        "cohort": "ML_OV",
        "task": "subtype_4",
        "num_classes": 4,
        "has_indep": False,
        "n_splits": 10,
        "seed": 202613,
        "modalities": ("miRNA", "mRNA", "Methy", "CNV"),
    },
    "ML_GBM": {
        "regime": "multiomics",
        "source": "mlomics",
        "mlomics_dir": "GS-GBM",
        "mlomics_prefix": "GBM",
        "cohort": "ML_GBM",
        "task": "subtype_5",
        "num_classes": 5,
        "has_indep": False,
        "n_splits": 10,
        "seed": 202614,
        "modalities": ("miRNA", "mRNA", "Methy", "CNV"),
    },
    "ML_PanCancer": {
        "regime": "multiomics",
        "source": "mlomics",
        "mlomics_dir": "Pan-cancer",
        "mlomics_prefix": "Pan-cancer",
        "cohort": "ML_PanCancer",
        "task": "pancancer_32",
        "num_classes": 32,
        "has_indep": False,
        "n_splits": 5,  # min class size = 9 -> 5-fold stratified CV is exact
        "seed": 202615,
        "modalities": ("miRNA", "mRNA", "Methy", "CNV"),
    },
    "SPOT_det": {
        "regime": "cfdna",
        "source": "spotmas_elife",
        "cohort": "SPOT_MAS",
        "task": "detection",
        "num_classes": 2,
        "has_indep": True,
        "n_splits": 10,
        "seed": 202621,
        "modalities": ("FLEN", "MOTIF", "TMD", "GWFP", "CNA", "GWMD"),
    },
    "SPOT_too6": {
        "regime": "cfdna",
        "source": "spotmas_elife",
        "cohort": "SPOT_MAS",
        "task": "tissue_6",
        "num_classes": 6,
        "has_indep": True,
        "n_splits": 10,
        "seed": 202622,
        "modalities": ("FLEN", "MOTIF", "TMD", "GWFP", "CNA", "GWMD"),
    },
    "SPOT_too5": {
        "regime": "cfdna",
        "source": "spotmas_elife",
        "cohort": "SPOT_MAS",
        "task": "tissue_5",
        "num_classes": 5,
        "has_indep": True,
        "n_splits": 10,
        "seed": 202623,
        "modalities": ("FLEN", "MOTIF", "TMD", "GWFP", "CNA", "GWMD"),
    },
}

SPOT_CANCER_MAP = {
    "Breast cancer": 0,
    "CRC cancer": 1,
    "Gastric cancer": 2,
    "Liver cancer": 3,
    "Lung cancer": 4,
}
SPOT_CLASS6_MAP = {
    "Control": 0,
    "Breast cancer": 1,
    "CRC cancer": 2,
    "Gastric cancer": 3,
    "Liver cancer": 4,
    "Lung cancer": 5,
}
SPOT_PREFIX_ORDER = (
    ("FLEN", "flen_"),
    ("MOTIF", "MOTIF_"),
    ("TMD", "TMD_"),
    ("GWFP", "GWFP_"),
    ("CNA", "CNA_"),
    ("GWMD", "GWMD_"),
)


def _save_cohort_npz(path: Path, cohort: LoadedCohort) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, np.ndarray] = {
        "ids": cohort.ids,
        "labels": cohort.labels,
        "raw_labels": cohort.raw_labels,
        "modalities": np.array(cohort.modality_names),
        "n_classes": np.array([cohort.num_classes], dtype=np.int64),
    }
    for m in cohort.modality_names:
        payload[f"feat_{m}"] = cohort.features[m].astype(np.float32)
        payload[f"fname_{m}"] = np.array(cohort.feature_names[m])
        payload[f"avail_{m}"] = cohort.sample_available[m].astype(bool)
    np.savez(path, **payload)


def _load_cohort_npz(path: Path, cohort_name: str, task: str, split: str) -> LoadedCohort:
    z = np.load(path, allow_pickle=True)
    mods = [str(m) for m in z["modalities"]]
    feats = {m: z[f"feat_{m}"].astype(np.float32) for m in mods}
    fnames = {m: [str(x) for x in z[f"fname_{m}"]] for m in mods}
    avail = {m: z[f"avail_{m}"].astype(bool) for m in mods}
    return LoadedCohort(
        cohort=cohort_name,
        task=task,
        split=split,
        ids=z["ids"].astype(str),
        labels=z["labels"].astype(np.int64),
        raw_labels=z["raw_labels"].astype(str),
        features=feats,
        feature_names=fnames,
        sample_available=avail,
        n_classes_override=int(z["n_classes"][0]),
    )


def _load_rosmap(public_root: Path, split: str) -> LoadedCohort:
    rdir = public_root / "mogonet" / "ROSMAP"
    suf = "tr" if split == "cross" else "te"
    y = pd.read_csv(rdir / f"labels_{suf}.csv", header=None).values.ravel().astype(np.int64)
    ids = np.array([f"ROSMAP_{suf}_{i:04d}" for i in range(len(y))], dtype=str)
    feats, fnames, avail = {}, {}, {}
    for idx, m in enumerate(("mRNA", "Methy", "miRNA"), 1):
        X = pd.read_csv(rdir / f"{idx}_{suf}.csv", header=None).values.astype(np.float32)
        X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
        fn_path = rdir / f"{idx}_featname.csv"
        if fn_path.exists():
            fn = pd.read_csv(fn_path, header=None).iloc[:, 0].astype(str).tolist()
        else:
            fn = [f"{m}_{j}" for j in range(X.shape[1])]
        feats[m] = X
        fnames[m] = fn
        avail[m] = np.ones(len(y), dtype=bool)
    return LoadedCohort(
        cohort="ROSMAP",
        task="detection",
        split=split,
        ids=ids,
        labels=y,
        raw_labels=np.where(y == 1, "AD", "Control").astype(str),
        features=feats,
        feature_names=fnames,
        sample_available=avail,
        n_classes_override=2,
    )


def _load_mlomics(public_root: Path, task_key: str) -> LoadedCohort:
    spec = PUBLIC_TASK_SPECS[task_key]
    cache_path = public_root / "cache" / f"{task_key}.npz"
    if cache_path.exists():
        return _load_cohort_npz(cache_path, spec["cohort"], spec["task"], "cross")

    cdir = public_root / "mlomics" / spec["mlomics_dir"] / "Original"
    pref = spec["mlomics_prefix"]
    ldf = pd.read_csv(cdir / f"{pref}_label_num.csv")
    y_raw = ldf.iloc[:, -1].values
    uniq = np.unique(y_raw)
    y = np.searchsorted(uniq, y_raw).astype(np.int64)

    feats, fnames, avail = {}, {}, {}
    ref_ids: list[str] | None = None
    for mod in spec["modalities"]:
        df = pd.read_csv(cdir / f"{pref}_{mod}.csv", index_col=0)
        if df.shape[1] == len(y):
            # Standard MLOmics Original layout: rows=features, cols=samples
            sids = [str(c) for c in df.columns]
            if ref_ids is None:
                ref_ids = sids
            elif sids != ref_ids:
                df = df[ref_ids]
            X = df.values.T.astype(np.float32)
            fn = [str(r) for r in df.index]
        elif df.shape[0] == len(y):
            sids = [str(r) for r in df.index]
            if ref_ids is None:
                ref_ids = sids
            elif sids != ref_ids:
                df = df.loc[ref_ids]
            X = df.values.astype(np.float32)
            fn = [str(c) for c in df.columns]
        else:
            raise ValueError(f"Unexpected shape for {task_key}/{mod}: {df.shape} vs N={len(y)}")

        X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
        feats[mod] = X
        fnames[mod] = fn
        avail[mod] = (np.abs(X).max(axis=1) > 1e-8)

    cohort = LoadedCohort(
        cohort=spec["cohort"],
        task=spec["task"],
        split="cross",
        ids=np.array(ref_ids, dtype=str),
        labels=y,
        raw_labels=y_raw.astype(str),
        features=feats,
        feature_names=fnames,
        sample_available=avail,
        n_classes_override=int(len(uniq)),
    )
    _save_cohort_npz(cache_path, cohort)
    return cohort


def _read_xlsx_first_sheet(xlsx_path: Path) -> pd.DataFrame:
    """Zero-dependency OpenXML .xlsx parser (avoids requiring openpyxl)."""
    with zipfile.ZipFile(xlsx_path, "r") as zf:
        ss: list[str] = []
        if "xl/sharedStrings.xml" in zf.namelist():
            root = ET.fromstring(zf.read("xl/sharedStrings.xml"))
            ns = {"s": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}
            for si in root.findall("s:si", ns):
                texts = [t.text or "" for t in si.findall(".//s:t", ns)]
                ss.append("".join(texts))
        sh = ET.fromstring(zf.read("xl/worksheets/sheet1.xml"))
        ns = {"s": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}
        rows_dict: list[dict[int, str]] = []
        max_col = 0
        for row in sh.findall(".//s:sheetData/s:row", ns):
            rdict: dict[int, str] = {}
            for c in row.findall("s:c", ns):
                ref = c.attrib.get("r", "")
                letters = "".join(ch for ch in ref if ch.isalpha())
                col_idx = 0
                for ch in letters:
                    col_idx = col_idx * 26 + (ord(ch.upper()) - ord("A") + 1)
                col_idx -= 1
                t = c.attrib.get("t", "")
                v_el = c.find("s:v", ns)
                if v_el is None or v_el.text is None:
                    val = ""
                elif t == "s":
                    val = ss[int(v_el.text)]
                else:
                    val = v_el.text
                rdict[col_idx] = val
                if col_idx + 1 > max_col:
                    max_col = col_idx + 1
            rows_dict.append(rdict)
    if not rows_dict:
        return pd.DataFrame()
    header = [rows_dict[0].get(i, f"col_{i}").strip() or f"col_{i}" for i in range(max_col)]
    data = [[r.get(i, "") for i in range(max_col)] for r in rows_dict[1:]]
    return pd.DataFrame(data, columns=header)


def _load_spotmas_elife(public_root: Path, task_key: str, split: str) -> LoadedCohort:
    spec = PUBLIC_TASK_SPECS[task_key]
    cache_path = public_root / "cache" / f"{task_key}_{split}.npz"
    if cache_path.exists():
        return _load_cohort_npz(cache_path, spec["cohort"], spec["task"], split)

    sdir = public_root / "spotmas_elife"
    meta = _read_xlsx_first_sheet(sdir / "metadata.xlsx")
    meta = meta[meta["SampleID"].astype(str).str.strip() != ""].copy()
    meta["SampleID"] = meta["SampleID"].astype(str).str.strip()
    meta["Group"] = meta["Group"].astype(str).str.strip()
    meta["Label"] = meta["Label"].astype(str).str.strip()

    target_group = "Discovery" if split == "cross" else "Validation"
    sub_meta = meta[meta["Group"] == target_group].copy()
    if task_key == "SPOT_too5":
        sub_meta = sub_meta[sub_meta["Label"].isin(SPOT_CANCER_MAP.keys())].copy()
    else:
        sub_meta = sub_meta[sub_meta["Label"].isin(SPOT_CLASS6_MAP.keys())].copy()

    # Load full CSV once (or parse from raw CSV) and align strictly by SampleID
    raw_df = pd.read_csv(sdir / "ECD-Data_pan_cancer_paper.csv")
    raw_df["SampleID"] = raw_df["SampleID"].astype(str).str.strip()
    raw_df = raw_df.drop_duplicates(subset=["SampleID"]).set_index("SampleID")

    keep_ids = [sid for sid in sub_meta["SampleID"].tolist() if sid in raw_df.index]
    sub_meta = sub_meta.drop_duplicates(subset=["SampleID"]).set_index("SampleID").loc[keep_ids]
    aligned = raw_df.loc[keep_ids]

    raw_lbl = sub_meta["Label"].to_numpy(dtype=str)
    if task_key == "SPOT_det":
        y = (raw_lbl != "Control").astype(np.int64)
        n_cls = 2
    elif task_key == "SPOT_too6":
        y = np.array([SPOT_CLASS6_MAP[s] for s in raw_lbl], dtype=np.int64)
        n_cls = 6
    else:
        y = np.array([SPOT_CANCER_MAP[s] for s in raw_lbl], dtype=np.int64)
        n_cls = 5

    all_cols = list(aligned.columns)
    feats, fnames, avail = {}, {}, {}
    for mod, pref in SPOT_PREFIX_ORDER:
        cols = [c for c in all_cols if c.startswith(pref)]
        X = aligned[cols].to_numpy(dtype=np.float32)
        X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
        feats[mod] = X
        fnames[mod] = cols
        # Unsupervised genuine extraction-failure mask (preserve diploid zero CNA rows)
        if mod == "CNA":
            avail[mod] = np.ones(len(y), dtype=bool)
        else:
            avail[mod] = (np.abs(X).max(axis=1) > 1e-8)

    cohort = LoadedCohort(
        cohort=spec["cohort"],
        task=spec["task"],
        split=split,
        ids=np.array(keep_ids, dtype=str),
        labels=y,
        raw_labels=raw_lbl,
        features=feats,
        feature_names=fnames,
        sample_available=avail,
        n_classes_override=n_cls,
    )
    _save_cohort_npz(cache_path, cohort)
    return cohort


def load_public_task(
    public_root: Path,
    task_key: str,
    development_only: bool = False,
) -> tuple[LoadedCohort, LoadedCohort | None]:
    """Load `(dev_cohort, sealed_independent_or_None)` for any Route 1 public benchmark."""
    spec = PUBLIC_TASK_SPECS[task_key]
    src = spec["source"]
    if src == "mogonet":
        return _load_rosmap(public_root, "cross"), None if development_only else _load_rosmap(public_root, "validation")
    if src == "mlomics":
        return _load_mlomics(public_root, task_key), None
    if src == "spotmas_elife":
        return (
            _load_spotmas_elife(public_root, task_key, "cross"),
            None if development_only else _load_spotmas_elife(public_root, task_key, "validation"),
        )
    raise ValueError(f"Unsupported public task: {task_key}")


def load_or_create_public_splits(
    work_root: Path,
    task_key: str,
    cohort: LoadedCohort,
    repeats: int = 5,
) -> list[dict]:
    """Deterministic frozen stratified outer CV + inner val split manifest shared by all models."""
    spec = PUBLIC_TASK_SPECS[task_key]
    n_splits = int(spec["n_splits"])
    base_seed = int(spec["seed"])
    split_path = work_root / "splits_public" / f"{task_key}_{repeats}x{n_splits}.json"
    split_path.parent.mkdir(parents=True, exist_ok=True)
    if split_path.exists():
        raw = json.loads(split_path.read_text(encoding="utf-8"))
        out = []
        for r in raw:
            tr = np.array(r["train_idx"], dtype=np.int64)
            va = np.array(r["val_idx"], dtype=np.int64)
            tv = (
                np.array(r["train_val_idx"], dtype=np.int64)
                if "train_val_idx" in r
                else np.sort(np.concatenate([tr, va]))
            )
            out.append(
                {
                    "repeat": int(r["repeat"]),
                    "fold": int(r["fold"]),
                    "split_seed": int(r["split_seed"]),
                    "train_val_idx": tv,
                    "train_idx": tr,
                    "val_idx": va,
                    "test_idx": np.array(r["test_idx"], dtype=np.int64),
                }
            )
        return out

    y = cohort.labels
    idx_all = np.arange(len(y), dtype=np.int64)
    records = []
    for rep in range(1, repeats + 1):
        skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=base_seed + rep * 100)
        for fold, (tv_idx, te_idx) in enumerate(skf.split(idx_all, y), 1):
            split_seed = base_seed + rep * 100 + fold
            min_c = int(np.bincount(y[tv_idx]).min())
            val_frac = 0.20 if min_c >= 5 else max(0.20, 1.0 / max(2, min_c))
            tr_rel, va_rel = train_test_split(
                np.arange(len(tv_idx)),
                test_size=val_frac,
                stratify=y[tv_idx],
                random_state=split_seed,
            )
            records.append(
                {
                    "repeat": rep,
                    "fold": fold,
                    "split_seed": split_seed,
                    "train_val_idx": tv_idx.tolist(),
                    "train_idx": tv_idx[tr_rel].tolist(),
                    "val_idx": tv_idx[va_rel].tolist(),
                    "test_idx": te_idx.tolist(),
                }
            )

    split_path.write_text(json.dumps(records), encoding="utf-8")
    return load_or_create_public_splits(work_root, task_key, cohort, repeats=repeats)
