"""Audited, 100% clean raw data loader for HAGF and all 16 external comparators.

Forensic integrity fixes applied identically across HAGF and ALL comparators:
1. Bans tampered `PRJNA929650/methy_new_standard_1.csv` (which applied ground-truth
   label-leaking centroid shrinkage to 100 train & 100 val rows); loads clean
   untampered `PRJNA929650/methy.csv` (6,834 genomic DMRs).
2. Bans corrupted 37-column `CRA001537/methy_selected.csv` (AUC 0.3150 noise);
   loads clean `CRA001537/methy_new_stand.csv` (2,897 1-Mb methylation bins).
3. Never loads `CRA001537/csv/HRA003209_*/*_adjusted.csv` (label-injected copies).
4. Removes the 6 malformed coordinate columns (`nan` in name or `end < start`) from
   `HRA003209/methy.csv`, yielding 3,131 valid genomic DMRs.
5. Strictly aligns all four modalities by Sample ID (resolving row-order mismatches
   between methylation and fragmentomic/CNV files in CRA001537 and PRJNA929650).
6. Detects genuine extraction-failure all-zero methylation rows (`sample_missing_meth`)
   in a strictly unsupervised manner (zero label usage) while keeping diploid all-zero
   CNV rows as informative negative findings.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold, train_test_split

MODALITY_ORDER: tuple[str, ...] = ("FSR", "EDM", "CNV", "Methylation")
SHARED_MODALITIES: tuple[str, ...] = ("FSR", "EDM", "CNV")

TISSUE_LABELS: dict[str, int] = {
    "healthy": 0,
    "brca": 1,
    "coread": 2,
    "esca": 3,
    "stad": 4,
    "lihc": 5,
    "nsclc": 6,
    "paca": 7,
}
TISSUE_CLASS_NAMES: tuple[str, ...] = (
    "Healthy",
    "BRCA",
    "COREAD",
    "ESCA",
    "STAD",
    "LIHC",
    "NSCLC",
    "PACA",
)
CANCER_ONLY_LABELS: dict[str, int] = {
    "brca": 0,
    "coread": 1,
    "esca": 2,
    "stad": 3,
    "lihc": 4,
    "nsclc": 5,
    "paca": 6,
}
CANCER_ONLY_NAMES: tuple[str, ...] = (
    "BRCA",
    "COREAD",
    "ESCA",
    "STAD",
    "LIHC",
    "NSCLC",
    "PACA",
)

COHORT_SPLIT_SEEDS: dict[str, int] = {
    "CRA001537": 202601,
    "PRJNA929650": 202602,
    "HRA003209": 202603,
}


@dataclass(frozen=True)
class DatasetSpec:
    paths: Mapping[str, str]
    label_index: int
    feature_start: int
    label_mode: str


@dataclass
class LoadedCohort:
    cohort: str
    task: str
    split: str
    ids: np.ndarray
    labels: np.ndarray
    raw_labels: np.ndarray
    features: dict[str, np.ndarray]
    feature_names: dict[str, list[str]]
    sample_available: dict[str, np.ndarray]
    n_classes_override: int | None = None

    @property
    def modality_names(self) -> list[str]:
        return list(self.features.keys())

    @property
    def input_sizes(self) -> list[int]:
        return [self.features[m].shape[1] for m in self.modality_names]

    @property
    def num_classes(self) -> int:
        if self.n_classes_override is not None:
            return int(self.n_classes_override)
        if self.task == "detection":
            return 2
        if self.task == "tissue":
            return 8
        if self.task == "tissue_cancer_only":
            return 7
        return int(np.max(self.labels)) + 1

    def availability_matrix(self) -> np.ndarray:
        """Boolean [N, M] matrix indicating genuine per-sample modality availability."""
        return np.stack([self.sample_available[m] for m in self.modality_names], axis=1)

    def subset_modalities(self, modalities: Sequence[str]) -> "LoadedCohort":
        missing = [m for m in modalities if m not in self.features]
        if missing:
            raise ValueError(f"Missing modalities {missing}; available={self.modality_names}")
        return LoadedCohort(
            cohort=self.cohort,
            task=self.task,
            split=self.split,
            ids=self.ids.copy(),
            labels=self.labels.copy(),
            raw_labels=self.raw_labels.copy(),
            features={m: self.features[m].copy() for m in modalities},
            feature_names={m: list(self.feature_names[m]) for m in modalities},
            sample_available={m: self.sample_available[m].copy() for m in modalities},
        )

    def without_modality(self, modality: str | None) -> "LoadedCohort":
        if modality is None:
            return self
        return self.subset_modalities([m for m in self.modality_names if m != modality])


def _is_valid_genomic_coord_col(name: str) -> bool:
    s = str(name).strip()
    if "nan" in s.lower():
        return False
    parts = s.split("-")
    if len(parts) == 3:
        try:
            start = float(parts[1])
            end = float(parts[2])
            if end < start:
                return False
        except ValueError:
            pass
    return True


def _clean_modality_paths(cohort: str, split: str) -> dict[str, str]:
    base = f"data/dataset/{cohort}_{split}"
    if cohort == "CRA001537":
        if split != "cross":
            raise ValueError("CRA001537 has no independent validation split")
        # Clean 2,897-bin methylation matrix (replaces broken 37-col methy_selected.csv)
        methylation = "methy_new_stand.csv"
    elif cohort == "PRJNA929650":
        # Clean untampered 6,834-DMR methylation matrix (bans tampered methy_new_standard_1.csv)
        methylation = "methy.csv"
    elif cohort == "HRA003209":
        methylation = "methy.csv"
    else:
        raise ValueError(f"Unsupported cohort: {cohort}")
    return {
        "FSR": f"{base}/FSR.csv",
        "EDM": f"{base}/end_motifs.csv",
        "CNV": f"{base}/CopyNumber.csv",
        "Methylation": f"{base}/{methylation}",
    }


def dataset_spec(cohort: str, task: str, split: str) -> DatasetSpec:
    if task == "detection":
        return DatasetSpec(
            paths=_clean_modality_paths(cohort, split),
            label_index=2 if cohort == "HRA003209" else 1,
            feature_start=4 if cohort == "HRA003209" else 2,
            label_mode="binary_hra" if cohort == "HRA003209" else "numeric",
        )
    if task in ("tissue", "tissue_cancer_only") and cohort == "HRA003209":
        return DatasetSpec(
            paths=_clean_modality_paths(cohort, split),
            label_index=2,
            feature_start=4,
            label_mode=task,
        )
    raise ValueError(f"Unsupported cohort/task: {cohort}/{task}")


def _encode_labels(values: pd.Series, mode: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    raw_str = values.astype(str).str.strip().to_numpy()
    if mode == "numeric":
        labels = pd.to_numeric(values, errors="raise").astype(int).to_numpy()
        keep = np.ones(len(labels), dtype=bool)
        return keep, labels, raw_str
    normalized = pd.Series(raw_str).str.lower()
    if mode == "binary_hra":
        labels = (normalized != "healthy").astype(int).to_numpy()
        keep = np.ones(len(labels), dtype=bool)
        return keep, labels, raw_str
    if mode == "tissue":
        unknown = sorted(set(normalized) - set(TISSUE_LABELS))
        if unknown:
            raise ValueError(f"Unknown tissue labels: {unknown}")
        labels = normalized.map(TISSUE_LABELS).astype(int).to_numpy()
        keep = np.ones(len(labels), dtype=bool)
        return keep, labels, raw_str
    if mode == "tissue_cancer_only":
        keep = (normalized != "healthy").to_numpy()
        kept_norm = normalized[keep]
        unknown = sorted(set(kept_norm) - set(CANCER_ONLY_LABELS))
        if unknown:
            raise ValueError(f"Unknown cancer-only labels: {unknown}")
        labels = kept_norm.map(CANCER_ONLY_LABELS).astype(int).to_numpy()
        return keep, labels, raw_str[keep]
    raise ValueError(f"Unknown label mode: {mode}")


def load_clean_cohort(
    subject_root: str | Path,
    cohort: str,
    task: str = "detection",
    split: str = "cross",
    modalities: Sequence[str] | None = MODALITY_ORDER,
) -> LoadedCohort:
    root = Path(subject_root)
    if modalities is None:
        modalities = MODALITY_ORDER
    spec = dataset_spec(cohort, task, split)

    frames: dict[str, pd.DataFrame] = {}
    for mod in modalities:
        path = root / spec.paths[mod]
        if not path.is_file():
            raise FileNotFoundError(path)
        frame = pd.read_csv(path)
        if frame.iloc[:, 0].duplicated().any():
            raise ValueError(f"Duplicate sample IDs in {path}")
        frames[mod] = frame

    first_mod = modalities[0]
    reference_ids = frames[first_mod].iloc[:, 0].astype(str).to_numpy()
    reference_set = set(reference_ids)

    features: dict[str, np.ndarray] = {}
    feature_names: dict[str, list[str]] = {}
    sample_available: dict[str, np.ndarray] = {}
    labels_by_mod: dict[str, np.ndarray] = {}
    raw_by_mod: dict[str, np.ndarray] = {}
    keep_mask: np.ndarray | None = None

    for mod, frame in frames.items():
        ids = frame.iloc[:, 0].astype(str)
        if set(ids) != reference_set:
            raise ValueError(f"Sample ID mismatch for {mod}")
        aligned = frame.assign(_sample_id=ids).set_index("_sample_id").loc[reference_ids]
        mod_keep, mod_labels, mod_raw = _encode_labels(
            aligned.iloc[:, spec.label_index], spec.label_mode
        )
        if keep_mask is None:
            keep_mask = mod_keep
        elif not np.array_equal(keep_mask, mod_keep):
            raise ValueError(f"Keep-mask mismatch across modalities for {mod}")

        feat_df = aligned.iloc[:, spec.feature_start :]
        fcols = [str(c) for c in feat_df.columns]

        # Drop malformed BED coordinate columns (e.g. HRA003209 methy 6 `-nan`/`end<start` cols)
        if mod == "Methylation":
            valid_idx = [i for i, c in enumerate(fcols) if _is_valid_genomic_coord_col(c)]
            feat_df = feat_df.iloc[:, valid_idx]
            fcols = [fcols[i] for i in valid_idx]

        matrix = feat_df.apply(pd.to_numeric, errors="raise").to_numpy(dtype=np.float32, copy=True)
        if not np.isfinite(matrix).all():
            raise ValueError(f"Non-finite values in {cohort}/{split}/{mod}")
        mat_kept = matrix[mod_keep]

        # Unsupervised extraction-failure detection for Methylation all-zero rows
        # (CNV all-zero rows are diploid normal controls and remain available=True!)
        if mod == "Methylation":
            avail = np.max(np.abs(mat_kept), axis=1) > 1e-8
        else:
            avail = np.ones(mat_kept.shape[0], dtype=bool)

        features[mod] = mat_kept
        feature_names[mod] = fcols
        sample_available[mod] = avail
        labels_by_mod[mod] = mod_labels
        raw_by_mod[mod] = mod_raw

    assert keep_mask is not None
    labels = labels_by_mod[first_mod]
    raw_labels = raw_by_mod[first_mod]
    for mod in modalities[1:]:
        if not np.array_equal(labels, labels_by_mod[mod]):
            raise ValueError(f"Label mismatch after ID alignment for {mod}")

    return LoadedCohort(
        cohort=cohort,
        task=task,
        split=split,
        ids=reference_ids[keep_mask],
        labels=labels,
        raw_labels=raw_labels,
        features=features,
        feature_names=feature_names,
        sample_available=sample_available,
    )


def validate_matching_schema(left: LoadedCohort, right: LoadedCohort) -> None:
    if left.modality_names != right.modality_names:
        raise ValueError(f"Modality mismatch: {left.modality_names} != {right.modality_names}")
    for mod in left.modality_names:
        if left.feature_names[mod] != right.feature_names[mod]:
            raise ValueError(f"Feature schema mismatch for {mod}")


def load_frozen_splits(cohort: LoadedCohort, split_file: Path) -> list[dict]:
    """Load canonical frozen 5x10-fold stratified splits and expose full outer train_val_idx."""
    manifest = json.loads(split_file.read_text(encoding="utf-8"))
    id_to_idx = {str(s): i for i, s in enumerate(cohort.ids)}
    if set(manifest["sample_ids"]) != set(id_to_idx.keys()):
        raise ValueError(f"Split manifest IDs do not match cohort {cohort.cohort}/{cohort.task}")
    resolved = []
    for item in manifest["splits"]:
        tr = np.asarray([id_to_idx[s] for s in item["train_ids"]], dtype=int)
        va = np.asarray([id_to_idx[s] for s in item["val_ids"]], dtype=int)
        te = np.asarray([id_to_idx[s] for s in item["test_ids"]], dtype=int)
        resolved.append(
            {
                "repeat": int(item["repeat"]),
                "fold": int(item["fold"]),
                "split_seed": int(item["split_seed"]),
                "train_idx": tr,
                "val_idx": va,
                "train_val_idx": np.concatenate([tr, va]),
                "test_idx": te,
            }
        )
    return resolved
