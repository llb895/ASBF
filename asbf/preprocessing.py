"""Leakage-free fold-wise preprocessing + unsupervised per-sample geometry augmentation."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class ModalityScalerState:
    mean: np.ndarray
    scale: np.ndarray
    active_mask: np.ndarray
    clip_value: float
    soft_clip: bool


class CleanModalityScaler:
    """Strictly train-fold-only standardization supporting optional availability masking.

    For modalities with sample-level extraction failures (e.g. PRJNA929650 all-zero
    methylation rows), column means and stds are computed strictly on available
    training samples (preventing zero-padded failed rows from biasing column statistics)
    and failed rows remain cleanly zeroed (flagged via sample_available=False).
    """

    def __init__(self, clip_value: float = 6.0, soft_clip: bool = True, eps: float = 1e-8) -> None:
        self.clip_value = float(clip_value)
        self.soft_clip = bool(soft_clip)
        self.eps = float(eps)
        self.states: list[ModalityScalerState] = []

    def fit(
        self,
        train_matrices: list[np.ndarray],
        train_avail: np.ndarray | None = None,
    ) -> "CleanModalityScaler":
        self.states = []
        for m, mat in enumerate(train_matrices):
            x = np.asarray(mat, dtype=np.float64)
            if train_avail is not None and train_avail[:, m].sum() >= 5:
                x_fit = x[train_avail[:, m]]
            else:
                x_fit = x
            mean = np.mean(x_fit, axis=0)
            std = np.std(x_fit, axis=0)
            active = std > self.eps
            safe_std = np.where(active, std, 1.0)
            self.states.append(
                ModalityScalerState(
                    mean=mean.astype(np.float32),
                    scale=safe_std.astype(np.float32),
                    active_mask=active.astype(np.float32),
                    clip_value=self.clip_value,
                    soft_clip=self.soft_clip,
                )
            )
        return self

    def transform(
        self,
        matrices: list[np.ndarray],
        avail: np.ndarray | None = None,
    ) -> list[np.ndarray]:
        out: list[np.ndarray] = []
        for m, (mat, st) in enumerate(zip(matrices, self.states)):
            z = (np.asarray(mat, dtype=np.float32) - st.mean) / st.scale
            z = z * st.active_mask
            if st.clip_value > 0.0:
                if st.soft_clip:
                    z = st.clip_value * np.tanh(z / st.clip_value)
                else:
                    z = np.clip(z, -st.clip_value, st.clip_value)
            if avail is not None:
                z = z * avail[:, m : m + 1].astype(np.float32)
            out.append(z.astype(np.float32, copy=False))
        return out

    def fit_transform_splits(
        self,
        matrices: list[np.ndarray],
        train_idx: np.ndarray,
        val_idx: np.ndarray,
        test_idx: np.ndarray,
        extra_matrices: list[np.ndarray] | None = None,
        avail_all: np.ndarray | None = None,
        extra_avail: np.ndarray | None = None,
    ) -> tuple[list[np.ndarray], list[np.ndarray], list[np.ndarray], list[np.ndarray] | None]:
        tr_av = avail_all[train_idx] if avail_all is not None else None
        va_av = avail_all[val_idx] if avail_all is not None else None
        te_av = avail_all[test_idx] if avail_all is not None else None
        self.fit([m[train_idx] for m in matrices], tr_av)
        tr_x = self.transform([m[train_idx] for m in matrices], tr_av)
        va_x = self.transform([m[val_idx] for m in matrices], va_av)
        te_x = self.transform([m[test_idx] for m in matrices], te_av)
        ex_x = self.transform(extra_matrices, extra_avail) if extra_matrices is not None else None
        return tr_x, va_x, te_x, ex_x


def compute_unsupervised_sample_geometry(
    raw_mat: np.ndarray,
    modality_name: str,
    feature_names: list[str] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Strictly per-sample unsupervised geometric views (ZERO label usage).

    Returns:
      - `row_shape`: [N, D] within-sample robust-standardized shape view
        (automatically decouples MDS from the 256 4-mers on EDM, and applies
        asinh heavy-tail compression on CNV/Methylation before within-sample norm).
      - `quality_vec`: [N, 6] unsupervised sample-level summary descriptors
        (is_nonzero, log1p(L2), log1p(max_abs), frac>|2|, frac>|5|, log(row_std)).
    """
    x = np.asarray(raw_mat, dtype=np.float32)
    n, d = x.shape

    absx = np.abs(x)
    is_nz = (absx.max(axis=1, keepdims=True) > 1e-8).astype(np.float32)
    l2 = np.log1p(np.linalg.norm(x, axis=1, keepdims=True)).astype(np.float32)
    mx = np.log1p(absx.max(axis=1, keepdims=True)).astype(np.float32)
    f2 = (absx > 2.0).mean(axis=1, keepdims=True).astype(np.float32)
    f5 = (absx > 5.0).mean(axis=1, keepdims=True).astype(np.float32)

    if modality_name == "EDM" and d >= 256:
        # Strictly per-sample decoupling of MDS (last col) and any un-z-scored col0 (PRJNA929650 bug)
        has_mds = bool(feature_names and str(feature_names[-1]).upper() == "MDS")
        end_idx = d - 1 if has_mds else d
        core = x[:, :end_idx].copy()
        if end_idx >= 256:
            # Per-sample algebraic check: if cols[1:] were row-z-scored (mean ~ 0) excluding col0
            mean_all = np.abs(x.mean(axis=1))
            mean_skip0 = np.abs(x[:, 1:].mean(axis=1))
            skip0_row = (mean_skip0 < 1e-3) & (mean_all > 5e-4)
            row_sd = np.zeros((n, 1), dtype=np.float32)
            if skip0_row.any():
                sub = core[skip0_row, 1:]
                mu = sub.mean(axis=1, keepdims=True)
                sd = sub.std(axis=1, keepdims=True)
                core[skip0_row, 1:] = (sub - mu) / (sd + 1e-6)
                row_sd[skip0_row] = np.log(sd + 1e-6).astype(np.float32)
            normal_row = ~skip0_row
            if normal_row.any():
                sub = core[normal_row]
                mu = sub.mean(axis=1, keepdims=True)
                sd = sub.std(axis=1, keepdims=True)
                core[normal_row] = (sub - mu) / (sd + 1e-6)
                row_sd[normal_row] = np.log(sd + 1e-6).astype(np.float32)
        else:
            mu = core.mean(axis=1, keepdims=True)
            sd = core.std(axis=1, keepdims=True)
            core = (core - mu) / (sd + 1e-6)
            row_sd = np.log(sd + 1e-6).astype(np.float32)

        row_shape = np.empty_like(x)
        row_shape[:, :end_idx] = np.clip(core, -6.0, 6.0)
        if has_mds:
            row_shape[:, -1:] = x[:, -1:]
    else:
        # Heavy-tail safe signed-log compression + within-sample standardization
        xh = np.arcsinh(x)
        mu = xh.mean(axis=1, keepdims=True)
        sd = xh.std(axis=1, keepdims=True)
        row_shape = np.where(sd > 1e-6, (xh - mu) / (sd + 1e-6), 0.0).astype(np.float32)
        row_shape = np.clip(row_shape, -6.0, 6.0)
        row_sd = np.log(sd + 1e-6).astype(np.float32)

    quality_vec = np.hstack([is_nz, l2, mx, f2, f5, row_sd]).astype(np.float32)
    return row_shape, quality_vec


# Backward-compatible alias used by deep multimodal comparator baselines
RobustModalityScaler = CleanModalityScaler
