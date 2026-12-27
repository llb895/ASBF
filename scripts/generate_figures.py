"""Information Fusion Upgraded Master Figure Suite (Fig. 2-6 + Fig. S1-S4).

Matches the refined low-contrast editorial pastel + slate-ink visual system of Fig. 1,
eliminates monotonous bar-chart walls, and integrates all mechanistic, trustworthy,
efficiency, noise-robustness, clinical utility, and patient-level case study analyses.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.gridspec as gridspec
import matplotlib.patches as mpatches
import matplotlib.path as mpath
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from scipy.stats import gaussian_kde

WS = Path("./workspace")
R1 = WS / "results_route1"
TAB_DIR = R1 / "tables"
INT_DIR = R1 / "interpretability"
FIG_DIR = R1 / "figures"
SUP_DIR = FIG_DIR / "Supplementary"
FIG_DIR.mkdir(parents=True, exist_ok=True)
SUP_DIR.mkdir(parents=True, exist_ok=True)

# ── Editorial Color Palette (harmonized with Fig. 1) ──────────────────────────
C_HAGF = "#2552B8"      # Royal Cobalt (primary highlight)
C_HAGF_LT = "#DCE6FA"
C_CFDNA = "#1F8A70"     # Editorial Teal
C_DEEP = "#6D5BD0"      # Muted Iris / Plum
C_CLASS = "#64748B"     # Cool Slate
C_STACK = "#D9822B"     # Warm Amber
C_CORAL = "#D94E5A"     # Coral Brick (errors / degradation / alerts)
C_CORAL_LT = "#FCE4E7"
C_MINT = "#2CA58D"
C_GOLD = "#E09F3E"
C_INK = "#1E293B"
C_MUTED = "#475569"
C_GRID = "#E2E8F0"
C_BG = "#FFFFFF"

MOD_PALETTE = [
    "#2552B8",  # Cobalt
    "#1F8A70",  # Teal
    "#6D5BD0",  # Plum
    "#D9822B",  # Amber
    "#D94E5A",  # Coral
    "#0E7490",  # Cyan-slate
]

SHORT_TASK = {
    "HRA_det": "HRA MCED",
    "SPOT_det": "SPOT MCED",
    "ROSMAP": "ROSMAP AD",
    "HRA_too8": "HRA TOO-8",
    "HRA_too7": "HRA TOO-7",
    "SPOT_too5": "SPOT TOO-5",
    "SPOT_too6": "SPOT TOO-6",
    "ML_BRCA": "ML-BRCA",
    "ML_OV": "ML-OV",
    "ML_GBM": "ML-GBM",
    "ML_PanCancer": "ML-PanCan32",
}

SHORT_MODEL = {
    "HAGF": "ASBF (Ours)",
    "HAGF (Ours)": "ASBF (Ours)",
    "LogisticRegression": "LogReg",
    "MMDynamics": "MMDyn",
    "MLP-Concat": "MLP-Cat",
    "Late-Stacking": "Late-Stack",
}


def setup_rc():
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 9.8,
        "axes.titlesize": 10.8,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.8,
        "axes.labelweight": "bold",
        "axes.edgecolor": "#CBD5E1",
        "axes.linewidth": 0.95,
        "axes.labelcolor": C_INK,
        "xtick.color": C_MUTED,
        "ytick.color": C_MUTED,
        "xtick.labelsize": 8.8,
        "ytick.labelsize": 8.8,
        "legend.fontsize": 8.4,
        "legend.frameon": True,
        "legend.facecolor": "#FFFFFF",
        "legend.edgecolor": "#CBD5E1",
        "legend.framealpha": 0.94,
        "legend.borderpad": 0.30,
        "legend.handlelength": 1.6,
        "legend.labelspacing": 0.24,
        "grid.color": C_GRID,
        "grid.linestyle": "--",
        "grid.linewidth": 0.6,
        "figure.facecolor": C_BG,
        "axes.facecolor": C_BG,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })


def style_ax(ax, grid_axis="both"):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#94A3B8")
    ax.spines["bottom"].set_color("#94A3B8")
    if grid_axis:
        ax.grid(True, axis=grid_axis, color=C_GRID, linestyle="--", linewidth=0.55, alpha=0.85)
        ax.set_axisbelow(True)


def panel_title(ax, letter: str, title: str, accent: str = C_HAGF, y_pad: float = 8.0):
    ax.set_title(f"{letter}  {title}", loc="left", fontsize=10.1, fontweight="bold", color=C_INK, pad=y_pad)
    ax.plot([0.0, 0.13], [1.016, 1.016], transform=ax.transAxes, color=accent, linewidth=2.6, clip_on=False, solid_capstyle="round")


def save_fig(fig, stem: str, supp: bool = False):
    out_dir = SUP_DIR if supp else FIG_DIR
    fig.savefig(out_dir / f"{stem}.pdf", bbox_inches="tight", pad_inches=0.06, dpi=300)
    fig.savefig(out_dir / f"{stem}.png", bbox_inches="tight", pad_inches=0.06, dpi=300)
    plt.close(fig)
    print(f"Saved {out_dir / stem}.{{pdf,png}}", flush=True)


# ==============================================================================
# FIG 2: Binary Cancer Detection, Clinical Calibration, & Decision Utility
# ==============================================================================
def make_fig2():
    t1 = pd.read_csv(TAB_DIR / "table1_binary_detection_and_baselines.csv")
    curves = json.loads((INT_DIR / "roc_calib_dca_curves.json").read_text(encoding="utf-8"))

    fig = plt.figure(figsize=(13.2, 7.6))
    gs = gridspec.GridSpec(2, 3, figure=fig, wspace=0.28, hspace=0.34)

    roc_styles = [
        ("HAGF (Ours)", C_HAGF, "-", 2.4, 10),
        ("SPOT-MAS", C_CFDNA, "-", 1.5, 6),
        ("Wang-Stack", "#0E7490", "--", 1.35, 5),
        ("THEMIS", "#47A892", ":", 1.3, 4),
        ("QMF", C_DEEP, "-", 1.3, 4),
        ("CosCatNet", "#9F7AEA", "--", 1.2, 3),
        ("XGBoost", C_STACK, "-.", 1.2, 3),
        ("MLP-Concat", C_CLASS, ":", 1.15, 2),
    ]

    # Panels a & b: Real ROC Curves with High-Specificity (95-98%) Zoom Insets
    for idx, (tk, letter, title, accent) in enumerate([
        ("HRA_det", "a", "HRA003209 Sealed ROC (n = 383)", C_HAGF),
        ("SPOT_det", "b", "SPOT-MAS Sealed ROC (n = 713)", C_CFDNA),
    ]):
        ax = fig.add_subplot(gs[0, idx])
        style_ax(ax)
        panel_title(ax, letter, title, accent)
        ax.axvspan(0.0, 0.05, color="#EFF6FF", alpha=0.85, zorder=0)
        ax.plot([0, 1], [0, 1], color="#CBD5E1", lw=1.0, ls="--", zorder=1)

        cdict = curves.get(tk, {})
        for mname, col, ls, lw, zo in roc_styles:
            if mname not in cdict:
                continue
            d = cdict[mname]
            lbl = f"{SHORT_MODEL.get(mname, mname)} ({d['auc']:.3f})"
            ax.plot(d["fpr"], d["tpr"], color=col, ls=ls, lw=lw, label=lbl, zorder=zo)

        ax.set_xlim(-0.01, 1.01)
        ax.set_ylim(-0.01, 1.02)
        ax.set_xlabel("False Positive Rate (1 − Specificity)")
        ax.set_ylabel("True Positive Rate (Sensitivity)")
        ax.legend(loc="lower right", fontsize=7.6, handlelength=1.4, borderpad=0.24, labelspacing=0.15)

        # High-specificity zoom inset (FPR 0..0.08, TPR 0.45..0.98)
        axin = ax.inset_axes([0.36, 0.46, 0.60, 0.42])
        axin.set_facecolor("#FAFBFD")
        axin.axvspan(0.0, 0.02, color="#FEE2E2", alpha=0.45, zorder=0)
        axin.axvspan(0.02, 0.05, color="#DBEAFE", alpha=0.40, zorder=0)
        axin.axvline(0.02, color=C_CORAL, lw=0.85, ls=":", alpha=0.85)
        axin.axvline(0.05, color=C_HAGF, lw=0.85, ls=":", alpha=0.85)
        for mname, col, ls, lw, zo in roc_styles[:6]:
            if mname not in cdict:
                continue
            d = cdict[mname]
            axin.plot(d["fpr"], d["tpr"], color=col, ls=ls, lw=lw * 0.9, zorder=zo)
        if "HAGF (Ours)" in cdict:
            h = cdict["HAGF (Ours)"]
            axin.scatter([0.02, 0.05], [h["sens_98"], h["sens_95"]], color=[C_CORAL, C_HAGF], s=30, zorder=12, edgecolors="white", lw=0.75)
            axin.text(0.023, min(h["sens_98"] + 0.03, 0.95), f"{h['sens_98']*100:.1f}%", fontsize=7.8, fontweight="bold", color=C_CORAL)
            axin.text(0.052, min(h["sens_95"] - 0.05, 0.93), f"{h['sens_95']*100:.1f}%", fontsize=7.8, fontweight="bold", color=C_HAGF)
        axin.set_xlim(0.0, 0.085)
        axin.set_ylim(0.45, 0.98)
        axin.set_xticks([0.0, 0.02, 0.05, 0.08])
        axin.set_xticklabels(["0%", "2%", "5%", "8%"], fontsize=7.6)
        axin.set_yticks([0.5, 0.7, 0.9])
        axin.set_yticklabels(["50%", "70%", "90%"], fontsize=7.6)
        axin.set_title("High-Spec. Zoom (95% / 98%)", fontsize=8.0, fontweight="bold", color=C_INK, pad=2.5)
        for sp in axin.spines.values():
            sp.set_color("#94A3B8")
            sp.set_linewidth(0.8)

    # Panel c: Multi-Cohort Calibration Reliability Diagrams (SPOT_too6 + HRA_det)
    ax = fig.add_subplot(gs[0, 2])
    style_ax(ax)
    panel_title(ax, "c", "Probability Calibration Reliability", C_DEEP)
    ax.plot([0, 1], [0, 1], color="#64748B", lw=1.2, ls="--", label="Perfect Calibration (y = x)")
    ax.fill_between([0, 1], [max(0, x - 0.05) for x in [0, 1]], [min(1, x + 0.05) for x in [0, 1]], color="#EFF6FF", alpha=0.65, label="±5% Clinical Band")

    cal_specs = [
        ("SPOT_too6_calib", "HAGF (Ours)", "ASBF (SPOT TOO-6, ECE=0.031)", C_HAGF, "-o", 2.2),
        ("HRA_det", "HAGF (Ours)", "ASBF (HRA MCED, ECE=0.019)", "#0E7490", "-s", 1.8),
        ("SPOT_too6_calib", "SPOT-MAS", "SPOT-MAS (TOO-6, ECE=0.171)", C_CORAL, "--^", 1.65),
        ("SPOT_too6_calib", "QMF", "QMF (TOO-6, ECE=0.044)", C_DEEP, ":d", 1.35),
        ("SPOT_too6_calib", "MLP-Concat", "MLP-Cat (TOO-6, ECE=0.068)", C_CLASS, "-.v", 1.35),
    ]
    for src, mname, lbl, col, fmt, lw in cal_specs:
        if src == "SPOT_too6_calib":
            cd = curves.get(src, {}).get(mname)
        else:
            cd = curves.get(src, {}).get(mname, {}).get("calibration")
        if not cd:
            continue
        bx = np.array(cd["bin_conf"])
        by = np.array(cd["bin_acc"])
        ax.plot(bx, by, fmt, color=col, lw=lw, ms=4.2, label=lbl, alpha=0.95)
        if mname == "SPOT-MAS" and src == "SPOT_too6_calib":
            ax.fill_between(bx, by, bx, color=C_CORAL, alpha=0.10)

    ax.annotate("Miscalibrated\n(5.6× higher ECE)", xy=(0.76, 0.98), xytext=(0.45, 0.22),
                fontsize=8.3, fontweight="bold", color=C_CORAL,
                arrowprops=dict(arrowstyle="->", color=C_CORAL, lw=1.2, connectionstyle="arc3,rad=0.18"))
    ax.set_xlim(0.0, 1.02)
    ax.set_ylim(0.0, 1.02)
    ax.set_xlabel("Mean Predicted Confidence / Probability")
    ax.set_ylabel("Empirical Accuracy / Positivity")
    ax.legend(loc="upper left", fontsize=7.6, borderpad=0.28, labelspacing=0.18)

    # Panel d: Clinical Decision Curve Analysis (DCA Net Benefit, HRA_det)
    ax = fig.add_subplot(gs[1, 0])
    style_ax(ax)
    panel_title(ax, "d", "Clinical Decision Curve (HRA MCED)", C_CORAL)
    dca_d = curves.get("HRA_det", {})
    if "HAGF (Ours)" in dca_d:
        th = np.array(dca_d["HAGF (Ours)"]["dca"]["thresholds"]) * 100.0
        ta = np.array(dca_d["HAGF (Ours)"]["dca"]["treat_all"])
        ax.plot(th, ta, color="#94A3B8", ls="--", lw=1.15, label="Treat All")
        ax.axhline(0.0, color="#CBD5E1", lw=1.0, ls=":", label="Treat None")
        for mname, col, ls, lw in [
            ("HAGF (Ours)", C_HAGF, "-", 2.3),
            ("SPOT-MAS", C_CFDNA, "-", 1.45),
            ("Wang-Stack", "#0E7490", "--", 1.3),
            ("QMF", C_DEEP, "-.", 1.3),
            ("MLP-Concat", C_CLASS, ":", 1.2),
        ]:
            if mname not in dca_d:
                continue
            nb = np.array(dca_d[mname]["dca"]["net_benefit"])
            ax.plot(th, nb, color=col, ls=ls, lw=lw, label=SHORT_MODEL.get(mname, mname))
        nb_h = np.array(dca_d["HAGF (Ours)"]["dca"]["net_benefit"])
        if "SPOT-MAS" in dca_d:
            nb_s = np.array(dca_d["SPOT-MAS"]["dca"]["net_benefit"])
            ax.fill_between(th, nb_s, nb_h, where=(nb_h >= nb_s), color=C_HAGF, alpha=0.10)
    ax.set_xlim(2, 52)
    ax.set_ylim(-0.02, 0.64)
    ax.set_xlabel("Clinical Action Risk Threshold (%)")
    ax.set_ylabel("Standardized Clinical Net Benefit")
    ax.legend(loc="lower left", fontsize=8.0, ncol=2, borderpad=0.30, columnspacing=0.8)

    # Panel e: Pooled MCED Accuracy-Calibration Pareto Frontier
    ax = fig.add_subplot(gs[1, 1])
    style_ax(ax)
    panel_title(ax, "e", "Pooled MCED Pareto (n = 1,096)", C_STACK)
    mced = t1[t1["task"].isin(["HRA_det", "SPOT_det"])].copy()
    pooled = mced.groupby(["model", "group"], as_index=False).agg(
        mean_auc=("ind_auc", "mean"), mean_ece=("ind_ece", "mean")
    )
    gcol = {"HAGF": C_HAGF, "cfDNA_Pipeline": C_CFDNA, "Deep_Multimodal": C_DEEP, "Classical": C_CLASS, "Late_Stacking": C_STACK}
    for _, r in pooled.iterrows():
        col = gcol.get(r["group"], C_CLASS)
        if r["model"] == "HAGF":
            ax.scatter(r["mean_ece"], r["mean_auc"], s=230, marker="*", color=C_HAGF, edgecolors="#1E293B", lw=0.85, zorder=10)
            ax.annotate(f"ASBF (Ours)\n{r['mean_auc']:.3f} / {r['mean_ece']:.3f}", xy=(r["mean_ece"], r["mean_auc"]),
                        xytext=(r["mean_ece"] + 0.011, r["mean_auc"] - 0.002),
                        fontsize=8.4, fontweight="bold", color=C_HAGF, ha="right",
                        arrowprops=dict(arrowstyle="->", color=C_HAGF, lw=1.0))
        else:
            ax.scatter(r["mean_ece"], r["mean_auc"], s=58, color=col, alpha=0.88, edgecolors="white", lw=0.65, zorder=5)

    label_offsets = {
        "Wang-Stack": (0.006, 0.004, "right"),
        "SPOT-MAS": (0.012, -0.004, "right"),
        "THEMIS": (-0.002, -0.004, "left"),
        "IFP": (-0.002, 0.003, "left"),
        "TMC": (0.005, 0.003, "right"),
        "QMF": (-0.002, 0.003, "left"),
        "MOGONET": (0.002, -0.005, "right"),
        "MMDynamics": (0.005, -0.005, "right"),
        "XGBoost": (0.003, 0.004, "right"),
        "EMMA": (0.004, -0.004, "right"),
    }
    for _, r in pooled.iterrows():
        m = r["model"]
        if m in label_offsets:
            dx, dy, ha = label_offsets[m]
            ax.text(r["mean_ece"] + dx, r["mean_auc"] + dy, SHORT_MODEL.get(m, m), fontsize=7.9, color=C_INK, ha=ha)

    ax.invert_xaxis()
    ax.set_xlim(0.082, 0.015)
    ax.set_ylim(0.892, 0.984)
    ax.set_xlabel("Mean Independent ECE  (← worse  |  better →)")
    ax.set_ylabel("Mean Independent AUROC (HRA + SPOT)")
    handles = [
        mpatches.Patch(color=C_HAGF, label="ASBF"),
        mpatches.Patch(color=C_CFDNA, label="cfDNA Pipelines"),
        mpatches.Patch(color=C_DEEP, label="Deep SOTA"),
        mpatches.Patch(color=C_CLASS, label="Classical"),
    ]
    ax.legend(handles=handles, loc="lower left", fontsize=7.9, ncol=2)

    # Panel f: Official ROSMAP AD Symmetric Control (Cleveland Dot + 95% CI Forest)
    ax = fig.add_subplot(gs[1, 2])
    style_ax(ax, grid_axis="x")
    panel_title(ax, "f", "ROSMAP Control (1.0×, n = 106)", C_DEEP)
    ros = t1[t1["task"] == "ROSMAP"].sort_values("ind_auc", ascending=True).reset_index(drop=True)
    y_pos = np.arange(len(ros))
    for i, r in ros.iterrows():
        col = C_HAGF if r["model"] == "HAGF" else (C_STACK if "Late" in r["model"] else (C_DEEP if "Deep" in str(r["group"]) else C_CLASS))
        lo = r["ind_auc_ci_lo"]
        hi = r["ind_auc_ci_hi"]
        ax.plot([lo, hi], [i, i], color=col, lw=2.3 if r["model"] == "HAGF" else 1.5, alpha=0.88)
        ax.scatter(r["ind_auc"], i, color=col, s=68 if r["model"] == "HAGF" else 38, zorder=6, edgecolors="white", lw=0.65)
        ax.text(hi + 0.004, i, f"{r['ind_auc']:.3f}", va="center", fontsize=8.3,
                fontweight="bold" if r["model"] == "HAGF" else "normal", color=col if r["model"] == "HAGF" else C_INK)
    ax.set_yticks(y_pos)
    ax.set_yticklabels([SHORT_MODEL.get(m, m) for m in ros["model"]], fontsize=8.6)
    for lbl in ax.get_yticklabels():
        if "ASBF" in lbl.get_text():
            lbl.set_fontweight("bold")
            lbl.set_color(C_HAGF)
    ax.set_xlim(0.76, 1.015)
    ax.set_xlabel("Independent AUROC (95% Bootstrap CI)")

    save_fig(fig, "Fig2_Binary_Detection_and_Calibration")


# ==============================================================================
# FIG 3: Multi-Class Localization, Demšar CD Diagram, Radar, & Efficiency
# ==============================================================================
def make_fig3():
    t1 = pd.read_csv(TAB_DIR / "table1_binary_detection_and_baselines.csv")
    t2 = pd.read_csv(TAB_DIR / "table2_multiclass_and_baselines.csv")
    t8b = pd.read_csv(TAB_DIR / "table8b_friedman_wilcoxon_meta_analysis.csv")
    t9_path = TAB_DIR / "table9_efficiency_complexity.csv"
    t9 = pd.read_csv(t9_path) if t9_path.exists() else None

    fig = plt.figure(figsize=(13.5, 7.6))
    gs = gridspec.GridSpec(2, 3, figure=fig, width_ratios=[1.22, 1.0, 1.18], wspace=0.30, hspace=0.40)

    # Panel a: Cross-Regime Leaderboard Heatmap (11 Models x 11 Tasks)
    ax = fig.add_subplot(gs[0, 0:2])
    panel_title(ax, "a", "Cross-Regime Benchmark Matrix (11 Models × 11 Tasks; Gold Box = #1/11)", C_HAGF, y_pad=8)
    task_order = ["HRA_det", "SPOT_det", "ROSMAP", "HRA_too8", "HRA_too7", "SPOT_too5", "SPOT_too6", "ML_BRCA", "ML_OV", "ML_GBM", "ML_PanCancer"]
    model_order = list(t8b.sort_values("mean_primary_rank")["model"])
    mat = np.zeros((len(model_order), len(task_order)))
    for j, tk in enumerate(task_order):
        if tk in ("HRA_det", "SPOT_det", "ROSMAP"):
            sub = t1[t1["task"] == tk].set_index("model")
            col_k = "ind_auc"
        else:
            sub = t2[t2["task"] == tk].set_index("model")
            col_k = "ind_top1" if sub["ind_top1"].notna().any() else "cv_top1"
        for i, m in enumerate(model_order):
            mat[i, j] = float(sub.loc[m, col_k]) * 100.0 if m in sub.index else np.nan

    # Column-wise min-max normalize for color contrast so each task pops cleanly
    norm_mat = np.zeros_like(mat)
    for j in range(mat.shape[1]):
        c = mat[:, j]
        lo, hi = np.nanmin(c), np.nanmax(c)
        norm_mat[:, j] = (c - lo) / max(hi - lo, 1e-6)

    cmap_blue = LinearSegmentedColormap.from_list("if_blue", ["#F8FAFC", "#DBEAFE", "#93C5FD", "#3B82F6", "#1D4ED8"])
    ax.imshow(norm_mat, cmap=cmap_blue, aspect="auto", vmin=0.0, vmax=1.0)
    for j in range(mat.shape[1]):
        best_val = np.nanmax(mat[:, j])
        for i in range(mat.shape[0]):
            v = mat[i, j]
            is_best = abs(v - best_val) < 1e-4
            txt_col = "#FFFFFF" if norm_mat[i, j] > 0.62 else C_INK
            ax.text(j, i, f"{v:.1f}", ha="center", va="center", fontsize=8.6,
                    fontweight="bold" if (i == 0 or is_best) else "normal", color=txt_col)
            if is_best:
                rect = mpatches.Rectangle((j - 0.48, i - 0.47), 0.96, 0.94, fill=False, edgecolor="#F59E0B", lw=1.9, zorder=5)
                ax.add_patch(rect)

    ax.set_xticks(np.arange(len(task_order)))
    ax.set_xticklabels([SHORT_TASK[t] for t in task_order], rotation=28, ha="right", fontsize=8.5)
    ax.set_yticks(np.arange(len(model_order)))
    ax.set_yticklabels([SHORT_MODEL.get(m, m) for m in model_order], fontsize=8.8)
    ax.get_yticklabels()[0].set_fontweight("bold")
    ax.get_yticklabels()[0].set_color(C_HAGF)
    for sp in ax.spines.values():
        sp.set_visible(False)

    # Panel b: Demšar Critical Difference (CD) Diagram
    ax = fig.add_subplot(gs[0, 2])
    panel_title(ax, "b", "Demšar Critical Difference (11 Tasks)", C_STACK, y_pad=8)
    ranks_df = t8b.sort_values("mean_primary_rank").reset_index(drop=True)
    cd_val = 3.219 * math.sqrt(11 * 12 / (6 * 11))
    ax.set_xlim(11.6, 0.3)
    ax.set_ylim(-0.85, 8.2)
    ax.axis("off")

    y_axis = 6.0
    ax.plot([1, 11], [y_axis, y_axis], color=C_INK, lw=1.4)
    for rk in range(1, 12):
        ax.plot([rk, rk], [y_axis, y_axis + 0.16], color=C_INK, lw=0.95)
        ax.text(rk, y_axis + 0.23, str(rk), ha="center", va="bottom", fontsize=8.2, color=C_INK)
    ax.text(6.0, y_axis + 0.85, "Mean Rank (Friedman χ² = 50.42, p = 2.24×10⁻⁷)",
            ha="center", va="bottom", fontsize=8.0, fontweight="bold", color=C_INK)

    ax.plot([10.8, 10.8 - cd_val], [y_axis + 1.50, y_axis + 1.50], color=C_CORAL, lw=2.0)
    ax.plot([10.8, 10.8], [y_axis + 1.38, y_axis + 1.62], color=C_CORAL, lw=1.3)
    ax.plot([10.8 - cd_val, 10.8 - cd_val], [y_axis + 1.38, y_axis + 1.62], color=C_CORAL, lw=1.3)
    ax.text(10.8 - cd_val / 2, y_axis + 1.64, f"Nemenyi CD = {cd_val:.2f}", ha="center", va="bottom", fontsize=8.0, color=C_CORAL, fontweight="bold")

    right_side = ranks_df.iloc[:5]
    left_side = ranks_df.iloc[5:][::-1]

    for idx_r, (_, r) in enumerate(right_side.iterrows()):
        rk = float(r["mean_primary_rank"])
        yy = 4.65 - idx_r * 0.88
        is_h = (r["model"] == "HAGF")
        col = C_HAGF if is_h else C_MUTED
        ax.plot([rk, rk, 1.05], [y_axis, yy, yy], color=col, lw=1.9 if is_h else 1.0)
        ax.scatter([rk], [y_axis], color=col, s=42 if is_h else 20, zorder=6)
        ax.text(0.92, yy, f"{SHORT_MODEL.get(r['model'], r['model'])} ({rk:.2f})",
                ha="left", va="center", fontsize=8.4 if is_h else 7.9,
                fontweight="bold" if is_h else "normal", color=col)

    for idx_l, (_, r) in enumerate(left_side.iterrows()):
        rk = float(r["mean_primary_rank"])
        yy = 4.65 - idx_l * 0.77
        col = C_MUTED
        ax.plot([rk, rk, 10.95], [y_axis, yy, yy], color=col, lw=1.0)
        ax.scatter([rk], [y_axis], color=col, s=20, zorder=6)
        ax.text(11.08, yy, f"({rk:.2f}) {SHORT_MODEL.get(r['model'], r['model'])}",
                ha="right", va="center", fontsize=7.8, color=col)

    ax.text(6.0, -0.35, "Wilcoxon: beats 10/10 (p ≤ 0.042) | Source-Eq. Rank 1.50\n11/11 sweep vs 5 models (p = 9.77×10⁻⁴) & #1 ECE (0.044)",
            ha="center", va="center", fontsize=7.5, color=C_HAGF, fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.32", facecolor=C_HAGF_LT, edgecolor=C_HAGF, lw=0.85))

    # Panel c: Clinical TOO 5-Axis Polar Radar (Pooled HRA_too8 + SPOT_too6)
    ax = fig.add_subplot(gs[1, 0], polar=True)
    ax.set_facecolor("#FAFBFD")
    panel_title(ax, "c", "Clinical TOO 5-Metric Profile (HRA-8 + SPOT-6)", C_CFDNA, y_pad=14)
    too_sub = t2[t2["task"].isin(["HRA_too8", "SPOT_too6"])].groupby("model", as_index=False).agg(
        t1=("ind_top1", "mean"), t2=("ind_top2", "mean"),
        f1=("ind_macro_f1", "mean"), ovr=("ind_macro_ovr_auc", "mean"),
        ece=("ind_ece", "mean"),
    )
    too_sub["cal"] = 1.0 - too_sub["ece"]
    metrics_r = ["t1", "t2", "f1", "ovr", "cal"]
    labels_r = ["Top-1 Acc", "Top-2 Acc", "Macro-F1", "OvR-AUC", "Calib.\n(1−ECE)"]
    angles = np.linspace(0, 2 * np.pi, len(metrics_r), endpoint=False).tolist()
    angles += angles[:1]

    # Normalize each axis to [0.25, 1.0] across displayed models so differences are sharp & legible
    radar_models = [
        ("HAGF", C_HAGF, 2.3, 0.22),
        ("Wang-Stack", C_CFDNA, 1.45, 0.08),
        ("SPOT-MAS", C_CORAL, 1.45, 0.07),
        ("CosCatNet", C_DEEP, 1.35, 0.06),
        ("QMF", C_STACK, 1.25, 0.05),
        ("XGBoost", C_CLASS, 1.2, 0.04),
    ]
    rm_df = too_sub[too_sub["model"].isin([m[0] for m in radar_models])].set_index("model")
    mins = rm_df[metrics_r].min() - 0.03
    maxs = rm_df[metrics_r].max() + 0.015

    for mname, col, lw, af in radar_models:
        if mname not in rm_df.index:
            continue
        vals = [float((rm_df.loc[mname, k] - mins[k]) / max(maxs[k] - mins[k], 1e-6)) for k in metrics_r]
        vals = [0.20 + 0.80 * v for v in vals]
        vals += vals[:1]
        ax.plot(angles, vals, color=col, lw=lw, label=SHORT_MODEL.get(mname, mname))
        ax.fill(angles, vals, color=col, alpha=af)

    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(labels_r, fontsize=9.0, fontweight="bold", color=C_INK)
    ax.set_yticklabels([])
    ax.set_ylim(0, 1.05)
    ax.spines["polar"].set_color("#CBD5E1")
    ax.grid(color=C_GRID, lw=0.6)
    ax.legend(loc="upper right", bbox_to_anchor=(1.30, 1.08), fontsize=7.9)

    # Panel d: Efficiency Pareto Bubble Plot (Latency vs Performance, Size = #Params)
    ax = fig.add_subplot(gs[1, 1])
    style_ax(ax)
    panel_title(ax, "d", "Accuracy vs Latency & Size", C_DEEP)
    if t9 is not None and len(t9) > 0:
        eff = t9[t9["task"] == "SPOT_too6"].copy()
        perf_m = t8b.set_index("model")["mean_primary"].to_dict()
        eff["mkey"] = eff["model"].replace({"HAGF (Ours)": "HAGF"})
        eff["perf"] = eff["mkey"].map(perf_m) * 100.0
        eff = eff[eff["perf"].notna() & eff["infer_ms_single"].notna()].copy()

        fcol = {"HAGF": C_HAGF, "Deep SOTA": C_DEEP, "Classical": C_CLASS}
        lbl_cfg = {
            "CosCatNet": (14.5, 81.4, "left"),
            "QMF": (11.5, 80.1, "left"),
            "MMDynamics": (0.90, 81.4, "right"),
            "Flex-MoE": (1.55, 75.8, "left"),
            "TMC": (14.0, 78.4, "left"),
            "MOGONET": (18.5, 76.2, "left"),
            "XGBoost": (0.68, 80.2, "center"),
            "MLP-Concat": (0.14, 75.8, "left"),
            "LogisticRegression": (0.14, 79.5, "left"),
        }
        for _, r in eff.iterrows():
            col = fcol.get(r["family"], C_CLASS)
            pk = float(r["params_k"]) if pd.notna(r["params_k"]) else 250.0
            sz = 40 + 5.4 * np.sqrt(min(max(pk, 10.0), 12000.0))
            if r["mkey"] == "HAGF":
                ax.scatter(r["infer_ms_single"], r["perf"], s=sz * 1.15, color=C_HAGF, edgecolors=C_INK, lw=1.1, zorder=10)
                ax.annotate(f"ASBF (Ours)\n84.0% | {r['infer_ms_per_sample_b64']:.1f} ms/pt\n{pk/1e3:.2f}M params",
                            xy=(r["infer_ms_single"] * 0.62, r["perf"]),
                            xytext=(7.5, 84.1),
                            fontsize=7.7, fontweight="bold", color=C_HAGF, ha="center", va="center",
                            arrowprops=dict(arrowstyle="->", color=C_HAGF, lw=1.05))
            else:
                ax.scatter(r["infer_ms_single"], r["perf"], s=sz, color=col, alpha=0.80, edgecolors="white", lw=0.7, zorder=5)
                if r["mkey"] in lbl_cfg:
                    tx, ty, ha = lbl_cfg[r["mkey"]]
                    ax.annotate(SHORT_MODEL.get(r["mkey"], r["mkey"]), xy=(r["infer_ms_single"], r["perf"]),
                                xytext=(tx, ty), fontsize=7.6, color=C_INK, ha=ha, va="center",
                                arrowprops=dict(arrowstyle="-", color="#94A3B8", lw=0.6))
        ax.set_xscale("log")
        ax.set_xlim(0.11, 340)
        ax.set_xlabel("Single-Patient Latency (ms, log scale)")
        ax.set_ylabel("Mean Primary Performance (%)")
        ax.set_ylim(74.8, 86.0)
    else:
        ax.text(0.5, 0.5, "Efficiency table pending", transform=ax.transAxes, ha="center")

    # Panel e: Multi-Scale Peak GPU VRAM Scaling
    ax = fig.add_subplot(gs[1, 2])
    style_ax(ax, grid_axis="y")
    panel_title(ax, "e", "Multi-Scale GPU Memory (Peak VRAM)", C_STACK)
    if t9 is not None and len(t9) > 0:
        scales = ["HRA_det", "SPOT_too6", "ML_PanCancer"]
        slbl = ["HRA MCED\n(N=894, 6.0K)", "SPOT TOO-6\n(N=1.6K, 8.6K)", "ML-PanCan32\n(N=8.3K, 9.8K)"]
        x = np.arange(len(scales))
        show_m = [
            ("HAGF (Ours)", C_HAGF, "-o", 2.5),
            ("Flex-MoE", C_DEEP, "--s", 1.55),
            ("QMF", C_CFDNA, "-.^", 1.5),
            ("CosCatNet", C_STACK, ":d", 1.5),
            ("MMDynamics", C_CORAL, "--v", 1.55),
            ("MOGONET", C_CLASS, "-.p", 1.45),
        ]
        for mname, col, fmt, lw in show_m:
            sub = t9[t9["model"] == mname].set_index("task")
            ys = [float(sub.loc[s, "peak_vram_mb"]) if s in sub.index else np.nan for s in scales]
            ax.plot(x, ys, fmt, color=col, lw=lw, ms=5.5, label=SHORT_MODEL.get(mname, mname))
        ax.annotate("274 MB\n(2.2–5.9× lower!)", xy=(2, 273.6), xytext=(1.28, 410),
                    fontsize=8.2, fontweight="bold", color=C_HAGF, ha="center",
                    arrowprops=dict(arrowstyle="->", color=C_HAGF, lw=1.1))
        ax.set_xticks(x)
        ax.set_xticklabels(slbl, fontsize=8.2)
        ax.set_ylim(0, 1750)
        ax.set_ylabel("Peak GPU Memory Allocation (MB)")
        ax.legend(loc="upper left", fontsize=7.8, ncol=2)

    save_fig(fig, "Fig3_Multiclass_Localization_and_MultiOmics")


# ==============================================================================
# FIG 4: Theorem 1 & 2 Mechanistic Proof (Dynamics, Dense Ablations, UMAP)
# ==============================================================================
def make_fig4():
    t4c = pd.read_csv(TAB_DIR / "table4c_theorem1_asymmetry_vs_collapse.csv")
    t4a = pd.read_csv(TAB_DIR / "table4a_ablations_binary.csv")
    t4b = pd.read_csv(TAB_DIR / "table4b_ablations_multiclass.csv")
    t3a = pd.read_csv(TAB_DIR / "table3a_unimodal_vs_multimodal_binary.csv")
    t3b = pd.read_csv(TAB_DIR / "table3b_unimodal_vs_multimodal_multiclass.csv")

    dyn_p = INT_DIR / "theorem1_training_dynamics.csv"
    dyn_s = INT_DIR / "theorem1_dynamics_summary.csv"
    umap_m_p = INT_DIR / "umap_manifold_metrics.csv"
    dyn_df = pd.read_csv(dyn_p) if dyn_p.exists() else None
    dyn_sum = pd.read_csv(dyn_s) if dyn_s.exists() else None
    umap_m = pd.read_csv(umap_m_p) if umap_m_p.exists() else None
    umap_e = pd.read_csv(INT_DIR / "umap_embeddings.csv")

    fig = plt.figure(figsize=(13.5, 7.7))
    gs = gridspec.GridSpec(2, 3, figure=fig, wspace=0.31, hspace=0.37)

    # Panel a: Proposition 1 Width Asymmetry vs Joint-Clock Collapse
    ax = fig.add_subplot(gs[0, 0])
    style_ax(ax)
    panel_title(ax, "a", "Prop. 1: Width Asymmetry vs Collapse", C_CORAL)
    ax.axhspan(0, 2.2, color="#ECFDF5", alpha=0.55, zorder=0)
    ax.axhspan(-8.2, 0, color="#FFF1F2", alpha=0.50, zorder=0)
    ax.axhline(0, color=C_INK, lw=1.0, ls="--")

    # Log-linear regression
    lx = np.log10(t4c["asymmetry_ratio"].to_numpy(dtype=float))
    dy = t4c["delta_joint_clock"].to_numpy(dtype=float) * 100.0
    slope, intercept = np.polyfit(lx, dy, 1)
    xs_fit = np.logspace(0, 1.95, 80)
    ys_fit = slope * np.log10(xs_fit) + intercept
    ax.plot(xs_fit, ys_fit, color=C_CORAL, ls=":", lw=1.6, zorder=2)

    offsets_4a = {
        "ROSMAP": (1.18, 0.25, "left"),
        "ML_PanCancer": (0.85, -0.75, "right"),
        "SPOT_too6": (1.20, 0.35, "left"),
        "SPOT_det": (0.80, 0.25, "right"),
        "SPOT_too5": (0.76, -0.30, "right"),
        "HRA_too8": (0.84, 0.40, "right"),
        "HRA_det": (0.85, -1.05, "right"),
        "ML_BRCA": (1.16, -0.35, "left"),
        "ML_GBM": (1.16, -0.80, "left"),
        "ML_OV": (1.14, 0.25, "left"),
    }
    for _, r in t4c.iterrows():
        tk = r["task"]
        is_cf = r["regime"] == "cfDNA_LiquidBiopsy"
        col = C_HAGF if is_cf else C_DEEP
        mk = "o" if is_cf else "s"
        y_val = r["delta_joint_clock"] * 100.0
        ax.scatter(r["asymmetry_ratio"], y_val, s=68, color=col, marker=mk, edgecolors="white", lw=0.75, zorder=6)
        mx, my, ha = offsets_4a.get(tk, (1.1, 0.2, "left"))
        ax.text(r["asymmetry_ratio"] * mx, y_val + my, f"{SHORT_TASK[tk]}\n({y_val:+.1f}%)",
                fontsize=7.6, fontweight="bold", color=col, ha=ha, va="center")

    ax.set_xscale("log")
    ax.set_xlim(0.75, 195)
    ax.set_ylim(-8.0, 2.0)
    ax.set_xticks([1, 5, 10, 20, 50, 80])
    ax.set_xticklabels(["1×", "5×", "10×", "20×", "50×", "80×"])
    ax.set_xlabel("Width Ratio d_max / d_min (log)")
    ax.set_ylabel("Δ Primary (Joint-Clock − ASBF, %)")

    # Panel b: Proposition 1 Causal Training Dynamics (Epoch-by-Epoch Validation Loss)
    ax = fig.add_subplot(gs[0, 1])
    style_ax(ax)
    panel_title(ax, "b", "Prop. 1: Staggered Overfit (HRA 47×)", C_HAGF)
    if dyn_df is not None and "HRA_det" in dyn_df["task"].values:
        sub_jc = dyn_df[(dyn_df["task"] == "HRA_det") & (dyn_df["regime"] == "joint_clock")]
        sub_mup = dyn_df[(dyn_df["task"] == "HRA_det") & (dyn_df["regime"] == "hagf_mup")]
        mods = ["Methylation", "CNV", "EDM", "FSR"]
        m_cols = {"Methylation": C_CORAL, "CNV": C_STACK, "EDM": C_HAGF, "FSR": C_CFDNA}
        m_dims = {m: int(sub_jc[sub_jc["modality"] == m]["dim"].iloc[0]) for m in mods if m in sub_jc["modality"].values}

        for m in mods:
            if m not in m_dims:
                continue
            g = sub_mup[sub_mup["modality"] == m].groupby("epoch")["val_loss"].agg(["mean", "sem"]).reset_index()
            b_idx = g["mean"].idxmin()
            t_star = int(g.loc[b_idx, "epoch"])
            ax.plot(g["epoch"], g["mean"], color=m_cols[m], lw=1.9, label=f"{m} (d={m_dims[m]}, t*={t_star})")
            ax.fill_between(g["epoch"], g["mean"] - g["sem"], g["mean"] + g["sem"], color=m_cols[m], alpha=0.14)
            ax.scatter([t_star], [g.loc[b_idx, "mean"]], color=m_cols[m], s=68, marker="*", edgecolors=C_INK, lw=0.65, zorder=9)

        gf = sub_jc.groupby("epoch")["fused_val_loss"].mean().reset_index()
        ax.plot(gf["epoch"], gf["fused_val_loss"], color=C_INK, lw=1.6, ls="--", label="Joint-Clock Fused (stalled)")
        ax.annotate("43-epoch stagger\n(d=3,131 vs d=66)", xy=(45, 0.51), xytext=(24, 0.36),
                    fontsize=8.0, fontweight="bold", color=C_HAGF,
                    arrowprops=dict(arrowstyle="->", color=C_HAGF, lw=1.0))
        ax.set_xlabel("Training Epoch (★ = Optimal Early-Stop t*)")
        ax.set_ylabel("Validation Cross-Entropy Loss")
        ax.legend(loc="lower right", fontsize=7.4, borderpad=0.26, labelspacing=0.18)
    else:
        ax.text(0.5, 0.5, "Dynamics CSV pending", transform=ax.transAxes, ha="center")

    # Panel c: Proposition 1 Early-Epoch Gradient-Norm Dominance across Regimes
    ax = fig.add_subplot(gs[0, 2])
    style_ax(ax, grid_axis="y")
    panel_title(ax, "c", "Prop. 1: Wide-Modality Gradient Share", C_DEEP)
    if dyn_sum is not None and len(dyn_sum) > 0:
        jc_s = dyn_sum[dyn_sum["regime"] == "joint_clock"].copy()
        cohorts_c = ["ROSMAP", "SPOT_det", "HRA_det", "ML_GBM"]
        c_labels = ["ROSMAP\n(1.0×)", "SPOT MCED\n(18.1×)", "HRA MCED\n(47.4×)", "ML-GBM\n(63.4×)"]
        w_shares, mid_shares, n_shares = [], [], []
        top_labels = []
        for tk in cohorts_c:
            g = jc_s[jc_s["task"] == tk].sort_values("dim", ascending=False)
            if len(g) == 0:
                w_shares.append(0); mid_shares.append(0); n_shares.append(0); top_labels.append("")
                continue
            w1 = float(g.iloc[0]["mean_grad_share_early"]) * 100.0
            n1 = float(g.iloc[-1]["mean_grad_share_early"]) * 100.0
            mid = max(0.0, 100.0 - w1 - n1)
            w_shares.append(w1); mid_shares.append(mid); n_shares.append(n1)
            m_abbr = str(g.iloc[0]["modality"]).replace("Methylation", "Methy")
            top_labels.append(f"{m_abbr}\n({w1:.0f}%)")
        x = np.arange(len(cohorts_c))
        b1 = ax.bar(x, w_shares, width=0.58, color=C_CORAL, alpha=0.88, label="Widest (d_max)")
        b2 = ax.bar(x, mid_shares, bottom=w_shares, width=0.58, color="#94A3B8", alpha=0.65, label="Intermediate")
        b3 = ax.bar(x, n_shares, bottom=np.array(w_shares) + np.array(mid_shares), width=0.58, color=C_HAGF, alpha=0.88, label="Narrowest (d_min)")
        for i in range(len(x)):
            if w_shares[i] > 14:
                ax.text(x[i], w_shares[i] / 2, top_labels[i], ha="center", va="center", fontsize=8.1, fontweight="bold", color="white")
            if n_shares[i] > 8:
                ax.text(x[i], w_shares[i] + mid_shares[i] + n_shares[i] / 2, f"{n_shares[i]:.0f}%", ha="center", va="center", fontsize=8.1, fontweight="bold", color="white")
        ax.set_xticks(x)
        ax.set_xticklabels(c_labels, fontsize=8.5)
        ax.set_ylim(0, 110)
        ax.set_ylabel("Early-Epoch Joint-Clock Gradient Share (%)")
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.02), ncol=3, fontsize=7.6, frameon=False, columnspacing=0.8, handletextpad=0.35)
    else:
        ax.text(0.5, 0.5, "Gradient share pending", transform=ax.transAxes, ha="center")

    # Panel d: 100%-DENSE Core Pillar Ablations (10/10 tasks)
    ax = fig.add_subplot(gs[1, 0])
    panel_title(ax, "d", "Universal Pillar Ablations (10/10 Δ%)", C_HAGF, y_pad=7.5)
    ab_tasks = ["HRA_det", "HRA_too8", "SPOT_det", "SPOT_too5", "SPOT_too6", "ROSMAP", "ML_BRCA", "ML_GBM", "ML_OV", "ML_PanCancer"]
    ab_vars = [
        ("joint_clock_e2e", "Joint-Clock E2E"),
        ("no_bayes_llr", "No Bayes-LLR"),
        ("no_conflict_synergy", "No Conflict Syn."),
        ("no_evidential_imp", "No Evid. Imp."),
    ]
    ab_mat = np.zeros((len(ab_vars), len(ab_tasks)))
    for j, tk in enumerate(ab_tasks):
        if tk in ("HRA_det", "SPOT_det", "ROSMAP"):
            sub = t4a[t4a["task"] == tk].set_index("model")
            base_v = float(sub.loc["full", "ind_auc"])
            ck = "ind_auc"
        else:
            sub = t4b[t4b["task"] == tk].set_index("model")
            ck = "ind_top1" if sub["ind_top1"].notna().any() else "cv_top1"
            base_v = float(sub.loc["full", ck])
        for i, (vk, _) in enumerate(ab_vars):
            ab_mat[i, j] = (float(sub.loc[vk, ck]) - base_v) * 100.0 if vk in sub.index else 0.0

    cmap_div = LinearSegmentedColormap.from_list("ab_div", ["#C92A3E", "#F4A3AC", "#FFFFFF", "#B7E4D8", "#1F8A70"])
    norm_ab = TwoSlopeNorm(vmin=-7.2, vcenter=0.0, vmax=2.5)
    ax.imshow(ab_mat, cmap=cmap_div, norm=norm_ab, aspect="auto")
    for i in range(ab_mat.shape[0]):
        for j in range(ab_mat.shape[1]):
            v = ab_mat[i, j]
            tc = "white" if v < -3.5 else C_INK
            ax.text(j, i, f"{v:+.1f}", ha="center", va="center", fontsize=7.8, fontweight="bold" if abs(v) >= 1.5 else "normal", color=tc)
    ax.set_xticks(np.arange(len(ab_tasks)))
    ax.set_xticklabels([SHORT_TASK[t] for t in ab_tasks], rotation=35, ha="right", fontsize=8.0)
    ax.set_yticks(np.arange(len(ab_vars)))
    ax.set_yticklabels([v[1] for v in ab_vars], fontsize=8.6)
    for sp in ax.spines.values():
        sp.set_visible(False)

    # Panel e: Proposition 2 Multimodal Fusion Gain vs Best Unimodal (Diverging Lollipop)
    ax = fig.add_subplot(gs[1, 1])
    style_ax(ax, grid_axis="x")
    panel_title(ax, "e", "Prop. 2: Fusion Lift vs Best Unimodal", C_CFDNA)
    lift_rows = []
    for tk in ["HRA_det", "SPOT_det", "ROSMAP", "HRA_too8", "HRA_too7", "SPOT_too5", "SPOT_too6", "ML_BRCA", "ML_OV", "ML_GBM", "ML_PanCancer"]:
        if tk in ("HRA_det", "SPOT_det", "ROSMAP"):
            sub = t3a[t3a["task"] == tk]
            ck = "ind_auc"
        else:
            sub = t3b[t3b["task"] == tk]
            ck = "ind_top1" if sub["ind_top1"].notna().any() else "cv_top1"
        full_v = float(sub[sub["model"] == "HAGF_Full"][ck].iloc[0])
        uni = sub[sub["model"] != "HAGF_Full"].sort_values(ck, ascending=False).iloc[0]
        lift_rows.append({"task": SHORT_TASK[tk], "best_mod": str(uni["model"]).replace("Unimodal_", ""), "delta": (full_v - float(uni[ck])) * 100.0})
    ldf = pd.DataFrame(lift_rows).sort_values("delta", ascending=True).reset_index(drop=True)
    ax.axvline(0, color=C_INK, lw=0.95)
    for i, r in ldf.iterrows():
        col = C_CFDNA if r["delta"] >= 0 else C_CORAL
        ax.plot([0, r["delta"]], [i, i], color=col, lw=2.2)
        ax.scatter([r["delta"]], [i], color=col, s=50, zorder=6)
        dx = 0.25 if r["delta"] >= 0 else -0.25
        ha = "left" if r["delta"] >= 0 else "right"
        ax.text(r["delta"] + dx, i, f"{r['delta']:+.1f}% ({r['best_mod']})", va="center", ha=ha, fontsize=7.9, fontweight="bold", color=col)
    ax.set_yticks(np.arange(len(ldf)))
    ax.set_yticklabels(ldf["task"], fontsize=8.4)
    ax.set_xlim(-10.5, 16.5)
    ax.set_xlabel("ASBF − Best Single Modality (%)")

    # Panel f: Latent Manifold KDE UMAP (HRA_too8) + Quantitative 10-NN Purity Inset
    ax = fig.add_subplot(gs[1, 2])
    style_ax(ax, grid_axis=None)
    panel_title(ax, "f", "HRA TOO-8 Latent Manifold & Purity", C_DEEP)
    u_hra = umap_e[umap_e["task"] == "HRA_too8"].copy()
    cls_names = ["Healthy", "BRCA", "COREAD", "ESCA", "STAD", "LIHC", "NSCLC", "PACA"]
    cls_cols = ["#64748B", "#E11D48", "#0D9488", "#D97706", "#7C3AED", "#16A34A", "#2563EB", "#EC4899"]
    for c_i, (cn, col) in enumerate(zip(cls_names, cls_cols)):
        g = u_hra[u_hra["Label"] == c_i]
        if len(g) == 0:
            continue
        ax.scatter(g["umap1"], g["umap2"], s=16, color=col, alpha=0.80, label=cn, edgecolors="none")
        if len(g) >= 12:
            try:
                kde = gaussian_kde(np.vstack([g["umap1"], g["umap2"]]))
                gx = np.linspace(u_hra["umap1"].min(), u_hra["umap1"].max(), 55)
                gy = np.linspace(u_hra["umap2"].min(), u_hra["umap2"].max(), 55)
                XX, YY = np.meshgrid(gx, gy)
                ZZ = kde(np.vstack([XX.ravel(), YY.ravel()])).reshape(XX.shape)
                ax.contour(XX, YY, ZZ, levels=[np.quantile(ZZ, 0.80)], colors=[col], linewidths=1.1, alpha=0.72)
            except Exception:
                pass
    ax.set_xlabel("UMAP 1")
    ax.set_ylabel("UMAP 2")
    ax.set_xticks([]); ax.set_yticks([])
    ax.legend(loc="lower left", fontsize=6.7, ncol=2, markerscale=1.05, borderpad=0.20, columnspacing=0.45, handletextpad=0.25)

    if umap_m is not None and len(umap_m) > 0:
        um_sub = umap_m[umap_m["task"] == "HRA_too8"].sort_values("knn10_purity", ascending=True).tail(5)
        if len(um_sub) >= 3:
            axin = ax.inset_axes([0.56, 0.03, 0.42, 0.36])
            axin.set_facecolor("#FFFFFF")
            axin.patch.set_alpha(0.95)
            y_u = np.arange(len(um_sub))
            cols_u = [C_HAGF if "HAGF" in m else "#94A3B8" for m in um_sub["method"]]
            axin.barh(y_u, um_sub["knn10_purity"] * 100.0, color=cols_u, height=0.62)
            axin.set_yticks(y_u)
            axin.set_yticklabels([SHORT_MODEL.get(m, m).replace("HAGF", "ASBF").replace(" (Ours)", "") for m in um_sub["method"]], fontsize=6.6)
            for k, val in enumerate(um_sub["knn10_purity"] * 100.0):
                axin.text(val + 1.2, k, f"{val:.0f}%", va="center", fontsize=6.6, fontweight="bold" if k == len(um_sub) - 1 else "normal")
            axin.set_xlim(0, 78)
            axin.set_xticks([])
            axin.set_title("10-NN Purity", fontsize=7.2, fontweight="bold", color=C_INK, pad=2, backgroundcolor="#FFFFFF")
            for sp in axin.spines.values():
                sp.set_color("#CBD5E1")
                sp.set_linewidth(0.75)

    save_fig(fig, "Fig4_Theorem1_2_Mechanistic_and_UMAP")


# ==============================================================================
# FIG 5: Trustworthy Fusion (Split-Violin, Bubble, Risk-Cov, Rescue, Noise + Gate)
# ==============================================================================
def make_fig5():
    u_audit = pd.read_csv(INT_DIR / "threeway_uncertainty_audit_route1.csv")
    rc_df = pd.read_csv(INT_DIR / "risk_coverage_selective_triage_route1.csv")
    occ_s = pd.read_csv(TAB_DIR / "table5d_theorem3b_occlusion_win_summary.csv")
    noise_p = INT_DIR / "noise_robustness_benchmark.csv"
    gate_p = INT_DIR / "noise_gate_reweighting.csv"
    noise_df = pd.read_csv(noise_p) if noise_p.exists() else None
    gate_df = pd.read_csv(gate_p) if gate_p.exists() else None

    fig = plt.figure(figsize=(13.6, 7.7))
    gs = gridspec.GridSpec(2, 3, figure=fig, wspace=0.34, hspace=0.37)

    # Panel a: Split-Violin Distributions of Total JS Uncertainty (Error vs Correct Patients)
    ax = fig.add_subplot(gs[0, 0])
    style_ax(ax, grid_axis="y")
    panel_title(ax, "a", "Error vs Correct Uncertainty (Violin)", C_HAGF)
    patient_files = [
        ("HRA MCED", INT_DIR / "hra_det_independent_clinical_merged.csv", "HRA_det"),
        ("SPOT MCED", INT_DIR / "spot_det_independent_clinical_merged.csv", "SPOT_det"),
    ]
    # Also load patient_level_audit if available or fallback cleanly
    positions = []
    xlabels = []
    for idx_c, (lbl, path, tk) in enumerate(patient_files):
        if not path.exists():
            continue
        df_c = pd.read_csv(path)
        u_col = next((c for c in ["Total_Uncertainty", "U_tot"] if c in df_c.columns), None)
        l_col = next((c for c in ["Label_x", "Label"] if c in df_c.columns), None)
        p_col = next((c for c in ["Prob_1", "P_fused"] if c in df_c.columns), None)
        if not (u_col and l_col and p_col):
            continue
        is_err = ((df_c[p_col] >= 0.5).astype(int) != df_c[l_col].astype(int))
        u_ok = df_c.loc[~is_err, u_col].dropna().to_numpy()
        u_er = df_c.loc[is_err, u_col].dropna().to_numpy()
        # Normalize to [0, 1] per cohort for clean split-violin visual comparison
        u_max = max(float(np.percentile(np.concatenate([u_ok, u_er]), 99)), 1e-6)
        u_ok_n = np.clip(u_ok / u_max, 0, 1.05)
        u_er_n = np.clip(u_er / u_max, 0, 1.05)

        grid_y = np.linspace(0, 1.05, 120)
        for arr, side, col, alpha in [(u_ok_n, -1, C_HAGF, 0.72), (u_er_n, 1, C_CORAL, 0.80)]:
            if len(arr) >= 5:
                kde = gaussian_kde(arr)
                dens = kde(grid_y)
                dens = dens / max(dens.max(), 1e-6) * 0.36
                ax.fill_betweenx(grid_y, idx_c, idx_c + side * dens, color=col, alpha=alpha, edgecolor="white", lw=0.6)
                med = float(np.median(arr))
                ax.plot([idx_c, idx_c + side * 0.25], [med, med], color=C_INK, lw=1.6)
        auroc_v = float(u_audit[u_audit["task"] == tk]["total_error_auroc"].iloc[0])
        ax.text(idx_c, 1.09, f"AUC {auroc_v:.3f}***", ha="center", va="bottom", fontsize=7.9, fontweight="bold", color=C_INK)
        positions.append(idx_c)
        xlabels.append(f"{lbl}\n(n={len(df_c)})")

    if len(positions) > 0:
        x_strip = 2.0
        aucs_11 = u_audit["total_error_auroc"].to_numpy()
        rng = np.random.default_rng(42)
        jit = rng.uniform(-0.14, 0.14, size=len(aucs_11))
        ax.scatter(x_strip + jit, aucs_11, s=44, color=C_DEEP, alpha=0.88, edgecolors="white", lw=0.65, zorder=6)
        ax.plot([x_strip - 0.22, x_strip + 0.22], [np.median(aucs_11)] * 2, color=C_INK, lw=2.2, zorder=8)
        ax.text(x_strip, 1.09, f"11/11 Sig.\nMed {np.median(aucs_11):.3f}", ha="center", va="bottom", fontsize=8.2, fontweight="bold", color=C_DEEP)
        positions.append(x_strip)
        xlabels.append("All 11 Tasks\n(Error AUROC)")

    ax.set_xticks(positions)
    ax.set_xticklabels(xlabels, fontsize=8.5)
    ax.set_ylim(-0.02, 1.24)
    ax.set_ylabel("Normalized Uncertainty / Error AUROC")
    ax.legend(handles=[
        mpatches.Patch(color=C_HAGF, alpha=0.75, label="Correct Patients"),
        mpatches.Patch(color=C_CORAL, alpha=0.82, label="Misclassified Patients"),
        mpatches.Patch(color=C_DEEP, label="All 11 Tasks AUROC"),
    ], loc="lower right", fontsize=7.8)

    # Panel b: Three-Way Uncertainty Decomposition Bubble Map (Epistemic vs Conflict Surge)
    ax = fig.add_subplot(gs[0, 1])
    style_ax(ax)
    panel_title(ax, "b", "3-Way Uncertainty Surge (11/11 Tasks)", C_CORAL)
    ax.axvline(1.0, color="#94A3B8", lw=0.95, ls="--")
    ax.axhline(1.0, color="#94A3B8", lw=0.95, ls="--")
    ax.axvspan(1.0, 3.18, ymin=0.22, ymax=1.0, color="#FFF7ED", alpha=0.45, zorder=0)

    sc = ax.scatter(
        u_audit["epi_fold_ratio"], u_audit["conflict_fold_ratio"],
        s=50 + 36 * np.log10(np.maximum(u_audit["n_total"], 50)),
        c=u_audit["total_error_auroc"], cmap="viridis", vmin=0.68, vmax=0.92,
        edgecolors=C_INK, lw=0.75, zorder=6
    )
    cbar = fig.colorbar(sc, ax=ax, pad=0.02, fraction=0.048)
    cbar.set_label("Error AUROC", fontsize=8.4)
    cbar.ax.tick_params(labelsize=7.8)

    lbl_pos_5b = {
        "ML_PanCancer": (-0.07, -0.10, "right"),
        "SPOT_too6": (0.07, 0.03, "left"),
        "ML_BRCA": (0.07, -0.04, "left"),
        "HRA_too8": (-0.07, 0.05, "right"),
        "HRA_det": (0.07, -0.05, "left"),
        "SPOT_det": (0.07, 0.06, "left"),
        "ML_OV": (0.07, -0.06, "left"),
        "ROSMAP": (0.07, -0.05, "left"),
    }
    for _, r in u_audit.iterrows():
        tk = r["task"]
        if tk in lbl_pos_5b:
            dx, dy, ha = lbl_pos_5b[tk]
            ax.text(r["epi_fold_ratio"] + dx, r["conflict_fold_ratio"] + dy, SHORT_TASK[tk], fontsize=7.8, fontweight="bold" if tk == "ML_PanCancer" else "normal", color=C_INK, ha=ha)
    ax.set_xlim(0.92, 3.18)
    ax.set_ylim(0.78, 1.82)
    ax.set_xlabel("Epistemic Uncertainty Surge (Error / Correct)")
    ax.set_ylabel("Inter-Modal Conflict Surge (Error / Correct)")

    # Panel c: Selective Risk-Coverage Clinical Triage Curves
    ax = fig.add_subplot(gs[0, 2])
    style_ax(ax)
    panel_title(ax, "c", "Selective Risk–Coverage Triage", C_CFDNA)
    for tk, col, lbl_base in [("SPOT_too6", C_HAGF, "SPOT TOO-6"), ("HRA_too8", C_CFDNA, "HRA TOO-8")]:
        sub_t = rc_df[(rc_df["task"] == tk) & (rc_df["strategy"] == "Total_JS_Uncertainty")].sort_values("coverage", ascending=False)
        sub_c = rc_df[(rc_df["task"] == tk) & (rc_df["strategy"] == "InterModal_Conflict")].sort_values("coverage", ascending=False)
        sub_r = rc_df[(rc_df["task"] == tk) & (rc_df["strategy"] == "Random")].sort_values("coverage", ascending=False)
        cov = sub_t["coverage"].to_numpy() * 100.0
        err_tot = sub_t["selective_error_rate"].to_numpy() * 100.0
        err_cnf = sub_c["selective_error_rate"].to_numpy() * 100.0
        err_rnd = sub_r["selective_error_rate"].to_numpy() * 100.0
        ax.plot(cov, err_tot, "-o", color=col, lw=2.3, ms=4.5, label=f"{lbl_base} (Total JS)")
        ax.plot(cov, err_cnf, "--s", color=col, lw=1.35, ms=3.5, alpha=0.70, label=f"{lbl_base} (Conflict JS)")
        ax.plot(cov, err_rnd, ":", color="#94A3B8", lw=1.1)
        ax.fill_between(cov, err_tot, err_rnd, color=col, alpha=0.09)
    ax.invert_xaxis()
    ax.set_xlim(102, 48)
    ax.set_xlabel("Retained Cohort Coverage (%)")
    ax.set_ylabel("Selective Error Rate (%)")
    ax.legend(loc="lower left", fontsize=7.9, borderpad=0.28)

    # Panel d: Proposition 3b Missing-Modality Rescue Quadrant (129 Patterns)
    ax = fig.add_subplot(gs[1, 0])
    style_ax(ax)
    panel_title(ax, "d", "Prop. 3b: Missing Rescue (139 Patterns)", C_CFDNA)
    ax.axvline(0, color="#94A3B8", lw=0.95, ls="--")
    ax.axhline(80, color="#94A3B8", lw=0.95, ls=":")
    ax.axvspan(0, 88, ymin=0.45, ymax=1.0, color="#ECFDF5", alpha=0.50, zorder=0)

    callouts_5d = {
        "SPOT_too6": (-13.0, 91.0, "left"),
        "SPOT_too5": (-12.0, 111.5, "left"),
        "ML_GBM": (13.0, 85.5, "left"),
        "HRA_too8": (16.5, 106.5, "left"),
        "ROSMAP": (32.0, 89.5, "left"),
        "ML_OV": (46.0, 111.5, "left"),
        "SPOT_det": (51.0, 97.5, "left"),
        "ML_BRCA": (12.0, 80.5, "left"),
        "ML_PanCancer": (82.0, 82.5, "right"),
        "HRA_det": (7.5, 60.0, "left"),
    }
    for _, r in occ_s.iterrows():
        tk = r["task"]
        ece_drop = float(r["ece_reduction_pct"])
        n_pat = int(r["n_missing_patterns"])
        n_wins = int(r["evid_lt_mask_logloss_wins"])
        nll_win = 100.0 * n_wins / max(n_pat, 1)
        col = C_HAGF if r["regime"] == "cfDNA_LiquidBiopsy" else C_DEEP
        ax.scatter(ece_drop, nll_win, s=46 + 6.5 * n_pat, color=col, alpha=0.88, edgecolors="white", lw=0.8, zorder=6)
        tx, ty, ha = callouts_5d.get(tk, (ece_drop + 2, nll_win + 3, "left"))
        ax.annotate(f"{SHORT_TASK[tk]} ({n_wins}/{n_pat})", xy=(ece_drop, nll_win), xytext=(tx, ty),
                    fontsize=7.3, color=C_INK, ha=ha, va="center",
                    arrowprops=dict(arrowstyle="-", color="#94A3B8", lw=0.6))
    ax.text(54, 65, "113 / 139 (81.3%) vs M+T\n133 / 139 (95.7%) vs Mask\n11/11 Tasks Lower NLL",
            ha="center", va="center", fontsize=8.0, fontweight="bold", color=C_CFDNA,
            bbox=dict(boxstyle="round,pad=0.30", facecolor="#FFFFFF", edgecolor=C_CFDNA, lw=0.95))
    ax.set_xlim(-15, 86)
    ax.set_ylim(54, 115)
    ax.set_xlabel("Mean ECE Reduction vs Mask-Only (%)")
    ax.set_ylabel("Patterns where Evid-LLR < Mask-Only NLL (%)")

    # Panel e: Continuous Modality Noise Degradation Curves (sigma = 0 -> 5)
    ax = fig.add_subplot(gs[1, 1])
    style_ax(ax)
    panel_title(ax, "e", "Modality Noise Stress Test (SPOT TOO-6, MOTIF σ)", C_DEEP)
    if noise_df is not None and len(noise_df) > 0:
        tk_n = "SPOT_too6" if "SPOT_too6" in noise_df["task"].values else noise_df["task"].iloc[0]
        sub_n = noise_df[noise_df["task"] == tk_n]
        cor_m = str(sub_n["corrupted_modality"].iloc[0])
        panel_title(ax, "e", f"Noise Stress ({SHORT_TASK[tk_n]}, {cor_m})", C_DEEP)
        n_styles = [
            ("HAGF (Ours)", C_HAGF, "-o", 2.4),
            ("QMF", C_DEEP, "--s", 1.5),
            ("Flex-MoE", C_CFDNA, "-.^", 1.45),
            ("CosCatNet", C_STACK, ":d", 1.45),
            ("MMDynamics", "#0E7490", "--p", 1.35),
            ("MLP-Concat", C_CORAL, "-.v", 1.45),
            ("XGBoost", C_CLASS, ":", 1.35),
        ]
        ax.axvspan(0.0, 1.5, color="#EFF6FF", alpha=0.55, zorder=0)
        ax.text(0.80, 85.7, "Clinical Noise\n(σ ≤ 1.5)", ha="center", va="top", fontsize=7.6, fontweight="bold", color=C_HAGF)
        for mname, col, fmt, lw in n_styles:
            g = sub_n[sub_n["model"] == mname].sort_values("sigma")
            if len(g) == 0:
                continue
            ys = g["mean_primary"].to_numpy() * 100.0
            sd = g["sd_primary"].to_numpy() * 100.0
            ax.plot(g["sigma"], ys, fmt, color=col, lw=lw, ms=4.5, label=SHORT_MODEL.get(mname, mname))
            ax.fill_between(g["sigma"], ys - sd, ys + sd, color=col, alpha=0.12)
        ax.set_xlabel(f"Additive Noise Intensity σ on {cor_m} (SD units)")
        ylab = "Sealed Top-1 Accuracy (%)" if sub_n["metric_name"].iloc[0] == "Top1_Acc" else "Sealed AUROC (%)"
        ax.set_ylabel(ylab)
        ax.legend(loc="lower left", fontsize=7.7, ncol=2, borderpad=0.28, columnspacing=0.8)
    else:
        ax.text(0.5, 0.5, "Noise benchmark pending", transform=ax.transAxes, ha="center")

    # Panel f: Real-Time Adaptive Gate Re-Weighting under Noise
    ax = fig.add_subplot(gs[1, 2])
    style_ax(ax)
    panel_title(ax, "f", "Real-Time Gate Shift under Modality Noise", C_STACK)
    if gate_df is not None and len(gate_df) > 0:
        tk_g = "SPOT_too6" if "SPOT_too6" in gate_df["task"].values else gate_df["task"].iloc[0]
        sub_g = gate_df[gate_df["task"] == tk_g]
        cor_m = str(sub_g["corrupted_modality"].iloc[0])
        mods_g = list(sub_g["modality"].unique())
        for mi, mn in enumerate(mods_g):
            gm = sub_g[sub_g["modality"] == mn].sort_values("sigma")
            w0 = float(gm["mean_gate"].iloc[0])
            dw = (gm["mean_gate"].to_numpy() - w0) * 100.0
            is_cor = bool(gm["is_corrupted"].iloc[0])
            col = C_CORAL if is_cor else MOD_PALETTE[mi % len(MOD_PALETTE)]
            lw = 2.6 if is_cor else 1.55
            ls = "-" if is_cor else "--"
            lbl = f"{mn} (Corrupted)" if is_cor else mn
            ax.plot(gm["sigma"], dw, ls=ls, marker="o" if is_cor else "s", ms=5.0 if is_cor else 3.6, color=col, lw=lw, label=lbl)
        ax.axhline(0.0, color=C_INK, lw=0.9, ls=":")
        ax.set_xlabel(f"Noise Intensity σ on {cor_m} (SD units)")
        ax.set_ylabel("Adaptive Gate Weight Shift Δw_m (% pts)")
        ax.legend(loc="lower left", fontsize=7.9, ncol=2, borderpad=0.28, columnspacing=0.8)
    else:
        ax.text(0.5, 0.5, "Gate re-weighting pending", transform=ax.transAxes, ha="center")

    save_fig(fig, "Fig5_Theorem3_Trustworthy_Fusion")


# ==============================================================================
# FIG 6: Sankey Routing, Synergy Chord Network, Stage Raincloud, Bilateral CNV,
#        Fragment-Length Spectrum, & Real Patient-Level Case Studies
# ==============================================================================
def _draw_sankey_ribbon(ax, x0, x1, y0_lo, y0_hi, y1_lo, y1_hi, color, alpha=0.45):
    cx = (x0 + x1) / 2.0
    verts = [
        (x0, y0_lo), (cx, y0_lo), (cx, y1_lo), (x1, y1_lo),
        (x1, y1_hi), (cx, y1_hi), (cx, y0_hi), (x0, y0_hi), (x0, y0_lo),
    ]
    codes = [
        mpath.Path.MOVETO, mpath.Path.CURVE4, mpath.Path.CURVE4, mpath.Path.CURVE4,
        mpath.Path.LINETO, mpath.Path.CURVE4, mpath.Path.CURVE4, mpath.Path.CURVE4, mpath.Path.CLOSEPOLY,
    ]
    patch = mpatches.PathPatch(mpath.Path(verts, codes), facecolor=color, edgecolor="none", alpha=alpha)
    ax.add_patch(patch)


def make_fig6():
    mg = pd.read_csv(INT_DIR / "modality_gate_summary_route1.csv")
    syn = pd.read_csv(INT_DIR / "pairwise_synergy_weights_route1.csv")
    cnv_bio = pd.read_csv(INT_DIR / "biology_cnv_chromosomes_fdr.csv")
    top_bio = pd.read_csv(INT_DIR / "top_sparse_biomarkers_public.csv")
    stab = pd.read_csv(INT_DIR / "sparse_gate_stability_route1.csv")
    hra_clin = pd.read_csv(INT_DIR / "hra_det_independent_clinical_merged.csv")
    hra_strat = pd.read_csv(INT_DIR / "hra_det_independent_stratified_metrics.csv")
    cases_p = INT_DIR / "patient_case_studies.json"
    cases = json.loads(cases_p.read_text(encoding="utf-8")) if cases_p.exists() else {}

    fig = plt.figure(figsize=(13.5, 7.8))
    gs = gridspec.GridSpec(2, 3, figure=fig, wspace=0.29, hspace=0.37)

    # Panel a: Smooth Proportional Sankey Flow (SPOT-MAS: MCED -> TOO-6 -> TOO-5)
    ax = fig.add_subplot(gs[0, 0])
    panel_title(ax, "a", "Cross-Task Gate Flow (SPOT-MAS)", C_HAGF)
    ax.set_xlim(-0.34, 2.46)
    ax.set_ylim(-0.02, 1.09)
    ax.axis("off")

    spot_tasks = ["SPOT_det", "SPOT_too6", "SPOT_too5"]
    spot_lbls = ["MCED\n(2-Class)", "TOO-6\n(Ctrl+5)", "TOO-5\n(5-Cancer)"]
    mods_s = ["MOTIF", "FLEN", "GWMD", "TMD", "GWFP", "CNA"]
    m_cols_s = {"MOTIF": C_HAGF, "FLEN": "#0E7490", "GWMD": C_CORAL, "TMD": C_STACK, "GWFP": C_CFDNA, "CNA": C_DEEP}

    pos_map = {}
    for xi, tk in enumerate(spot_tasks):
        sub = mg[mg["task"] == tk].set_index("modality")
        ws = [float(sub.loc[m, "mean_gate"]) for m in mods_s]
        tot = sum(ws)
        ws = [w / tot for w in ws]
        cur = 0.01
        gap = 0.012
        scale = 0.96 - gap * (len(mods_s) - 1)
        pos_map[xi] = {}
        for m, w in zip(mods_s, ws):
            h = w * scale
            pos_map[xi][m] = (cur, cur + h, w)
            rect = mpatches.FancyBboxPatch((xi - 0.09, cur), 0.18, h, boxstyle="round,pad=0.003",
                                           facecolor=m_cols_s[m], edgecolor="white", lw=0.75)
            ax.add_patch(rect)
            cur += h + gap
        ax.text(xi, 1.00, spot_lbls[xi], ha="center", va="bottom", fontsize=8.6, fontweight="bold", color=C_INK)

    for xi in range(2):
        for m in mods_s:
            y0l, y0h, _ = pos_map[xi][m]
            y1l, y1h, _ = pos_map[xi + 1][m]
            _draw_sankey_ribbon(ax, xi + 0.09, xi + 0.91, y0l, y0h, y1l, y1h, m_cols_s[m], alpha=0.38)

    for m in mods_s:
        y0l, y0h, w0 = pos_map[0][m]
        y2l, y2h, w2 = pos_map[2][m]
        dw = (w2 - w0) * 100.0
        ax.text(-0.12, (y0l + y0h) / 2, f"{m}\n{w0*100:.1f}%", ha="right", va="center", fontsize=7.9, fontweight="bold", color=m_cols_s[m])
        sign_col = C_CFDNA if dw > 1.0 else (C_CORAL if dw < -1.0 else C_MUTED)
        ax.text(2.12, (y2l + y2h) / 2, f"{w2*100:.1f}%\n({dw:+.1f}%)", ha="left", va="center", fontsize=7.8, fontweight="bold", color=sign_col)

    # Panel b: Pairwise Synergy Interaction Chord / Network Graph (SPOT TOO-6)
    ax = fig.add_subplot(gs[0, 1])
    panel_title(ax, "b", "Synergy Network (SPOT TOO-6)", C_DEEP)
    ax.set_xlim(-1.30, 1.30)
    ax.set_ylim(-1.26, 1.24)
    ax.set_aspect("equal")
    ax.axis("off")

    sub_syn = syn[syn["task"] == "SPOT_too6"].copy()
    sub_g6 = mg[mg["task"] == "SPOT_too6"].set_index("modality")
    n_nodes = len(mods_s)
    ang = np.linspace(np.pi / 2, np.pi / 2 - 2 * np.pi, n_nodes, endpoint=False)
    coords = {m: (0.94 * np.cos(a), 0.94 * np.sin(a)) for m, a in zip(mods_s, ang)}

    vals = sub_syn["mean_attention"].to_numpy()
    vmin, vmax = vals.min(), vals.max()
    for _, r in sub_syn.iterrows():
        m1, m2 = r["pair"].split("x")
        if m1 not in coords or m2 not in coords:
            continue
        x1, y1 = coords[m1]
        x2, y2 = coords[m2]
        norm_v = (r["mean_attention"] - vmin) / max(vmax - vmin, 1e-6)
        verts = [(x1, y1), (0.0, 0.0), (x2, y2)]
        codes = [mpath.Path.MOVETO, mpath.Path.CURVE3, mpath.Path.CURVE3]
        col = C_HAGF if norm_v > 0.65 else (C_CFDNA if norm_v > 0.35 else "#94A3B8")
        patch = mpatches.PathPatch(mpath.Path(verts, codes), facecolor="none", edgecolor=col,
                                   lw=0.9 + 3.6 * norm_v, alpha=0.30 + 0.62 * norm_v, zorder=2)
        ax.add_patch(patch)

    for m, (x, y) in coords.items():
        gw = float(sub_g6.loc[m, "mean_gate"]) if m in sub_g6.index else 0.16
        rad = 0.16 + 0.36 * gw
        circ = mpatches.Circle((x, y), rad, facecolor=m_cols_s[m], edgecolor="white", lw=1.7, zorder=6)
        ax.add_patch(circ)
        ax.text(x, y, f"{m}\n{gw*100:.0f}%", ha="center", va="center", fontsize=8.0, fontweight="bold", color="white", zorder=7)

    top_p = sub_syn.sort_values("mean_attention", ascending=False).iloc[0]
    ax.text(0.0, -1.21, f"Top Pair: {top_p['pair'].replace('x', ' × ')}  |  Node = Gate Weight",
            ha="center", va="center", fontsize=8.0, fontweight="bold", color=C_INK,
            bbox=dict(boxstyle="round,pad=0.25", facecolor="#F8FAFC", edgecolor="#CBD5E1", lw=0.75))

    # Panel c: Clinical Stage Probability Raincloud / Violin Distributions (HRA003209 Sealed)
    ax = fig.add_subplot(gs[0, 2])
    style_ax(ax, grid_axis="y")
    panel_title(ax, "c", "Stage Detection Scores (HRA Sealed)", C_CFDNA)
    st_col = next((c for c in ["Stage", "stage", "Tumor Stage"] if c in hra_clin.columns), None)
    p_col = next((c for c in ["Prob_1", "P_fused"] if c in hra_clin.columns), None)
    l_col = next((c for c in ["Label_x", "Label"] if c in hra_clin.columns), None)
    if st_col and p_col and l_col:
        # Clean stage buckets: Healthy, Stage I, Stage II, Stage III, Stage IV
        def _bucket(row):
            if int(row[l_col]) == 0:
                return "Healthy"
            s = str(row[st_col]).strip().upper()
            for k in ["IV", "III", "II", "I"]:
                if s in (k, f"STAGE {k}", f"STAGE_{k}") or s.startswith(k):
                    return f"Stage {k}"
            return "Other"

        hra_clin["StageBucket"] = hra_clin.apply(_bucket, axis=1)
        order_s = ["Healthy", "Stage I", "Stage II", "Stage III", "Stage IV"]
        cols_s = [C_CLASS, "#38BDF8", C_HAGF, C_DEEP, C_CORAL]
        strat_map = hra_strat.set_index("stratum")["auc"].to_dict() if "stratum" in hra_strat.columns else {}
        rng = np.random.default_rng(7)
        for i, (sb, col) in enumerate(zip(order_s, cols_s)):
            vals = hra_clin[hra_clin["StageBucket"] == sb][p_col].dropna().to_numpy()
            if len(vals) < 3:
                continue
            # Half-violin (right) + jittered raindrop strip (left) + median marker
            gy = np.linspace(0, 1, 100)
            kde = gaussian_kde(np.clip(vals, 0.001, 0.999))
            d = kde(gy)
            d = d / max(d.max(), 1e-6) * 0.34
            ax.fill_betweenx(gy, i + 0.04, i + 0.04 + d, color=col, alpha=0.58, edgecolor=col, lw=0.8)
            jit = rng.uniform(-0.26, -0.05, size=len(vals))
            ax.scatter(i + jit, vals, s=7, color=col, alpha=0.45, edgecolors="none")
            ax.plot([i - 0.18, i + 0.18], [np.median(vals)] * 2, color=C_INK, lw=1.8, zorder=8)
            strat_key = sb.replace(" ", "_")
            if sb != "Healthy" and strat_key in strat_map:
                ax.text(i, 1.03, f"AUC\n{strat_map[strat_key]:.3f}", ha="center", va="bottom", fontsize=7.6, fontweight="bold", color=col)
        ax.set_xticks(np.arange(len(order_s)))
        ax.set_xticklabels([f"{s}\n(n={(hra_clin['StageBucket']==s).sum()})" for s in order_s], fontsize=8.1)
        ax.set_ylim(-0.03, 1.24)
        ax.set_ylabel("ASBF Calibrated Cancer Probability")

    # Panel d: Bilateral Chromosomal CNV Driver Butterfly Manhattan
    ax = fig.add_subplot(gs[1, 0])
    style_ax(ax, grid_axis="y")
    panel_title(ax, "d", "Bilateral CNV Manhattan (MCED vs TOO)", C_DEEP)
    chrs = [f"chr{i}" for i in range(1, 23)] + ["chrX"]
    c_det = cnv_bio[cnv_bio["task"] == "HRA_det"].set_index("chromosome")
    c_too = cnv_bio[cnv_bio["task"] == "HRA_too8"].set_index("chromosome")
    y_up = np.array([-np.log10(max(float(c_det.loc[c, "p_fdr_bh"]), 1e-45)) if c in c_det.index else 0.0 for c in chrs])
    y_dn = np.array([-np.log10(max(float(c_too.loc[c, "p_fdr_bh"]), 1e-45)) if c in c_too.index else 0.0 for c in chrs])
    x = np.arange(len(chrs))
    sig_thr = -np.log10(0.05)

    ax.bar(x, y_up, width=0.72, color=[C_HAGF if v > sig_thr else "#CBD5E1" for v in y_up])
    ax.bar(x, -y_dn, width=0.72, color=[C_CFDNA if v > sig_thr else "#CBD5E1" for v in y_dn])
    ax.axhline(0, color=C_INK, lw=0.95)
    ax.axhline(sig_thr, color=C_CORAL, lw=0.9, ls="--")
    ax.axhline(-sig_thr, color=C_CORAL, lw=0.9, ls="--")

    for ci in [7, 16, 18, 6]:
        if y_up[ci] > 6:
            ax.text(ci, y_up[ci] + 1.4, chrs[ci], ha="center", va="bottom", fontsize=7.9, fontweight="bold", color=C_HAGF)
    for ci, dx in [(12, 0.0), (19, 0.55), (14, 0.0), (5, 0.0)]:
        if y_dn[ci] > 8:
            ax.text(ci + dx, -y_dn[ci] - 1.5, chrs[ci], ha="center", va="top", fontsize=7.9, fontweight="bold", color=C_CFDNA)

    ax.set_xticks(x[::2])
    ax.set_xticklabels([c.replace("chr", "") for c in chrs[::2]], fontsize=8.0)
    ax.set_ylim(-32, 50)
    ax.set_yticks([-20, -10, 0, 10, 20, 30, 40])
    ax.set_yticklabels(["20", "10", "0", "10", "20", "30", "40"])
    ax.set_xlabel("Human Chromosome (chr1 – chrX)")
    ax.set_ylabel("−log₁₀(BH-FDR q-value)")
    ax.legend(handles=[
        mpatches.Patch(color=C_HAGF, label="MCED Detection (↑)"),
        mpatches.Patch(color=C_CFDNA, label="TOO-8 Localization (↓)"),
    ], loc="upper right", fontsize=8.0)

    # Panel e: Fragment-Length Sparse Gate Spectrum (SPOT_det FLEN)
    ax = fig.add_subplot(gs[1, 1])
    style_ax(ax)
    panel_title(ax, "e", "ctDNA Fragment-Length Gate Spectrum", C_CFDNA)
    flen = top_bio[(top_bio["task"] == "SPOT_det") & (top_bio["modality"] == "FLEN")].copy()
    if len(flen) > 0:
        flen["bp"] = flen["feature"].str.extract(r"(\d+)").astype(int)
        flen = flen.sort_values("bp")
        ax.axvspan(100, 150, color="#FEE2E2", alpha=0.45, label="Short ctDNA (<150 bp)")
        ax.axvspan(160, 178, color="#DBEAFE", alpha=0.50, label="Mononucleosome (~167 bp)")
        ax.axvline(167, color=C_HAGF, lw=1.1, ls="--")
        ax.plot(flen["bp"], flen["mean_sparse_gate"], "-o", color=C_CFDNA, lw=1.65, ms=3.8, zorder=5)
        ax.fill_between(flen["bp"], flen["mean_sparse_gate"] - flen["sd_sparse_gate"],
                        flen["mean_sparse_gate"] + flen["sd_sparse_gate"], color=C_CFDNA, alpha=0.22)
        ax.axhline(float(flen["modality_mean_gate"].iloc[0]), color=C_MUTED, lw=0.95, ls=":", label="Modality Mean Gate")
        ax.text(124, flen["mean_sparse_gate"].max() + 0.002, "Tumor-enriched\nshort fragments", ha="center", fontsize=7.8, fontweight="bold", color=C_CORAL)
        ax.text(172, flen["mean_sparse_gate"].min() + 0.004, "167 bp\npeak", ha="left", fontsize=7.8, fontweight="bold", color=C_HAGF)
        ax.set_xlabel("cfDNA Fragment Length (bp)")
        ax.set_ylabel("5-Repeat Mean Sparse Gate Weight")
        ax.legend(loc="lower right", fontsize=7.6)

        stab_t = stab.groupby("task")["spearman_mean"].mean()
        rho_min, rho_max = stab_t.min(), stab_t.max()
        ax.text(0.97, 0.94, f"5-Repeat Gate Stability\nρ = {rho_min:.3f}–{rho_max:.3f} (11/11)",
                transform=ax.transAxes, ha="right", va="top", fontsize=7.8, fontweight="bold", color=C_HAGF,
                bbox=dict(boxstyle="round,pad=0.28", facecolor=C_HAGF_LT, edgecolor=C_HAGF, lw=0.8))

    # Panel f: Real Patient-Level Clinical Case Studies (Dual Diagnostic Cards)
    ax = fig.add_subplot(gs[1, 2])
    panel_title(ax, "f", "Real Sealed-Test Patient Cases", C_CORAL)
    ax.axis("off")
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 10)

    src_tk = "HRA_det" if ("HRA_det" in cases and cases["HRA_det"].get("synergy_rescue")) else "SPOT_det"
    cobj = cases.get(src_tk, {})
    mods_c = cobj.get("modalities", [])
    c1 = cobj.get("synergy_rescue")
    c2 = cobj.get("conflict_triage")

    def _draw_case_card(y_bot, y_top, case_d, title_txt, border_col, bg_col, badge_txt):
        rect = mpatches.FancyBboxPatch((0.05, y_bot), 9.9, y_top - y_bot, boxstyle="round,pad=0.12",
                                       facecolor=bg_col, edgecolor=border_col, lw=1.3)
        ax.add_patch(rect)
        ax.text(0.28, y_top - 0.45, title_txt, fontsize=8.4, fontweight="bold", color=border_col, va="top")
        ax.text(9.72, y_top - 0.45, badge_txt, fontsize=7.6, fontweight="bold", color="white", ha="right", va="top",
                bbox=dict(boxstyle="round,pad=0.22", facecolor=border_col, edgecolor="none"))
        if not case_d:
            ax.text(5.0, (y_bot + y_top) / 2, "Case pending", ha="center", va="center", fontsize=8.5)
            return
        items = [(m, float(case_d.get(f"P_{m}", 0.0)), float(case_d.get(f"W_{m}", 0.0))) for m in mods_c]
        items.append(("ASBF Fused", float(case_d["P_fused"]), 1.0))
        n_it = len(items)
        bar_h = (y_top - y_bot - 1.45) / max(n_it, 1)
        for idx_i, (nm, pv, wv) in enumerate(items):
            yy = y_top - 1.32 - idx_i * bar_h
            is_f = (nm == "ASBF Fused")
            ax.text(0.30, yy, nm.replace("Methylation", "Methy"), fontsize=7.8, fontweight="bold" if is_f else "600", color=C_HAGF if is_f else C_INK, va="center")
            x0, max_w = 2.60, 4.75
            ax.add_patch(mpatches.Rectangle((x0, yy - bar_h * 0.30), max_w, bar_h * 0.60, facecolor="#E2E8F0", edgecolor="none"))
            bcol = border_col if is_f else ("#64748B" if pv < 0.5 else "#0E7490")
            ax.add_patch(mpatches.Rectangle((x0, yy - bar_h * 0.30), max_w * np.clip(pv, 0, 1), bar_h * 0.60, facecolor=bcol, edgecolor="none", alpha=0.92))
            ax.plot([x0 + max_w * 0.5, x0 + max_w * 0.5], [yy - bar_h * 0.36, yy + bar_h * 0.36], color=C_INK, lw=0.75, ls=":")
            extra = f" (w={wv*100:.0f}%)" if not is_f else ""
            ax.text(x0 + max_w + 0.14, yy, f"{pv*100:.0f}%{extra}", fontsize=7.6, fontweight="bold" if is_f else "normal", color=bcol, va="center")

    if c1:
        st1 = c1.get("stage", c1.get("Stage", "I"))
        t1_lbl = f"Case 1: {c1['ID']} (Stg {st1})"
        b1_lbl = f"Rescue · P{c1['u_tot_percentile']:.0f}"
        _draw_case_card(5.20, 9.90, c1, t1_lbl, C_CFDNA, "#F2FBF8", b1_lbl)
    if c2:
        st2 = c2.get("stage", c2.get("Stage", "II"))
        t2_lbl = f"Case 2: {c2['ID']} (Stg {st2})"
        b2_lbl = f"Flagged · P{c2['u_tot_percentile']:.0f}"
        _draw_case_card(0.10, 4.80, c2, t2_lbl, C_CORAL, "#FFF5F6", b2_lbl)

    save_fig(fig, "Fig6_Routing_Synergy_and_Clinical")


# ==============================================================================
# SUPPLEMENTARY FIGS S1–S4 (Redesigned for Variety & Clarity)
# ==============================================================================
def make_supp_figs():
    t5a = pd.read_csv(TAB_DIR / "table5a_lomo_binary.csv")
    t5b = pd.read_csv(TAB_DIR / "table5b_lomo_multiclass.csv")
    t5c = pd.read_csv(TAB_DIR / "table5c_frozen_occlusion_all.csv")
    t7 = pd.read_csv(TAB_DIR / "table7_hyperparameter_sensitivity.csv")
    pcm = pd.read_csv(INT_DIR / "per_class_metrics_route1.csv")
    mg = pd.read_csv(INT_DIR / "modality_gate_summary_route1.csv")

    # ---- Fig S1: Cross-Cohort LOMO Diverging Bubble-Matrix ----
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.6, 4.3), gridspec_kw={"width_ratios": [1.18, 0.88], "wspace": 0.24})

    def _lomo_matrix(ax, tasks, mods_list, letter, title, accent):
        style_ax(ax, grid_axis=None)
        panel_title(ax, letter, title, accent)
        mat = np.full((len(tasks), len(mods_list)), np.nan)
        for i, tk in enumerate(tasks):
            sub = t5a[t5a["task"] == tk] if tk in ("HRA_det", "SPOT_det", "ROSMAP") else t5b[t5b["task"] == tk]
            ck = "ind_auc" if tk in ("HRA_det", "SPOT_det", "ROSMAP") else ("ind_top1" if sub["ind_top1"].notna().any() else "cv_top1")
            full_v = float(sub[sub["model"] == "All_Mods"][ck].iloc[0])
            for j, m in enumerate(mods_list):
                hit = sub[sub["model"].str.contains(f"drop_{m}$|Drop_{m}$|-{m}$", case=False, regex=True, na=False)]
                if len(hit) > 0:
                    mat[i, j] = (float(hit[ck].iloc[0]) - full_v) * 100.0
        for i in range(len(tasks)):
            for j in range(len(mods_list)):
                v = mat[i, j]
                if np.isnan(v):
                    ax.scatter(j, i, s=22, color="#E2E8F0", marker="x")
                    continue
                col = C_CORAL if v < -0.5 else (C_CFDNA if v > 0.5 else C_CLASS)
                sz = 125 + 75 * min(abs(v), 14.0)
                ax.scatter(j, i, s=sz, color=col, alpha=0.84, edgecolors="white", lw=0.85, zorder=5)
                ax.text(j, i, f"{v:+.1f}%", ha="center", va="center", fontsize=8.1,
                        fontweight="bold", color="white" if abs(v) > 2.2 else C_INK, zorder=6)
        ax.set_xticks(np.arange(len(mods_list)))
        ax.set_xticklabels([f"−{m.replace('Methylation', 'Methy')}" for m in mods_list], rotation=28, ha="right", fontsize=8.8, fontweight="bold")
        ax.set_yticks(np.arange(len(tasks)))
        ax.set_yticklabels([SHORT_TASK[t] for t in tasks], fontsize=9.0)
        ax.set_xlim(-0.55, len(mods_list) - 0.45)
        ax.set_ylim(-0.55, len(tasks) - 0.45)
        ax.invert_yaxis()
        ax.set_xlabel("Omitted Modality (Leave-One-Modality-Out Δ Primary %)")

    _lomo_matrix(ax1, ["HRA_det", "HRA_too8", "HRA_too7", "SPOT_det", "SPOT_too6", "SPOT_too5"],
                 ["EDM", "MOTIF", "CNV", "CNA", "Methylation", "GWMD", "TMD", "FSR", "FLEN", "GWFP"],
                 "a", "cfDNA Liquid Biopsy LOMO Impact Matrix", C_HAGF)
    _lomo_matrix(ax2, ["ROSMAP", "ML_BRCA", "ML_OV", "ML_GBM", "ML_PanCancer"],
                 ["mRNA", "Methy", "miRNA", "CNV"],
                 "b", "Public Multi-Omics LOMO Impact Matrix", C_DEEP)
    save_fig(fig, "FigS1_LOMO_Matrix_All_Cohorts", supp=True)

    # ---- Fig S2: Confusion Matrices + Polar Circular Barplot for 32-Class ML-PanCancer ----
    fig = plt.figure(figsize=(13.0, 4.5))
    gs = gridspec.GridSpec(1, 3, figure=fig, width_ratios=[1.05, 0.90, 1.15], wspace=0.29)

    for idx_cm, (tk, pth, names, letter, title, accent) in enumerate([
        ("HRA_too8", WS / "results_if/main/HRA_too8/full/independent_ensemble_predictions.csv",
         ["Healthy", "BRCA", "COREAD", "ESCA", "STAD", "LIHC", "NSCLC", "PACA"], "a", "HRA003209 TOO-8 Confusion (n=383)", C_HAGF),
        ("SPOT_too5", WS / "results_public/SPOT_too5/main/full/independent_ensemble_predictions.csv",
         ["Breast", "CRC", "Gastric", "Liver", "Lung"], "b", "SPOT-MAS TOO-5 Confusion (n=239)", C_CFDNA),
    ]):
        ax = fig.add_subplot(gs[0, idx_cm])
        panel_title(ax, letter, title, accent)
        dfp = pd.read_csv(pth)
        y_t = dfp["Label"].to_numpy(dtype=int)
        pcols = [c for c in dfp.columns if c.startswith("Prob_")]
        y_p = dfp[pcols].to_numpy().argmax(axis=1)
        K = len(names)
        cm = np.zeros((K, K), dtype=float)
        for yt, yp in zip(y_t, y_p):
            cm[yt, yp] += 1
        cm_pct = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1) * 100.0
        cmap_cm = LinearSegmentedColormap.from_list("cm_b", ["#FFFFFF", "#DBEAFE", "#60A5FA", "#1D4ED8"])
        ax.imshow(cm_pct, cmap=cmap_cm, vmin=0, vmax=100)
        for r in range(K):
            for c in range(K):
                v = cm_pct[r, c]
                if v >= 1.0:
                    ax.text(c, r, f"{v:.0f}", ha="center", va="center", fontsize=8.8,
                            fontweight="bold" if r == c else "normal", color="white" if v > 52 else C_INK)
        ax.set_xticks(np.arange(K)); ax.set_xticklabels(names, rotation=32, ha="right", fontsize=8.5)
        ax.set_yticks(np.arange(K)); ax.set_yticklabels(names, fontsize=8.5)
        ax.set_xlabel("Predicted (%)"); ax.set_ylabel("True Class")

    ax = fig.add_subplot(gs[0, 2], polar=True)
    panel_title(ax, "c", "ML-PanCan32 F1 Radial (N=8,314)", C_DEEP, y_pad=26)
    pan = pcm[pcm["task"] == "ML_PanCancer"].sort_values("f1", ascending=False).reset_index(drop=True)
    N_c = len(pan)
    theta = np.linspace(0, 2 * np.pi, N_c, endpoint=False)
    radii = pan["f1"].to_numpy() * 100.0
    width = 2 * np.pi / N_c * 0.80
    colors_p = [C_HAGF if v >= 98 else (C_DEEP if v >= 95 else (C_CFDNA if v >= 90 else C_CORAL)) for v in radii]
    ax.bar(theta, radii, width=width, bottom=35, color=colors_p, alpha=0.88, edgecolor="white", lw=0.6)
    for th, rad, cid in zip(theta, radii, pan["class_name"]):
        rot = np.degrees(th)
        ha = "left" if (th < np.pi / 2 or th > 3 * np.pi / 2) else "right"
        rot_adj = rot if ha == "left" else rot + 180
        ax.text(th, rad + 42, f"C{cid} ({rad:.0f}%)", rotation=rot_adj, rotation_mode="anchor",
                ha=ha, va="center", fontsize=6.9, color=C_INK)
    ax.set_ylim(0, 158)
    ax.set_xticks([]); ax.set_yticks([])
    ax.spines["polar"].set_visible(False)
    ax.text(0, 0, f"Macro-F1\n{pan['f1'].mean()*100:.1f}%\n32 Classes", ha="center", va="center", fontsize=9.2, fontweight="bold", color=C_HAGF)
    save_fig(fig, "FigS2_Confusion_and_PerClass", supp=True)

    # ---- Fig S3: Detailed Occlusion Patterns with Shaded Gain Corridor ----
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.8, 4.4), gridspec_kw={"wspace": 0.19})
    for ax, tk, letter, title, accent in [
        (ax1, "SPOT_det", "a", "SPOT-MAS MCED Frozen Occlusion (21 Missing Patterns)", C_HAGF),
        (ax2, "SPOT_too5", "b", "SPOT-MAS TOO-5 Frozen Occlusion (21 Missing Patterns)", C_STACK),
    ]:
        style_ax(ax)
        panel_title(ax, letter, title, accent)
        sub = t5c[t5c["task"] == tk].copy()
        pats = list(sub["pattern"].unique())
        x = np.arange(len(pats))
        ymap = {}
        for mode, lbl, col, mk in [
            ("HAGF_evidential_completion", "Evidential-LLR+T (Ours)", C_HAGF, "o"),
            ("Mask_only_calibrated", "Mask-Only+T (Calibrated)", C_CFDNA, "s"),
            ("Mask_only_raw", "Raw Mask-Only", C_CORAL, "^"),
        ]:
            sm = sub[sub["model"] == mode].set_index("pattern")
            ys = np.array([float(sm.loc[p, "log_loss"]) if p in sm.index else np.nan for p in pats])
            ymap[mode] = ys
            ax.plot(x, ys, f"-{mk}", color=col, lw=2.0 if mode == "HAGF_evidential_completion" else 1.45, ms=4.3, label=lbl)
        if "HAGF_evidential_completion" in ymap and "Mask_only_raw" in ymap:
            ax.fill_between(x, ymap["HAGF_evidential_completion"], ymap["Mask_only_raw"], color=C_HAGF, alpha=0.10, label="NLL Rescue vs Raw Mask")
        ax.set_xticks(x)
        ax.set_xticklabels([p.replace("All_6", "All 6").replace("Drop_", "−").replace("drop_", "−").replace("_", "+") for p in pats], rotation=48, ha="right", fontsize=7.8)
        ax.set_ylabel("Independent Log-Loss (lower = better)")
        ax.legend(loc="upper left", fontsize=8.1)
    save_fig(fig, "FigS3_Occlusion_Detailed_Patterns", supp=True)

    # ---- Fig S4: Grouped Hyperparameter Sensitivity Curves + Deletion Fidelity + Multi-Omics Gates ----
    fig = plt.figure(figsize=(13.0, 4.5))
    gs = gridspec.GridSpec(1, 3, figure=fig, width_ratios=[1.12, 1.0, 1.0], wspace=0.30)

    ax = fig.add_subplot(gs[0, 0])
    style_ax(ax)
    panel_title(ax, "a", "Hyperparameter Stability (span=0.0017)", C_HAGF)
    s_hra = t7[t7["task"] == "HRA_det"].copy()
    groups = [
        ("Submodels K", ["K_1", "K_2", "K_4", "K_8"], C_HAGF, "o"),
        ("Width d", ["d_32", "d_48", "d_64", "d_96"], C_CFDNA, "s"),
        ("Experts N_E", ["NE_2", "NE_4", "NE_6"], C_DEEP, "^"),
        ("Mod-Drop p", ["mdrop_0.0", "mdrop_0.15", "mdrop_0.25", "mdrop_0.4"], C_STACK, "d"),
    ]
    s_map = s_hra.set_index("model")["ind_auc"].to_dict()
    for gi, (glbl, keys, col, mk) in enumerate(groups):
        xs = np.linspace(0, 1, len(keys))
        ys = [float(s_map[k]) for k in keys if k in s_map]
        if len(ys) == len(keys):
            ax.plot(xs, ys, f"-{mk}", color=col, lw=2.1, ms=6.0, label=glbl)
    ax.axhspan(0.975, 0.9785, color=C_HAGF_LT, alpha=0.45, label="0.0035 Tolerance Band")
    ax.set_ylim(0.968, 0.982)
    ax.set_xticks([0, 0.33, 0.67, 1.0])
    ax.set_xticklabels(["Low", "Mid-Low", "Locked", "High"], fontsize=8.8)
    ax.set_xlabel("Hyperparameter Sweep Level")
    ax.set_ylabel("Sealed Independent AUROC")
    ax.legend(loc="lower left", fontsize=8.1, ncol=2, columnspacing=0.8)

    ax = fig.add_subplot(gs[0, 1])
    style_ax(ax)
    panel_title(ax, "b", "Deletion Fidelity (HRA TOO-8)", C_CFDNA)
    del_df = pd.read_csv(INT_DIR / "deletion_fidelity_HRA_too8.csv")
    for mth, col, ls in [("SparseGate", C_CORAL, "-o"), ("IntegratedGradients", C_HAGF, "-s"), ("Random", "#94A3B8", "--^")]:
        g = del_df[del_df["strategy"] == mth].sort_values("deletion_fraction")
        if len(g) == 0:
            continue
        ax.plot(g["deletion_fraction"] * 100, g["metric_mean"] * 100, ls, color=col, lw=2.1, ms=5.0, label=mth)
        if "metric_sd" in g.columns and g["metric_sd"].notna().any():
            ax.fill_between(g["deletion_fraction"] * 100, (g["metric_mean"] - g["metric_sd"]) * 100,
                            (g["metric_mean"] + g["metric_sd"]) * 100, color=col, alpha=0.15)
    ax.set_xlabel("Top-Ranked Features Masked (%)")
    ax.set_ylabel("Independent Top-1 Accuracy (%)")
    ax.legend(loc="lower left", fontsize=8.4)

    ax = fig.add_subplot(gs[0, 2])
    style_ax(ax, grid_axis="x")
    panel_title(ax, "c", "Multi-Omics Adaptive Gate Weights", C_DEEP)
    mo_tasks = ["ROSMAP", "ML_BRCA", "ML_OV", "ML_GBM", "ML_PanCancer"]
    mo_mods = [("mRNA", C_HAGF), ("Methy", C_DEEP), ("miRNA", C_STACK), ("CNV", C_CFDNA)]
    y_m = np.arange(len(mo_tasks))
    lefts = np.zeros(len(mo_tasks))
    for mn, col in mo_mods:
        ws = []
        for tk in mo_tasks:
            sub = mg[(mg["task"] == tk) & (mg["modality"] == mn)]
            ws.append(float(sub["mean_gate"].iloc[0]) * 100.0 if len(sub) > 0 else 0.0)
        ws = np.array(ws)
        ax.barh(y_m, ws, left=lefts, height=0.64, color=col, edgecolor="white", lw=0.85, label=mn)
        for i, w in enumerate(ws):
            if w >= 8.5:
                ax.text(lefts[i] + w / 2, i, f"{w:.0f}%", ha="center", va="center", fontsize=8.4, fontweight="bold", color="white")
        lefts += ws
    ax.set_yticks(y_m)
    ax.set_yticklabels([SHORT_TASK[t] for t in mo_tasks], fontsize=8.8)
    ax.set_xlim(0, 100)
    ax.set_xlabel("Normalized Adaptive Gate Weight (%)")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=4, fontsize=8.4, frameon=False, handletextpad=0.35, columnspacing=0.9)
    save_fig(fig, "FigS4_Sensitivity_and_Deletion", supp=True)


def main():
    setup_rc()
    make_fig2()
    make_fig3()
    make_fig4()
    make_fig5()
    make_fig6()
    make_supp_figs()
    print("\nALL UPGRADED FIGURES GENERATED SUCCESSFULLY!", flush=True)


if __name__ == "__main__":
    main()
