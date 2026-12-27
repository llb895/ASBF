# ASBF: Asynchronous Spectral-Width Bayes-LLR Fusion

Official PyTorch implementation and reproducible benchmark suite for:

> **ASBF: Asynchronous Spectral-Width Bayes Log-Likelihood-Ratio Fusion and Privileged Evidential Completion for Asymmetric-Dimension Biomedical Multimodal Learning**  
> **Libo Lu\*** (School of Artificial Intelligence, Wuhan University; `llb345732448@gmail.com`) and **Zixian Xu** (Kyoto University; `xu.zixian.q3@dc.tohoku.ac.jp`)  
> *Submitted to Information Fusion (Elsevier)*

<p align="center">
  <img src="assets/Fig1_ASBF_Architecture.png" width="96%" alt="ASBF Unified Architecture"/>
</p>

## Overview

Biomedical multimodal fusion frequently combines compact low-dimensional molecular views (66–446 features, e.g., cfDNA fragment-size ratios and miRNA profiles) with ultra-wide matrices (2,594–19,539 features, e.g., copy-number variations, transcriptomics, and genome-wide DNA methylation — spanning **1× to 80× dimensionality asymmetry**). Under standard joint-clock optimization, wide modalities overfit sample noise far earlier than compact branches converge.

**ASBF** (*Asynchronous Spectral-Width Bayes-LLR Fusion*) resolves this failure mode through three coupled pillars under a **single locked configuration** (`configs/asbf_if_final.json`):

1. **Pillar 1 — Asynchronous Spectral-Width Cross-Fitting (Proposition 1):** Dual-geometry sparse-evidence encoders ($K=4$ rank-1 parallel sub-models) trained asynchronously across 5 nested inner-CV folds with $\mu$P-inspired input scaling blending raw column width $D_m$ and finite-sample bias-corrected covariance participation ratio $R_m$ ($W_m = \max(64, D_m(R_m/D_m)^{1/2})$), producing strictly unbiased OOF MAP temperatures ($T_m$) and McFadden pseudo-$R^2$ reliabilities ($r_m$).
2. **Pillar 2 — Prior-Subtracted Bayes-LLR, Zero-Drift Diagonal Class-Evidence Residual, Three-Way JS Entropy Decomposition & Conflict-Gated Bilinear Synergy MoE (Propositions 2 & 3a):** Eliminates $(|\mathcal{S}|-1)\log\boldsymbol{\pi}$ prior over-counting and missing-modality intercept drift while capturing per-class assay affinity via a zero-initialized, bias-free diagonal class-evidence residual ($MC$ parameters), paired with an exact single-pass three-way JS entropy identity across 20 cross-fitted sub-models and conflict-modulated pairwise bilinear Top-2 MoE arbitration.
3. **Pillar 3 — Symmetrically Calibrated Heteroscedastic Privileged Evidential-LLR Completion (Proposition 3b):** Trained under mixed Drop-1/Drop-2 privileged distillation with strict masked-value isolation, inverse-variance discounting $(1+\beta_{\mathrm{imp}}\sigma_m^2)^{-1}$, and OOF missing-count temperature calibration — guaranteeing zero complete-modality distortion and a safe Mask-Only limit as $\sigma_m^2 \to \infty$.

## Key Benchmark Results (7 Audited Cohorts, 4 Sources, 12,758 Unique Patients, 11 Tasks)

| Benchmark | Regime & Split | Metric | **ASBF** | Rank | Key Comparison |
| :--- | :--- | :--- | :---: | :---: | :--- |
| `HRA_det` | cfDNA Sealed ($n=383$) | ROC-AUC | **0.9773** | **#1/17** | Beats all 16/16 comparators ($q_{\mathrm{BH}} \le 0.005$); ECE **0.0190** |
| `SPOT_det` | cfDNA Sealed ($n=713$) | ROC-AUC | **0.9736** | **#1/17** | Beats `SPOT-MAS` ($q=0.006$), `THEMIS`, `IFP`, & 7/7 deep SOTA; locked 98% thr: **98.9% spec / 77.0% sens** |
| `HRA_too8` | cfDNA Sealed ($n=383$) | Top-1 | **67.62%** | **#1/17** | Macro-F1 **54.2%**, Top-2 **83.55%** |
| `HRA_too7` | cfDNA Sealed ($n=238$) | Top-1 | **55.88%** | **#1/17** | Surpasses `SPOT-MAS` (55.04%); **6/6 cfDNA #1/17 sweep** |
| `SPOT_too5` | cfDNA Sealed ($n=239$) | Top-1 | **74.06%** | **#1/17** | Macro-F1 **72.7%**, OvR-AUC **0.926** |
| `SPOT_too6` | cfDNA Sealed ($n=713$) | Top-1 | **86.68%** | **#1/17** | **+7.02%** over `SPOT-MAS` (79.66%), ECE **0.0307** vs. 0.1710 |
| `ROSMAP` | Multi-Omics Sealed ($n=106$) | ROC-AUC | **0.9191** | **#1/12** | **+7.20%** over `MOGONET`; $1.0\times$ symmetric control |
| `ML_BRCA` | TCGA Multi-Omics (CV) | Top-1 | **84.50%** | — | ECE **0.0296** (+1.2% over `Late-Stack`) |
| `ML_OV` | TCGA Multi-Omics (CV) | Top-1 | **87.68%** | — | ECE **0.0385** (-44.6% ECE vs. unimodal `mRNA`) |
| `ML_GBM` | TCGA Multi-Omics (CV) | Top-1 | **82.79%** | — | Macro-F1 **84.0%**, beats 7/7 deep SOTA & `XGBoost` (80.3%) |
| `ML_PanCancer` | 32-Class TCGA ($N=8{,}314$) | Top-1 | **97.55%** | — | Macro-F1 **96.3%**, **#1 lowest ECE 0.0025** |

- **Cross-Benchmark Meta-Analysis (11 Universal Models × 11 Tasks):** **#1 task-equal rank (1.73)**, **#1 four-source equal-weight rank (1.50**, LOSO `[1.00, 1.67]` vs. runner-up `QMF` 3.81 and `CosCatNet` 3.82), **#1 lowest mean ECE (0.0437)**; Friedman $\chi^2 = 50.42, p = 2.24\times 10^{-7}$; paired two-sided Wilcoxon $p \le 0.042$ vs. all 10/10 comparators.
- **Missing-Modality Rescue (All 11 Tasks / 139 Frozen Patterns):** Under symmetric missing-count temperature calibration, `Evidential-LLR+T` beats `Mask-Only+T` in mean NLL on **11/11 tasks (100%)** and **113/139 (81.3%)** patterns (**133/139 = 95.7%** vs. raw `Mask-Only`), and recovers Top-1 accuracy on **8/8 multi-class tasks**.

## Repository Structure

```text
ASBF/
├── asbf/                      # Core PyTorch architecture, trainer, audited data loaders & comparators
│   ├── model.py               # Dual-geometry encoders, Bayes-LLR, diagonal residual, 3-way JS, MoE, Evidential completer
│   ├── trainer.py             # Leakage-free asynchronous nested cross-fitting, MAP calibration & missing-modality audit
│   ├── data.py                # Audited cfDNA loaders (HRA003209, SPOT-MAS)
│   ├── public_data.py         # Audited public multi-omics loaders (ROSMAP, MLOmics TCGA)
│   ├── preprocessing.py       # Zero-leakage fold-wise CleanModalityScaler + sample geometry
│   ├── faithful_baselines.py  # Source-paper-faithful cfDNA comparators (THEMIS, SPOT-MAS, Wang-Stack, IFP, EMMA, FrEIA)
│   ├── sota_baselines.py      # Deep multimodal SOTA (CosCatNet, Flex-MoE, QMF, TMC, MMDynamics, MOGONET, MLP-Concat)
│   ├── metrics.py             # ROC-AUC, DeLong, bootstrap CI, ECE, NLL, Top-k, Macro-F1
│   └── utils.py               # Seeding, class weighting, MAP temperature optimization
├── configs/
│   └── asbf_if_final.json     # Unified locked configuration used across all 11 benchmarks
├── scripts/                   # Benchmark runners, interpretability, controls, and figure generators
├── tests/
│   └── test_asbf.py           # Unit tests for masked isolation, zero-drift class evidence, and spectral scaling
├── results/tables/            # All 24 reproducible master & audit CSV tables
└── assets/                    # Publication architecture figure
```

## Installation & Quick Verification

```bash
git clone https://github.com/llb895/ASBF.git
cd ASBF
pip install -r requirements.txt

# Run unit tests (verifies zero-drift diagonal class evidence, strict masked isolation & spectral width scaling)
pytest -q tests/test_asbf.py
```

## Data Access

All seven benchmark cohorts are open-access public studies:
- **SPOT-MAS** (*eLife* 2023): [GS-ECD-Research/Multimodal_analysis_for_ECD](https://github.com/GS-ECD-Research/Multimodal_analysis_for_ECD)
- **ROSMAP** (*Nat. Commun.* 2021): [txWang/MOGONET](https://github.com/txWang/MOGONET)
- **MLOmics TCGA** (*Scientific Data* 2025): [AIBIC/MLOmics](https://huggingface.co/datasets/AIBIC/MLOmics)
- **HRA003209** (*Nat. Commun.* 2023): Controlled human-genomic access at NGDC GSA-Human (`HRA003209`), with derived non-identifiable feature matrices from Bie et al. (2023).

## Citation

If you find ASBF useful in your research, please cite:

```bibtex
@article{lu2026asbf,
  title   = {ASBF: Asynchronous Spectral-Width Bayes Log-Likelihood-Ratio Fusion and Privileged Evidential Completion for Asymmetric-Dimension Biomedical Multimodal Learning},
  author  = {Lu, Libo and Xu, Zixian},
  journal = {Information Fusion},
  year    = {2026},
  note    = {Submitted}
}
```

## Contact

- **Libo Lu** (Corresponding Author): `llb345732448@gmail.com`
- **Zixian Xu**: `xu.zixian.q3@dc.tohoku.ac.jp`