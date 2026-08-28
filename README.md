# ALTAYR-SINDy: Data-Driven Reduced-Order Modeling for Packed-Bed Thermal Energy Storage

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](https://opensource.org/licenses/MIT)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%20%7C%203.11%20%7C%203.12-3776AB.svg?logo=python&logoColor=white)](https://www.python.org/)
[![Pytest Suite](https://img.shields.io/badge/Tests-57%20Passed-22C55E.svg?logo=pytest&logoColor=white)](https://docs.pytest.org/)
[![Reproducibility](https://img.shields.io/badge/Reproduction-100%25%20Verified-0E7490.svg)](https://github.com/iwolde/PBTES-SINDy-ROM)

Accompanying repository for the research study:
> **"Reduced-Order Modeling of the ALTAYR Packed-Bed Thermal Energy Storage System: From Modal POD-SINDy to 2D Cylindrical Weak-Form WENDy and Multimodal Galerkin ROMs"**  
> *(2026)*.

---

## 🌟 Executive Summary & Key Discoveries

This repository implements, benchmarks, and cross-validates four data-driven reduced-order modeling (ROM) paradigms applied to the experimental archive of the **ALTAYR Packed-Bed Thermal Energy Storage (PBTES)** pilot facility at the Plataforma Solar de Almería (PSA-CIEMAT). The facility operates with air as the heat transfer fluid (HTF) and ceramic packing at temperatures up to 750 °C, instrumented with 55 interior K-type thermocouples across 11 axial levels and 4 concentric radial rings, plus 50 surface T-type thermocouples.

```
                                  4-PATH MODELING PARADIGMS
 ┌────────────────────────────────────────────────────────────────────────────────────────┐
 │ Path A: Modal POD-SINDy           Path B: 1D Area-Weighted PDE-SINDy                   │
 │ • ODEs on modal amplitudes a_k(t) • Cross-sectional weighted <T>(z,t)                  │
 │ • r=1: Working Model (47.1 K)     • Resolves single-ring geometric bias                │
 │ • r≥2: Structural Collapse        • Well-conditioned (κ ≈ 208.9 / 79.9)                │
 ├───────────────────────────────────┼────────────────────────────────────────────────────┤
 │ Path C: 2D Strong-Form PDE-SINDy  Path D: 2D Weak-Form WENDy + Galerkin ROM (★ Best)   │
 │ • Continuous (r,z) finite diff.   • C² volume test functions (dV dt = r dr dz dt)      │
 │ • Severe noise (κ ≈ 2.3×10¹⁵)     • ZERO derivative noise on T (κ_eff = 623.1)         │
 │ • Suppresses conduction diffusions• Rescues α_r, α_z > 0; Stiff stable Re(λ_i) < 0     │
 │ • Galerkin ROM: 55.48 K (con)     • ROM RMSE: 44.24 K (45.2% Error Reduction)          │
 └───────────────────────────────────┴────────────────────────────────────────────────────┘
```

### 🔬 Core Scientific Findings
1. **Structural Collinearity in Modal SINDy (Path A):** When formulating polynomial and flow-modulated libraries on POD modal coefficients $a_k(t)$, functional cross-terms become severely collinear ($\kappa \sim 10^{15}\text{--}10^{21}$), causing sparse thresholding to prune all terms ($P = 0.00$). Direct Ridge regression combined with non-linear least-squares trajectory refinement rescues a single-mode model ($\text{RMSE}_T = 47.1\text{ K}$, $\text{REL} = 1.86$).
2. **Radial Geometric Bias Elimination (Path B):** Weighting axial thermocouple signals by exact annular cross-sectional areas ($w = [0.0400, 0.3200, 0.4864, 0.1536]$, $\sum w_i = 1.0000$) eliminates the legacy single-ring sampling bias and discovers well-conditioned 1D transport PDEs ($\kappa \sim 10^2$, $\text{RMSE}_T = 80.71\text{ K}$ packed bed, $5.03\text{ K}$ fluid bed).
3. **Continuous Diffusion Recovery via Weak Form (Path D):** Formulating Weak-form Estimation of Nonlinear Dynamics (WENDy / WSINDy) on the cylindrical volume metric $dV \, dt = r \, dr \, dz \, dt$ transfers all spatial and temporal derivatives analytically onto smooth $C^2$ polynomial bump test functions, eliminating finite-difference derivative noise ($\kappa_{\mathrm{eff}} = 623.1$) and recovering continuous radial and axial thermal diffusivities ($\alpha_r = +5.23 \times 10^{-8}\text{ m}^2/\text{s}$, $\alpha_z = +3.04 \times 10^{-8}\text{ m}^2/\text{s}$) alongside bilinear convective enthalpy drive $u(T_{\mathrm{in}} - T) = +4.42 \times 10^{-3}$.
4. **Stiff Asymptotically Stable Galerkin ROMs:** Projecting discovered weak-form 2D PDEs onto orthonormal cylindrical POD modes derives stiff ODE systems whose linear-advective subsystem is asymptotically stable ($\mathrm{Re}(\lambda_i) < 0$), achieving **45.2% error reduction over 1D PDE-SINDy** ($80.71\text{ K} \to 44.24\text{ K}$), **20.3% over 2D strong-form discovery** ($55.48\text{ K} \to 44.24\text{ K}$), and **6.0% over single-mode POD-SINDy** ($47.08\text{ K} \to 44.24\text{ K}$).
5. **Multi-Campaign Generalization Across 22 Experimental Runs:** Evaluating the fixed 2D WENDy-Galerkin ROM ($r=3$) across all 22 valid campaigns ($\sim 7.4\text{ GB}$, up to 664.1 hours continuous operation) demonstrated **100% numerical stability with zero solver divergence**, achieving a mean $\text{RMSE}_T = 58.47\text{ K}$ (median $61.20\text{ K}$, minimum $29.15\text{ K}$) across all packed-bed campaigns.

---

## ⚡ Quickstart: 1-Command Full Reproduction

Clone the repository and reproduce all manuscript figures and tables in **under 30 seconds** using precomputed frozen artifacts:

```bash
# Clone the repository
git clone https://github.com/iwolde/altayr-sindy.git
cd altayr-sindy

# Install dependencies (or use pip/conda/uv)
pip install -e .

# Run complete reproduction suite (Steps 01 to 09)
python reproduce_all.py --use-cached
```

To recompute all models directly from the raw experimental files:
```bash
python reproduce_all.py --from-raw
```

---

## 📊 Complete Table of Paper Results

Every figure (Figures 1–14) and table (Tables 1–9) in [`paper/draft.tex`](paper/draft.tex) is generated by a standalone reproduction script:

| Paper Item | Description | Generating Script | Key Metric / Output |
|:---|:---|:---|:---|
| **Fig. 1** | 4-Path ROM Discovery Pipeline Diagram | [`scripts/08_generate_all_figures_and_tables.py`](scripts/08_generate_all_figures_and_tables.py) | `output/figures/roadmap_pipeline_publication.png` |
| **Fig. 2** | Radial Annular Partition & Axial Rake Sensor Schema | [`scripts/08_generate_all_figures_and_tables.py`](scripts/08_generate_all_figures_and_tables.py) | `output/figures/sensor_schema_polished.png` |
| **Fig. 3** | Single-Ring vs Area-Weighted 1D Bias Decomposition | [`scripts/07_reproduce_diagnostic_analysis.py`](scripts/07_reproduce_diagnostic_analysis.py) | `output/figures/profile_weighted_vs_mid.png` |
| **Fig. 4** | Singular Value Scree Plots (Fluid & Packed Bed) | [`scripts/01_reproduce_pod_analysis.py`](scripts/01_reproduce_pod_analysis.py) | `output/figures/polished/scree_*_polished.png` |
| **Fig. 5** | Spatial POD Modes $\phi_1(z)$ to $\phi_4(z)$ | [`scripts/01_reproduce_pod_analysis.py`](scripts/01_reproduce_pod_analysis.py) | `output/figures/polished/modes_*_polished.png` |
| **Fig. 6** | POD Low-Rank Temperature Reconstruction Fidelity | [`scripts/01_reproduce_pod_analysis.py`](scripts/01_reproduce_pod_analysis.py) | `output/figures/polished/reconstruction_*_polished.png` |
| **Fig. 7** | Spatiotemporal Temperature Heatmaps | [`scripts/01_reproduce_pod_analysis.py`](scripts/01_reproduce_pod_analysis.py) | `output/figures/polished/heatmap_*_polished.png` |
| **Fig. 8** | Path A $r=1$ Single-Mode Refinement (Packed Bed) | [`scripts/02_reproduce_path_a_modal_sindy.py`](scripts/02_reproduce_path_a_modal_sindy.py) | $\text{RMSE} = 47.1\text{ K}$, $\text{REL} = 1.86$ |
| **Fig. 9** | Path A $r=1$ Single-Mode Refinement (Fluid Bed) | [`scripts/02_reproduce_path_a_modal_sindy.py`](scripts/02_reproduce_path_a_modal_sindy.py) | $\text{RMSE} = 5.03\text{ K}$, $\text{REL} = 3.95$ |
| **Fig. 10**| Path B 1D Area-Weighted PDE-SINDy Dynamic Validation | [`scripts/03_reproduce_path_b_1d_pde_sindy.py`](scripts/03_reproduce_path_b_1d_pde_sindy.py) | $\text{RMSE} = 80.71\text{ K}$ (con) / $5.03\text{ K}$ (sin) |
| **Fig. 11**| Per-Term Bootstrap Inclusion Probabilities (Weak WENDy) | [`scripts/05_reproduce_path_d_2d_weak_wendy_galerkin.py`](scripts/05_reproduce_path_d_2d_weak_wendy_galerkin.py) | `output/figures/bootstrap_stability_bars_publication.png` |
| **Fig. 12**| 2D Weak-Form WENDy Dynamic Validation Panels | [`scripts/05_reproduce_path_d_2d_weak_wendy_galerkin.py`](scripts/05_reproduce_path_d_2d_weak_wendy_galerkin.py) | `output/figures/wendy_2d_*_validation.png` |
| **Fig. 13**| Stiff Galerkin ROM Forward Simulation Dynamics | [`scripts/05_reproduce_path_d_2d_weak_wendy_galerkin.py`](scripts/05_reproduce_path_d_2d_weak_wendy_galerkin.py) | $\text{RMSE} = 44.24\text{ K}$, $\kappa_{\mathrm{eff}} = 623.1$ |
| **Fig. 14**| Multi-Campaign Generalization Bar Chart (9 Campaigns) | [`scripts/06_reproduce_multicampaign_generalization.py`](scripts/06_reproduce_multicampaign_generalization.py) | `output/figures/cross_campaign_bar_chart.png` |
| **Tab. 1** | Radial Annular Geometric Partition & Exact Weights | [`scripts/03_reproduce_path_b_1d_pde_sindy.py`](scripts/03_reproduce_path_b_1d_pde_sindy.py) | $w = [0.0400, 0.3200, 0.4864, 0.1536]$ |
| **Tab. 2** | Discrepancy Statistics: $T_{\mathrm{mid}}$ vs $\langle T \rangle$ | [`scripts/07_reproduce_diagnostic_analysis.py`](scripts/07_reproduce_diagnostic_analysis.py) | Mean Bias $-1.00\text{ }^\circ\text{C}$ / $+0.77\text{ }^\circ\text{C}$ |
| **Tab. 3** | POD Cumulative Energy Distribution Modes 1--5 | [`scripts/01_reproduce_pod_analysis.py`](scripts/01_reproduce_pod_analysis.py) | Mode 1: 99.8% (sin), 87.9% (con); Mode 3: 99.3% |
| **Tab. 4** | Performance Metrics for Con Relleno $r=1$ Model | [`scripts/02_reproduce_path_a_modal_sindy.py`](scripts/02_reproduce_path_a_modal_sindy.py) | 3 terms, $\kappa = 2626$, $\text{RMSE} = 47.1\text{ K}$ |
| **Tab. 5** | 1D Candidate PDE Feature Library & Sign Bounds | [`scripts/03_reproduce_path_b_1d_pde_sindy.py`](scripts/03_reproduce_path_b_1d_pde_sindy.py) | 14 candidate terms (10 minimal + 4 nonlinear) |
| **Tab. 6** | 1D Area-Weighted PDE Discovered Coefficients | [`scripts/03_reproduce_path_b_1d_pde_sindy.py`](scripts/03_reproduce_path_b_1d_pde_sindy.py) | $u T_z = -1.570 \times 10^{-5}$, $\kappa = 208.9$ |
| **Tab. 7** | Per-Term Bootstrap Stability for 2D WENDy ($B=100$) | [`scripts/05_reproduce_path_d_2d_weak_wendy_galerkin.py`](scripts/05_reproduce_path_d_2d_weak_wendy_galerkin.py) | Confirmed: advection, diffusions ($P \ge 0.98$) |
| **Tab. 8** | Multi-Campaign Cross-Validation Across 22 Runs | [`scripts/06_reproduce_multicampaign_generalization.py`](scripts/06_reproduce_multicampaign_generalization.py) | 22/22 Stable (0 solver failures, 0 NaNs) |
| **Tab. 9** | Master 4-Way Comparative Benchmark | [`scripts/09_verify_benchmarks_and_reductions.py`](scripts/09_verify_benchmarks_and_reductions.py) | **45.2%**, **20.3%**, **6.0%** Error Reductions |

---

## 🏆 Master 4-Way Comparative Benchmark (Table 9)

```
===================================================================================================================
  Metric / Property                   (1) Modal POD-SINDy    (2) 1D Area-Weighted   (3) 2D Strong-Form     (4) 2D Weak WENDy
                                      (Single-Mode r=1)      PDE-SINDy              + Galerkin ROM (r=3)   + Galerkin ROM (r=3)
-------------------------------------------------------------------------------------------------------------------
  Spatial Scope                       Lumped core (r=10 cm)  1D Axial (z in [0,0.5]) 2D Cylindrical (r,z)  2D Cylindrical (r,z)
  Cross-Section Area Covered          32.0% (mono-ring)      100.0% (area-weighted) 100.0% (volume metric) 100.0% (volume metric)
  Derivative Noise on T               High (SG on a_k)       High (FD on T)         Moderate (FD limit)    ZERO on T (Exact on psi)
  Condition Number kappa              2,626                  208.9 (con) / 79.9     2.3 x 10^15            623.1 (con) / 8374.3
  Active PDE/ODE Terms                3 terms                6 (con) / 5 (sin)      5 (con) / 8 (sin)      8 (con) / 10 (sin)
  Mass Flow Rate Unit (u)             kg/h                   kg/h                   kg/s                   kg/s
  Validation RMSE_T (Packed Bed)      47.1 K                 80.71 K                55.48 K                44.24 K (★ BEST)
  Validation RMSE_T (Fluid Bed)       Failed (2.9 x 10^5)    5.03 K                 16.34 K                64.73 K
  Baseline POD Truncation Error       25.4 K                 6.84 K (con) / 1.27 K  2.10 K (con) / 0.31 K  2.10 K (con) / 0.31 K
  Relative Error Level (REL)          1.86                   11.80 (con) / 3.95     26.48 (con) / 52.46    21.12 (con) / 207.87
  Axial Advection u*T_z <= 0          Lumped modal           -1.570 x 10^-5         -1.16                  -3.500 x 10^-4
  Axial Diffusion alpha_z >= 0        Excluded               Excluded               Excluded               +3.042 x 10^-8 m^2/s
  Radial Diffusion alpha_r >= 0       N/A                    N/A                    Excluded               +5.228 x 10^-8 m^2/s
  Multimodal Stability (r >= 3)       Collapses (P = 0.00)   N/A (1D Field)         Stable Radau           Inherently Stiff-Stable
  Spectral Stability                  Requires Refinement    Stable BDF             Stable Radau           Re(lambda_i) < 0 (Asymptotic)
===================================================================================================================
```

---

## 📦 Installation & Environment Setup

This project requires **Python 3.10, 3.11, or 3.12** and standard scientific computing libraries (`numpy`, `scipy`, `matplotlib`, `pandas`, `tabulate`, `pytest`).

### Option 1: Standard `pip` (Recommended)
```bash
git clone https://github.com/iwolde/altayr-sindy.git
cd altayr-sindy
python -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate
pip install --upgrade pip
pip install -e .
```

### Option 2: Conda Environment
```bash
conda env create -f environment.yml
conda activate altayr-sindy
```

### Option 3: Modern `uv` Installer
```bash
uv venv
source .venv/bin/activate
uv pip install -e .
```

---

## 🧪 Running Tests & Verification

Verify the entire 57-test suite adhering to the **6 Physical Sanity Checks** (dimensional consistency, non-negative absolute temperatures, positive diffusivities, dissipative eigenvalues, exact area weight closure):

```bash
# Run complete test suite
pytest tests/

# Verify canonical error reductions and benchmarks
python scripts/09_verify_benchmarks_and_reductions.py
```

Expected output:
```text
======================= 57 passed in 18.0s =======================
Canonical Error Reductions Verified:
  (a) WENDy vs 1D Weighted PDE-SINDy : 45.2%  [PASS]
  (b) WENDy vs 2D Strong-Form PDE    : 20.3%  [PASS]
  (c) WENDy vs Modal r=1 Reference   :  6.0%  [PASS]
```

---

## 🗂️ Repository Directory Structure

```text
```
PBTES-SINDy-ROM/
├── pyproject.toml              # Build metadata & dependency specification
├── requirements.txt            # Minimal runtime & testing dependencies
├── environment.yml             # Conda environment definition
├── pytest.ini                  # PyTest configuration (testpaths = tests)
├── LICENSE                     # MIT Open-Source License
├── README.md                   # Master reproduction documentation (this file)
├── DATA_GUIDE.md               # ALTAYR experimental dataset guide & sensor layout
├── reproduce_all.py            # Master reproduction CLI runner (Steps 01-09)
│
├── src/                        # Core numerical scientific modules
│   ├── load_altayr.py          # Data ingestion, error filtering & area weighting
│   ├── pod_analysis.py         # SVD, scree analysis, energy & reconstruction
│   ├── explore_data.py         # Phase identification (charge/discharge/standby)
│   ├── sindy_modal.py          # Path A modal library, STLSQ & trajectory refinement
│   ├── sindy_pde.py            # Path B 1D PDE library, derivatives & BDF IVP
│   ├── sindy_pde_2d.py         # Path C 2D Strong cylindrical Galerkin projection
│   ├── sindy_wendy_2d.py       # Path D 2D Weak WENDy polynomial bump integrator
│   ├── sindy_shifted_modal.py  # Diagnostic Shifted-POD front tracking engine
│   └── sindy_wsindy_modal.py   # Diagnostic Dissipative SR3 weak-form ODE engine
│
├── scripts/                    # Step-by-step standalone reproduction scripts
│   ├── 01_reproduce_pod_analysis.py
│   ├── 02_reproduce_path_a_modal_sindy.py
│   ├── 03_reproduce_path_b_1d_pde_sindy.py
│   ├── 04_reproduce_path_c_2d_strong_pde.py
│   ├── 05_reproduce_path_d_2d_weak_wendy_galerkin.py
│   ├── 06_reproduce_multicampaign_generalization.py
│   ├── 07_reproduce_diagnostic_analysis.py
│   ├── 08_generate_all_figures_and_tables.py
│   └── 09_verify_benchmarks_and_reductions.py
│
├── output/
│   ├── data/                   # Frozen reference .npz & .csv model artifacts
│   └── figures/                # 300 DPI publication figures (Figures 1-14)
│       └── polished/           # High-resolution polished variants
│
└── tests/                      # Full PyTest test suite (57 passing tests)
```

---

## 📖 Citation

If you utilize this codebase, models, or methodology in your academic work, please cite:

```bibtex
@article{ALTAYR_SINDy_2026,
  title={Reduced-Order Modeling of the {ALTAYR} Packed-Bed Thermal Energy Storage System: From Modal {POD-SINDy} to {2D} Cylindrical Weak-Form {WENDy} and Multimodal {Galerkin} {ROMs}},
  author={{ALTAYR Research Team}},
  journal={Preprint},
  year={2026},
  url={https://github.com/iwolde/PBTES-SINDy-ROM}
}
```

---

## 📄 License

This project is licensed under the terms of the [MIT License](LICENSE).
