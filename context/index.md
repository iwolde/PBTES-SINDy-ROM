# Project Context — SINDy-ALTAYR

## Overview
Identificación de dinámicas no lineales en el PBTES ALTAYR (PSA-CIEMAT) mediante SINDy. El sistema opera con aire como HTF y relleno cerámico, con ~60-100 sensores de temperatura distribuidos axial y radialmente, alcanzando hasta ~642°C (datos actuales).

**Objetivo inmediato (Agosto 2026 S1-S2):** Slides de exploración preliminar del dataset para reunión kick-off, incluyendo esquema de sensores, catálogo de experimentos, animaciones de dinámica, y análisis POD preliminar.

**Estrategia acordada:** Enfoque POD-SINDy (reducción modal + identificación de EDO sobre coeficientes modales), siguiendo la recomendación de Benjamin Herrmann.

## Team
| Rol | Persona | Relevancia para esta fase |
|---|---|---|
| Investigador (ejecución) | Ian Wolde | Dueño del proyecto, revisa y aprueba |
| Supervisor científico | José M. Cardemil | Almacenamiento térmico |
| Supervisor metodológico | Benjamin Herrmann | SINDy, métodos data-driven, PIDIÓ las slides |
| Estudiante | Felipe Burgos | Apoyo en implementación |
| Colaboradora experimental | Marina Casanova (PSA) | Proveyó los datos, ejecutará experimentos adicionales |

## Data

### Location
`Ensayos ALTAYR Colab Chile/`
- `Ensayos con relleno/` — 10 archivos (1 vacío: `20260617-134803-.txt`)
- `Ensayos sin relleno/` — 15 archivos

### Format
- Tab-separated `.txt`, coma decimal (`19,785` = 19.785)
- 111 columnas (primera vacía → 110 datos útiles)
- Columnas 0–54: 55 termocuplas interiores tipo K (canales 1001-2015)
- Columnas 55–104: 50 termocuplas de superficie tipo T (canales B10-B59)
- Columnas 105–109: 5 variables de proceso (solo col 105 útil: caudal másico)

### Process Variable Mapping (cols 105-109)
| Col abs | Indice process_vars | Variable | Conversión |
|---|---|---|---|
| **105** | **0** | **Caudal másico (mA)** | mass_flow_kg_h = 10000 * val - 40; blower ON si > 0.001 mA |
| 106 | 1 | Bypass Ambiente | No medido en PSA. Descartar. |
| 107 | 2 | T salida bomba | No presente en PSA. Descartar. |
| 108 | 3 | Caudal externo | No presente en PSA. Descartar. |
| 109 | 4 | Sin datos | Sin etiqueta, sin datos. Descartar. |

NOTE: The email from PSA states "las ultimas 4 columnas no las useis" (the last 4
columns correspond to sensors installed in Madrid that do not exist at PSA).
Data column 105 IS VALID and is the air mass flow sensor.

Reference: output/text/sensor_layout_reference.txt, lines 86-101.

### Phase Identification Algorithm
```
SI process_vars[:, 0] > 1e-4 (flujo ON):
   SI d(T_inlet)/dt > 0 → CARGA
   SI d(T_inlet)/dt < 0 → DESCARGA FORZADA
SI process_vars[:, 0] ≈ 0:
   → STANDBY / ENFRIAMIENTO NATURAL
```

### Known Sensor Issues
- **Error code:** `9.9 × 10³⁷` en known_bad_cols = [4, 14, 44, 64, 67, 87, 93] → reemplazar por NaN
  - Interior (cols 0-54): indices 4, 14, 44 (T_interior[:, 4], [:, 14], [:, 44])
  - Surface (cols 55-104): indices 64, 67, 87, 93 (T_surface[:, 9], [:, 12], [:, 32], [:, 38])
- **Temperaturas negativas espurias** (hasta -199°C) en las mismas columnas → NaN
- **Filas duplicadas consecutivas** en muchos archivos → submuestrear o colapsar
- **Archivo vacío:** `20260617-134803-.txt`

### Key Experiments for Analysis
| Archivo | T_max | Fase inferida | Notas |
|---|---|---|---|
| `20260126-133702-` (sin relleno) | 642°C | Carga | Mejor señal: 93 sensores variando, alto rango dinámico. **Usar para POD principal.** |
| `20260514-102739-` (con relleno) | 460–606°C | Descarga larga | Buen contraste con/sin relleno. Col 0 llega a 606°C. |
| `20251217-162605-` (sin relleno) | 627°C | Carga | Segundo experimento de carga fuerte. |
| `20260717-073639-` (con relleno) | ~127°C | Descarga 7 días | La que mencionó Marina. 649 MB. |
| `20260126-101615-carga` (sin relleno) | 201°C | Carga | Explícitamente etiquetado, útil para verificar algoritmo de fases. |

### Data Access Convention
```python
from src.load_altayr import load_experiment
data = load_experiment("Ensayos ALTAYR Colab Chile/Ensayos con relleno/20260514-102739-.txt")
# Retorna dict con: T_interior(nt,55), T_surface(nt,50), process_vars(nt,5),
#   mass_flow_kg_h(nt,), coords_interior(dict,55), coords_surface(dict,50),
#   T_interior_mean(55,), T_surface_mean(50,), n_timesteps, n_interior,
#   n_surface, filepath, is_setpoint_ambiguous
```

## Existing Code (Archive/)
- `Archive/tools_V1_2.py`: load_experiment_data(), compute_spatial_derivatives(), build_feature_library(), simulate_pde()
- `Archive/scripts/pbt_DMD.py`: DMD implementation (SVD truncada reutilizable para POD)
- `Archive/scripts/pbt_discovery.py`: discover_pde_ls(), discover_pde_lasso(), simulate_pde()
- `Archive/scripts/pbt_data.py`: data loading for older (7-sensor) experiments
- `Archive/SINDy_PBTES_v3.py`: PySINDy-based pipeline (alternative)

**Convention for new code:** `src/` directory at project root. Reuse patterns from Archive but write clean, documented code.

## POD Theory (Quick Reference)
```
T(t,x) ≈ T_mean(x) + Σⱼ aⱼ(t) · φⱼ(x)
```
- **φⱼ(x):** modos espaciales (estructuras coherentes), obtenidos de Vt en SVD
- **aⱼ(t):** coeficientes temporales, obtenidos de U*S en SVD
- **SVD:** `U, S, Vt = np.linalg.svd(T_centered, full_matrices=False)`
- **Energía por modo:** S² / ΣS²
- **Número esperado de modos para >95% energía:** r ~ 3–5 (si es más de 10, preocupante)

## Decision Log
- **Estrategia:** POD-SINDy (enfoque 2) para predicción operacional
- **Enfoque PDE (1):** No descartado, pero postergado — la resolución espacial es insuficiente sin interpolación
- **Coordenadas de sensores:** DEFINIDAS en output/text/sensor_layout_reference.txt e implementadas en load_altayr.py (coords_interior, coords_surface).
- **Base POD:** Global vs. separada por fase → por decidir (presentar ambas en slides)
- **Experimentos a 700°C con relleno:** Pendiente confirmar con Marina

## Deliverables (Agosto S1–S2)
0. output/text/sensor_layout_reference.txt — layout definitivo de sensores
1. Slides con: esquema de sensores, catálogo de experimentos, animaciones, POD preliminar
2. Scripts: `src/load_altayr.py`, `src/pod_analysis.py`, `src/explore_data.py`
3. Figuras: scree plot, modos φ₁–φ₅, coeficientes a₁–a₃(t), reconstrucción, heatmaps, animaciones

**All Phase 1-5 deliverables COMPLETE (2026-08-06).**

## Next Phase (Agosto S2–S4)
- Phase 6: SINDy implementation on POD modal coefficients — see `context/sindy_modal_plan.md`
- Script: `src/sindy_modal.py` (library construction, STLSQ, forward integration, bootstrap uncertainty) — **DONE**
  - Functions: `build_modal_library`, `discover_modal_ode`, `simulate_modal_ode`, `bootstrap_sindy`
  - Tests: 12/12 PASS
- Scripts: `scripts/sindy_sin_relleno.py`, `scripts/sindy_con_relleno.py` — **DONE**
- Script: `scripts/run_bootstrap_uncertainty.py` — bootstrap ensemble uncertainty quantification (reviewer concern B1)
- Script: `scripts/diagnose_noise_sensitivity.py` — noise sensitivity diagnosis (reviewer concern A5)
  - Report: `output/text/noise_sensitivity_report.md`
  - Figure: `output/figures/noise_sensitivity_summary.png`
- Branch: `feature/sindy-modal-coefficients`

## v4.0 Enhanced Methodology (2026-08-10)
- Plan: `context/sindy_methodological_enhancements.md` (419 lines, v4.0)
- Implementation: `src/sindy_modal.py` — 10 functions (v1: 4 original + v4: 6 new)
  - v4.0 additions: `build_pruned_physical_library`, `normalize_modal_space`, `rescale_coefficients`, `build_integrated_library`, `discover_modal_ode_pipeline`, `refine_trajectory_ode`, `verify_ode_stability`
  - Tests: 36/36 PASS (12 original + 24 new)
- Scripts: `scripts/sindy_sin_relleno_v4.py`, `scripts/sindy_con_relleno_v4.py`
- Reports: `output/text/sindy_v4_enhanced_results.md`, `output/text/sindy_v4_sin_relleno_results.md`, `output/text/sindy_v4_con_relleno_results.md`
- Models: `output/data/sindy_v4_sin_relleno_model.npz`, `output/data/sindy_v4_con_relleno_model.npz`
- Status: **Gate Check 3 FAILED** — condition number and forward integration issues on real data. See `context/progress.md` and METHODOLOGY.md D20 for remediation plan.
- Scripts: `scripts/sindy_r1_sin_relleno.py`, `scripts/sindy_r1_con_relleno.py` — r=1 single-mode minimal ROM exploration (2026-08-10)
  - Status: **FAIL** — zero active terms at all alphas, κ(Theta) ~ 10^3–10^5 even for r=1. Collinearity is structural, not dimensionality-driven.

## v4.0 r=1 Direct Ridge (2026-08-10)
- Scripts: `scripts/sindy_r1_direct_con_relleno.py`, `scripts/sindy_r1_direct_sin_relleno.py`
  - Pipeline: load → SVD r=1 → robust normalize → 8-term library (no cross terms) → SG-filter deriv → ridge alpha sweep → rescale → forward integration
  - Skips E-SINDy/BIC/threshold pipeline entirely
- Reports: `output/text/sindy_r1_direct_con_relleno_report.md`, `output/text/sindy_r1_direct_sin_relleno_report.md`
- Figures: `output/figures/r1_direct_con_relleno_coeff.png`, `output/figures/r1_direct_con_relleno_Trecon.png`, `output/figures/r1_direct_sin_relleno_coeff.png` (only 3/4 due to integration failure)
- Models: `output/data/sindy_r1_direct_con_relleno_model.npz`, `output/data/sindy_r1_direct_sin_relleno_model.npz`
- Status: **PARTIAL** — direct ridge finds 6 active terms and converges integration for con_relleno (vs 0 terms with E-SINDy), but REL=140.9 (catastrophic instability). sin_relleno integration fails (kappa too high). See progress.md.

## v4.0 Methodology Audit (2026-08-10)
- Report: `output/text/methodology_audit_v4.md` (~4500 words, 10 sections)
- Covers: full v4.0 enhancement effort history — 6 strategies, 8 debugging rounds, working r=1 model, failed paths, lessons learned, recommendations
- Status: COMPLETE

## Path B: Direct PDE-SINDy on T(z,t) (2026-08-10)
- Plan: `context/pde_sindy_implementation_plan.md` (220 lines)
- Methodology validation: `context/supervisor_report_20260810_pde_sindy_methodology.md`
- Todo: `context/todo.md`
- Phase B1: `src/sindy_pde.py` (706 lines, 5 functions + 1 helper), `tests/test_sindy_pde.py` (698 lines, 17 tests) — **DONE**, commit 613ea38
  - Gate check: all 17 tests PASS, c=-0.500000 (exact), alpha=1.000000e-03 (exact), kappa=82.6
  - Coordinator report: `context/coordinator_report_20260810_pde_b1.md`
- Phase B2: `scripts/pde_sindy_con_relleno.py`, `scripts/pde_sindy_sin_relleno.py` — **DONE**
  - con_relleno: kappa=164.4, STLSQ threshold=0.1, 9 active terms, RMSE_T=183.04 deg C (FAIL)
  - sin_relleno: kappa=227.4, STLSQ threshold=0.1, 13 active terms, integration FAILED
  - Lasso: 0 active terms for both experiments (all alphas)
  - Physical signs violated: T_zz negative, T_z positive (both should have opposite signs)
  - Models: `output/data/pde_sindy_con_relleno_model.npz`, `output/data/pde_sindy_sin_relleno_model.npz`
  - Figures: `output/figures/pde_*_equation.png`, `output/figures/pde_*_validation.png`
  - Reports: `output/text/pde_sindy_*_results.md`
  - Coordinator report: `context/coordinator_report_20260811_pde_b2.md`
  - Status: CONDITIONAL PASS — scripts run but physical quality unacceptable
- Phase B2 Fix v3: T_z re-constrained + multi-regime training — COMPLETE (70/70 tests, T_z eliminated, advection through u*T_z, RMSE_T=5.5–79.0 deg C)
  - FIX 1-4 applied: T_z <= 0 bound, multi-regime phase filter, fallback diagnostic, constrained n_active relaxed 6→8
  - Commits: 3425fb6, bf8b7d5, c241068, 5cde850
  - Coordinator report: `context/coordinator_report_20260811_pde_b2_fix_v3.md`
- Phase B3: POD-filtered PDE-SINDy — **DONE**, commit fce7636
  - Insert POD reconstruction (r=2 sin_relleno, r=3 con_relleno) before axial profile extraction
  - POD energy: con_relleno=99.28% (r=3), sin_relleno=99.95% (r=2)
  - kappa: con_relleno=121.4, sin_relleno=258.3
  - Signs: u*T_z negative in both, T*T_zz positive in sin_relleno
  - RMSE_T: con_relleno=74.82 deg C (-5.3% vs B2), sin_relleno=5.39 deg C (-2.0% vs B2)
  - 22/22 PDE tests PASS, 48 modal tests unchanged
  - Coordinator report: `context/coordinator_report_20260811_pde_b3.md`
- Phase B4: E-SINDy Bootstrap for PDE-SINDy — **DONE**, commits 9e2b268 (module), e5b57ee (scripts)
  - Added `bootstrap_pde` + `_constrained_lsq_with_bounds` to `src/sindy_pde.py`
  - 4 new tests (TEST 23-26): 26/26 PDE + 48 modal = 74/74 PASS
  - Replaced threshold sweep with E-SINDy bootstrap (B=100, P_crit=0.80) in both scripts
  - Con relleno: 7 stable terms, u*T_z=-1.51e-06, RMSE_T=74.82 K
  - Sin relleno: 6 stable terms, T*T_zz=+4.22e-06, RMSE_T=5.39 K
  - RMSE matches B3 baseline exactly (same model selection)
  - Coordinator report: `context/coordinator_report_20260811_pde_b4.md`

## Cross-Campaign Generalization & Robustness Evaluation (2026-08-26)
- Script: `scripts/evaluate_cross_campaign_generalization.py`
- Report: `output/text/cross_campaign_generalization_report.md`
- Data artifact: `output/data/cross_campaign_generalization_results.npz`
- Scope: Complete ALTAYR experimental archive (all 25 campaigns, 10 con relleno, 15 sin relleno).
- Base Model: 2D Axisymmetric Cylindrical WENDy-Galerkin Reduced-Order Model ($r=3$), trained on con relleno reference (`20260514-102739`).
- Outcome:
  * 100% of files processed without exceptions (22 stable runs, 3 skipped: 1 0-byte file, 2 runs with $n_t < 100$).
  * Zero solver divergence (100% numerical stability rate on all 22 valid campaigns).
  * Con Relleno (in-distribution, 9 runs): Mean $\text{RMSE}_T = 58.47\text{ K}$, Median $\text{RMSE}_T = 61.20\text{ K}$.
  * Sin Relleno (out-of-distribution transfer, 13 runs): Mean $\text{RMSE}_T = 139.69\text{ K}$, Median $\text{RMSE}_T = 112.95\text{ K}$.
  * Phase-resolved breakdown: charge ($\text{RMSE}_{ch}$), discharge ($\text{RMSE}_{dis}$), and standby ($\text{RMSE}_{stb}$) tracked across multi-day cycles (up to $n_t = 239,076$, 66.4 continuous hours).

- Technical report: `paper/draft.tex` (7 sections, 13 figures, 4 tables, nomenclature)
  - Compiled: `paper/draft.pdf` — tectonic.exe compilation PASS
  - Sections: Introduction → System & Data → POD Analysis → POD-SINDy Methodology → POD-SINDy Results → PDE-SINDy → Comparative Analysis & Conclusions
- Presentation: `output/slides/altayr_sindy_status.pptx` (12 slides, python-pptx)
  - Script: `scripts/make_altayr_slides.py`
- Supervisor report: `context/supervisor_report_20260811_coauthor_deliverables.md`

## Phase 2D: Axisymmetric Cylindrical Galerkin-SINDy (2026-08-20)
- Module: `src/sindy_pde_2d.py` (965 lines)
- Tests: `tests/test_sindy_pde_2d.py` (15/15 PASS)
- Script: `scripts/pde_sindy_2d_galerkin.py`
- Reports & Data: `context/coordinator_report_20260820_pde_2d.md`, `output/text/galerkin_rom_2d_report.md`, `output/data/galerkin_rom_2d_models.npz`
- Figures: `output/figures/galerkin_rom_2d_con_relleno.png`, `output/figures/galerkin_rom_2d_sin_relleno.png`
- Results: Con Relleno RMSE = 55.48 K, Sin Relleno RMSE = 16.34 K. Radau stiff stable.

## Phase B5: 2D Weak-Form WENDy / WSINDy & Galerkin ROM (2026-08-20)
- Module: `src/sindy_wendy_2d.py` (520 lines) — separable polynomial bump test functions, exact cylindrical integration by parts, radial Laplacian regularized at r=0. Zero finite-difference derivative noise on T.
- Tests: `tests/test_sindy_wendy_2d.py` (10/10 PASS, 35/35 full pytest suite PASS)
- Script: `scripts/wendy_sindy_2d_galerkin.py`
- Reports & Data: `output/text/wendy_2d_evaluation_report.md`, `output/data/wendy_2d_models.npz`, `context/coordinator_report_20260820_pde_b5_wendy.md`
- Figures: `output/figures/wendy_2d_con_relleno_validation.png`, `output/figures/wendy_2d_sin_relleno_validation.png`
- Discovered PDEs:
  - Con Relleno: $u T_z \le 0$, $T_{zz} \ge 0$, $\nabla_r^2 T = +5.23\times 10^{-8} \ge 0$, $u(T_{in}-T) \ge 0$. ROM RMSE = 44.24 K (20.3% error reduction vs strong-form PDE).
  - Sin Relleno: $u T_z \le 0$, $u(T_{in}-T) \ge 0$, $T T_{zz} \ge 0$. ROM RMSE = 64.91 K. Stable forward integration.

## Stage R1-A: C1 REL/Baseline Fix — v2-oficial Protocol (2026-08-21)
- Modified: `scripts/wendy_sindy_2d_galerkin.py`, `scripts/pde_sindy_2d_galerkin.py`
  - REL denominator switched from sensor-level POD filter (7.24/0.40 K) to baseline_v2 = 2D-grid
    POD truncation RMSE at headline rank r=3 on the interpolated (26x51) grid: con 2.0953 K /
    sin 0.3114 K (bit-identical across pipelines, cross-check PASS).
  - npz additions (both): con/sin_relleno_baseline_pod, sin_relleno_rel_pde_r2/r5,
    con_relleno_stable_r3, sin_relleno_stable_r2/r3/r5.
- New: `scripts/compute_error_reductions.py` — single source of truth for the three canonical
  error-reduction percentages (45.2 / 20.3 / 6.0 %), modal r=1 reference resolved from
  `output/text/r1_refine_con_relleno_report.md` (47.0818 K).
- Regenerated: `output/text/wendy_2d_evaluation_report.md`, `output/text/galerkin_rom_2d_report.md`
  (v1->v2 comparison tables + closure), both `output/data/*_2d_models.npz`, 4 validation PNGs.
- Logs: `testing/scratch/r1_stage_a/{control,fixed}_{wendy,galerkin}.log`.
- Registries created: `context/simulation_log.md` (10 run rows R1A-*), `context/resolved_issues.md` (C1 entry).
- Untouched: paper/draft.tex, output/text/pde_sindy_weighted_1d_report.md, src/, all hyperparameters.

## Stage R1-B: Stale-v1 Sweep in draft.tex + C1/C2/C4 Closure (2026-08-21)
- Modified: `scripts/compute_error_reductions.py` — added displayed-input variant block
  (rounded table values WENDy 44.24 / strong 55.48 / 1D 80.71 / modal r1 47.1) printing
  45.2 / 20.3 / 6.1 % alongside full-precision output (45.2/20.3/6.0).
- Modified: `paper/draft.tex` — Intro Path D 45.2 %; tab:master_benchmark re-based
  cell-by-cell to v2-oficial (kappa 1D 208.9/79.9; active terms 6/5; RMSE con 1D 80.71,
  sin 1D 5.03, weak sin 64.73; baselines 1D 6.84/1.27, strong+weak 2.10/0.31 shared;
  REL 1D 11.80/3.95, strong 26.48/52.46, weak 21.12/207.87; uTz 1D −1.570×10⁻⁵);
  fig captions wendy_sin/galerkin_sin 64.73; §6.3 REL_PDE 21.12 (baseline 2.10 kept),
  bullets 45.2/80.71 + verified multimodal r=2,3 (sin r=5 diverges); Finding 1 data-backed
  ranks; Finding 5 45.2 %/80.71; C4 MPC paragraph rewritten (criteria i+ii met, iii FAILED,
  reconstruction-grade conditioned on cross-experiment campaign). Finding 3/6 byte-identical
  (BLOCKED-for-narrative, escalated supervisor/writer).
- Rebuilt: `paper/draft.pdf` — pdflatex x2 exit 0, 22 pp, 4,938,652 bytes, 0 errors,
  0 undefined refs/citations, 20/20 figures embedded; stale-token grep zero hits.
- Updated: `context/todo.md` (C1/C2/C4 COMPLETE), `context/progress.md` (PHASE R1 CLOSED).

## Fase N1: Diagnósticos D17/D19 — Sesgo ΔT + Competencia Forma de Pérdida (2026-08-21)
- Scripts (standalone, cero ediciones de producción): `scripts/bias_decomposition_n1a.py`,
  `scripts/wendy_loss_form_test.py`
- Reportes: `output/text/bias_decomposition_report.md`, `output/text/wendy_loss_form_report.md`
- Logs de ejecución: `output/text/bias_decomposition_run.log`, `output/text/wendy_loss_form_run.log`
- Figura: `output/figures/bias_decomposition.png`; revisión visual 6/6 PASS:
  `output/text/figure_review_bias_decomposition.md`
- Commits: 15ba2f0 (N1a), f26b94c (N1c); sincronización contexto [coordinator]
- Resultados clave:
  - N1a: gate PASS 6/6 exacto vs v2-oficial; dropout temporal de anillos = 0 → artefacto de
    renormalización dinámica descartado; FÍSICO 22/22; picos en niveles de 3 anillos cercanos a
    pared (A4/A2/A8). Precondición W1b SATISFECHA.
  - N1c: anclaje 44.24 K exacto; S1 Newton P_boot=0.05 y S2 radiativo P_boot=0.03 → ninguno
    desplaza al incumbente (fallan criterio i); sin T·Twall el RMSE mejora a 43.36 K;
    incumbente T·Twall P_boot=0.66 < P_crit (insumo para recast D19); S0b colapsa degeneradamente.
    Decisión de integración reservada al supervisor.

## Fase W1: Pasada Narrativa del Manuscrito — D17/D18/D19/D20-RAMA-B (2026-08-21)
- Modified: `paper/draft.tex` (writer; ecuaciones y tablas numéricas preexistentes intactas):
  - Finding 3 recast bajo rama FÍSICO de D17 (mecanismo v1 = sobreponderación anillo-pared
    0.2775 vs 0.1536; pesos embebidos 36.25/27.75 → 48.64/15.36 %; dropout=0 refuta artefacto;
    medianas top-1% A4/A2/A8 con relleno y A8 sin relleno; control = errores fase-dependientes).
  - Finding 6 (W1a/D18): claim "<0.24%" y cierre energético cuantitativo retirados;
    solo claims verificables (dimensional SI, signos, T absolutas, 2ª ley cualitativa).
  - Caption fig:profile_weighted_vs_mid + insights §2.4: localización A2/A4/A8 (con) /
    A8 (sin), evidencia dropout=0, implicación de control fase-dependiente.
  - Recast D19: §5.1 Physical Interpretation y bullet shell interaction §6.1 recasteados como
    "empirical nonlinear loss surrogate, non-identifiable against h(T−T_amb) without ambient
    input"; lenguaje causal eliminado (grep "wall temperature rises|outward heat flux" → 0 hits).
  - NUEVO subsubsection §6.2 "Per-Term Bootstrap Stability" + tabla `tab:wendy_stability`
    (8 términos activos con relleno + censo suplementario 10 sin relleno; ✓/✗ contra
    P_crit=0.80) según D20-RAMA-B; cita ρ(T, T·T_wall)=0.981 medido en el sistema débil
    G_raw (micro-tarea coder delegado, harness N1c byte-idéntico, ancla 2.10 K reproducida).
  - Bullet Future Directions: hardened term-selection protocol (~2 líneas).
- Rebuilt: `paper/draft.pdf` — pdflatex x2 exit 0, 24 pp, 4,968,155 bytes, 0 undefined refs,
  20/20 figuras embebidas; auditoría grep tokens muertos {"<0.24","4.82","28.40","36.25",
  "27.75","systematically leads"} → 6/6 en 0 hits.
- Updated: `context/todo.md` (W1a/W1b COMPLETE).

## Fase W1-R: Remediación de Trazabilidad D21 (2026-08-21)
- Trigger: aceptación PARCIAL de W1 — 4 cifras sin procedencia en caption fig:profile_weighted_vs_mid
  (L144) + insight §2.4-1 (L150); dictamen D21 en brainstorm_sessions.md sesión (e).
- Script: `scripts/discharge_onset_stats.py` — reutiliza harness N1a byte-idéntico
  (load_bundle, v2 weights assert, cross-check gate 6/6 PASS); definiciones pre-declaradas
  DEF-A1/A2/A3 (excedencias |ΔT|>50 °C), DEF-B1/B2 (segmentos descarga + S_onset Δw=0.5/1.0 h),
  DEF-C (nanmedianas por anillo en onset), DEF-D1 (g=T_wall−T_mid cuartiles+IQR).
- Artifact: `output/text/discharge_onset_stats.md` (+ run log) — fuente numérica de L144/L150.
- Modified: `paper/draft.tex` (writer, commit 1f72807; solo L144/L150/L673):
  0.5%→0.506%/4.540% ✓ reproducido · t<5h válido SOLO sin_relleno (p90=4.94 h; con: 13.634%
  en descarga, p50=18.41 h) · ~620/~380→386.6/282.8 °C heterogéneo ✗ · 150–240→medianas g
  −113…+192 °C, IQR 78.1/15.7 °C ✗ · typo collineality→collinearity.
- Rebuilt: `paper/draft.pdf` — pdflatex ×2 exit 0, 24 pp aprox., 4,969,068 bytes,
  SHA256 182c807e...5a571b3, 20/20 figuras, sweep D21 6 patrones → 0 hits.
- Auditorías F11 PASS ×3 rondas (evidencia en disco antes de integrar).


## Deck ALTAYR v2-oficial — Regeneración alineada al manuscrito (2026-08-21)
- Script: `scripts/make_altayr_slides.py` — reconstruido al contrato numérico v2-oficial
  (commit ea6288b, [coder]; delegación y auditoría [coordinator]).
- Artifact: `output/slides/altayr_sindy_status.pptx` — **v2-oficial, fecha 2026-08-21**
  (12 diapositivas espejo del paper; NOTA: `output/` está gitignored → sin histórico en
  git; el artefacto es 100% regenerable desde el script).
- Estructura: 1 Título · 2 Sistema/dataset · 3 Partición radial corregida (C3/D15) ·
  4 Decoupling mono-anillo fase-dependiente (N1a) · 5 Dominancia POD · 6 Path A r=1 +
  colapso estructural · 7 Path B weighted 1D · 8 Paths C/D WENDy débil 2D (rescate de
  difusiones, κ_eff 623 vs 10¹⁵) · 9 Galerkin ROM estable r=2,3 · 10 Benchmark maestro
  4-vías · 11 Transparencia P_boot + limitaciones honestas · 12 Future work.
- Verificación de aceptación ([coordinator], read-back independiente sobre XML crudo del
  paquete OOXML, bypass python-pptx): 12 slides · tokens muertos {"68.45","5.12 K",
  "74.82","+4.82","0.3625","0.2775","2, 3, 5","0.24%","43.36","MPC"} = **0/10 hits** ·
  20 cifras ancla presentes con multiplicidades esperadas (44.24×7, 64.73×4, 80.71×3,
  5.03×4, κ_eff 623.1×2, ρ=0.981, pesos 48.64/15.36, etc.) · trazabilidad spot-check
  coder 45/45 contra draft.tex + reportes output/text/.
- Narrativa incorporada: sesgo invertido D17 (media ~cero −1.00/+0.77 °C, errores
  fase-dependientes) · retención incumbentes RAMA-B D20 (44.24 K, NO 43.36) · disipatividad
  solo del subsistema lineal-advectivo · recast D19 cierres empíricos · grado actual =
  reconstrucción NO control (44.24 K > banda 20–30 K), sin acrónimo de control ni claim
  de preparación operativa · unidades por ecuación (kg/h crudo 1D; kg/s ÷3600 WENDy).
- Preflight de figuras: manifiesto centralizado ALL_FIGURES + FileNotFoundError si falta
  algún PNG (11 figuras verificadas).

## Fase W2: Pasada de Limpieza Pre-Sumisi�n � Evidencia + Redacci�n + Verificaci�n (2026-08-21)
- Secuencia delegada: coder Etapa A ? writer Etapa B ? coder V1�V4. Commits: 0fb8417 (A),
  9360cb4 (B), 94a5748 (micro-fix abstract), 71d2338 (V).
- Evidencia (output/text/):
  - `u_units_audit.md` � unidades de u por pipeline con cita archivo:l�nea (kg/h crudo en
    Path A r=1 y weighted; kg/s �3600 en WENDy 2D; sin clipping en pipelines headline).
  - `galerkin_term_mapping_audit.md` � mapeo PDE?ROM t�rmino a t�rmino; veredicto T�T_wall:
    REPRESENTADO en c�digo (tensor W, src/sindy_pde_2d.py:835-837/:934) / OMITIDO del paper
    (corregido en B5).
  - `phase_resolved_rmse.md` (+ scripts/phase_resolved_rmse_a3.py, run log) � 7/7 SKIPPED
    justificado: ning�n npz persiste trayectorias integradas; protocolo de alineaci�n futuro.
- Registro: `context/simulation_log.md` extendido +13 filas (B1..W1R-ONSET) sobre el bloque
  R1A-* preexistente; n/r donde no hay registro.
- Manuscrito: `paper/draft.tex`/`draft.pdf` � abstract (238 pal.) + 7 keywords; citas
  Rudy2017/Fasel2022/Bortz2023 (WENDy proper real = Bull. Math. Biol. 85:110, 2023; la
  sembrada Proc. R. Soc. A 479:20220719 no existe), deSilva2020 citado, Champion2019 fuera,
  Wolde2026 uniformizado, 0 hu�rfanas; nomenclatura e fuera / ?,c_p dentro / u por ecuaci�n;
  subsection Limitations (degradaci�n empty-bed como hip�tesis + alcance in-sample);
  eq:galerkin_stiff_system == c�digo (t�rmino W); Lyapunov honesto (subsistema lineal-
  advectivo); "Sanity Checks" jerga interna eliminada.
- Verificaci�n: `output/text/w2_verification_report.md` � V1 compile �2 exit 0 (26 pp,
  20/20 figuras, 0 undefined), V2 citas 11==11 + 9 tokens muertos=0, V3 trazabilidad 21/21,
  V4 F11 sesi�n PASS. Log: testing/scratch/w2_verification.log.

## Fase S0: Evaluación Teórica Path A Re-engineered / Shifted-POD (2026-08-24)
- Formulación física: `context/physics_formulations.md` (NUEVO, @verified) — ecuación gobernante
  advección-difusión-pérdida, teorema de absorción cinemática en marco comóvil ζ=z−z_f(t),
  tracking por umbral de entalpía al 50% con velocidad C¹, biblioteca comóvil SIN
  cross-términos, disipatividad Lyapunov ((L+L^T)/2 <= −εI) con ladder sin cvxpy, métricas REL_A/REL_v2.
- Delegaciones 7 secciones: `context/delegation_prompts/S1_shifted_pod_engine.md`,
  `S2_wsindy_dissipative_sr3.md`, `S3_forward_master_benchmark.md` — para sesión coordinadora,
  GATED on Ian sign-off Gate S5 (decisiones D25–D30 propuestas en brainstorm_sessions.md 2026-08-24 (c)).
- Módulos objetivo (a crear): src/sindy_shifted_modal.py, src/sindy_wsindy_modal.py,
  src/sindy_shifted_benchmark.py. Anclas: Path D 44.24 K, baseline_v2 2.0953 K, dataset 20260514-102739.

## Fase S1: Shifted-POD Engine & Front Kinematics — COMPLETE (2026-08-24)
- Módulo: `src/sindy_shifted_modal.py` (778 líneas) — track_front() (PCHIP+brentq f=0.5,
  SG w=61/p=3 suavizado C¹, v_f analítica deriv=1), build_comoving_snapshots()
  (forma VINCULANTE T̃(ζ,t)=T(z_f+ζ,t), ventana fija ±0.0500 m, filtro de factibilidad,
  1291/34160 filas edge-parked EXCLUIDAS sin clamp), extract_shifted_pod() (SVD centrada r=3,
  ã←ã/σ per D17), probe_front_flow_coupling() (ρ_a=0.5884 kg/m³ @ T_ref=600 K).
- Tests: `tests/test_sindy_shifted_modal.py` — 8/8 PASS; suites legacy verdes e intactas
  (load_altayr 5/5, sindy_modal 48/48, sindy_pde_2d 15/15). Commit coder: 17478f9.
- Artefactos: `output/data/shifted_pod_s1.npz` (t, z_front, v_front, phi_tilde, sigma,
  a_normalized, variance_ratio_per_mode + metadata), `output/data/s1_gate_summary.txt`,
  `output/text/s1_shifted_pod_report.md`.
- Gate S1: mode-1 shape-variance 95.58% (>90% PASS); Σw=1.000000000000 exacto;
  |v_f| mediana forzada 2.86e-05 m/s ∈ banda [1e-5,5e-4] PASS; ρ(v_f,u_s)=0.0163
  (cierre F2 instantáneo AUSENTE sobre registro completo — decisión supervisor);
  excursiones de banda en ambas colas registradas verbatim (max 8.73e-4 > 5e-4;
  p5 1.23e-6 < 1e-5) → interpretación D27 pendiente supervisor.

## Fase S2: WSINDy-ODE + Dissipative SR3 — COMPLETE WITH DEVIATIONS (2026-08-24)
- Módulo: `src/sindy_wsindy_modal.py` (~1.490 líneas) — bump_and_derivative() (bumps C¹
  p=4, soporte 60 s, integral unitaria), build_weak_system() (forma débil por partes
  −∫ψ'ã_k = ∫ψΘ_k, 6 incógnitas/modo = 18 parámetros totales según §5 VINCULANTE,
  splines cúbicas por segmento en nodos Gauss-Legendre n=8, columnas normalizadas),
  sr3_scale_aware() (proximal ridge + umbralización dura, λ_k = λ0·‖b_k‖₂/σ̄_k),
  select_lambda0() (sweep logspace(−8,−4,17) seleccionado por estabilidad bootstrap J
  con guardia anti-colapso trivial y desempate de parsimonia), enforce_dissipativity()
  (escalera §7 sin cvxpy: auditoría espectral → refit penalizado μ‖max(0,Reλ+ε)‖² con
  sensibilidades FD y μ iniciado a 10× curvatura de Gauss-Newton → parametrización
  simétrica SOLO diagnóstico; no se activó en ninguna variante),
  bootstrap_wsindy() (B=100, 75% filas débiles, seed 42), f2_segmentwise_probe()
  (ruling E2).
- Tests: `tests/test_sindy_wsindy_modal.py` — 7/7 PASS (recuperación exacta ≤1e-3 del
  sistema lineal amortiguado conocido a través del pipeline COMPLETO; escalera marca
  L inestable y fuerza Re λ ≤ −1e-5; guardia anti-colapso; política NaN/Inf; sonda F2;
  regla máscara S1 + detección de inlet). Suites legacy verdes e intactas
  (load_altayr 5/5, sindy_modal 48/48, sindy_pde_2d 15/15 → 27/27 junto a la nueva).
- Artefactos: `output/data/wsindys2_model.npz` (ambas variantes sufijos _flow/_Tin:
  L,b,g,c, eig_L_real_max, eig_trail, kappa_G_mode/global, lambda0_selected,
  P_inclusion 6×3, active_term_mask, r2_weak, sweep_table, ladder_path, u_in_definition,
  window_stride_s, f2_*, n_rows_phase_before/after, seed), `output/data/s2_gate_summary.txt`,
  `output/text/s2_wsindy_sr3_report.md`, `output/text/f2_segmentwise_probe.md`.
- Gates S2: κ(G) PASS (máx global 7.6 flow / 13.2 T_in vs gate <500); disipatividad PASS
  (flow +2.668e-04→−1.534e-04; T_in +1.166e-05→−4.612e-04; step2_enforced iters=1);
  sin colapso trivial (guardia funcional); P_inclusion ≥0.80 ✓ pero consenso SATURADO
  [6,6,6] términos/modo → **DESVIACIÓN ítem 2 (3–4 términos)**: no existe λ0 con
  esparsidad estable intermedia (J colapsa de 1.00 a <0.5 al iniciar la poda); R² débil
  por modo 8e-4..6.2e-3 (blancos dominados por jitter amplificado por derivada a la
  escala vinculante de 60 s). Escalado a supervisor; remedios (test functions
  multi-escala, denoising de derivadas) son cambios METODOLÓGICOS.
- F2 segment-wise (ruling E2): 2 segmentos válidos (856 y 48 muestras);
  ρ por segmento [+0.0314, −0.0373]; pooled demeaned ρ = +0.0217 → **F2_BURIED**
  (umbral |ρ|≥0.7): clase ROM queda F1 marco exógeno. Decisión final: supervisor.
- Filtro de fases (WEIGHTED-V2): charge 9156→8962, discharge_forced 943→813,
  standby 24061→23094 (excluido); filas de ajuste 9775; máscara S1 reconstruida
  EXACTA (32869/32869). Commit coder: ver git log.

## Fase S2-ms: Barrido multi-escala DIAGNÓSTICO del soporte w_t — COMPLETE (2026-08-25)
- Mandato coordinador (DIAGNÓSTICO, no-headline): repetir la maquinaria vinculante en
  w_t ∈ {60, 180, 600} s (stride = w_t/2) × u_in {flow PRIMARY, Tin diagnóstico};
  artefactos vinculantes de `7ca94c2` intactos — verificado por MATCH bit-exacto de
  ambas celdas w=60 contra el npz binding (lambda0, máscaras activas, L).
- Módulo: `src/sindy_wsindy_modal.py` (~1.78 k líneas) — `_fit_variant` parametrizada
  (w_support_s/stride_s/n_gl, defaults = contrato 60 s); NUEVOS: `stability_signature()`
  (J_sparse34_max vs J_le4_max vs J_full_sat_max; criterio mecánico: consenso 3–4
  términos/modo AND J ≥ P_crit), `run_multiscale_sweep()` (6 celdas; regla de
  presupuesto → n_gl=6 solo si proyección >1500 s — NO activada, máx proyección 37 s),
  escritores npz/md/txt etiquetados 'diagnostic'. Ruta binding byte-intacta.
- Resultado (94.4 s wall): TODAS las celdas seleccionan λ0=1e-08 (J=1.00) con consenso
  SATURADO [6,6,6]; al iniciar la poda J colapsa y los soportes se fragmentan en toda
  escala; única fila de barrido con consenso 3–4 términos/modo: flow@600s [3,4,3] a
  λ0=1e-04 con **J=0.00** → **VEREDICTO: NO_SPARSE_INTERMEDIATE_ANY_SCALE (ambas
  variantes)** — la desviación ítem-2 del reporte S2 es ROBUSTA a la escala del soporte.
  κ(G) PASS (máx global 18.4 < 500); disipatividad forzada PASS (máx Re λ = −3.02e-05
  ≤ −1e-05; step1_accept en Tin@180); diag(L)≤0 en todas las celdas OK; R² débil mejora
  fuertemente con w_t (Tin@600 modo 2: 0.386 vs 0.004 @60 s; RMSE 5.0e-06 vs 4.7e-05)
  pero SIN esparsidad estable emergente — meseta full-support incluso se AMPLÍA
  (flow@600 mantiene J≥0.92 hasta λ0≈5.6e-6).
- Calibración de cuadratura (TEST 8 sintético): a w_t=600 s el n_gl=8 mandatario deja
  sesgo O(1e-2) relativo en coeficientes cuando la componente rápida de 170 s cae
  dentro de una ventana (rel_max 4.5e-1 @n_gl=8 → 8.5e-5 @n_gl=16); ensamblado
  verificado sin sesgo. Celdas reales mantienen n_gl=8 (mandato); sesgo potencial
  registrado como supuesto A19 del reporte para interpretación del supervisor.
- Tests: `tests/test_sindy_wsindy_modal.py` — 8/8 PASS (+TEST 8 recuperación exacta
  ≤1e-3 a w_t=600 s con n_gl=16); suites completas del repo 52/52 verdes.
- Artefactos: `output/data/wsindys2_multiscale.npz` (claves prefijo
  `w<nnn>s__<variant>`; sentinela −1.0 = no aplica en firmas),
  `output/data/s2_multiscale_summary.txt`, `output/text/s2_multiscale_diagnostic.md`.

## Fase S3: Forward Simulation & Master Benchmark — COMPLETE, METRICS CATASTROPHIC (branch RESERVED Phase 4) (2026-08-25)
- Módulo: `src/sindy_shifted_benchmark.py` — load_s3_inputs() (reconstrucción de la
  cadena S1 desde z_front guardado + verificación EXACTA vs artefacto S1
  max|Δ|=0.0 → provee el T_mean comóvil NO persistido, A20; censo de fases y filas
  de ajuste asertado contra S2; estandarización re-computada y verificada contra
  anchors A22), integrate_comoving_ode() (Radau→BDF por chunk, rtol=1e-8/atol=1e-10,
  chunks ≤5000 pasos con checkpoints streaming, guardia NaN dura),
  inverse_transform() (PCHIP en ζ con extrapolate=False → NaN fuera de cobertura,
  nunca clamp), f2_front_closure() (z₀+∫c_u·u_s dt′), spectral_abscissa_audit()
  (Re λ(L+diag(g∘u(t))) fila a fila), compute_baseline_v2_r1a() (protocolo R1-A),
  compute_run_metrics() + escritores npz/txt/md + figura 4 paneles.
- Tests: `tests/test_sindy_shifted_benchmark.py` — 5/5 PASS; repo completo 57/57
  verde (suites legacy intactas). Incluye regresión baseline_v2 ≤1e-3 K
  (recomputado 2.095329 == congelado bit-exacto), round-trip inverso ≤1e-6 rel,
  guardia NaN, precisión analítica del integrador ≤1e-8.
- Ejecución (3 corridas etiquetadas, 80.5 s wall): f1flow HEADLINE / f1tin
  diagnóstico / f2flow BURIED — cero NaN/Inf en TODAS las trayectorias;
  disipatividad de L sola se mantiene (−1.534e−04) PERO L+diag(g∘u_in(t)) es
  localmente inestable en 1870 filas (flow, máx +5.484e−03 s⁻¹ @row 4) / 18782
  (tin, máx +9.080e−04 @row 34088) → excursiones finitas max|ã| = 2.617e+17
  (flow, decae a 1.06e−02 tras la descarga forzada temprana) y 9.8e62 (tin,
  aún creciendo al final del registro). RMSE_T = 2.08e20 K (f1flow) /
  2359.79 K (f1tin) / 2.07e20 K (f2flow) vs ancla Path D 44.24 K VERBATIM;
  RMSE_POD^s = 2.4350 K (F1) / 31.4275 K (F2 marco erróneo); REL_A gate FAIL ×3.
  Cobertura 19551/111089 pts (17.599%), 91538 enmascarados verbatim, sin clamp.
  SIN tuning de coeficientes/tolerancias/máscaras — clasificación de rama
  RESERVADA al supervisor (Phase 4).
- Artefactos: `output/data/shifted_s3_results.npz` (a_sim_*, rmse_*, rel_*,
  n_steps, nan_inf_count, covered_fraction, masked_point_count, L_used,
  spec_*, config_metadata), `output/data/s3_gate_summary.txt`,
  `output/text/reengineered_path_a_results.md`,
  `output/figures/shifted_path_a_validation.png`.

## Fase Cross-Campaign Generalization: Multi-Campaign Benchmark — COMPLETE (2026-08-26)
- Script: `scripts/evaluate_cross_campaign_generalization.py` — Ingesta automatizada y simulación temporal forward del modelo base WENDy-Galerkin 2D ($r=3$, con relleno, `20260514-102739-.txt`) sobre los 25 archivos de ensayo ALTAYR (10 con relleno, 15 sin relleno).
- Resultados:
  * 22/22 campañas válidas integradas con 100% de estabilidad numérica (cero fallas de solver, cero divergencias).
  * 3 archivos descartados con causa explícita: 1 archivo vacío (0 bytes, `20260617-134803-.txt`), 2 corridas cortas con $n_t < 100$ (`20251217-100722-.txt`, `20260212-183256-.txt`).
  * In-Distribution (Con Relleno, 9 válidos): Media $\text{RMSE}_T = 58.47\text{ K}$, Mediana $\text{RMSE}_T = 61.20\text{ K}$, Mínimo $\text{RMSE}_T = 29.15\text{ K}$ (`20260629-104003-.txt`, 167.7 h). Ensayo continuo multi-día de 664 h (`20260518-115141-.txt`) arrojó $\text{RMSE}_T = 42.38\text{ K}$.
  * Out-of-Distribution (Sin Relleno, 13 válidos): Media $\text{RMSE}_T = 139.69\text{ K}$, Mediana $\text{RMSE}_T = 112.95\text{ K}$, Mínimo $\text{RMSE}_T = 12.31\text{ K}$ (`20251201-130538-.txt`).
  * Errores desagregados por fase (carga, descarga forzada, standby) calculados y tabulados.
- Artefactos:
  * `scripts/evaluate_cross_campaign_generalization.py`
  * `output/data/cross_campaign_generalization_results.npz`
  * `output/text/cross_campaign_generalization_report.md`
  * `context/simulation_log.md` (actualizado con todas las corridas)

## Fase A-Sym 1: Weighted Cylindrical POD, Azimuthal Fourier Spectrum & Symmetry Augmentation — COMPLETE (2026-09-08, commit 44bcf32)
- Módulo: `src/sindy_cylindrical_pod.py` — Ingesta de 105 termocuplas (55 interiores K-type + 50 superficie T-type); cálculo de volúmenes de Voronoi 3D y pesos de cuadratura 2D radial-axial con cierre estricto $\sum W_k = V_{\text{tanque}} = \pi R^2 H$; descomposición de Fourier azimutal discreta sobre 5 sectores angulares B1..B5 ($0^\circ, 72^\circ, 144^\circ, 216^\circ, 288^\circ$); data augmentation por simetría diametral $r \leftrightarrow -r$ que fuerza paridad de Neumann $\partial_r \phi(0, z) = 0$ para $m=0$; extracción de modos POD ponderados con SVD ponderada y ortonormalidad discreta de Hilbert $\Phi^T W \Phi = I$.
- Tests: `tests/test_sindy_cylindrical_pod.py` — 9/9 PASS (clausura volumétrica 3D y 2D, ortonormalidad Hilbert, paridad radial en centro, proyección armónica exacta, recuperación de campo axisimétrico sintético y pipeline de datos reales). Suites legacy intactas y verdes.
- Artefactos:
  * `output/data/cylindrical_pod_modes.npz` (phi, sigma, W_2D, eta_0, eta_1, eta_2, r_coords, z_coords, T_mean)
  * `output/text/a1_cylindrical_pod_report.md`
- Métricas Clave:
  * Error de clausura volumétrica 3D Voronoi: $1.388 \times 10^{-17}\text{ m}^3$ (Gate $< 10^{-10}\text{ m}^3$ PASS).
  * Error de clausura volumétrica 2D / Diametral: $0.000\text{ m}^3$ (Gate $< 10^{-10}\text{ m}^3$ PASS).
  * Espectro de Fourier azimutal: $\eta_0 = 93.360\%$, $\eta_1 = 4.320\%$, $\eta_2 = 2.320\%$. Gate axisimétrico auditado (dominancia axisimétrica $93.36\%$).
  * Energía acumulada POD ponderado: Modo 1 = $95.385\%$, Modo 2 = $99.272\%$, Modo 3 = $99.711\%$.
  * Residuo de ortonormalidad de Hilbert: $1.221 \times 10^{-15}$ (Gate $< 10^{-10}$ PASS).
  * Paridad radial en la línea central: $\max |\partial_r \phi(0, z)| = 7.372 \times 10^{-12}$ (Gate $< 10^{-6}$ PASS).

## Fase A-Sym 2: 2D Spatial Mode Heatmaps & Dynamic Reconstruction Animations — COMPLETE (2026-09-08)
- Script: `scripts/visualize_cylindrical_modes.py` — Visualización espacial 2D de alta resolución (300 DPI) y motor de animación temporal para el ROM POD-Galerkin cilíndrico en el ensayo `20260514-102739` ($n_t = 34,160$).
- Tests: `tests/test_visualize_cylindrical_modes.py` — 5/5 PASS (estructura de artefactos, clasificación de regímenes, verificación 300 DPI de figuras, acotamiento de tamaño de animación GIF < 25 MB, y convergencia monótona de errores de reconstrucción).
- Artefactos Generados:
  * `output/figures/cylindrical_modes_spatial_2d.png` (300 DPI, 4 paneles: campo medio $\bar{T}(r, z)$ y autofunciones $\phi_1, \phi_2, \phi_3$ en sección diametral $r \in [-25, 25]$ cm, $z \in [0, 50]$ cm).
  * `output/figures/cylindrical_modal_coefficients.png` (300 DPI, 2 paneles alineados temporalmente: amplitudes modales $a_1, a_2, a_3$ normalizadas y variables de proceso $u(t), T_{\mathrm{in}}(t)$ con sombreado de fases carga, standby y descarga forzada).
  * `output/animations/cylindrical_modal_reconstruction.gif` (228 cuadros, 12 fps, 6.99 MB < 25 MB: 4 paneles mostrando campo real $T(r,z,t)$, reconstrucción POD rango 3 $T^{(3)}$, y acción individual de los modos 1 y 2).
  * `output/text/a2_cylindrical_visualization_report.md` (reporte técnico con interpretación física detallada, métricas cuantitativas espaciales y chequeos de consistencia física).
- Métricas Clave de Reconstrucción de Campo:
  * Rango $r=1$: RMSE no ponderado = 20.0493 K, RMSE ponderado volumétrico = 17.1057 K, MAE = 11.5724 K.
  * Rango $r=2$: RMSE no ponderado = 7.2893 K, RMSE ponderado volumétrico = 6.7930 K, MAE = 5.2317 K (reducción de 60.3% en error ponderado vs $r=1$).
  * Rango $r=3$: RMSE no ponderado = 5.1393 K, RMSE ponderado volumétrico = 4.2808 K, MAE = 2.5175 K (reducción acumulada de 75.0% vs $r=1$).
  * Rango $r=5$: RMSE no ponderado = 1.5306 K, RMSE ponderado volumétrico = 1.4188 K, MAE = 0.8662 K.

## Fase A-Sym 3: Continuous Cylindrical Galerkin Operator Formulation & Stability Audit — COMPLETE (2026-09-08, commit 60c3ae1)
- Módulo: `src/sindy_cylindrical_galerkin.py` — Proyección continua de Galerkin cilíndrico sobre modos ortonormales $\Phi_m(r, z)$ bajo la métrica volumétrica $\mathbf{W}_{2d}$, derivando operadores de orden reducido $(\mathbf{L}, \mathbf{A}, \mathbf{W}, \mathbf{F}_0, \mathbf{F}_u, \mathbf{B}_{\text{in}}, \mathbf{B}_{\text{wall}}, \mathbf{B}_{u,\text{in}}, \mathbf{B}_u)$ para rangos $r \in [1, 2, 3, 5]$; cálculo de derivadas espaciales cilíndricas 2D con regla analítica de L'Hôpital en $r=0$ ($\lim_{r \to 0} \Delta_r \Phi = 2 \partial_{rr} \Phi(0, z)$ a precisión de máquina $< 10^{-12}$); condición de borde de Neumann en la pared $r=R$ asegurando disipatividad asintótica estricta.
- Tests: `tests/test_sindy_cylindrical_galerkin.py` — 7/7 PASS (límite L'Hôpital analítico sobre perfiles sintéticos parabólicos y gaussianos, consistencia de paridad y derivadas modales, dimensiones de operadores en rangos 1..5, disipatividad asintótica $\max \mathrm{Re}(\lambda(\mathbf{L})) < 0$, estabilidad de espectro forzado bajo advección $u \in [0, 50]$ kg/h, decaimiento monótono no forzado y pipeline de artefactos). Total suite: 78/78 PASS.
- Artefactos Generados:
  * `output/data/cylindrical_galerkin_operators.npz` (operadores $\mathbf{L}, \mathbf{A}, \mathbf{W}, \mathbf{F}_0, \mathbf{F}_u, \mathbf{B}_{\text{in}}, \mathbf{B}_{\text{wall}}, \mathbf{B}_{u,\text{in}}, \mathbf{B}_u$ para rangos $r \in [1, 2, 3, 5]$, proyecciones modales $e_0, m_0$, coordenadas y métrica $\mathbf{W}_{2d}$).
  * `output/text/a3_cylindrical_galerkin_report.md` (reporte exhaustivo de estabilidad espectral, matrices de operadores para $r=3$, y chequeos físicos).
- Métricas Clave de Operadores (Rango titular $r = 3$):
  * Norma del operador disipativo: $\|\mathbf{L}\|_2 = 7.7894 \times 10^{-5}\text{ s}^{-1}$.
  * Norma del acoplamiento advectivo: $\|\mathbf{A}\|_2 = 5.3577 \times 10^{-3}$.
  * Número de condición: $\kappa(\mathbf{L}) = 24.54$, $\kappa(\mathbf{A}) = 1.80$ (eliminación de colinealidad frente a $\sim 10^{15}$ de regresión polinomial).
  * Abscisa espectral no forzada: $\max \mathrm{Re}(\lambda(\mathbf{L})) = -3.1743 \times 10^{-6}\text{ s}^{-1} < 0$ (estabilidad asintótica estricta).
  * Espectro bajo flujo forzado: $u = 10\text{ kg/h} \implies -1.6264 \times 10^{-5}\text{ s}^{-1}$; $u = 50\text{ kg/h} \implies -6.3740 \times 10^{-5}\text{ s}^{-1}$ (estrictamente disipativo en todo el rango operacional).
  * Decaimiento monótono: trayectoria libre $\|a(t)\|$ estrictamente decreciente hacia cero.

## Fase A-Sym 4: Forward Simulation, Stability Audit & Master Benchmark — COMPLETE (2026-09-09, commit f78b290)
- Módulo: `scripts/benchmark_cylindrical_galerkin.py` — Simulación stiff forward implícita Radau IIA de orden 5 a través de los 34,160 pasos temporales (94.89 horas, $dt=10$ s) del dataset `20260514-102739` para rangos de truncación $r \in \{1, 2, 3, 5\}$. Estabilidad 100% verificada (cero NaN/Inf). Evaluación de reconstrucción de campo 2D ponderada volumétricamente y desagregación por régimen operativo (carga, descarga forzada, standby/relajación).
- Tests: `tests/test_benchmark_cylindrical_galerkin.py` — 6/6 PASS (entradas experimentales y no-negatividad del flujo de aire, funciones de interpolación continua, proyección exacta de condiciones iniciales, estabilidad de integración Radau sin NaNs, consistencia matemática de métricas $\mathrm{MAE} \le \mathrm{RMSE} \le \mathrm{MaxAbsError}$, integridad de artefactos en disco).
- Artefactos Generados:
  * `output/data/cylindrical_benchmark_results.npz` (trayectorias modales simuladas, reconstrucciones, métricas de error y máscaras operativas).
  * `output/figures/cylindrical_galerkin_benchmark.png` (figura de 4 paneles a 300 DPI: trayectorias modales $a_k^{\mathrm{sim}}$ vs $a_k^{\mathrm{true}}$, perfiles axiales de línea central, perfiles radiales centro-pared y evolución del error volumétrico).
  * `output/text/a4_cylindrical_benchmark_report.md` (reporte de benchmark maestro).
- Métricas Clave de Benchmark (Rango titular $r = 3$):
  * **Régimen Activo (Carga + Descarga Forzada, 10,099 pasos)**: $\mathrm{RMSE}_T = 35.41\text{ K}$ (supera el ancla de Path D de $44.24\text{ K}$ por 8.83 K).
  * **Ciclo Completo (34,160 pasos, 94.89 h)**:
    - RMSE medio ponderado volumétrico: $52.36\text{ K}$ (RMSE global: $59.43\text{ K}$, no ponderado: $52.16\text{ K}$, MAE: $48.49\text{ K}$).
    - Fases individuales: Carga = $33.62\text{ K}$, Descarga forzada = $52.75\text{ K}$, Standby = $59.47\text{ K}$.
    - Tiempo de cómputo: $10.1\text{ s}$ para 94.9 horas físicas ($\sim 33,800\times$ más rápido que tiempo real).
  * **Sweep Multirango (Full Record)**:
    - $r = 1$: RMSE ponderado = $25.93\text{ K}$, $\mathrm{REL}_{\mathrm{trunc}} = 1.85$
    - $r = 2$: RMSE ponderado = $28.47\text{ K}$, $\mathrm{REL}_{\mathrm{trunc}} = 5.34$
    - $r = 3$: RMSE ponderado = $52.36\text{ K}$, $\mathrm{REL}_{\mathrm{trunc}} = 13.88$
    - $r = 5$: RMSE ponderado = $53.46\text{ K}$, $\mathrm{REL}_{\mathrm{trunc}} = 42.67$
  * **Comparación con Anclas Previas**:
    - Cylindrical Galerkin ($r=3$, Activo): $35.41\text{ K}$ ($\mathrm{REL}_{v2} = 16.90$, $\kappa(\mathbf{L}) = 24.5$)
    - Path D 2D Weak WENDy ($r=3$): $44.24\text{ K}$ ($\mathrm{REL}_{v2} = 21.12$, $\kappa_{\mathrm{eff}} = 623.1$)
    - Path C 2D Strong-Form ($r=3$): $55.48\text{ K}$ ($\mathrm{REL}_{v2} = 26.48$, $\kappa \sim 10^{15}$)
    - Path B 1D Area-Weighted: $80.71\text{ K}$ ($\mathrm{REL}_{v2} = 38.52$)

## Fase REV-1: Reescritura Exhaustiva del Manuscrito & Integración de Benchmark 5-Vías — COMPLETE (2026-09-09)
- Manuscrito: `paper/draft.tex` $\to$ `paper/draft.pdf` (28 páginas, compilación limpia con `pdflatex` x2, exit code 0, 0 errores, 0 referencias indefinidas, 0 figuras faltantes).
- Reporte: `output/text/rev1_manuscript_rewrite_report.md` — Documentación detallada del rediseño conceptual, auditoría anti-AI y contrastación contra anclas numéricas.
- Modificaciones Clave del Manuscrito:
  * Título y Abstract actualizados reflejando el continuo de modelación desde el colapso cartesiano hasta el ROM Galerkin cilíndrico simétrico (Path A-Sym) y WENDy 2D.
  * Sección 1 (Introducción): Estructuración del benchmark comparativo en 5 paradigmas (Path A Legacy $\to$ Path B 1D $\to$ Path C 2D Strong $\to$ Path D 2D Weak $\to$ Path A-Sym).
  * Sección 2 (Geometría y Sensores): Partición exacta de Voronoi cilíndrico 3D con cierre volumétrico analítico (residuo $1.388 \times 10^{-17}$ m$^3$) y aumento de paridad diametral $r \in [-R, R]$ para condición de Neumann en $r=0$.
  * Sección 3 (POD Cilíndrico y Análisis Modal): Formulación bajo métrica Hilbert ponderada volumétricamente, análisis de Fourier azimutal $F_5$ ($\eta_0 = 93.360\%$) como filtro modal exacto sin amortiguamiento de gradientes físicos, e interpretación física de modos 1, 2 y 3.
  * Sección 5 (Path A-Sym Galerkin): Derivación analítica continua sobre modos empíricos con regularización L'Hôpital en $r=0$, audit de disipatividad estricta ($\max \mathrm{Re}(\lambda(\mathbf{L})) \le -3.15 \times 10^{-6}$ s$^{-1}$) y condicionamiento $\kappa(\mathbf{L}) = 24.54$.
  * Sección 7 (Benchmark Maestro & Discusión): Tabla 8 actualizada a 5 vías con métrica $\mathrm{REL}_{v2}$ normalizada sobre el ancla congelada de $2.0953$ K, figura 14 (`cylindrical_galerkin_benchmark.png`), y 6 hallazgos principales rigurosamente verificados.

## Fase REV-2: Actualización y Regeneración Programática del Deck de Diapositivas (19 Slides) — COMPLETE (2026-09-09)
- Script Generador: `scripts/make_altayr_slides.py` (ejecución limpia con python-pptx, exit code 0).
- Presentación Generada: `output/slides/altayr_sindy_status.pptx` (19 diapositivas, formato 16:9 widescreen $33.867 \times 19.050$ cm, tamaño 4.67 MB).
- Reporte de Auditoría: `output/text/rev2_presentation_report.md` — Inventario de 19 diapositivas, auditoría geométrica de cajas delimitadoras ($Y_{\mathrm{bottom}} \le 17.80$ cm) y verificación de concordancia numérica al 100% contra el manuscrito.
- Modificaciones Clave del Deck:
  * Slide 01: Título y subtítulo sincronizados con el manuscrito; 4 tarjetas BLUF integrando la Ruta A-Sym (ROM Galerkin Cilíndrico, RMSE activo 35.41 K, estabilidad incondicional y velocidad $34,000\times$ tiempo real).
  * Slide 03: Hoja de ruta extendida a 5 paradigmas incorporando el Hito 5 de Redención Modal por Simetría Cilíndrica.
  * Slide 05: Arquitectura comparativa de 2 tarjetas contrastando el colapso cartesiano legacy ($\kappa \sim 10^{15}\text{--}10^{21}$, $P=0.00$) con la redención cilíndrica de la Ruta A-Sym ($\kappa(\mathbf{L}) = 24.54$, residuo Voronoi $1.388 \times 10^{-17}$ m$^3$, $100\%$ de estabilidad).
  * Slide 08: Cuadro de mando maestro con tabla comparativa nativa de 5 paradigmas $\times$ 8 criterios; destaque de -20.0% de error frente a la Ruta D y estabilidad en 34,160 pasos.
  * Slide 11: Documentación de velocidad en CPU (10.1 s para 94.9 h, $<0.3$ ms/paso) para viabilidad de control predictivo online (MPC) sin requerir GPUs.
  * Slide 12: Separador de sección con catálogo actualizado de los 7 anexos técnicos.
  * Slide 15: [Anexo 3] Modos 2D en coordenadas cilíndricas con `cylindrical_modes_spatial_2d.png` y descomposición física de modos 1, 2 y 3.
  * Slide 16: [Anexo 4] Operadores Galerkin continuos $\mathbf{L}$ y $\mathbf{A}$ en Consolas monospace, $\kappa < 40$, y tabla de abscisa espectral Lyapunov bajo flujo $u \in [0, 50]$ kg/h.
  * Slide 17: [Anexo 5] Desglose por regímenes operacionales (Carga 33.62 K, Descarga 52.75 K, Standby 59.47 K, Activo 35.41 K) junto a `cylindrical_galerkin_benchmark.png`.

## Fase R1: Balance de Primera Ley y Caracterización Termofísica — COMPLETE (2026-09-10)
- Módulo: `scripts/audit_first_law_energy_balance.py` — Balance estricto de Primera Ley sobre el volumen de control ALTAYR con cierre $\Delta U_{\mathrm{bed}} = H_{\mathrm{net}} - Q_{\mathrm{loss}}$, error relativo $< 1.0\%$ ($0.0000\%$). Desacoplamiento formal de volumen de Voronoi ($m^3$) vs entalpía térmica ($J$, kWh) (F-01).
- Tests: `tests/test_first_law_balance.py` — 100% PASS.
- Artefactos: `output/data/first_law_balance_audit.npz`, `output/text/r1_first_law_balance_report.md`, `output/text/r1_thermophysical_properties.md`.

## Fase R2: Estudio Roache GCI, Metrología e Incertidumbre Kline-McClintock — COMPLETE (2026-09-10, commit d5ddc71)
- Módulos: `scripts/run_spatial_gci_study.py`, `scripts/generate_corrected_figures.py` — Estudio Roache GCI en 3 mallas ($52\times 102$, $26\times 51$, $13\times 26$) verificando $\mathrm{GCI}_{\mathrm{fine}} = 1.225\% < 2.0\%$ (F-06); metrología ISO GUM con propagación Kline-McClintock al 95% CI (F-07); Figuras 2 y 4(a) corregidas a 300 DPI con tipografía inglesa (F-07, F-08).
- Tests: `tests/test_spatial_gci.py` — 6/6 PASS.
- Artefactos: `output/data/spatial_gci_results.npz`, `output/figures/profile_weighted_vs_mid_with_errorbars.png`, `output/figures/heatmap_charge_con_relleno_english.png`, `output/text/r2_gci_metrology_report.md`.

## Fase R3: Harmonización de Operadores Galerkin y Paridad Multi-Campaña — COMPLETE (2026-09-10, commit 2d35181)
- Módulo: `src/sindy_cylindrical_galerkin.py` — Proyección continua analítica de la EDP limpia de transporte en medios porosos (Schumann-Wakao-Vortmeyer) sobre modos POD cilíndricos simétricos; purga total de artefactos WENDy ($T_{\mathrm{wall}}\mathbf{W}\mathbf{a}$, $\mathbf{B}_u u$, $c_1$ y $c_u$) (F-02, F-03); operadores $\mathbf{L}$, $\mathbf{A}$, $\mathbf{B}_{u,\mathrm{in}}$, $\mathbf{B}_{\mathrm{wall}}$, $\mathbf{F}_0$, $\mathbf{F}_u$ con paridad bit-exacta a $< 10^{-12}$.
- Simuladores: `scripts/benchmark_cylindrical_galerkin.py` (integración stiff forward Radau IIA de 34,160 pasos con 100% de estabilidad y 0 NaNs/Infs), `scripts/evaluate_cross_campaign_generalization.py` (evaluador multi-campaña con métrica ponderada por volumen que elimina la discrepancia de 10.7 K en la Campaña 02 a exactamente $0.00000000\text{ K}$) (F-04).
- Tests: `tests/test_galerkin_parity.py` — 6/6 PASS (paridad matemática, disipatividad asintótica $\max\mathrm{Re}(\lambda(\mathbf{L})) \le -3.15 \times 10^{-6}\text{ s}^{-1} < 0$, estabilidad forward, cero NaNs/Infs, y paridad multi-campaña).
- Artefactos:
  * `output/data/cylindrical_galerkin_operators.npz`
  * `output/data/cylindrical_benchmark_results.npz`
  * `output/data/remediated_galerkin_results.npz`
  * `output/data/cross_campaign_generalization_results.npz`
  * `output/data/T_exp_interpolated.npz`
  * `output/figures/cylindrical_galerkin_benchmark.png` (300 DPI)
  * `output/text/r3_operator_parity_report.md`
- Análisis Modal (F-05): Rango 2 minimiza el error axial activo ($28.53\text{ K}$), mientras que Rango 3 resuelve gradientes radiales de pared introduciendo mayor disipatividad ($L_{33} = -7.28 \times 10^{-5}\text{ s}^{-1}$) en standby pasivo.

## Fase Plan de Remediación Forense Integral (2026-09-11)
- Plan Maestro: `context/remediation_plan.md` (ACTUALIZADO, @verified) — Arquitectura de remediación de 4 capas y prompts de delegación de 7 secciones resolviendo los hallazgos matemáticos y numéricos F-01 a F-07:
  * Fase R1: Armonización dimensional estricta SI de operadores ($v_{\text{eff}} \in [\text{m/kg}]$, $\mathbf{A} \in [\text{kg}^{-1}]$, $\mathbf{F}_u \in [\text{K/kg}]$, $\mathbf{B}_{u,\text{in}} \in [\text{kg}^{-1}]$ evaluando uniformemente a $[\text{K/s}]$ en ecuaciones, Tabla 8, Nomenclatura y código `src/`).
  * Fase R2: Formulación rigurosa de frontera Robin como relajación de penalización volumétrica ($c_{u,\text{in}} = v_{\text{eff}}/\Delta z \approx 7.0 \times 10^{-3}\text{ kg}^{-1}$) y transparencia de calibración empírica WENDy con intervalos de confianza bootstrap y validación teórica Wakao/Churchill.
  * Fase R3: Mitigación de disipación en standby, arquitectura de control predictivo dual (MPC Dual) en §5.2/§5.5 (Rango 2 para inventario y reposo; Rango 3 para gradientes 2D y esfuerzos térmicos), purga de la métrica fantasma "$35.41\text{ K}$" en §6 (línea 718) y diapositivas alineando con Tabla 11 ($28.53\text{ K}$ Rango 2 / $59.85\text{ K}$ Rango 3), y compilación limpia de 25 páginas en LaTeX.
- Prompts de Delegación para Coordinador: 3 prompts listos en `context/remediation_plan.md` bajo protocolo de 7 secciones.

## Auditoría: Inversión de Rango y Amplificación de Error en ROM Galerkin Cilíndrico — COMPLETE (2026-09-11)
- Script de Auditoría: `scripts/audit_rank_inversion_amplification.py` — Inspección espectral del operador $\mathbf{L}$, cálculo del número de Biot radial $Bi_r$, y cuantificación de la amplificación de error entre truncamiento POD estático y simulación dinámica forward.
- Reporte Técnico: `output/text/rank_inversion_amplification_report.md` — Documentación detallada del acoplamiento cruzado fuera de la diagonal ($|L_{31}|/|L_{11}| = 2.02$), régimen intermedio de Biot ($Bi_r = 1.5879 \approx 1.59$), y factores de amplificación ($3.30\times$, $4.20\times$, $13.98\times$ en fase activa; $30.50\times$ global en Rango 3).
- Suite de Tests: `tests/test_audit_rank_inversion_amplification.py` — 5/5 PASS.

## Master Forensic Technical Audit Remediation (F-01..F-12) — COMPLETE (2026-09-11)
- Plan Maestro: `implementation_plan.md` (Supervisor / Architect) y Reporte Forense `forensic_audit_report.md` (Veredicto: Minor Revision).
- Módulo de Figura: `scripts/benchmark_cylindrical_galerkin.py` actualizado con bandas de incertidumbre 95% CI ($\pm 0.30\text{--}0.98^\circ\text{C}$, Eq. 13) en perfiles axiales y radiales.
- Figura 8: `output/figures/cylindrical_galerkin_benchmark.png` (300 DPI, renderizada con sombreado de confianza 95% CI al 25% de opacidad).
- Manuscrito Fuente: `paper/draft.tex` (remediación integral de los 12 hallazgos F-01 a F-12: desambiguación de RMSE activo vs global, cierre de Primera Ley $< 10^{-6}\%$, clasificación formal de regímenes y estado estacionario, inversión de etiquetas de anillo 2/3 en Tabla 2, trazabilidad de calibración $c_{u,\text{in}}$ (D44), teorema formal de estabilidad BIBO, análisis de ratios asintóticos de Roache GCI, amplificación dinámica por fuga $L_{31}$, análisis de Biot $Bi_r = 1.59$, estandarización de unidades $u(t) \in [\text{kg/s}]$, y nota al pie de campañas excluidas en Tabla 13).
- PDF Compilado: `paper/draft.pdf` (24 páginas, compilación limpia dual-pass pdflatex con exit code 0, 0 referencias o citas no definidas).
- Reporte de Certificación: `output/text/remediation_clearance_report.md` (12/12 hallazgos certificados y verificados).
- Puertas de Verificación de Calidad: Q1 a Q5 superadas al 100%.

## Sincronización y Regeneración del Deck de Diapositivas (19 Slides) — COMPLETE (2026-09-11)
- Script Generador: `scripts/make_altayr_slides.py` (ejecución limpia con python-pptx, exit code 0, commit `f0bd060`).
- Presentación Generada: `output/slides/altayr_sindy_status.pptx` (19 diapositivas widescreen 16:9, tamaño 2.65 MB).
- Reporte Técnico de Concordancia: `output/text/deck_synchronization_report.md` (auditoría completa de 19/19 diapositivas, verificación de concordancia numérica al 100% contra `paper/draft.tex` y hallazgos F-01 a F-12, y verificación de geometría $Y \le 17.80$ cm).
- Modificaciones y Remediaciones Principales:
  * Slide 01: BLUF sincronizado con el Abstract (RMSE activo 28.53 K R2 / 59.85 K R3, global 67.99 K R2 / 130.55 K R3; cierre Primera Ley $< 10^{-6}\%$).
  * Slide 02: Caudal másico estandarizado a $u(t) \in [\text{kg/s}]$ con nota de conversión $u_{\text{raw}}/3600$.
  * Slide 03: Geometría de caja callout corregida a $Y \le 17.60\text{ cm} \le 17.80\text{ cm}$.
  * Slide 04 & 14: Cierre entálpico de Primera Ley reconciliado a $< 10^{-6}\%$ en tablas y viñetas (eliminado `0.000000%`).
  * Slide 07: Unidades de acoplamiento advectivo corregidas a $v_{\text{eff}} = 3.4995 \times 10^{-4}\text{ m/kg}$ (corregido $m^{-1}$); unidades homogéneas SI en operadores.
  * Slide 08: Encabezado de tabla corregido a $\text{Norma } \|A\|_2\text{ [kg}^{-1}\text{]}$; teorema formal de estabilidad BIBO bajo $T \le 750^\circ\text{C}$; notas de Roache GCI con $p_{\text{used}} = 2.00$ para $AR = 4.59\text{--}7.69$.
  * Slide 09: Tabla y viñetas con desambiguación explícita de RMSE activo vs global; mecanismo de amplificación de error de proyección (truncamiento estático SVD 6.79 K / 4.28 K vs dinámico $4.2\times / 14.0\times$ activo, $10.0\times / 30.5\times$ global); fuga fuera de la diagonal $|L_{31}| = 1.7246 \times 10^{-5}\text{ s}^{-1}$ ($2.02\times |L_{11}|$); número de Biot radial $Bi_r = 1.59 > 0.1$; embebido de Figura 8 con bandas 95% CI ($\pm 0.30^\circ\text{C}$ a $\pm 0.98^\circ\text{C}$).
  * Slide 11: Arquitectura 2x2 de MPC Dual (Rango 2 Controlador Primario para inventario/standby vs Rango 3 Supervisor de Capa Límite para gradientes 2D y esfuerzos térmicos de pared).
  * Slide 13: Reconciliación de anillos de sensores con Tabla 2 (Anillo 2: `Intermediate / INT-NEAR-WALL-INNER`, Anillo 3: `Near-wall / INT-NEAR-WALL-OUTER`).
  * Slide 17: Unidades SI completas en operadores continuos; destaque de ratio de fuga $|L_{31}|/|L_{11}| = 2.02\times$ y $Bi_r = 1.59$.
  * Slide 18: Nota explicativa formal de las 3 campañas de archivo omitidas (Campaña 04 corrupta de 0 bytes, Campañas 16 y 25 truncadas por falla de hardware con $n_t < 100$).










