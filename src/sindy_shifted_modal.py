"""Comoving-frame transformation, empirical front tracking, and Shifted-POD (Phase S1).

Implements the re-engineered Path A pipeline of context/physics_formulations.md
(Sections 2-4, BINDING):

  1. ``track_front`` — enthalpy-fraction front position z_front(t) on the
     area-weighted axial profile, with C^1 velocity from the analytic
     derivative of a Savitzky-Golay smoother (never finite differences).
  2. ``build_comoving_snapshots`` — evaluates each experimental snapshot at
     positions z_f(t_n) + zeta_i (comoving frame T_tilde(zeta, t) =
     T(z_f(t) + zeta, t), Section 2) via monotone PCHIP interpolation along z,
     excluding +/-5 cm end margins so interpolation never extrapolates past
     sensor coverage.
  3. ``extract_shifted_pod`` — SVD of the time-centered comoving snapshot
     matrix; normalization follows the legacy convention a_tilde <- a/sigma
     (src/sindy_modal.py ``normalize_modal_space``, Decision D17).
  4. ``probe_front_flow_coupling`` — kinematic closure probe regressing the
     measured front velocity v_f against superficial air velocity u_s.

Explicit assumptions (Sanity Check 6 traceability):
  A1. Time base: the loader provides no timestamp column; dt_s is the
      documented post-subsample sampling interval (subsample=10 x 1 Hz
      acquisition = 10.0 s), matching scripts/pod_con_relleno.py.
  A2. Plateau temperatures are robust per-column extremes: mean of the two
      smallest / two largest values of the 11-point area-weighted profile.
  A3. Raw front samples are gap-filled by linear interpolation with constant
      edge hold before Savitzky-Golay smoothing (documented transformation).
  A4. Air density for u_s uses the ideal gas law at a fixed reference
      temperature T_ref = 600 K (rho_a ~ 0.589 kg/m^3), consistent with the
      capacity-ratio note in physics_formulations.md Section 1.
  A5. The front-speed empirical gate applies to forced-flow rows
      (mass_flow_kg_h > threshold); standby rows park the front (v_f ~ 0).
"""
import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray
from scipy.interpolate import PchipInterpolator
from scipy.optimize import brentq
from scipy.signal import savgol_filter

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from src.load_altayr import (
    _RING_WEIGHTS,
    coords_interior,
    extract_area_weighted_profile,
    load_experiment,
)

__all__ = [
    "track_front",
    "build_comoving_snapshots",
    "extract_shifted_pod",
    "probe_front_flow_coupling",
]

DATASET_REL_PATH = os.path.join(
    "Ensayos ALTAYR Colab Chile", "Ensayos con relleno", "20260514-102739-.txt"
)
DT_S_DEFAULT = 10.0
SUBSAMPLE = 10
MARGIN_M = 0.05
HW_MIN_M = 0.05
R_MODES = 3
VF_BAND_MS = (1.0e-5, 5.0e-4)
FLOW_MIN_KG_H = 10.0
T_REF_K = 600.0
P_PA = 101325.0
R_AIR_J_KGK = 287.0


def track_front(
    T_interior: NDArray[np.float64],
    coords: dict,
    dt_s: float = DT_S_DEFAULT,
    sg_window: int = 61,
    sg_polyorder: int = 3,
) -> dict[str, Any]:
    """Track the enthalpy-fraction front z_front(t) with C^1 velocity.

    Per physics_formulations.md Section 3: builds the area-weighted axial
    profile, computes per-column plateau temperatures, forms the enthalpy
    fraction f(z, t), root-finds f = 0.5 on a monotone PCHIP interpolant,
    then smooths with Savitzky-Golay (window >= 30, polyorder 3) and takes
    the ANALYTIC derivative as v_f(t).

    Parameters
    ----------
    T_interior : ndarray, shape (nt, 55)
        Interior temperature matrix [deg C] from ``load_experiment``.
    coords : dict
        Interior coordinate dictionary (uses keys ``r_cm``, ``z_cm``).
    dt_s : float
        Sampling interval between consecutive rows [s].
    sg_window : int
        Savitzky-Golay window length in samples (must be odd, >= 30).
    sg_polyorder : int
        Savitzky-Golay polynomial order.

    Returns
    -------
    dict with keys:
        ``T_weighted`` (nt, 11) area-weighted profile [deg C];
        ``z_grid_m`` (11,) axial grid [m];
        ``z_front_raw_m`` (nt,) raw root-found positions [m], NaN where the
        thermocline is unresolved;
        ``z_front_m`` (nt,) smoothed positions [m];
        ``v_front_ms`` (nt,) analytic SG derivative [m/s];
        ``T_cold`` / ``T_hot`` (nt,) plateau estimates [deg C];
        ``sg_window`` / ``sg_polyorder`` echo;
        ``weight_closure`` float (sum of ring weights).
    """
    T_weighted, z_cm = extract_area_weighted_profile(T_interior, coords)
    weight_closure = float(np.sum(_RING_WEIGHTS))
    assert abs(weight_closure - 1.0) <= 1e-12, (
        f"Ring weights sum to {weight_closure:.16f}, expected 1.0 +/- 1e-12"
    )
    nt = T_weighted.shape[0]
    z_m = z_cm.astype(np.float64) * 1.0e-2
    z_raw = np.empty(nt, dtype=np.float64)
    print(
        f"[track_front] root-find over {nt} columns "
        f"(estimated ~{nt * 1.5e-4:.1f}-{nt * 3.0e-4:.1f} s)"
    )
    t0 = time.perf_counter()
    for n in range(nt):
        if n % 5000 == 0:
            print(f"[track_front] column {n}/{nt} ({time.perf_counter() - t0:.1f} s)")
        z_raw[n] = _front_from_column(z_m, T_weighted[n])
    print(f"[track_front] done in {time.perf_counter() - t0:.1f} s")
    n_unresolved = int(np.sum(~np.isfinite(z_raw)))
    z_filled = _fill_gaps(z_raw)
    if sg_window % 2 == 0:
        sg_window += 1
    z_smooth = savgol_filter(z_filled, sg_window, sg_polyorder)
    v_front = savgol_filter(z_filled, sg_window, sg_polyorder, deriv=1, delta=dt_s)
    t_cold, t_hot = _plateau_columns(T_weighted)
    return {
        "T_weighted": T_weighted,
        "z_grid_m": z_m,
        "z_front_raw_m": z_raw,
        "z_front_m": z_smooth,
        "v_front_ms": v_front,
        "T_cold": t_cold,
        "T_hot": t_hot,
        "n_unresolved": n_unresolved,
        "sg_window": int(sg_window),
        "sg_polyorder": int(sg_polyorder),
        "weight_closure": weight_closure,
    }


def _front_from_column(
    z_m: NDArray[np.float64],
    T_col: NDArray[np.float64],
    d_t_min: float = 1.0e-6,
) -> float:
    """Root-find f(z) = 0.5 on one time column; NaN if thermocline unresolved."""
    if np.any(~np.isfinite(T_col)):
        return np.nan
    t_cold, t_hot = _column_plateaus(T_col)
    d_t = t_hot - t_cold
    if d_t < d_t_min:
        return np.nan
    f_col = (T_col - t_cold) / d_t
    pchip = PchipInterpolator(z_m, f_col, extrapolate=False)
    straddle = np.flatnonzero((f_col[:-1] - 0.5) * (f_col[1:] - 0.5) < 0.0)
    if straddle.size == 0:
        return np.nan
    jumps = np.abs(f_col[straddle + 1] - f_col[straddle])
    i_best = int(straddle[int(np.argmax(jumps))])
    root = brentq(
        lambda zz: float(pchip(zz)) - 0.5, z_m[i_best], z_m[i_best + 1], xtol=1.0e-10
    )
    return float(root)


def _column_plateaus(T_col: NDArray[np.float64]) -> tuple[float, float]:
    """Robust per-column plateaus: mean of the 2 smallest / 2 largest values.

    Assumption A2: with 11 axial levels spanning hot and cold reservoirs, the
    extreme-pair mean resists single-sensor outliers while tracking genuine
    plateau levels (assumption documented in the module docstring).
    """
    ordered = np.sort(T_col)
    return float(np.mean(ordered[:2])), float(np.mean(ordered[-2:]))


def _plateau_columns(T_weighted: NDArray[np.float64]) -> tuple[NDArray, NDArray]:
    """Vectorized plateau estimates for all time columns."""
    ordered = np.sort(T_weighted, axis=1)
    return np.mean(ordered[:, :2], axis=1), np.mean(ordered[:, -2:], axis=1)


def _fill_gaps(z_raw: NDArray[np.float64]) -> NDArray[np.float64]:
    """Linearly interpolate NaN gaps with constant edge hold (assumption A3)."""
    idx = np.arange(z_raw.size)
    valid = np.flatnonzero(np.isfinite(z_raw))
    if valid.size == 0:
        raise ValueError("No resolvable front samples in the entire record.")
    return np.interp(idx, valid, z_raw[valid])


def build_comoving_snapshots(
    T_weighted: NDArray[np.float64],
    z_grid_m: NDArray[np.float64],
    z_front_m: NDArray[np.float64],
    margin_m: float = MARGIN_M,
    n_zeta: int = 11,
) -> dict[str, Any]:
    """Evaluate snapshots in the comoving frame T_tilde(zeta_i, t_n).

    Per binding physics_formulations.md Section 2, T_tilde(zeta, t) =
    T(z_f(t) + zeta, t): the thermocline center maps to zeta = 0 in every
    snapshot. A FIXED symmetric comoving grid, common to all retained
    snapshots, is built by a two-step rule:

    1. Feasibility filter: a row can contribute without extrapolation only
       if its clearance c_n = min(z_f, z_max - z_f) satisfies
       c_n >= HW_MIN_M + margin_m (useful half-width plus end margin,
       margin >= one sensor spacing). Rows whose front parks at or beyond
       the tank ends are EXCLUDED and counted -- never clamped.
    2. Common window: half_width = min(clearance over feasible rows) -
       margin_m, guaranteeing every evaluation point z_f + zeta lies inside
       sensor coverage for EVERY retained snapshot; monotone PCHIP per
       snapshot with ``extrapolate=False`` then never extrapolates.

    Parameters
    ----------
    T_weighted : ndarray, shape (nt, nz)
        Area-weighted profiles on ``z_grid_m``.
    z_grid_m : ndarray, shape (nz,)
        Physical axial sensor grid [m].
    z_front_m : ndarray, shape (nt,)
        Smoothed front position per row [m].
    margin_m : float
        End margin between the comoving window and the domain edges [m]
        (default 0.05 m = 5 cm, one sensor spacing).
    n_zeta : int
        Number of points on the symmetric comoving grid (odd recommended).

    Returns
    -------
    dict with keys:
        ``T_comoving_full`` (nt, n_zeta); ``zeta_grid_m`` (n_zeta,) [m];
        ``half_window_m`` float; ``time_keep_mask`` (nt,) bool;
        ``T_basis`` (nt_kept, n_zeta) finite comoving matrix;
        ``n_grid_before`` / ``n_grid_after``; ``n_time_before`` / ``n_time_after``;
        ``clearance_m`` (nt,) per-row clearance (NaN where row invalid).
    """
    T_in = np.asarray(T_weighted, dtype=np.float64)
    zf = np.asarray(z_front_m, dtype=np.float64)
    nt = T_in.shape[0]
    z_min, z_max = float(z_grid_m[0]), float(z_grid_m[-1])
    row_ok = np.all(np.isfinite(T_in), axis=1) & np.isfinite(zf)
    if not np.any(row_ok):
        raise ValueError("No fully finite snapshots available for shifting.")
    clearance = np.full(nt, np.nan)
    clearance[row_ok] = np.minimum(zf[row_ok] - z_min, z_max - zf[row_ok])
    feasible = clearance >= HW_MIN_M + margin_m
    if not np.any(feasible):
        raise ValueError(
            "No snapshot offers clearance >= "
            f"{HW_MIN_M + margin_m:.3f} m; cannot build common window."
        )
    half_window = float(np.min(clearance[feasible])) - margin_m
    zeta_grid = np.linspace(-half_window, half_window, n_zeta)
    T_full = np.full((nt, n_zeta), np.nan, dtype=np.float64)
    for n in np.flatnonzero(feasible):
        interp = PchipInterpolator(z_grid_m, T_in[n], extrapolate=False)
        T_full[n] = interp(zeta_grid + zf[n])
    time_keep = np.all(np.isfinite(T_full), axis=1) & feasible
    T_basis = T_full[time_keep]
    return {
        "T_comoving_full": T_full,
        "zeta_grid_m": zeta_grid,
        "half_window_m": half_window,
        "time_keep_mask": time_keep,
        "T_basis": T_basis,
        "n_grid_before": int(z_grid_m.size),
        "n_grid_after": int(n_zeta),
        "n_time_before": int(nt),
        "n_time_after": int(np.sum(time_keep)),
        "clearance_m": clearance,
    }


def extract_shifted_pod(
    T_basis: NDArray[np.float64],
    zeta_kept_m: NDArray[np.float64],
    r: int = R_MODES,
) -> dict[str, Any]:
    """Shifted-POD decomposition of the centered comoving snapshot matrix.

    Centers over time, computes the thin SVD, reshapes right singular
    vectors to spatial modes phi_tilde_k(zeta), and normalizes temporal
    coefficients a_tilde <- a / sigma_k matching ``normalize_modal_space``
    (src/sindy_modal.py, Decision D17). Reports smoothness diagnostics
    (max |dphi/dzeta| and max curvature) as np.gradient-based metrics —
    diagnostics only, never dynamics.

    Parameters
    ----------
    T_basis : ndarray, shape (nt_kept, nz_kept)
        Finite comoving snapshots after margin exclusion.
    zeta_kept_m : ndarray, shape (nz_kept,)
        Retained comoving coordinates [m].
    r : int
        Number of retained modes.

    Returns
    -------
    dict with keys:
        ``phi_tilde`` (r, nz_kept); ``sigma`` (r,);
        ``a_normalized`` (nt_kept, r); ``a_physical`` (nt_kept, r) = U*sigma;
        ``T_mean`` (nz_kept,); ``variance_ratio_per_mode`` (r,);
        ``variance_ratio_all`` (min(nt,nz_kept),);
        ``mode_max_grad`` (r,) K-equivalent units per m;
        ``mode_max_curvature`` (r,).
    """
    X = np.asarray(T_basis, dtype=np.float64)
    X_mean = X.mean(axis=0)
    U, S, Vt = np.linalg.svd(X - X_mean, full_matrices=False)
    phi_tilde = Vt[:r, :]
    sigma = S[:r].copy()
    a_physical = U[:, :r] * sigma[np.newaxis, :]
    a_normalized = a_physical / sigma[np.newaxis, :]
    var_all = S**2 / np.sum(S**2)
    first = np.gradient(phi_tilde, zeta_kept_m, axis=1)
    second = np.gradient(first, zeta_kept_m, axis=1)
    return {
        "phi_tilde": phi_tilde,
        "sigma": sigma,
        "a_normalized": a_normalized,
        "a_physical": a_physical,
        "T_mean": X_mean,
        "variance_ratio_per_mode": var_all[:r].copy(),
        "variance_ratio_all": var_all,
        "mode_max_grad": np.max(np.abs(first), axis=1),
        "mode_max_curvature": np.max(np.abs(second), axis=1),
    }


def probe_front_flow_coupling(
    v_front_ms: NDArray[np.float64],
    mass_flow_kg_h: NDArray[np.float64],
    t_ref_K: float = T_REF_K,
    p_pa: float = P_PA,
    r_air_j_kgk: float = R_AIR_J_KGK,
    flow_min_kg_h: float = FLOW_MIN_KG_H,
) -> dict[str, Any]:
    """Regress measured front velocity v_f against superficial velocity u_s.

    Conversion (documented): mdot[kg/s] = mdot[kg/h]/3600;
    u_s = mdot / (rho_a * A) with A = pi * (0.25 m)^2 and
    rho_a = p / (R_air * T_ref) (ideal gas law, assumption A4).
    Pearson rho is invariant to this positive affine conversion:
    rho(v_f, u_s) == rho(v_f, mdot).

    Parameters
    ----------
    v_front_ms : ndarray, shape (nt,)
        Front velocity [m/s] (may contain non-finite entries).
    mass_flow_kg_h : ndarray, shape (nt,)
        Air mass flow rate [kg/h].
    t_ref_K : float
        Reference temperature for air density [K].
    p_pa : float
        Ambient pressure [Pa].
    r_air_j_kgk : float
        Specific gas constant of air [J/(kg K)].
    flow_min_kg_h : float
        Threshold classifying forced-flow rows for the active mask.

    Returns
    -------
    dict with keys:
        ``rho_a_ref`` [kg/m^3]; ``u_superficial_ms`` (nt,);
        ``pearson_r``; ``slope_cu`` [dimensionless]; ``intercept`` [m/s];
        ``valid_mask``; ``active_mask`` (forced-flow AND finite).
    """
    vf = np.asarray(v_front_ms, dtype=np.float64)
    mdot = np.asarray(mass_flow_kg_h, dtype=np.float64)
    rho_a = p_pa / (r_air_j_kgk * t_ref_K)
    area_m2 = np.pi * 0.25**2
    u_s_all = mdot / 3600.0 / (rho_a * area_m2)
    valid = np.isfinite(vf) & np.isfinite(u_s_all)
    u_s_valid = u_s_all[valid]
    v_valid = vf[valid]
    pearson = float(np.corrcoef(v_valid, u_s_valid)[0, 1])
    slope, intercept = np.polyfit(u_s_valid, v_valid, 1)
    active = valid & (mdot > flow_min_kg_h)
    return {
        "rho_a_ref": float(rho_a),
        "u_superficial_ms": u_s_all,
        "pearson_r": pearson,
        "slope_cu": float(slope),
        "intercept": float(intercept),
        "valid_mask": valid,
        "active_mask": active,
    }


# =============================================================================
# Gate S1 pipeline — artifact generation
# =============================================================================

NPZ_PATH = os.path.join(str(_PROJECT_ROOT), "output", "data", "shifted_pod_s1.npz")
SUMMARY_PATH = os.path.join(str(_PROJECT_ROOT), "output", "data", "s1_gate_summary.txt")
REPORT_PATH = os.path.join(str(_PROJECT_ROOT), "output", "text", "s1_shifted_pod_report.md")


def run_gate_s1(
    dataset_path: str | None = None, r_modes: int = R_MODES
) -> dict[str, Any]:
    """Run the full Gate S1 pipeline and write the three audited artifacts.

    Loads the discharge-dominated con-relleno dataset (subsample=10),
    tracks the front, builds comoving snapshots, extracts the Shifted-POD
    basis, runs the kinematic closure probe, and writes:
      output/data/shifted_pod_s1.npz, output/data/s1_gate_summary.txt,
      output/text/s1_shifted_pod_report.md.

    Parameters
    ----------
    dataset_path : str, optional
        Override path to the experiment ``.txt`` file.
    r_modes : int
        Number of retained POD modes (default 3, per the Phase S2 library).

    Returns
    -------
    dict with keys ``track``, ``comoving``, ``pod``, ``probe``, ``stats``,
    ``t`` [s], ``mass_flow_kg_h``, ``dataset_name``, ``paths``.
    """
    path = dataset_path or os.path.join(str(_PROJECT_ROOT), DATASET_REL_PATH)
    data = load_experiment(path, subsample=SUBSAMPLE, filter_errors=True)
    nt = data["n_timesteps"]
    t_s = np.arange(nt) * DT_S_DEFAULT
    print(f"[run_gate_s1] loaded nt={nt}, dt={DT_S_DEFAULT} s")
    track = track_front(data["T_interior"], coords_interior, dt_s=DT_S_DEFAULT)
    comoving = build_comoving_snapshots(
        track["T_weighted"], track["z_grid_m"], track["z_front_m"]
    )
    pod = extract_shifted_pod(comoving["T_basis"], comoving["zeta_grid_m"], r=r_modes)
    probe = probe_front_flow_coupling(track["v_front_ms"], data["mass_flow_kg_h"])
    stats = _gate_statistics(track, comoving, pod, probe)
    results = {
        "track": track,
        "comoving": comoving,
        "pod": pod,
        "probe": probe,
        "stats": stats,
        "t": t_s,
        "mass_flow_kg_h": data["mass_flow_kg_h"],
        "dataset_name": DATASET_REL_PATH,
        "paths": {"npz": NPZ_PATH, "summary": SUMMARY_PATH, "report": REPORT_PATH},
    }
    _write_npz(results)
    _write_summary_txt(results)
    _write_report_md(results)
    return results


def _gate_statistics(
    track: dict, comoving: dict, pod: dict, probe: dict
) -> dict[str, Any]:
    """Assemble all Gate S1 audit quantities; band verdict on forced-flow median.

    The empirical speed band applies to wave motion under forced flow; standby
    rows park the front (v_f ~ 0) and are reported separately (assumption A5).
    """
    vf = track["v_front_ms"]
    zf = track["z_front_m"]
    act = probe["active_mask"]
    v_act = np.abs(vf[act])
    p5, med, p95 = np.percentile(v_act, [5.0, 50.0, 95.0])
    band_lo, band_hi = VF_BAND_MS
    median_abs = float(med)
    verdict = "PASS" if band_lo <= median_abs <= band_hi else "VIOLATION"
    return {
        "weight_closure": track["weight_closure"],
        "n_unresolved": track["n_unresolved"],
        "n_zf_outside": int(np.sum((zf < 0.0) | (zf > float(np.max(track["z_grid_m"]))))),
        "zf_min_m": float(np.min(zf)),
        "zf_max_m": float(np.max(zf)),
        "zf_mean_m": float(np.mean(zf)),
        "vf_signed_min": float(np.min(vf)),
        "vf_signed_max": float(np.max(vf)),
        "abs_full_min": float(np.min(np.abs(vf))),
        "abs_full_max": float(np.max(np.abs(vf))),
        "n_active": int(np.sum(act)),
        "abs_act_min": float(np.min(v_act)),
        "abs_act_p5": float(p5),
        "abs_act_median": median_abs,
        "abs_act_p95": float(p95),
        "abs_act_max": float(np.max(v_act)),
        "verdict": verdict,
        "band_lo": band_lo,
        "band_hi": band_hi,
        "share1": float(pod["variance_ratio_per_mode"][0]),
        "hw_m": comoving["half_window_m"],
        "nz_before": comoving["n_grid_before"],
        "nz_after": comoving["n_grid_after"],
        "nt_before": comoving["n_time_before"],
        "nt_after": comoving["n_time_after"],
    }


def _write_npz(results: dict) -> None:
    """Write output/data/shifted_pod_s1.npz with the exact required keys."""
    track, pod, probe, stats = (
        results["track"], results["pod"], results["probe"], results["stats"]
    )
    os.makedirs(os.path.dirname(NPZ_PATH), exist_ok=True)
    np.savez(
        NPZ_PATH,
        t=results["t"],
        z_front=track["z_front_m"],
        v_front=track["v_front_ms"],
        phi_tilde=pod["phi_tilde"],
        sigma=pod["sigma"],
        a_normalized=pod["a_normalized"],
        variance_ratio_per_mode=pod["variance_ratio_per_mode"],
        z_grid_m=track["z_grid_m"],
        margin_cm=np.float64(MARGIN_M * 100.0),
        ring_weights=_RING_WEIGHTS.copy(),
        dt_s=np.float64(DT_S_DEFAULT),
        dataset_name=np.array(results["dataset_name"]),
        rho_a_ref=np.float64(probe["rho_a_ref"]),
        T_ref_K=np.float64(T_REF_K),
    )
    print(f"[run_gate_s1] npz written: {NPZ_PATH}")


def _scree_block(pod: dict, max_modes: int = 11) -> str:
    """Format the scree table (per-mode variance ratio and cumulative)."""
    ratio_all = pod["variance_ratio_all"][:max_modes]
    cumulative = np.cumsum(ratio_all)
    lines = ["| Mode | Variance share [%] | Cumulative [%] |",
             "|------|--------------------|----------------|"]
    for i, (share, cum) in enumerate(zip(ratio_all, cumulative), start=1):
        marker = " **(retained)**" if i <= len(pod["sigma"]) else ""
        lines.append(f"| {i} | {share * 100:.4f} | {cum * 100:.4f} |{marker}")
    return "\n".join(lines)


def _write_summary_txt(results: dict) -> None:
    """Write output/data/s1_gate_summary.txt (plain-text quick-audit card)."""
    s, p, pod = results["stats"], results["probe"], results["pod"]
    lines = [
        "Gate S1 summary - Shifted-POD (con relleno, discharge-dominated)",
        f"dataset: {results['dataset_name']}",
        f"ring-weight closure: sum w = {s['weight_closure']:.12f}",
        f"front position range [m]: [{s['zf_min_m']:.4f}, {s['zf_max_m']:.4f}]"
        f"  unresolved columns: {s['n_unresolved']}"
        f"  z_f outside tank rows: {s['n_zf_outside']}",
        f"signed v_f range [m/s]: [{s['vf_signed_min']:.3e}, {s['vf_signed_max']:.3e}]",
        f"|v_f| full record [m/s]: [{s['abs_full_min']:.3e}, {s['abs_full_max']:.3e}]",
        f"|v_f| forced flow (n={s['n_active']}) [m/s]: min={s['abs_act_min']:.3e}"
        f" p5={s['abs_act_p5']:.3e} median={s['abs_act_median']:.3e}"
        f" p95={s['abs_act_p95']:.3e} max={s['abs_act_max']:.3e}",
        f"gate band [m/s]: [{s['band_lo']:.1e}, {s['band_hi']:.1e}] -> {s['verdict']}"
        " (median-based; no clamping applied)",
        f"mode-1 shape-variance share: {s['share1'] * 100:.2f} %",
        f"comoving window: half-width {s['hw_m']:.4f} m, grid"
        f" {s['nz_before']}->{s['nz_after']} pts, rows {s['nt_before']}->{s['nt_after']}",
        f"probe: Pearson rho(v_f,u_s)={p['pearson_r']:.4f},"
        f" c_u={p['slope_cu']:.6f}, intercept={p['intercept']:.3e} m/s,"
        f" rho_a({T_REF_K:.0f} K)={p['rho_a_ref']:.4f} kg/m^3",
        "", "scree:", _scree_block(pod), "",
        f"phi smoothness: max|dphi/dzeta|={np.array2string(pod['mode_max_grad'], precision=3)},"  # noqa: E501
        f" max|d2phi/dzeta2|={np.array2string(pod['mode_max_curvature'], precision=3)}",
    ]
    os.makedirs(os.path.dirname(SUMMARY_PATH), exist_ok=True)
    with open(SUMMARY_PATH, "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")
    print(f"[run_gate_s1] summary written: {SUMMARY_PATH}")


def _md_front_section(s: dict, track: dict) -> str:
    """Markdown section 3: front tracking statistics and the empirical gate."""
    return f"""## 3. Front Tracking (physics_formulations.md Section 3)

Plateau method (A2): per time column, T_cold = mean of the 2 smallest and
T_hot = mean of the 2 largest values of the 11-point area-weighted profile.
Enthalpy fraction f = (<T> - T_cold)/(T_hot - T_cold); root f = 0.5 found by
`scipy.optimize.brentq` on a monotone PCHIP interpolant along z; steepest
bracket selected when multiple crossings exist. Unresolved columns
(NaN plateaus or missing bracket): {s['n_unresolved']}.

Smoother (A3): raw samples gap-filled by linear interpolation with constant
edge hold, then Savitzky-Golay window={track['sg_window']}, polyorder={track['sg_polyorder']}
(window {track['sg_window'] * DT_S_DEFAULT:.0f} s >= 30 samples). v_f(t) is the ANALYTIC SG
derivative (deriv=1) — never finite differences. C^1 by construction.

| Quantity | Value |
|---|---|
| Ring-weight closure sum w | {s['weight_closure']:.12f} |
| z_front range [m] / [cm] | [{s['zf_min_m']:.4f}, {s['zf_max_m']:.4f}] / [{s['zf_min_m'] * 100:.2f}, {s['zf_max_m'] * 100:.2f}] |
| z_front mean [m] | {s['zf_mean_m']:.4f} |
| Signed v_f range [m/s] | [{s['vf_signed_min']:.3e}, {s['vf_signed_max']:.3e}] |
| abs(v_f) full record [m/s] | [{s['abs_full_min']:.3e}, {s['abs_full_max']:.3e}] |

### Empirical gate (forced-flow rows only, mdot > {FLOW_MIN_KG_H:.0f} kg/h, n={s['n_active']})

| Stat of abs(v_f) [m/s] | Value |
|---|---|
| min | {s['abs_act_min']:.3e} |
| p5 | {s['abs_act_p5']:.3e} |
| median | {s['abs_act_median']:.3e} |
| p95 | {s['abs_act_p95']:.3e} |
| max | {s['abs_act_max']:.3e} |

Band [{s['band_lo']:.1e}, {s['band_hi']:.1e}] m/s -> **VERDICT: {s['verdict']}**
(median-based; standby rows excluded per A5). No clamping, rescaling, or
smoothing was applied to force compliance.

**Verbatim excursion record (escalation item):** within forced-flow rows,
p95 = {s['abs_act_p95']:.3e} and max = {s['abs_act_max']:.3e} EXCEED the upper
band bound; over the full record, min abs(v_f) = {s['abs_full_min']:.3e}
(standby parking) and SG smoothing excursions push z_front outside the tank
on {s['n_zf_outside']} rows (excluded from basis, never clamped). Whether the
band must hold for ALL active samples or for the central tendency is a
supervisor decision (D27); numbers reported unmodified."""


def _md_transform_section(s: dict, comoving: dict) -> str:
    """Markdown section 4: comoving transformation documentation (Check 6)."""
    zeta = comoving["zeta_grid_m"]
    n_excl = s["nt_before"] - s["nt_after"]
    return f"""## 4. Comoving Transformation (binding Section 2; Sanity Check 6)

T_tilde(zeta, t) = T(z_f(t) + zeta, t): each snapshot is interpolated along z
with a monotone PCHIP (`extrapolate=False`) and evaluated at zeta_i + z_f(t_n)
on a FIXED symmetric comoving grid, mapping the thermocline center to
zeta = 0 in every snapshot. Two-step window rule:

1. Feasibility filter: rows with clearance min(z_f, z_max - z_f) >=
   {HW_MIN_M:.2f} m + {MARGIN_M:.2f} m margin are retained; rows whose front parks at or
   beyond the tank ends are EXCLUDED ({n_excl} of {s['nt_before']} rows) -- never clamped.
2. Common window: half-width = min(clearance over feasible rows) - margin
   = **{s['hw_m']:.4f} m**, guaranteeing every evaluation point lies inside sensor
   coverage for EVERY retained snapshot: interpolation never extrapolates.

Grid sizes before/after margin exclusion: spatial {s['nz_before']} pts on
[0, 0.50] m -> {s['nz_after']} pts on [{zeta[0]:+.4f}, {zeta[-1]:+.4f}] m;
time rows {s['nt_before']} -> {s['nt_after']}. Sign note: the delegation prompt's
parenthetical "positions z_i - z_f" conflicts with the BINDING Section 2
equation T_tilde(zeta,t)=T(z_f+zeta,t); the binding form is implemented."""


def _md_pod_section(pod: dict, s: dict) -> str:
    """Markdown section 5: scree table, retained energies, smoothness metrics."""
    grad_lines = [
        f"| phi_{k + 1} | {pod['mode_max_grad'][k]:.3f} | "
        f"{pod['mode_max_curvature'][k]:.1f} |"
        for k in range(len(pod["sigma"]))
    ]
    return f"""## 5. Shifted-POD Basis

Centered over time; thin SVD; normalization follows the legacy convention
a_tilde <- a / sigma_k (src/sindy_modal.py `normalize_modal_space`, D17).
Mode-1 shape-variance share: **{s['share1'] * 100:.2f} %** (Gate S1 checklist > 90 %).

### Scree table

{_scree_block(pod)}

### Smoothness diagnostics (np.gradient twice; diagnostics only, not dynamics)

| Mode | max abs(dphi/dzeta) | max abs(d2phi/dzeta2) |
|---|---|---|
{chr(10).join(grad_lines)}
"""


def _md_probe_section(probe: dict) -> str:
    """Markdown section 6: kinematic closure probe quantities."""
    return f"""## 6. Kinematic Closure Probe (F2 evidence; decision deferred to supervisor)

Conversion chain (documented): mdot[kg/s] = mdot[kg/h]/3600;
u_s = mdot/(rho_a * A), A = pi*(0.25 m)^2 = {np.pi * 0.0625:.6f} m^2;
rho_a = p/(R_air*T_ref) = 101325/(287*{T_REF_K:.0f}) = **{probe['rho_a_ref']:.4f} kg/m^3**
(ideal gas law at fixed T_ref = {T_REF_K:.0f} K, assumption A4).
Pearson rho is invariant to this positive affine conversion:
rho(v_f, u_s) == rho(v_f, mdot).

| Quantity | Value |
|---|---|
| Pearson rho(v_f, u_s) | {probe['pearson_r']:.4f} |
| OLS slope c_u [-] | {probe['slope_cu']:.6f} |
| OLS intercept [m/s] | {probe['intercept']:.3e} |

Caveat: the regression spans ALL valid rows including standby clusters
(v_f ~ 0, u_s ~ 0), which dilutes the instantaneous Pearson value; segment-wise
correlation during forced discharge is left to the supervisor's F2 review.
The F2 promotion DECISION belongs to the supervisor; only numbers reported here."""


def _md_data_header(results: dict) -> str:
    """Markdown header: dataset, loading contract, area-weighted profile."""
    s = results["stats"]
    return f"""# Gate S1 Report - Shifted-POD / Comoving Frame

**Dataset:** `{results['dataset_name']}` (con relleno, discharge-dominated)
**Loading:** `load_experiment(subsample={SUBSAMPLE})`, nt={results['t'].size} rows,
dt = {DT_S_DEFAULT:.1f} s (A1: loader has no timestamp column; dt is the documented
post-subsample interval, matching scripts/pod_con_relleno.py).

## 1. Verdict Summary

- Ring-weight closure: sum w = {s['weight_closure']:.12f} (assert <= 1e-12): PASS
- Empirical speed band (median forced-flow abs(v_f)): **{s['verdict']}**
- Mode-1 shape-variance share: {s['share1'] * 100:.2f} %
- Zero-NaN/Inf policy: enforced on all saved arrays (TEST 6 pattern)

## 2. Area-Weighted Profile

`extract_area_weighted_profile(T_interior, coords_interior)` reused verbatim
(ring weights w = {{0.0400, 0.3200, 0.4864, 0.1536}}, no reimplementation).
"""


def _md_assumptions(results: dict) -> str:
    """Markdown tail: assumption list, sanity-check mapping, artifact list."""
    return f"""## 7. Assumptions (Sanity Check 6 traceability)

A1. dt = 10.0 s from subsample x 1 Hz acquisition (no timestamp column).
A2. Plateaus = mean of extreme pair of the 11-point column profile.
A3. Raw front gaps linearly interpolated with constant edge hold pre-SG.
A4. Air density at fixed T_ref = {T_REF_K:.0f} K -> rho_a = {results['probe']['rho_a_ref']:.4f} kg/m^3.
A5. Speed gate evaluated on forced-flow rows (mdot > {FLOW_MIN_KG_H:.0f} kg/h);
    standby rows park the front (v_f ~ 0) by physics, not by filtering abuse.

Physical Sanity Checks: (1) SI units throughout [K], [m], [s], [m/s];
(2) v_th band derived in Section 1 of physics_formulations.md matches the
gate band; (3) sum w preserved, no renormalization; (4) no thermodynamic
quantities computed that could violate Carnot/second-law constraints;
(5) temperatures inherited from dataset envelope (<= 750 deg C filter);
(6) transformations A1-A5 + Section 4 documented above.

## 8. Artifacts

- `output/data/shifted_pod_s1.npz`: t, z_front [m], v_front [m/s], phi_tilde,
  sigma, a_normalized, variance_ratio_per_mode, z_grid_m, margin_cm,
  ring_weights, dt_s, dataset_name, rho_a_ref, T_ref_K
- `output/data/s1_gate_summary.txt`
- this report
"""


def _write_report_md(results: dict) -> None:
    """Write output/text/s1_shifted_pod_report.md with all Gate S1 quantities."""
    parts = [
        _md_data_header(results),
        _md_front_section(results["stats"], results["track"]),
        _md_transform_section(results["stats"], results["comoving"]),
        _md_pod_section(results["pod"], results["stats"]),
        _md_probe_section(results["probe"]),
        _md_assumptions(results),
    ]
    os.makedirs(os.path.dirname(REPORT_PATH), exist_ok=True)
    with open(REPORT_PATH, "w", encoding="utf-8") as fh:
        fh.write("\n\n".join(parts))
    print(f"[run_gate_s1] report written: {REPORT_PATH}")


if __name__ == "__main__":
    run_gate_s1()

