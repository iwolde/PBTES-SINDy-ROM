"""Experimental data exploration and phase classification.

This module provides utilities for automatically classifying experimental
phases (charge, discharge, standby) and building a catalog of all available
experiments with key summary metrics.
"""
import csv
import os
import sys
from typing import Optional

import numpy as np

from src.load_altayr import load_experiment


__all__ = ["identify_phases", "catalog_experiments"]


def identify_phases(
    T_interior: np.ndarray,
    process_vars: np.ndarray,
    window_length: int = 15,
    polyorder: int = 3,
) -> tuple[np.ndarray, list[int]]:
    """Classify each timestep into charge, discharge_forced, or standby.

    Uses the flow indicator ``process_vars[:, 0]`` (data column 105,
    mass flow indicator in mA) combined with the smoothed time-derivative
    of the inlet temperature to determine the operating phase.

    Alternately, ``mass_flow_kg_h > 0`` from ``load_experiment()`` output
    provides a physically meaningful flow threshold.

    Algorithm
    ---------

    1. **Flow indicator:**
       ``flow_on = process_vars[:, 0] > 1e-4``
       (data column 105, mass flow indicator in mA).

       Alternatively, use ``mass_flow_kg_h > 0`` from ``load_experiment()``
       for a physically meaningful threshold.

    2. **Inlet sensor detection:**
       The inlet temperature sensor is identified as the column among
       ``T_interior[:, 0:5]`` (top-level A0 sensors, z=0 cm, canal IDs
       SP1001, 1002–1005) with the highest overall mean temperature.

       .. warning::
          Column 0 (SP1001, r=0) may record the temperature setpoint
          rather than a measured temperature.  The implementation should
          inspect this column before using it as the inlet sensor; if it
          appears to be a setpoint (e.g. piecewise-constant trace), fall
          back to T_interior[:, 1:5] for inlet detection.

    3. **Smoothed derivative:**
       A Savitzky–Golay filter (or moving-average smoothed ``np.gradient``)
       is applied to ``T_inlet(t)`` to obtain ``dT_inlet_dt`` robust to
       sensor noise.

     4. **Phase assignment (priority order):**

        - ``flow ON`` **and** ``dT_inlet/dt >= 0``  → ``"charge"``
        - ``flow ON`` **and** ``dT_inlet/dt < 0``   → ``"discharge_forced"``
        - ``flow OFF``                              → ``"standby"``

        A deadband of |dT_inlet/dt| < 0.05 deg C/sample is applied
        symmetrically: dT/dt >= -0.05 deg C/sample is treated as
        ``"charge"`` to absorb SG-filter noise, slow thermal drift during
        steady-state hot-air charging, and thermal equilibration near
        the heater setpoint.  True forced-discharge events (several
        deg C per minute) produce dT/dt << -0.05 and are correctly
        classified.

    5. **Minimum duration filter:**
       Phase blocks shorter than 60 samples (~5 min at typical subsampling)
       are merged into their longer neighboring block.  This prevents
       high-frequency oscillation at flow/no-flow boundaries caused by
       residual SG-filter noise crossing the deadband threshold
       (0.05 deg C/sample).

    Parameters
    ----------
    T_interior : np.ndarray, shape (nt, 55)
        Interior K-type thermocouple data [deg C] as returned by
        ``load_experiment()["T_interior"]``.
    process_vars : np.ndarray, shape (nt, 5)
        Process variable matrix as returned by
        ``load_experiment()["process_vars"]``.
    window_length : int
        Savitzky–Golay window length for derivative smoothing.
        Must be odd.  Default 15.
    polyorder : int
        Savitzky–Golay polynomial order.  Default 3.

    Returns
    -------
    phases : np.ndarray of str, shape (nt,)
        Phase label per timestep: ``"charge"``, ``"discharge_forced"``,
        or ``"standby"``.
    transitions : list of int
        Indices (row numbers) where the phase label changes.
    """
    nt = T_interior.shape[0]
    if nt == 0:
        return np.array([], dtype=str), []

    # Step 0 — Detect whether col 0 (SP1001, r=0) is a setpoint signal.
    # A setpoint is piecewise-constant with very few distinct values
    # compared to the total number of timesteps.
    col0 = T_interior[:, 0]
    n_unique_col0 = int(np.unique(col0[np.isfinite(col0)]).size)
    is_setpoint = (n_unique_col0 < 0.01 * nt) or (n_unique_col0 <= 10)

    if is_setpoint:
        print(
            f"  detect_setpoint: col 0 (SP1001) appears to be a setpoint "
            f"({n_unique_col0} unique values in {nt} timesteps). "
            f"Using T_interior[:, 1:5] for inlet detection.",
            file=sys.stderr, flush=True,
        )
        inlet_candidates = T_interior[:, 1:5]  # cols 1002-1005
    else:
        print(
            f"  detect_setpoint: col 0 (SP1001) appears to be measured "
            f"({n_unique_col0} unique values in {nt} timesteps). "
            f"Using T_interior[:, 0:5] for inlet detection.",
            file=sys.stderr, flush=True,
        )
        inlet_candidates = T_interior[:, 0:5]

    # Step 1 — Flow indicator: process_vars[:, 0] > 1e-4
    flow_on = process_vars[:, 0] > 1e-4

    # Step 2 — Inlet sensor selection: A0-level column with highest mean temperature
    candidate_means = np.nanmean(inlet_candidates, axis=0)
    best_col_idx = int(np.nanargmax(candidate_means))
    T_inlet = T_interior[:, best_col_idx].astype(np.float64)

    # Step 3 — Handle NaN in T_inlet: forward-fill then backward-fill
    T_inlet_nonan = _fill_nan_forward_backward(T_inlet)

    # Step 4 — Smoothed derivative via Savitzky–Golay filter
    try:
        from scipy.signal import savgol_filter

        T_smooth = savgol_filter(T_inlet_nonan, window_length=window_length, polyorder=polyorder)
    except ImportError:
        # Fallback: simple moving-average smoothed np.gradient
        kernel = np.ones(window_length) / window_length
        T_smooth = np.convolve(T_inlet_nonan, kernel, mode="same")
        # Fix edge effects by extending with boundary values
        half = window_length // 2
        T_smooth[:half] = T_inlet_nonan[:half]
        T_smooth[-half:] = T_inlet_nonan[-half:]

    dT_inlet_dt = np.gradient(T_smooth)

    # Step 5 — Phase assignment
    # Deadband for dT_dt around zero: |dT_dt| < 0.05 deg C/sample is treated as
    # "charge" when flow is ON.  Wide enough to absorb SG-filter residual noise,
    # slow temperature drift during steady-state hot-air charging, and thermal
    # equilibration.  Small enough that a real forced discharge (several deg C/min)
    # is correctly classified.
    DEADBAND = 0.05  # deg C per sample (~0.005 deg C/s at subsample=10)

    phases = np.full(nt, "standby", dtype="<U16")
    phases[flow_on] = np.where(
        dT_inlet_dt[flow_on] >= -DEADBAND,
        "charge",
        "discharge_forced",
    )

    # Step 5B — Merge short phase blocks (minimum duration filter)
    phases = _merge_short_blocks(phases, min_duration=60)

    # Step 6 — Transitions: indices where phases change
    change_mask = phases[:-1] != phases[1:]
    transition_indices = np.where(change_mask)[0] + 1  # +1: index of the new phase
    transitions = list(transition_indices.tolist())

    return phases, transitions


def catalog_experiments(
    data_root: str,
    output_csv: str,
    subsample: int = 10,
) -> None:
    """Build a CSV catalog of all ALTAYR experiments with summary metrics.

    Iterates over the ``data_root`` directory tree, loads every ``.txt``
    experiment file via ``load_experiment()``, identifies operating phases,
    and computes key descriptive statistics for each experiment.

    Data Access Convention
    ----------------------
    The function uses the new ``load_experiment`` API::

        data = load_experiment(filepath, subsample=subsample)
        T_interior = data["T_interior"]   # (nt, 55)
        T_surface  = data["T_surface"]    # (nt, 50)
        mass_flow  = data["mass_flow_kg_h"]

    Computed Metrics
    ----------------
    * **T_max** — maximum temperature across ``T_interior`` (55 interior
      K-type thermocouples) [deg C].
    * **T_min** — minimum (finite) temperature across ``T_interior``
      (55 interior K-type thermocouples) [deg C].
    * **T_ambient** — approximate ambient temperature, estimated from
      the mean of ``T_surface[:, 0:5]`` (surface sensors B10–B14, data
      columns 55–59) during standby periods.  These are the coolest
      sensors and best approximate ambient.
    * **T_surface_max** — maximum temperature across ``T_surface``
      (50 surface T-type thermocouples) [deg C].
    * **duration_hours** — total experiment duration [h].
    * **pct_charge** — percentage of timesteps in ``charge`` phase.
    * **pct_discharge** — percentage of timesteps in
      ``discharge_forced`` phase.
    * **pct_standby** — percentage of timesteps in ``standby`` phase.
    * **flow_indicator_mean** — mean of ``mass_flow_kg_h`` (computed by
      ``load_experiment``) when flow is ON, or equivalently mean of
      ``process_vars[:, 0] > 1e-4``.

    Output CSV Columns
    ------------------
    ``filename``, ``category`` (``con_relleno`` / ``sin_relleno``),
    ``T_max``, ``T_min``, ``T_ambient``, ``T_surface_max``,
    ``duration_hours``, ``pct_charge``, ``pct_discharge``,
    ``pct_standby``, ``flow_indicator_mean``, ``notes``.

    Parameters
    ----------
    data_root : str
        Root directory containing ``Ensayos con relleno/`` and
        ``Ensayos sin relleno/`` subdirectories.
    output_csv : str
        Path for the output CSV file.
    subsample : int
        Subsample factor passed to ``load_experiment()``. Default 10
        for faster catalog generation.

    Returns
    -------
    None
        Writes the catalog CSV to disk.
    """
    # --- Collect .txt files ---
    txt_files: list[str] = []
    for root, _dirs, files in os.walk(data_root):
        for fname in files:
            if fname.lower().endswith(".txt"):
                txt_files.append(os.path.join(root, fname))

    total_files = len(txt_files)
    print(f"Found {total_files} .txt files in {data_root}", flush=True)

    # --- Ensure output directory exists ---
    os.makedirs(os.path.dirname(output_csv), exist_ok=True)

    # --- CSV columns ---
    fieldnames = [
        "filename", "category",
        "T_max", "T_min", "T_ambient", "T_surface_max",
        "duration_hours",
        "pct_charge", "pct_discharge", "pct_standby",
        "flow_indicator_mean",
        "notes",
    ]

    loaded_count = 0
    failed_count = 0
    rows: list[dict] = []

    for idx, fpath in enumerate(txt_files, start=1):
        fname = os.path.basename(fpath)
        print(f"Processing [{idx}/{total_files}]: {fname} ...", flush=True)

        # --- Detect category ---
        if "sin relleno" in fpath.lower():
            category = "sin_relleno"
        else:
            category = "con_relleno"

        # --- Skip 0-byte files ---
        try:
            fsize = os.path.getsize(fpath)
        except OSError:
            fsize = -1
        if fsize == 0:
            row = {
                "filename": fname,
                "category": category,
                "T_max": float("nan"),
                "T_min": float("nan"),
                "T_ambient": float("nan"),
                "T_surface_max": float("nan"),
                "duration_hours": float("nan"),
                "pct_charge": float("nan"),
                "pct_discharge": float("nan"),
                "pct_standby": float("nan"),
                "flow_indicator_mean": float("nan"),
                "notes": "load_failed: empty file (0 bytes)",
            }
            rows.append(row)
            failed_count += 1
            continue

        # --- Load experiment ---
        try:
            data = load_experiment(fpath, subsample=subsample, filter_errors=True)
        except Exception as exc:
            row = {
                "filename": fname,
                "category": category,
                "T_max": float("nan"),
                "T_min": float("nan"),
                "T_ambient": float("nan"),
                "T_surface_max": float("nan"),
                "duration_hours": float("nan"),
                "pct_charge": float("nan"),
                "pct_discharge": float("nan"),
                "pct_standby": float("nan"),
                "flow_indicator_mean": float("nan"),
                "notes": f"load_failed: {exc}",
            }
            rows.append(row)
            failed_count += 1
            continue

        T_interior = data["T_interior"]
        T_surface = data["T_surface"]
        process_vars = data["process_vars"]
        mass_flow = data["mass_flow_kg_h"]
        nt = data["n_timesteps"]

        # --- Phase classification ---
        notes_parts: list[str] = []
        notes_parts.append("duration_estimated_from_row_count_1s_per_row")
        try:
            phases, _transitions = identify_phases(T_interior, process_vars)
            phase_ok = True
        except Exception as exc:
            phases = np.array([], dtype=str)
            phase_ok = False
            notes_parts.append(f"phase_classification_failed: {exc}")

        # --- Compute metrics ---
        # T_max: nanmax across all interior sensors
        T_max_val = float(np.nanmax(T_interior)) if nt > 0 else float("nan")

        # T_min: nanmin using only finite values
        finite_interior = T_interior[np.isfinite(T_interior)]
        T_min_val = float(np.min(finite_interior)) if finite_interior.size > 0 else float("nan")

        # T_ambient: mean of T_surface[:, 0:5] during standby,
        #   or overall if no standby
        standby_mask = (phases == "standby") if phase_ok and phases.size > 0 else None
        if standby_mask is not None and np.any(standby_mask):
            T_amb_candidates = T_surface[standby_mask, 0:5]
        else:
            T_amb_candidates = T_surface[:, 0:5]
        T_ambient_val = float(np.nanmean(T_amb_candidates))

        # T_surface_max
        T_surface_max_val = float(np.nanmax(T_surface)) if nt > 0 else float("nan")

        # duration_hours: assume 1 row ~ 1 second
        duration_hours = nt / 3600.0

        # Phase percentages
        n_total = nt if nt > 0 else 1
        if phase_ok and phases.size > 0:
            pct_charge_val = np.sum(phases == "charge") / n_total * 100.0
            pct_discharge_val = np.sum(phases == "discharge_forced") / n_total * 100.0
            pct_standby_val = np.sum(phases == "standby") / n_total * 100.0
        else:
            pct_charge_val = float("nan")
            pct_discharge_val = float("nan")
            pct_standby_val = float("nan")

        # Flow indicator mean: mean of mass_flow_kg_h where flow > 0
        flow_on_mask = process_vars[:, 0] > 1e-4
        if np.any(flow_on_mask):
            flow_mean_val = float(np.nanmean(mass_flow[flow_on_mask]))
        else:
            flow_mean_val = float("nan")

        row = {
            "filename": fname,
            "category": category,
            "T_max": round(T_max_val, 1) if np.isfinite(T_max_val) else float("nan"),
            "T_min": round(T_min_val, 1) if np.isfinite(T_min_val) else float("nan"),
            "T_ambient": round(T_ambient_val, 1) if np.isfinite(T_ambient_val) else float("nan"),
            "T_surface_max": round(T_surface_max_val, 1) if np.isfinite(T_surface_max_val) else float("nan"),
            "duration_hours": round(duration_hours, 1),
            "pct_charge": round(pct_charge_val, 1) if np.isfinite(pct_charge_val) else float("nan"),
            "pct_discharge": round(pct_discharge_val, 1) if np.isfinite(pct_discharge_val) else float("nan"),
            "pct_standby": round(pct_standby_val, 1) if np.isfinite(pct_standby_val) else float("nan"),
            "flow_indicator_mean": round(flow_mean_val, 2) if np.isfinite(flow_mean_val) else float("nan"),
            "notes": "; ".join(notes_parts) if notes_parts else "",
        }
        rows.append(row)
        loaded_count += 1

    # --- Write CSV ---
    with open(output_csv, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)

    # --- Summary ---
    print(f"--- Catalog complete ---", flush=True)
    print(f"  Total .txt files found: {total_files}", flush=True)
    print(f"  Successfully loaded:    {loaded_count}", flush=True)
    print(f"  Failed to load:         {failed_count}", flush=True)
    print(f"  Output CSV:             {output_csv}", flush=True)


# =============================================================================
# Private helpers
# =============================================================================

def _fill_nan_forward_backward(x: np.ndarray) -> np.ndarray:
    """Fill NaN values using forward-fill then backward-fill.

    If all values are NaN, returns the input unchanged.

    Parameters
    ----------
    x : np.ndarray, shape (n,)
        Input array that may contain NaN.

    Returns
    -------
    np.ndarray, shape (n,)
        Array with NaN values filled.
    """
    if not np.any(np.isnan(x)):
        return x.copy()

    result = x.copy()
    # Forward fill
    mask = np.isnan(result)
    idx = np.where(~mask)[0]
    if idx.size == 0:
        # All NaN — nothing to fill
        return result
    # Fill leading NaN with first valid value
    result[:idx[0]] = result[idx[0]]
    # Forward fill interior
    for i in range(1, len(result)):
        if np.isnan(result[i]):
            result[i] = result[i - 1]
    return result


def _merge_short_blocks(phases: np.ndarray, min_duration: int = 60) -> np.ndarray:
    """Merge phase blocks shorter than min_duration into the longer
    neighboring block's phase label.

    Parameters
    ----------
    phases : np.ndarray of str, shape (nt,)
        Phase labels per timestep from Step 5.
    min_duration : int
        Minimum number of samples for a block to be kept.

    Returns
    -------
    np.ndarray of str, shape (nt,)
        Phases with short blocks merged.
    """
    nt = len(phases)
    if nt == 0:
        return phases.copy()

    result = phases.copy()
    total_merged = 0
    n_initial_blocks = 0
    first_pass = True
    MAX_ITER = 100  # safety cap

    for _ in range(MAX_ITER):
        # --- Build block list from current result ---
        change_mask_blocks = result[:-1] != result[1:]
        transition_idx = np.where(change_mask_blocks)[0] + 1

        n_blocks = len(transition_idx) + 1
        if first_pass:
            n_initial_blocks = n_blocks
            print(f"  _merge_short_blocks: found {n_initial_blocks} blocks total", flush=True)
            first_pass = False

        blocks = []
        for i in range(n_blocks):
            start = 0 if i == 0 else transition_idx[i - 1]
            end = (nt - 1) if i == n_blocks - 1 else (transition_idx[i] - 1)
            length = end - start + 1
            label = result[start]
            blocks.append((start, end, length, label))

        # --- Identify short blocks ---
        is_short = np.array([blk[2] < min_duration for blk in blocks], dtype=bool)

        if not np.any(is_short):
            if total_merged == 0:
                print(
                    f"  _merge_short_blocks: no short blocks — all {n_blocks} keep. Nothing merged.",
                    flush=True,
                )
            break

        # Degenerate case: every block is short — collapse to majority label
        if np.all(is_short):
            label = blocks[0][3]  # first block's label
            result[:] = label
            total_merged += n_blocks
            print(
                f"  _merge_short_blocks: all {n_blocks} blocks short — collapsed to '{label}'.",
                flush=True,
            )
            break

        # --- Merge short blocks in this pass ---
        n_merged_this_pass = 0
        for i in range(n_blocks):
            if not is_short[i]:
                continue
            start, end, _length, _label = blocks[i]
            if i == 0:
                neighbor_label = blocks[1][3]
            elif i == n_blocks - 1:
                neighbor_label = blocks[-2][3]
            else:
                left_len = blocks[i - 1][2]
                right_len = blocks[i + 1][2]
                if right_len > left_len:
                    neighbor_label = blocks[i + 1][3]
                else:
                    neighbor_label = blocks[i - 1][3]
            result[start:end + 1] = neighbor_label
            n_merged_this_pass += 1

        total_merged += n_merged_this_pass

        if n_merged_this_pass == 0:
            break

    # --- Count final blocks ---
    change_mask_after = result[:-1] != result[1:]
    n_final = int(np.sum(change_mask_after)) + 1

    if total_merged > 0:
        print(
            f"  _merge_short_blocks: merged {total_merged} short blocks (across passes). "
            f"{n_final} blocks remain (was {n_initial_blocks}).",
            flush=True,
        )
    return result
