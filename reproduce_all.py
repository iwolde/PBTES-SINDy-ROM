#!/usr/bin/env python3
"""Master Reproduction Runner for SINDy / ALTAYR Thermal Energy Storage Project.

Orchestrates sequential reproduction of all figures (1-14) and tables (1-9) in draft.tex:
    Step 01: POD Analysis & Coherent Structures (Figures 4-7, Table 3)
    Step 02: Path A Modal POD-SINDy & r=1 Refinement (Figures 8-9, Table 4)
    Step 03: Path B 1D Area-Weighted PDE-SINDy (Figure 10, Tables 1, 5, 6)
    Step 04: Path C 2D Strong-Form PDE & Galerkin ROM (Figure 13, Table 9 Path C)
    Step 05: Path D 2D Weak-Form WENDy & Galerkin ROM (Figures 11-13, Tables 7, 9)
    Step 06: Multi-Campaign Generalization across 22 Runs (Figure 14, Table 8)
    Step 07: Diagnostic Analysis & Spatial Bias Decomposition (Figure 3, Table 2)
    Step 08: Master Generator & Audit for All Figures (1-14) & Tables (1-9)
    Step 09: Canonical Verification of Error Reductions (45.2%, 20.3%, 6.0%)

CLI Usage:
    python reproduce_all.py --all                # Run complete reproduction pipeline (default)
    python reproduce_all.py --step 5             # Run a single step (e.g. Step 05: Path D WENDy)
    python reproduce_all.py --use-cached         # Fast mode using precomputed artifacts (< 30 s)
    python reproduce_all.py --from-raw           # Full recomputation from raw ALTAYR text files
"""
from __future__ import annotations

import argparse
import importlib.util
import os
import sys
import time
from pathlib import Path
from typing import Callable, Dict, List, Tuple

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

STEPS = [
    (1, "01_reproduce_pod_analysis.py", "POD Analysis & Energy Spectrum (Figs 4-7, Tab 3)"),
    (2, "02_reproduce_path_a_modal_sindy.py", "Path A Modal POD-SINDy & r=1 Refinement (Figs 8-9, Tab 4)"),
    (3, "03_reproduce_path_b_1d_pde_sindy.py", "Path B 1D Area-Weighted PDE-SINDy (Fig 10, Tabs 1, 5, 6)"),
    (4, "04_reproduce_path_c_2d_strong_pde.py", "Path C 2D Strong-Form PDE & Galerkin ROM (Fig 13, Tab 9)"),
    (5, "05_reproduce_path_d_2d_weak_wendy_galerkin.py", "Path D 2D Weak-Form WENDy & Galerkin ROM (Figs 11-13, Tabs 7, 9)"),
    (6, "06_reproduce_multicampaign_generalization.py", "Multi-Campaign Generalization across 22 Runs (Fig 14, Tab 8)"),
    (7, "07_reproduce_diagnostic_analysis.py", "Diagnostic Analysis & Spatial Bias (Fig 3, Tab 2)"),
    (8, "08_generate_all_figures_and_tables.py", "Master Generator & Audit for All Figures & Tables"),
    (9, "09_verify_benchmarks_and_reductions.py", "Verification of Canonical Error Reductions (45.2%, 20.3%, 6.0%)"),
]


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments for master reproduction runner."""
    parser = argparse.ArgumentParser(
        description="Master reproduction runner for SINDy / ALTAYR PBTES paper results."
    )
    parser.add_argument(
        "--step",
        type=int,
        choices=[s[0] for s in STEPS],
        help="Run a specific step number (1 to 9).",
    )
    parser.add_argument(
        "--all",
        action="store_true",
        default=True,
        help="Run all steps 01-09 sequentially (default: True).",
    )
    parser.add_argument(
        "--use-cached",
        action="store_true",
        default=True,
        help="Use cached models/artifacts if raw data is unavailable (default: True).",
    )
    parser.add_argument(
        "--from-raw",
        action="store_true",
        help="Force recomputation from raw experimental datasets.",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=str(PROJECT_ROOT / "output" / "figures"),
        help="Directory to save generated figures.",
    )
    parser.add_argument(
        "--dpi",
        type=int,
        default=300,
        help="Resolution in DPI for figure export (default: 300).",
    )
    return parser.parse_args()


def run_script_module(script_filename: str, extra_args: List[str]) -> int:
    """Import and execute the main() function of a reproduction script."""
    script_path = PROJECT_ROOT / "scripts" / script_filename
    if not script_path.exists():
        print(f"[ERROR] Script not found: {script_path}", file=sys.stderr)
        return 1

    spec = importlib.util.spec_from_file_location("step_module", str(script_path))
    if spec is None or spec.loader is None:
        print(f"[ERROR] Could not load spec for: {script_path}", file=sys.stderr)
        return 1

    module = importlib.util.module_from_spec(spec)
    saved_argv = sys.argv
    try:
        sys.argv = [str(script_path)] + extra_args
        spec.loader.exec_module(module)
        if hasattr(module, "main"):
            ret = module.main()
            return int(ret) if ret is not None else 0
        return 0
    except SystemExit as e:
        return int(e.code) if isinstance(e.code, int) else 0
    except Exception as e:
        print(f"[ERROR] Exception occurred in {script_filename}: {e}", file=sys.stderr)
        import traceback
        traceback.print_exc()
        return 1
    finally:
        sys.argv = saved_argv


def print_banner() -> None:
    """Print master reproduction header banner."""
    print("=" * 90)
    print("   ALTAYR PBTES DATA-DRIVEN REDUCED-ORDER MODELING REPRODUCTION RUNNER")
    print("   Project: Reduced-Order Modeling of the ALTAYR Packed-Bed Thermal Energy Storage")
    print("            From Modal POD-SINDy to 2D Cylindrical Weak-Form WENDy and Galerkin ROMs")
    print("=" * 90)


def main() -> int:
    """Execute reproduction suite."""
    args = parse_args()
    print_banner()

    extra_args = []
    if args.from_raw:
        extra_args.append("--from-raw")
    elif args.use_cached:
        extra_args.append("--use-cached")
    if args.output_dir:
        extra_args.extend(["--output-dir", args.output_dir])
    if args.dpi:
        extra_args.extend(["--dpi", str(args.dpi)])

    steps_to_run = [s for s in STEPS if (args.step is None or s[0] == args.step)]

    results: List[Tuple[int, str, str, float, str]] = []
    start_total = time.time()

    for step_num, filename, description in steps_to_run:
        print(f"\n>>> EXECUTING STEP {step_num:02d}: {description}")
        t0 = time.time()
        ret = run_script_module(filename, extra_args)
        elapsed = time.time() - t0
        status = "PASS" if ret == 0 else "FAIL"
        results.append((step_num, filename, description, elapsed, status))
        if ret != 0:
            print(f"[ERROR] Step {step_num:02d} failed with exit code {ret}!")
            break

    total_time = time.time() - start_total

    print("\n" + "=" * 90)
    print("  REPRODUCTION EXECUTION SUMMARY")
    print("=" * 90)
    print(f"  {'Step':<6} | {'Status':<8} | {'Time [s]':<10} | {'Description':<56}")
    print("-" * 90)
    all_pass = True
    for step_num, filename, desc, el, st in results:
        print(f"  {step_num:02d}     | {st:<8} | {el:<10.2f} | {desc:<56}")
        if st != "PASS":
            all_pass = False
    print("-" * 90)
    print(f"  Total Execution Time: {total_time:.2f} s | Overall Status: {'SUCCESS (ALL PASS)' if all_pass else 'FAILED'}")
    print("=" * 90)
    return 0 if all_pass else 1


if __name__ == "__main__":
    sys.exit(main())
