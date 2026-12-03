#!/usr/bin/env python3
"""5-Day (120-Hour) Mesh & DV Resolution Refinement and Testing Orchestrator.

Runs a structured, memory-guarded, crash-resilient refinement & verification
campaign for `ex_rectangular_wing_to_bwb.py`:
  - Phase 0: Unit/integration pytest suite + AD/mode smoke checks + timing/RAM calibration
  - Phase 1: Frozen-design analysis mesh convergence sweep (15S..90S, 20C..100C, aux grids)
  - Phase 2: Coupled 5DV mesh-refinement optimizations (explicit, both)
  - Phase 3: Spanwise (6..10DV), chordwise (7-CP FFD), beam (29-node), and implicit DV ladders
  - Phase 4: Flagship fine-mesh run, coupled subsystems, tight KKT polish, & -1g/stall checks
  - Phase 5: Cross-mesh re-evaluation matrix on common fine reference mesh + summary plots

Features:
  - Pinned to Intel P-cores (taskset -c 0-11) with CPU-only JAX & preallocation disabled
  - Live /proc/<pid>/status VmRSS watchdog (aborts cleanly before 64 GB RAM OOM)
  - Per-case wall-clock timeout guards + automatic warm-start fallback on failure
  - Resume-safe manifest (suite_manifest.json), live dashboard (suite_status.md), & CSV logs
"""

from __future__ import annotations

import argparse
import csv
import datetime
import json
import os
import shutil
import signal
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

REPO_ROOT = Path(__file__).resolve().parents[4]
SHOWCASE_DIR = REPO_ROOT / "examples" / "showcase_examples" / "rectangular_wing"
BWB_SCRIPT = SHOWCASE_DIR / "ex_rectangular_wing_to_bwb.py"
OUTPUT_ROOT = REPO_ROOT / "rectangular_wing_to_bwb_aerostructural_optimization_outputs"
SUITE_DIR = OUTPUT_ROOT / "suite_5day_refinement"
PYTHON_BIN = "/home/andrewfletcher/anaconda3/envs/py314/bin/python"
PYTEST_BIN = "/home/andrewfletcher/anaconda3/envs/py314/bin/pytest"

# 64 GiB physical RAM -> hard watchdog ceiling at 52.0 GiB to keep desktop/OS responsive
DEFAULT_RSS_LIMIT_GIB = 52.0
OPT_CALIBRATION_RSS_LIMIT_GIB = 44.0
DEFAULT_TOTAL_BUDGET_HOURS = 120.0
PCORE_LIST = "0-11"


@dataclass
class SuiteCase:
    case_id: str
    phase: int
    mode: str  # "opt" | "eval" | "calibrate"
    env: Dict[str, str]
    timeout_hours: float
    warm_start_from: Optional[str] = None
    fallback_warm_start: Optional[str] = None
    eval_x_from: Optional[str] = None
    description: str = ""
    depends_on_calibration_mesh: Optional[str] = None
    optional_bonus: bool = False
    meta: Dict[str, Any] = field(default_factory=dict)


def _read_proc_rss_gib(pid: int) -> float:
    """Read current VmRSS of process (and direct children) in GiB from /proc."""
    total_kb = 0
    pids = [pid]
    try:
        children_file = Path(f"/proc/{pid}/task/{pid}/children")
        if children_file.exists():
            txt = children_file.read_text().strip()
            if txt:
                pids.extend(int(p) for p in txt.split() if p.isdigit())
    except Exception:
        pass
    for p in pids:
        try:
            status = Path(f"/proc/{p}/status")
            if not status.exists():
                continue
            for line in status.read_text().splitlines():
                if line.startswith("VmRSS:"):
                    parts = line.split()
                    if len(parts) >= 2:
                        total_kb += int(parts[1])
                    break
        except Exception:
            pass
    return total_kb / (1024.0 * 1024.0)


def _list_timestamp_dirs() -> set[str]:
    if not OUTPUT_ROOT.exists():
        return set()
    return {
        p.name for p in OUTPUT_ROOT.iterdir()
        if p.is_dir() and p.name[:4].isdigit() and "_" in p.name
    }


def _parse_modopt_results(out_dir: Path) -> Dict[str, Any]:
    mod_file = out_dir / "modopt_results.out"
    res: Dict[str, Any] = {}
    if not mod_file.exists():
        return res
    for line in mod_file.read_text().splitlines():
        if ":" not in line:
            continue
        k, v = line.split(":", 1)
        k, v = k.strip(), v.strip()
        if k == "Success":
            res["success"] = (v == "True")
        elif k == "Message":
            res["message"] = v
        elif k == "Objective":
            try:
                res["objective"] = float(v)
            except ValueError:
                pass
        elif k == "Feasibility":
            try:
                res["feasibility"] = float(v)
            except ValueError:
                pass
        elif k == "Optimality":
            try:
                res["optimality"] = float(v)
            except ValueError:
                pass
        elif k == "Major iterations":
            try:
                res["major_iters"] = int(v)
            except ValueError:
                pass
        elif k == "Total function evals":
            try:
                res["nfev"] = int(v)
            except ValueError:
                pass
        elif k == "Total gradient evals":
            try:
                res["ngev"] = int(v)
            except ValueError:
                pass
        elif k == "Total time":
            try:
                res["solver_time_s"] = float(v)
            except ValueError:
                pass
        elif k == "Function eval. time":
            try:
                res["fev_time_s"] = float(v)
            except ValueError:
                pass
        elif k == "Derivative eval. time":
            try:
                res["gev_time_s"] = float(v)
            except ValueError:
                pass
    if res.get("nfev", 0) > 0 and "fev_time_s" in res:
        res["sec_per_fev"] = res["fev_time_s"] / res["nfev"]
    if res.get("ngev", 0) > 0 and "gev_time_s" in res:
        res["sec_per_gev"] = res["gev_time_s"] / res["ngev"]
    return res


def _extract_npz_metrics(out_dir: Path) -> Dict[str, Any]:
    import numpy as np
    metrics: Dict[str, Any] = {}
    l_path = out_dir / "lift_and_moment_data.npz"
    if l_path.exists():
        try:
            d = np.load(l_path, allow_pickle=True)
            for k in [
                "cl_val", "cdi_val", "cdi_fourier_val", "cd_wave_val",
                "cd_viscous_val", "cd_profile_val", "d_total_val",
                "sref_val", "ar_val", "overall_geonic_margin",
                "geonic_margin", "pallet_margin", "wake_load_mismatch",
                "max_stratford", "h_max_ibl", "f_attached_min_cruise",
                "f_attached_min_ss", "static_margin_corrected",
            ]:
                if k in d:
                    val = d[k]
                    metrics[k] = float(np.asarray(val).flatten()[0])
        except Exception as exc:
            metrics["npz_read_err"] = str(exc)
    s_path = out_dir / "structural_data.npz"
    if s_path.exists():
        try:
            d = np.load(s_path, allow_pickle=True)
            if "elem_stress_ss" in d:
                metrics["max_elem_stress_mpa"] = float(np.max(d["elem_stress_ss"]) / 1e6)
        except Exception:
            pass
    return metrics


def _resolve_existing_baseline_2026_11_24() -> Optional[str]:
    cand = OUTPUT_ROOT / "2026-11-24_09.30.09.761710"
    if (cand / "x.out").exists():
        return str(cand)
    return None


def _resolve_existing_baseline_implicit_none() -> Optional[str]:
    cand = OUTPUT_ROOT / "2026-11-23_18.37.14.585712"
    if (cand / "x.out").exists():
        return str(cand)
    return None


def build_suite_cases() -> List[SuiteCase]:
    """Construct the ordered 5-day (120h) refinement & testing queue."""
    cases: List[SuiteCase] = []

    # Common baseline physics environment (Nov 24 defaults)
    base_env = {
        "JAX_PLATFORMS": "cpu",
        "XLA_PYTHON_CLIENT_PREALLOCATE": "false",
        "MALLOC_TRIM_THRESHOLD_": "131072",
        "OMP_NUM_THREADS": "12",
        "OPENBLAS_NUM_THREADS": "12",
        "MKL_NUM_THREADS": "12",
        "VISCOUS_DRAG_MODE": "ibl",
        "STALL_MODEL": "stratford_closure",
        "WAVE_DRAG_MODEL": "karman_tsien_rh",
        "WAVE_DRAG_C_CAL": "8.5",
        "SLSQP_ACC": "5.e-5",
        "RHO_SMOOTH_MAX": "40.0",
        "STRESS_CONSTRAINT_SCALER_FACTOR": "0.2",
        "SKIP_FRAMES": "1",
    }

    # ------------------------------------------------------------------
    # PHASE 0: Calibration Probes (after pytest & AD checks in main)
    # ------------------------------------------------------------------
    calib_meshes = [
        ("CAL_35S_80C", 5, 35, 80, 0.5),
        ("CAL_45S_60C", 8, 45, 60, 0.5),
        ("CAL_45S_80C", 8, 45, 80, 0.75),
        ("CAL_60S_60C", 8, 60, 60, 0.75),
        ("CAL_60S_80C", 8, 60, 80, 1.0),
    ]
    for cid, ndv, ns, nc, tout in calib_meshes:
        cases.append(SuiteCase(
            case_id=cid,
            phase=0,
            mode="calibrate",
            env={
                **base_env,
                "BWB_GEOMETRY_PARAMETERIZATION_FORMULATION": "explicit",
                "BWB_NUM_DVS": str(ndv),
                "BWB_NUM_SPANWISE_SECTIONS": str(ns),
                "BWB_NUM_CHORDWISE_PANELS": str(nc),
                "GEONIC_PAYLOAD_MODE": "both",
                "WARM_START": "0",
                "MAX_ITER": "1",
            },
            timeout_hours=tout,
            description=f"Calibration probe ({ndv}DV_{ns}S_{nc}C): compile time, t_fev, t_gev, peak RSS",
            meta={"mesh_key": f"{ns}S_{nc}C", "ndv": ndv, "ns": ns, "nc": nc},
        ))

    # ------------------------------------------------------------------
    # PHASE 1: Frozen-Design Analysis Mesh Convergence Sweep (~3.5 h)
    # ------------------------------------------------------------------
    baseline_none = _resolve_existing_baseline_2026_11_24()
    if baseline_none:
        # 1A: Spanwise sweep at 60C
        for ns in [15, 25, 35, 45, 60, 75, 90]:
            cases.append(SuiteCase(
                case_id=f"P1A_EVAL_NONE_{ns}S_60C",
                phase=1,
                mode="eval",
                env={
                    **base_env,
                    "BWB_GEOMETRY_PARAMETERIZATION_FORMULATION": "explicit",
                    "BWB_NUM_DVS": "5",
                    "BWB_NUM_SPANWISE_SECTIONS": str(ns),
                    "BWB_NUM_CHORDWISE_PANELS": "60",
                    "GEONIC_PAYLOAD_MODE": "none",
                    "SKIP_OPTIMIZATION": "1",
                    "BWB_EVAL_X_OPT": str(Path(baseline_none) / "x.out"),
                },
                timeout_hours=0.25,
                description=f"Frozen baseline (none) spanwise sweep: {ns}S_60C",
            ))
        # 1B: Chordwise sweep at 45S
        for nc in [20, 40, 50, 60, 80, 100]:
            cases.append(SuiteCase(
                case_id=f"P1B_EVAL_NONE_45S_{nc}C",
                phase=1,
                mode="eval",
                env={
                    **base_env,
                    "BWB_GEOMETRY_PARAMETERIZATION_FORMULATION": "explicit",
                    "BWB_NUM_DVS": "5",
                    "BWB_NUM_SPANWISE_SECTIONS": "45" if nc != 20 else "35",
                    "BWB_NUM_CHORDWISE_PANELS": str(nc),
                    "GEONIC_PAYLOAD_MODE": "none",
                    "SKIP_OPTIMIZATION": "1",
                    "BWB_EVAL_X_OPT": str(Path(baseline_none) / "x.out"),
                },
                timeout_hours=0.25,
                description=f"Frozen baseline (none) chordwise sweep: {nc}C",
            ))
        # 1C: Continuum super-fine anchors
        for ns, nc in [(60, 80), (75, 80)]:
            cases.append(SuiteCase(
                case_id=f"P1C_EVAL_NONE_{ns}S_{nc}C",
                phase=1,
                mode="eval",
                env={
                    **base_env,
                    "BWB_GEOMETRY_PARAMETERIZATION_FORMULATION": "explicit",
                    "BWB_NUM_DVS": "5",
                    "BWB_NUM_SPANWISE_SECTIONS": str(ns),
                    "BWB_NUM_CHORDWISE_PANELS": str(nc),
                    "GEONIC_PAYLOAD_MODE": "none",
                    "SKIP_OPTIMIZATION": "1",
                    "BWB_EVAL_X_OPT": str(Path(baseline_none) / "x.out"),
                },
                timeout_hours=0.35,
                description=f"Continuum reference eval: {ns}S_{nc}C",
            ))
        # 1D: Auxiliary discretization checks (drag strips & beam nodes)
        for ndrag, nbeam in [(50, 15), (200, 15), (100, 29), (100, 43)]:
            cases.append(SuiteCase(
                case_id=f"P1D_EVAL_AUX_D{ndrag}_B{nbeam}",
                phase=1,
                mode="eval",
                env={
                    **base_env,
                    "BWB_GEOMETRY_PARAMETERIZATION_FORMULATION": "explicit",
                    "BWB_NUM_DVS": "5",
                    "BWB_NUM_SPANWISE_SECTIONS": "35",
                    "BWB_NUM_CHORDWISE_PANELS": "60",
                    "BWB_NUM_DRAG_STRIPS": str(ndrag),
                    "BWB_NUM_BEAM_NODES": str(nbeam),
                    "GEONIC_PAYLOAD_MODE": "none",
                    "SKIP_OPTIMIZATION": "1",
                    "BWB_EVAL_X_OPT": str(Path(baseline_none) / "x.out"),
                },
                timeout_hours=0.25,
                description=f"Auxiliary discretization check: drag_strips={ndrag}, beam_nodes={nbeam}",
            ))

    # ------------------------------------------------------------------
    # PHASE 2: Coupled 5DV Mesh Refinement Optimizations (~39 h)
    # ------------------------------------------------------------------
    cases.extend([
        SuiteCase(
            case_id="M1_5DV_35S_50C_both",
            phase=2,
            mode="opt",
            env={
                **base_env,
                "BWB_GEOMETRY_PARAMETERIZATION_FORMULATION": "explicit",
                "BWB_NUM_DVS": "5",
                "BWB_NUM_SPANWISE_SECTIONS": "35",
                "BWB_NUM_CHORDWISE_PANELS": "50",
                "GEONIC_PAYLOAD_MODE": "both",
                "WARM_START": "0",
                "MAX_ITER": "250",
            },
            timeout_hours=9.0,
            description="5DV baseline anchor (35S_50C, explicit, both)",
        ),
        SuiteCase(
            case_id="M2_5DV_15S_40C_both",
            phase=2,
            mode="opt",
            env={
                **base_env,
                "BWB_GEOMETRY_PARAMETERIZATION_FORMULATION": "explicit",
                "BWB_NUM_DVS": "5",
                "BWB_NUM_SPANWISE_SECTIONS": "15",
                "BWB_NUM_CHORDWISE_PANELS": "40",
                "GEONIC_PAYLOAD_MODE": "both",
                "WARM_START": "0",
                "MAX_ITER": "250",
            },
            timeout_hours=2.5,
            description="Coarse mesh distortion check (15S_40C, explicit, both)",
        ),
        SuiteCase(
            case_id="M3_5DV_35S_40C_both",
            phase=2,
            mode="opt",
            env={
                **base_env,
                "BWB_GEOMETRY_PARAMETERIZATION_FORMULATION": "explicit",
                "BWB_NUM_DVS": "5",
                "BWB_NUM_SPANWISE_SECTIONS": "35",
                "BWB_NUM_CHORDWISE_PANELS": "40",
                "GEONIC_PAYLOAD_MODE": "both",
                "WARM_START": "0",
                "MAX_ITER": "250",
            },
            timeout_hours=6.0,
            description="Symmetric 40C chordwise anchor (35S_40C, explicit, both)",
        ),
        SuiteCase(
            case_id="M4_5DV_35S_60C_both",
            phase=2,
            mode="opt",
            env={
                **base_env,
                "BWB_GEOMETRY_PARAMETERIZATION_FORMULATION": "explicit",
                "BWB_NUM_DVS": "5",
                "BWB_NUM_SPANWISE_SECTIONS": "35",
                "BWB_NUM_CHORDWISE_PANELS": "60",
                "GEONIC_PAYLOAD_MODE": "both",
                "MAX_ITER": "180",
            },
            warm_start_from="M1_5DV_35S_50C_both",
            timeout_hours=8.5,
            description="Chordwise refinement 60C on 35S (warm from M1)",
        ),
        SuiteCase(
            case_id="M5_5DV_35S_80C_both",
            phase=2,
            mode="opt",
            env={
                **base_env,
                "BWB_GEOMETRY_PARAMETERIZATION_FORMULATION": "explicit",
                "BWB_NUM_DVS": "5",
                "BWB_NUM_SPANWISE_SECTIONS": "35",
                "BWB_NUM_CHORDWISE_PANELS": "80",
                "GEONIC_PAYLOAD_MODE": "both",
                "MAX_ITER": "140",
            },
            warm_start_from="M4_5DV_35S_60C_both",
            fallback_warm_start="M1_5DV_35S_50C_both",
            depends_on_calibration_mesh="35S_80C",
            timeout_hours=13.0,
            description="Fine chordwise optimization 80C on 35S (warm from M4)",
        ),
        SuiteCase(
            case_id="M6_5DV_45S_60C_both",
            phase=2,
            mode="opt",
            env={
                **base_env,
                "BWB_GEOMETRY_PARAMETERIZATION_FORMULATION": "explicit",
                "BWB_NUM_DVS": "5",
                "BWB_NUM_SPANWISE_SECTIONS": "45",
                "BWB_NUM_CHORDWISE_PANELS": "60",
                "GEONIC_PAYLOAD_MODE": "both",
                "MAX_ITER": "140",
            },
            warm_start_from="M4_5DV_35S_60C_both",
            fallback_warm_start="M1_5DV_35S_50C_both",
            depends_on_calibration_mesh="45S_60C",
            timeout_hours=12.0,
            description="Spanwise refinement 45S at 60C (warm from M4)",
        ),
    ])

    # ------------------------------------------------------------------
    # PHASE 3: DV Resolution Refinement Ladders (<=10 spanwise DVs, ~36 h)
    # ------------------------------------------------------------------
    cases.extend([
        SuiteCase(
            case_id="D1_6DV_35S_50C_both",
            phase=3,
            mode="opt",
            env={
                **base_env,
                "BWB_GEOMETRY_PARAMETERIZATION_FORMULATION": "explicit",
                "BWB_NUM_DVS": "6",
                "BWB_NUM_SPANWISE_SECTIONS": "35",
                "BWB_NUM_CHORDWISE_PANELS": "50",
                "GEONIC_PAYLOAD_MODE": "both",
                "MAX_ITER": "160",
            },
            warm_start_from="M1_5DV_35S_50C_both",
            timeout_hours=6.5,
            description="6DV spanwise ladder at 35S_50C (warm from M1)",
        ),
        SuiteCase(
            case_id="D2_8DV_35S_50C_both",
            phase=3,
            mode="opt",
            env={
                **base_env,
                "BWB_GEOMETRY_PARAMETERIZATION_FORMULATION": "explicit",
                "BWB_NUM_DVS": "8",
                "BWB_NUM_SPANWISE_SECTIONS": "35",
                "BWB_NUM_CHORDWISE_PANELS": "50",
                "GEONIC_PAYLOAD_MODE": "both",
                "MAX_ITER": "160",
            },
            warm_start_from="D1_6DV_35S_50C_both",
            fallback_warm_start="M1_5DV_35S_50C_both",
            timeout_hours=7.0,
            description="8DV spanwise ladder at 35S_50C (warm from D1)",
        ),
        SuiteCase(
            case_id="D3_10DV_35S_50C_both",
            phase=3,
            mode="opt",
            env={
                **base_env,
                "BWB_GEOMETRY_PARAMETERIZATION_FORMULATION": "explicit",
                "BWB_NUM_DVS": "10",
                "BWB_NUM_SPANWISE_SECTIONS": "35",
                "BWB_NUM_CHORDWISE_PANELS": "50",
                "BWB_NUM_BEAM_NODES": "29",
                "GEONIC_PAYLOAD_MODE": "both",
                "MAX_ITER": "160",
            },
            warm_start_from="D2_8DV_35S_50C_both",
            fallback_warm_start="D1_6DV_35S_50C_both",
            timeout_hours=7.5,
            description="10DV spanwise ladder at 35S_50C + 29 beam nodes (warm from D2)",
        ),
        SuiteCase(
            case_id="D5_8DV_45S_60C_both",
            phase=3,
            mode="opt",
            env={
                **base_env,
                "BWB_GEOMETRY_PARAMETERIZATION_FORMULATION": "explicit",
                "BWB_NUM_DVS": "8",
                "BWB_NUM_SPANWISE_SECTIONS": "45",
                "BWB_NUM_CHORDWISE_PANELS": "60",
                "BWB_NUM_BEAM_NODES": "29",
                "GEONIC_PAYLOAD_MODE": "both",
                "MAX_ITER": "130",
            },
            warm_start_from="M6_5DV_45S_60C_both",
            fallback_warm_start="D2_8DV_35S_50C_both",
            depends_on_calibration_mesh="45S_60C",
            timeout_hours=14.0,
            description="8DV on refined 45S_60C mesh (warm from M6)",
        ),
        SuiteCase(
            case_id="C1_6DV_35S_50C_7FFD_both",
            phase=3,
            mode="opt",
            env={
                **base_env,
                "BWB_GEOMETRY_PARAMETERIZATION_FORMULATION": "explicit",
                "BWB_NUM_DVS": "6",
                "BWB_NUM_SPANWISE_SECTIONS": "35",
                "BWB_NUM_CHORDWISE_PANELS": "50",
                "BWB_NUM_FFD_CHORDWISE": "7",
                "GEONIC_PAYLOAD_MODE": "both",
                "MAX_ITER": "150",
            },
            warm_start_from="D1_6DV_35S_50C_both",
            fallback_warm_start="M1_5DV_35S_50C_both",
            timeout_hours=7.0,
            description="Chordwise DV refinement: 7 chordwise FFD CPs (5 camber + 6 thick rows)",
        ),
        SuiteCase(
            case_id="C2_8DV_35S_50C_29Beam_both",
            phase=3,
            mode="opt",
            env={
                **base_env,
                "BWB_GEOMETRY_PARAMETERIZATION_FORMULATION": "explicit",
                "BWB_NUM_DVS": "8",
                "BWB_NUM_SPANWISE_SECTIONS": "35",
                "BWB_NUM_CHORDWISE_PANELS": "50",
                "BWB_NUM_BEAM_NODES": "29",
                "GEONIC_PAYLOAD_MODE": "both",
                "MAX_ITER": "140",
            },
            warm_start_from="D2_8DV_35S_50C_both",
            timeout_hours=6.5,
            description="Structural FEM refinement: 29 beam nodes vs 15 at 8DV_35S_50C",
        ),
    ])

    # Implicit formulation warm-start stability test (if 2026-11-23 implicit baseline exists)
    implicit_none = _resolve_existing_baseline_implicit_none()
    if implicit_none:
        cases.append(SuiteCase(
            case_id="I1_8DV_35S_50C_implicit_none",
            phase=3,
            mode="opt",
            env={
                **base_env,
                "BWB_GEOMETRY_PARAMETERIZATION_FORMULATION": "implicit",
                "BWB_NUM_DVS": "8",
                "BWB_NUM_SPANWISE_SECTIONS": "35",
                "BWB_NUM_CHORDWISE_PANELS": "50",
                "GEONIC_PAYLOAD_MODE": "none",
                "WARM_START": "1",
                "BWB_WARM_START_FOLDER": implicit_none,
                "MAX_ITER": "130",
            },
            timeout_hours=6.0,
            description="Verify warm-started 8DV implicit (none) avoids Nov 16 cold-start blowup",
        ))

    # ------------------------------------------------------------------
    # PHASE 4: Flagship Fine-Mesh Run, Subsystems & Physics Audits (~29 h)
    # ------------------------------------------------------------------
    cases.extend([
        SuiteCase(
            case_id="F1_10DV_60S_60C_both",
            phase=4,
            mode="opt",
            env={
                **base_env,
                "BWB_GEOMETRY_PARAMETERIZATION_FORMULATION": "explicit",
                "BWB_NUM_DVS": "10",
                "BWB_NUM_SPANWISE_SECTIONS": "60",
                "BWB_NUM_CHORDWISE_PANELS": "60",
                "BWB_NUM_BEAM_NODES": "29",
                "BWB_NUM_DRAG_STRIPS": "150",
                "GEONIC_PAYLOAD_MODE": "both",
                "MAX_ITER": "110",
            },
            warm_start_from="D5_8DV_45S_60C_both",
            fallback_warm_start="D3_10DV_35S_50C_both",
            depends_on_calibration_mesh="60S_60C",
            timeout_hours=20.0,
            description="Flagship production run: 10DV_60S_60C + 29 beam + 150 drag strips",
        ),
        SuiteCase(
            case_id="M7_5DV_60S_60C_both",
            phase=4,
            mode="opt",
            env={
                **base_env,
                "BWB_GEOMETRY_PARAMETERIZATION_FORMULATION": "explicit",
                "BWB_NUM_DVS": "5",
                "BWB_NUM_SPANWISE_SECTIONS": "60",
                "BWB_NUM_CHORDWISE_PANELS": "60",
                "GEONIC_PAYLOAD_MODE": "both",
                "MAX_ITER": "100",
            },
            warm_start_from="M6_5DV_45S_60C_both",
            fallback_warm_start="M4_5DV_35S_60C_both",
            depends_on_calibration_mesh="60S_60C",
            timeout_hours=15.0,
            optional_bonus=True,
            description="Bonus fine-mesh 5DV data point (60S_60C) if time budget allows",
        ),
        SuiteCase(
            case_id="S1_8DV_35S_50C_both_fullsub",
            phase=4,
            mode="opt",
            env={
                **base_env,
                "BWB_GEOMETRY_PARAMETERIZATION_FORMULATION": "explicit",
                "BWB_NUM_DVS": "8",
                "BWB_NUM_SPANWISE_SECTIONS": "35",
                "BWB_NUM_CHORDWISE_PANELS": "50",
                "GEONIC_PAYLOAD_MODE": "both",
                "GEONIC_SUBSYSTEMS": "nlg,mlg,actuators,apu",
                "MAX_ITER": "150",
            },
            warm_start_from="D2_8DV_35S_50C_both",
            fallback_warm_start="M1_5DV_35S_50C_both",
            timeout_hours=7.5,
            description="Coupled subsystems packaging (NLG, MLG, actuators, APU) at 8DV",
        ),
        SuiteCase(
            case_id="V1_8DV_45S_60C_tight_acc",
            phase=4,
            mode="opt",
            env={
                **base_env,
                "BWB_GEOMETRY_PARAMETERIZATION_FORMULATION": "explicit",
                "BWB_NUM_DVS": "8",
                "BWB_NUM_SPANWISE_SECTIONS": "45",
                "BWB_NUM_CHORDWISE_PANELS": "60",
                "BWB_NUM_BEAM_NODES": "29",
                "GEONIC_PAYLOAD_MODE": "both",
                "SLSQP_ACC": "1.e-5",
                "MAX_ITER": "60",
            },
            warm_start_from="D5_8DV_45S_60C_both",
            depends_on_calibration_mesh="45S_60C",
            timeout_hours=6.0,
            optional_bonus=True,
            description="Tight KKT polish (SLSQP_ACC=1e-5) on 8DV_45S_60C",
        ),
        SuiteCase(
            case_id="V2_8DV_35S_50C_maneuver_attach",
            phase=4,
            mode="opt",
            env={
                **base_env,
                "BWB_GEOMETRY_PARAMETERIZATION_FORMULATION": "explicit",
                "BWB_NUM_DVS": "8",
                "BWB_NUM_SPANWISE_SECTIONS": "35",
                "BWB_NUM_CHORDWISE_PANELS": "50",
                "GEONIC_PAYLOAD_MODE": "both",
                "ENFORCE_MANEUVER_ATTACHMENT_CONSTRAINT": "1",
                "F_ATTACHED_SS_MIN": "0.85",
                "MAX_ITER": "100",
            },
            warm_start_from="D2_8DV_35S_50C_both",
            timeout_hours=4.5,
            optional_bonus=True,
            description="Maneuver attachment constraint check (f_attached_ss >= 0.85)",
        ),
    ])

    return cases


def run_pytest_and_smoke(dry_run: bool = False) -> bool:
    """Phase 0 pre-flight: run pytest suite + multi-mode DIAGNOSTIC_ONLY smoke checks."""
    print("\n" + "=" * 80)
    print("PHASE 0A: RUNNING AUTOMATED PYTEST SUITE")
    print("=" * 80, flush=True)
    cmd = [
        PYTEST_BIN, "-q",
        "tests/test_signed_distance.py",
        "examples/showcase_examples/rectangular_wing/tests/",
        "--ignore=examples/showcase_examples/rectangular_wing/tests/test_geonic_sdfpack.py",
    ]
    if dry_run:
        print("[DRY-RUN]", " ".join(cmd))
        return True

    t0 = time.time()
    proc = subprocess.run(cmd, cwd=str(REPO_ROOT), capture_output=True, text=True)
    dt = time.time() - t0
    (SUITE_DIR / "phase0_pytest.log").write_text(proc.stdout + "\n" + proc.stderr)
    print(f"Pytest exited with {proc.returncode} in {dt:.1f}s")
    if proc.returncode != 0:
        print(proc.stdout[-1500:])
        print(proc.stderr[-1500:])
        return False

    print("\n" + "=" * 80)
    print("PHASE 0B: RUNNING MULTI-MODE DIAGNOSTIC_ONLY SMOKE CHECKS")
    print("=" * 80, flush=True)
    for label, extra_env in [
        ("smoke_fast_both", {"BWB_RESOLUTION": "fast", "GEONIC_PAYLOAD_MODE": "both"}),
        ("smoke_fast_subsystems", {"BWB_RESOLUTION": "fast", "GEONIC_PAYLOAD_MODE": "both", "GEONIC_SUBSYSTEMS": "nlg,mlg,actuators,apu"}),
    ]:
        env = os.environ.copy()
        env.update({
            "JAX_PLATFORMS": "cpu",
            "XLA_PYTHON_CLIENT_PREALLOCATE": "false",
            "DIAGNOSTIC_ONLY": "true",
            "SKIP_OPTIMIZATION": "1",
            "WARM_START": "0",
            **extra_env,
        })
        t_s = time.time()
        res = subprocess.run(
            ["taskset", "-c", PCORE_LIST, PYTHON_BIN, str(BWB_SCRIPT)],
            cwd=str(REPO_ROOT),
            env=env,
            capture_output=True,
            text=True,
            timeout=600,
        )
        (SUITE_DIR / f"{label}.log").write_text(res.stdout + "\n" + res.stderr)
        print(f"  {label}: rc={res.returncode} in {time.time() - t_s:.1f}s")
        if res.returncode != 0:
            print(res.stderr[-1000:])
            return False
    return True


def execute_case(
    case: SuiteCase,
    manifest: Dict[str, Any],
    rss_limit_gib: float = DEFAULT_RSS_LIMIT_GIB,
    dry_run: bool = False,
) -> Dict[str, Any]:
    """Execute one suite case with P-core pinning, RSS watchdog, and timeout."""
    log_path = SUITE_DIR / "logs" / f"{case.case_id}.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)

    env = os.environ.copy()
    env.update(case.env)

    # Resolve warm-start folder dynamically from manifest
    if case.warm_start_from:
        parent = manifest.get("cases", {}).get(case.warm_start_from, {})
        parent_dir = parent.get("output_dir")
        if parent_dir and (Path(parent_dir) / "x.out").exists():
            env["WARM_START"] = "1"
            env["BWB_WARM_START_FOLDER"] = str(parent_dir)
        elif case.fallback_warm_start:
            fb = manifest.get("cases", {}).get(case.fallback_warm_start, {})
            fb_dir = fb.get("output_dir")
            if fb_dir and (Path(fb_dir) / "x.out").exists():
                env["WARM_START"] = "1"
                env["BWB_WARM_START_FOLDER"] = str(fb_dir)
            else:
                env["WARM_START"] = "0"
        else:
            env["WARM_START"] = "0"

    if case.mode == "eval":
        eval_dir = SUITE_DIR / "evals" / case.case_id
        eval_dir.mkdir(parents=True, exist_ok=True)
        env["TARGET_OUTPUT_FOLDER"] = str(eval_dir)
        eval_x_src = env.get("BWB_EVAL_X_OPT")
        if eval_x_src and Path(eval_x_src).exists():
            import numpy as _np
            _x_hist = _np.loadtxt(eval_x_src)
            _x_last = _x_hist[-1] if _x_hist.ndim > 1 else _x_hist
            _np.savetxt(eval_dir / "x.out", _x_last.reshape(1, -1))

    cmd = ["taskset", "-c", PCORE_LIST, PYTHON_BIN, str(BWB_SCRIPT)]
    print(f"\n[{datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}] >>> START {case.case_id} (phase={case.phase}, timeout={case.timeout_hours:.2f}h)")
    print(f"    {case.description}", flush=True)

    if dry_run:
        return {
            "status": "DRY_RUN",
            "wall_s": 0.0,
            "peak_rss_gib": 0.0,
        }

    pre_dirs = _list_timestamp_dirs()
    t0 = time.time()
    peak_rss_gib = 0.0
    abort_reason = None

    with open(log_path, "w") as f_log:
        proc = subprocess.Popen(
            cmd,
            cwd=str(REPO_ROOT),
            env=env,
            stdout=f_log,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        timeout_s = case.timeout_hours * 3600.0
        while True:
            rc = proc.poll()
            rss_gib = _read_proc_rss_gib(proc.pid)
            if rss_gib > peak_rss_gib:
                peak_rss_gib = rss_gib
            elapsed = time.time() - t0
            if rc is not None:
                break
            if rss_gib > rss_limit_gib:
                abort_reason = f"OOM_GUARD ({rss_gib:.2f} GiB > {rss_limit_gib:.1f} GiB)"
                os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
                time.sleep(3.0)
                if proc.poll() is None:
                    os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
                rc = -9
                break
            if elapsed > timeout_s:
                abort_reason = f"TIMEOUT ({elapsed/3600.0:.2f}h > {case.timeout_hours:.2f}h)"
                os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
                time.sleep(3.0)
                if proc.poll() is None:
                    os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
                rc = -15
                break
            time.sleep(5.0)

    wall_s = time.time() - t0
    post_dirs = _list_timestamp_dirs()
    new_dirs = sorted(post_dirs - pre_dirs)

    out_dir: Optional[Path] = None
    if case.mode == "eval":
        out_dir = Path(env["TARGET_OUTPUT_FOLDER"])
    elif new_dirs:
        out_dir = OUTPUT_ROOT / new_dirs[-1]

    mod_info = _parse_modopt_results(out_dir) if out_dir else {}
    npz_info = _extract_npz_metrics(out_dir) if out_dir else {}

    if abort_reason:
        status = abort_reason
    elif rc != 0:
        status = f"FAILED (rc={rc})"
    elif case.mode == "opt" and mod_info.get("success") is False:
        status = f"UNCONVERGED ({mod_info.get('message', 'unknown')})"
    else:
        status = "SUCCESS"

    record = {
        "case_id": case.case_id,
        "phase": case.phase,
        "mode": case.mode,
        "status": status,
        "rc": rc,
        "wall_s": wall_s,
        "peak_rss_gib": round(peak_rss_gib, 3),
        "output_dir": str(out_dir) if out_dir else None,
        "log_path": str(log_path),
        "description": case.description,
        "meta": {
            **case.meta,
            "ndv": int(case.env.get("BWB_NUM_DVS", 5)),
            "ns": int(case.env.get("BWB_NUM_SPANWISE_SECTIONS", 35)),
            "nc": int(case.env.get("BWB_NUM_CHORDWISE_PANELS", 50)),
            "formulation": case.env.get("BWB_GEOMETRY_PARAMETERIZATION_FORMULATION", "explicit"),
            "payload": case.env.get("GEONIC_PAYLOAD_MODE", "both"),
            "ffd_chord": case.env.get("BWB_NUM_FFD_CHORDWISE", "5"),
            "beam_nodes": case.env.get("BWB_NUM_BEAM_NODES", "15"),
            "drag_strips": case.env.get("BWB_NUM_DRAG_STRIPS", "100"),
            "subsystems": case.env.get("GEONIC_SUBSYSTEMS", ""),
        },
        **mod_info,
        **npz_info,
    }
    print(
        f"<<< END {case.case_id}: {status} | wall={wall_s/3600.0:.2f}h ({wall_s:.0f}s) "
        f"| peak_rss={peak_rss_gib:.2f} GiB | obj={record.get('objective')} | feas={record.get('feasibility')}",
        flush=True,
    )
    return record


def run_phase5_cross_evaluation(
    manifest: Dict[str, Any],
    ref_mesh: tuple[int, int] = (60, 80),
    dry_run: bool = False,
) -> None:
    """Re-evaluate all converged optimal x.out vectors on a common fine reference mesh."""
    ns_ref, nc_ref = ref_mesh
    print("\n" + "=" * 80)
    print(f"PHASE 5: CROSS-MESH RE-EVALUATION ON COMMON {ns_ref}S_{nc_ref}C REFERENCE MESH")
    print("=" * 80, flush=True)

    rows = []
    for cid, rec in manifest.get("cases", {}).items():
        if rec.get("mode") != "opt" or not rec.get("output_dir"):
            continue
        x_file = Path(rec["output_dir"]) / "x.out"
        if not x_file.exists():
            continue
        # Only cross-evaluate explicit 5-CP chordwise cases cleanly unless matching FFD
        m_meta = rec.get("meta", {})
        env_eval = {
            "JAX_PLATFORMS": "cpu",
            "XLA_PYTHON_CLIENT_PREALLOCATE": "false",
            "VISCOUS_DRAG_MODE": "ibl",
            "STALL_MODEL": "stratford_closure",
            "WAVE_DRAG_MODEL": "karman_tsien_rh",
            "WAVE_DRAG_C_CAL": "8.5",
            "BWB_GEOMETRY_PARAMETERIZATION_FORMULATION": m_meta.get("formulation", "explicit"),
            "BWB_NUM_DVS": str(m_meta.get("ndv", 5)),
            "BWB_NUM_SPANWISE_SECTIONS": str(ns_ref),
            "BWB_NUM_CHORDWISE_PANELS": str(nc_ref),
            "BWB_NUM_FFD_CHORDWISE": str(m_meta.get("ffd_chord", "5")),
            "BWB_NUM_BEAM_NODES": str(m_meta.get("beam_nodes", "15")),
            "BWB_NUM_DRAG_STRIPS": str(m_meta.get("drag_strips", "100")),
            "GEONIC_PAYLOAD_MODE": m_meta.get("payload", "both"),
            "GEONIC_SUBSYSTEMS": m_meta.get("subsystems", ""),
            "SKIP_OPTIMIZATION": "1",
            "SKIP_FRAMES": "1",
            "BWB_EVAL_X_OPT": str(x_file),
        }
        eval_case = SuiteCase(
            case_id=f"P5_XEVAL_{cid}_on_{ns_ref}S_{nc_ref}C",
            phase=5,
            mode="eval",
            env=env_eval,
            timeout_hours=0.5,
            description=f"Cross-mesh eval of {cid} on {ns_ref}S_{nc_ref}C",
        )
        res = execute_case(eval_case, manifest, dry_run=dry_run)
        rows.append({"source_case": cid, **res})

    cross_csv = SUITE_DIR / "phase5_cross_mesh_matrix.csv"
    if rows:
        keys = sorted({k for r in rows for k in r.keys() if not isinstance(r[k], (dict, list))})
        with open(cross_csv, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=keys)
            w.writeheader()
            for r in rows:
                w.writerow({k: r.get(k, "") for k in keys})
        print(f"Saved cross-mesh evaluation matrix to {cross_csv}")


def write_dashboard(manifest: Dict[str, Any]) -> None:
    """Write suite_manifest.json, suite_summary.csv, and human-readable suite_status.md."""
    SUITE_DIR.mkdir(parents=True, exist_ok=True)
    manifest_path = SUITE_DIR / "suite_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, default=str))

    cases_dict = manifest.get("cases", {})
    csv_path = SUITE_DIR / "suite_summary.csv"
    cols = [
        "case_id", "phase", "mode", "status", "wall_s", "peak_rss_gib",
        "objective", "feasibility", "major_iters", "nfev", "ngev",
        "sec_per_fev", "sec_per_gev", "cl_val", "cdi_val", "cd_wave_val",
        "cd_viscous_val", "d_total_val", "sref_val", "ar_val",
        "overall_geonic_margin", "max_elem_stress_mpa", "output_dir",
    ]
    with open(csv_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for r in cases_dict.values():
            w.writerow({c: r.get(c, "") for c in cols})

    md_lines = [
        f"# 5-Day BWB Refinement Suite Status",
        f"Updated: `{datetime.datetime.now().isoformat(timespec='seconds')}`  ",
        f"Total elapsed: `{manifest.get('total_elapsed_h', 0.0):.2f} h` / `{manifest.get('budget_hours', DEFAULT_TOTAL_BUDGET_HOURS):.1f} h`\n",
        "| Case ID | Phase | Status | Wall (h) | Peak RSS (GiB) | s/gev | Iters | Obj | Feas |",
        "| :--- | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for cid, r in cases_dict.items():
        wall_h = f"{r.get('wall_s', 0.0)/3600.0:.2f}"
        rss = f"{r.get('peak_rss_gib', 0.0):.2f}"
        s_gev = f"{r.get('sec_per_gev', 0.0):.1f}" if "sec_per_gev" in r else "-"
        it = str(r.get("major_iters", "-"))
        obj = f"{r.get('objective', 0.0):.4f}" if "objective" in r else "-"
        feas = f"{r.get('feasibility', 0.0):.2e}" if "feasibility" in r else "-"
        md_lines.append(f"| `{cid}` | {r.get('phase')} | {r.get('status')} | {wall_h} | {rss} | {s_gev} | {it} | {obj} | {feas} |")

    (SUITE_DIR / "suite_status.md").write_text("\n".join(md_lines) + "\n")


def main() -> int:
    parser = argparse.ArgumentParser(description="5-day BWB mesh/DV refinement orchestrator")
    parser.add_argument("--phase", type=str, default="all", help="Phase to run: all | 0 | 1 | 2 | 3 | 4 | 5")
    parser.add_argument("--max-hours", type=float, default=DEFAULT_TOTAL_BUDGET_HOURS, help="Total wall-clock budget in hours")
    parser.add_argument("--rss-limit-gib", type=float, default=DEFAULT_RSS_LIMIT_GIB, help="Per-process RSS memory guard in GiB")
    parser.add_argument("--resume", action="store_true", help="Skip cases already marked SUCCESS in suite_manifest.json")
    parser.add_argument("--cases", nargs="*", default=None, help="Optional list of specific case_ids to run")
    parser.add_argument("--dry-run", action="store_true", help="Print plan without executing")
    args = parser.parse_args()

    SUITE_DIR.mkdir(parents=True, exist_ok=True)
    manifest_path = SUITE_DIR / "suite_manifest.json"
    if args.resume and manifest_path.exists():
        manifest = json.loads(manifest_path.read_text())
    else:
        manifest = {
            "created_at": datetime.datetime.now().isoformat(timespec="seconds"),
            "budget_hours": args.max_hours,
            "rss_limit_gib": args.rss_limit_gib,
            "calibration": {},
            "cases": {},
        }

    suite_t0 = time.time()
    target_phases = {0, 1, 2, 3, 4, 5} if args.phase == "all" else {int(args.phase)}

    if 0 in target_phases and not args.cases:
        ok_p0 = run_pytest_and_smoke(dry_run=args.dry_run)
        if not ok_p0:
            print("ERROR: Phase 0 pytest/smoke checks failed. Aborting suite.", file=sys.stderr)
            return 1

    cases = build_suite_cases()
    for case in cases:
        if case.phase not in target_phases:
            continue
        if args.cases and case.case_id not in args.cases:
            continue

        elapsed_h = (time.time() - suite_t0) / 3600.0
        if elapsed_h >= args.max_hours - 0.5:
            print(f"Budget ceiling reached ({elapsed_h:.2f}h >= {args.max_hours - 0.5:.2f}h). Stopping queue.")
            break

        if args.resume and manifest["cases"].get(case.case_id, {}).get("status") == "SUCCESS":
            print(f"Skipping completed case: {case.case_id}")
            continue

        # Enforce Phase 0 memory/timing calibration gate for heavy meshes
        if case.depends_on_calibration_mesh:
            cal_info = manifest.get("calibration", {}).get(case.depends_on_calibration_mesh)
            if cal_info and cal_info.get("peak_rss_gib", 0.0) > OPT_CALIBRATION_RSS_LIMIT_GIB:
                print(f"SKIP {case.case_id}: calibration RSS {cal_info['peak_rss_gib']:.2f} GiB > {OPT_CALIBRATION_RSS_LIMIT_GIB} GiB")
                manifest["cases"][case.case_id] = {
                    "case_id": case.case_id,
                    "phase": case.phase,
                    "mode": case.mode,
                    "status": "SKIPPED_MEMORY_GATE",
                    "wall_s": 0.0,
                    "peak_rss_gib": cal_info["peak_rss_gib"],
                }
                write_dashboard(manifest)
                continue

        # Reserve time for Phase 5 cross-evaluation if running full suite
        if case.optional_bonus and (args.max_hours - elapsed_h) < (case.timeout_hours + 6.0):
            print(f"SKIP optional bonus {case.case_id}: remaining budget {args.max_hours - elapsed_h:.2f}h insufficient.")
            continue

        rec = execute_case(case, manifest, rss_limit_gib=args.rss_limit_gib, dry_run=args.dry_run)
        manifest["cases"][case.case_id] = rec
        if case.mode == "calibrate" and "mesh_key" in case.meta:
            manifest["calibration"][case.meta["mesh_key"]] = {
                "peak_rss_gib": rec.get("peak_rss_gib", 0.0),
                "sec_per_fev": rec.get("sec_per_fev"),
                "sec_per_gev": rec.get("sec_per_gev"),
                "status": rec.get("status"),
            }
        manifest["total_elapsed_h"] = round((time.time() - suite_t0) / 3600.0, 3)
        write_dashboard(manifest)

    if 5 in target_phases:
        # Select finest memory-safe reference mesh for cross-evaluation
        cal_60_80 = manifest.get("calibration", {}).get("60S_80C", {})
        ref_mesh = (60, 80) if cal_60_80.get("peak_rss_gib", 0.0) <= args.rss_limit_gib else (45, 60)
        run_phase5_cross_evaluation(manifest, ref_mesh=ref_mesh, dry_run=args.dry_run)
        manifest["total_elapsed_h"] = round((time.time() - suite_t0) / 3600.0, 3)
        write_dashboard(manifest)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
