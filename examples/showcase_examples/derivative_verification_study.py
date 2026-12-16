#!/usr/bin/env python3
"""
Derivative Verification Study for Showcase Geometry Parameterizations
=====================================================================
Verifies end-to-end analytical total derivatives (computed via CSDL/JAX AD
through the implicit ParameterizationSolver) against central finite differences
across step sizes for all four non-BWB showcase cases:

  1. Laser-Powered UAV
  2. Quadruped Robot
  3. Lift+Cruise (Equality-Only)
  4. Lift+Cruise (With Inequality Constraints)

Output quantity differentiated:
  y(x) = || concat(flatten(c_k) for all geometry functions) ||_2

Input formulation:
  Full gradient vector g = dy/dx with respect to all native design variables
  (jax_inputs), using scale-normalized central finite-difference steps
  Delta_j = h * max(|x_0,j|, 1.0) and reporting the relative L2 gradient error:
      E_rel(h) = || g_AD - g_FD(h) ||_2 / || g_AD ||_2

Each case executes in an isolated subprocess so module-level CSDL recorder
state and LPC_ENABLE_INEQUALITIES toggles remain completely independent, while
keeping the entire study and combined V-curve figure generator in this single file.

Usage:
  python examples/showcase_examples/derivative_verification_study.py
  python examples/showcase_examples/derivative_verification_study.py --case uav
  python examples/showcase_examples/derivative_verification_study.py --figures-only
"""

import os
os.environ["JAX_PLATFORMS"] = "cpu"

import sys
import time
import pickle
import argparse
import subprocess
import numpy as np
import matplotlib.pyplot as plt


CASE_SPECS = [
    {
        "key": "uav",
        "name": "Laser-Powered UAV",
        "legend_label": "Laser-Powered UAV",
        "color": "#1f4e79",
        "marker": "o",
        "linestyle": "-",
    },
    {
        "key": "quadruped",
        "name": "Quadruped Robot",
        "legend_label": "Quadruped Robot",
        "color": "#d95f02",
        "marker": "s",
        "linestyle": "-",
    },
    {
        "key": "lpc_eq",
        "name": "Lift+Cruise (Equality)",
        "legend_label": "Lift+Cruise (Equality)",
        "color": "#2a9d8f",
        "marker": "^",
        "linestyle": "-",
    },
    {
        "key": "lpc_ineq",
        "name": "Lift+Cruise (Inequalities)",
        "legend_label": "Lift+Cruise (Inequalities)",
        "color": "#c0392b",
        "marker": "D",
        "linestyle": "--",
    },
]

DEFAULT_STEP_SIZES = np.logspace(-11, -1, 15)


def _get_cache_path(case_key: str) -> str:
    base_dir = os.path.dirname(os.path.abspath(__file__))
    return os.path.join(base_dir, f"derivative_verification_results_{case_key}.pkl")


def _build_eval_point(case_key: str, variable_names: list[str], baseline: np.ndarray) -> np.ndarray:
    """
    Construct a non-trivial, well-conditioned evaluation point x_0 for each case.
    For Lift+Cruise, uses the exact same perturbed configuration for both lpc_eq
    and lpc_ineq so that rotor-rotor clearance inequalities are actively engaged
    in lpc_ineq while remaining directly comparable to lpc_eq.
    """
    x0 = baseline.copy()
    if case_key == "uav":
        for i, name in enumerate(variable_names):
            if name == "tail_incidence_angle":
                x0[i] = baseline[i] + 2.0
            else:
                x0[i] = baseline[i] * 1.05
    elif case_key == "quadruped":
        x0 = baseline * 1.05
    elif case_key in ("lpc_eq", "lpc_ineq"):
        for i, name in enumerate(variable_names):
            if name in ("wing_area", "wing_aspect_ratio"):
                x0[i] = baseline[i] * 0.90
            elif name == "wing_tip_twist":
                x0[i] = baseline[i] + 2.0
            else:
                x0[i] = baseline[i] * 1.05
    else:
        raise ValueError(f"Unknown case key: {case_key}")
    return x0


def _load_showcase_module(case_key: str):
    """Imports the requested showcase example module and returns (geometry, recorder, jax_inputs, variable_names)."""
    base_dir = os.path.dirname(os.path.abspath(__file__))

    if case_key == "uav":
        mod_dir = os.path.join(base_dir, "laser_powered_uav")
        if mod_dir not in sys.path:
            sys.path.insert(0, mod_dir)
        import ex_laser_powered_uav as mod
        return mod, mod.geometry, mod.recorder, mod.jax_inputs, mod.variable_names

    if case_key == "quadruped":
        mod_dir = os.path.join(base_dir, "quadruped_robot")
        if mod_dir not in sys.path:
            sys.path.insert(0, mod_dir)
        import ex_quadruped_robot as mod
        return mod, mod.geometry, mod.recorder, mod.jax_inputs, mod.variable_names

    if case_key in ("lpc_eq", "lpc_ineq"):
        os.environ["LPC_ENABLE_INEQUALITIES"] = "True" if case_key == "lpc_ineq" else "False"
        if case_key == "lpc_ineq":
            os.environ["LPC_INEQ_METHOD"] = "log_barrier"
            os.environ["LPC_LINE_SEARCH"] = "True"
        mod_dir = os.path.join(base_dir, "lift_plus_cruise")
        if mod_dir not in sys.path:
            sys.path.insert(0, mod_dir)
        import ex_lift_plus_cruise as mod
        return mod, mod.geometry, mod.recorder, mod.jax_inputs, mod.variable_names

    raise ValueError(f"Unsupported case key: {case_key}")


def run_single_case(case_key: str, step_sizes: np.ndarray) -> dict:
    """Runs AD and central finite-difference verification for a single showcase case."""
    import jax
    jax.config.update("jax_enable_x64", True)
    import csdl_alpha as csdl

    spec = next(s for s in CASE_SPECS if s["key"] == case_key)
    print("=" * 76)
    print(f"DERIVATIVE VERIFICATION CASE: {spec['name']} ({case_key})")
    print("=" * 76)

    t_import_start = time.perf_counter()
    mod, geometry, recorder, jax_inputs, variable_names = _load_showcase_module(case_key)
    t_import = time.perf_counter() - t_import_start
    print(f"Imported showcase model in {t_import:.2f} s ({len(jax_inputs)} inputs).")

    # Build scalar output: Euclidean norm of all geometry B-spline coefficients
    coeff_vectors = [fn.coefficients.flatten() for fn in geometry.functions.values()]
    all_coeffs = csdl.concatenate(coeff_vectors)
    coeff_norm = csdl.norm(all_coeffs)
    coeff_norm.add_name("geometry_coefficients_l2_norm")

    baseline_values = np.array([float(np.asarray(inp.value).flatten()[0]) for inp in jax_inputs], dtype=np.float64)
    x0 = _build_eval_point(case_key, variable_names, baseline_values)
    scales = np.maximum(np.abs(x0), 1.0)

    print("Compiling JaxSimulator (forward + AD total derivatives, f64=True)...")
    t_comp_start = time.perf_counter()
    sim = csdl.experimental.JaxSimulator(
        recorder=recorder,
        additional_inputs=jax_inputs,
        additional_outputs=[coeff_norm],
        gpu=False,
        f64=True,
    )

    for j, val in enumerate(x0):
        sim[jax_inputs[j]] = np.array([val], dtype=np.float64)

    out_x0 = sim.run()
    y0 = float(np.asarray(out_x0[coeff_norm]).flatten()[0])
    t_fwd_compile = time.perf_counter() - t_comp_start

    t_ad_start = time.perf_counter()
    totals = sim.compute_totals()
    t_ad = time.perf_counter() - t_ad_start

    g_ad = np.array(
        [float(np.asarray(totals[(coeff_norm, inp)]).flatten()[0]) for inp in jax_inputs],
        dtype=np.float64,
    )
    ad_norm = float(np.linalg.norm(g_ad))

    print(f"Forward compile + eval: {t_fwd_compile:.2f} s | y(x0) = {y0:.8f}")
    print(f"AD compile + eval:      {t_ad:.2f} s | ||g_AD||_2 = {ad_norm:.8e}")
    print("\nAnalytical gradient components at x0:")
    for name, val0, sc, g_val in zip(variable_names, x0, scales, g_ad):
        print(f"  {name:25s}: x0={val0:10.4f} | scale={sc:8.4f} | dy/dx={g_val:+.8e}")

    # Check active inequality clearances for lpc_ineq if available
    ineq_margins = {}
    if case_key == "lpc_ineq" and getattr(mod, "ineq_clearance_vars", None):
        # Evaluate clearance expressions using a lightweight forward-only simulator
        # (kept separate from `sim` so compute_totals() only differentiates coeff_norm)
        clr_vars = [cvar for _, cvar, _ in mod.ineq_clearance_vars]
        sim_clr = csdl.experimental.JaxSimulator(
            recorder=recorder,
            additional_inputs=jax_inputs,
            additional_outputs=clr_vars,
            gpu=False,
            f64=True,
        )
        for j, val in enumerate(x0):
            sim_clr[jax_inputs[j]] = np.array([val], dtype=np.float64)
        clr_out = sim_clr.run()
        print("\nActive inequality clearance margins at x0:")
        for cname, cvar, cmin in mod.ineq_clearance_vars:
            cval = float(np.asarray(clr_out[cvar]).flatten()[0])
            margin = cval - cmin
            ineq_margins[cname] = margin
            print(f"  {cname:20s}: dist={cval:+.4f} m, min={cmin:.4f} m, margin={margin:+.4f} m")

    def eval_coeff_norm(x_vec: np.ndarray) -> float:
        for j, val in enumerate(x_vec):
            sim[jax_inputs[j]] = np.array([val], dtype=np.float64)
        res = sim.run()
        return float(np.asarray(res[coeff_norm]).flatten()[0])

    # Central finite-difference sweep
    print("\nSweeping central finite-difference step sizes h...")
    rel_errors = []
    max_comp_rel_errors = []
    fd_gradients = []
    valid_flags = []

    t_sweep_start = time.perf_counter()
    for h in step_sizes:
        g_fd = np.zeros_like(g_ad)
        failed = False
        for j in range(len(jax_inputs)):
            delta = h * scales[j]
            x_plus = x0.copy()
            x_minus = x0.copy()
            x_plus[j] += delta
            x_minus[j] -= delta

            y_plus = eval_coeff_norm(x_plus)
            y_minus = eval_coeff_norm(x_minus)
            if not (np.isfinite(y_plus) and np.isfinite(y_minus)):
                failed = True
                break
            g_fd[j] = (y_plus - y_minus) / (2.0 * delta)

        # Restore x0
        for j, val in enumerate(x0):
            sim[jax_inputs[j]] = np.array([val], dtype=np.float64)

        if failed:
            rel_err = np.nan
            max_comp_err = np.nan
        else:
            diff = g_ad - g_fd
            rel_err = float(np.linalg.norm(diff) / ad_norm)
            # Guard tiny AD partials when reporting max componentwise relative error
            denom = np.maximum(np.abs(g_ad), 1e-12 * ad_norm)
            max_comp_err = float(np.max(np.abs(diff) / denom))

        rel_errors.append(rel_err)
        max_comp_rel_errors.append(max_comp_err)
        fd_gradients.append(g_fd)
        valid_flags.append(not failed)
        print(f"  h = {h:.3e} | rel_err = {rel_err:.4e} | max_comp_rel_err = {max_comp_err:.4e}")

    t_sweep = time.perf_counter() - t_sweep_start
    rel_errors_arr = np.array(rel_errors, dtype=np.float64)
    finite_mask = np.isfinite(rel_errors_arr)
    best_idx = int(np.nanargmin(rel_errors_arr)) if np.any(finite_mask) else 0

    result = {
        "case_key": case_key,
        "name": spec["name"],
        "variable_names": variable_names,
        "baseline_values": baseline_values,
        "x0": x0,
        "scales": scales,
        "y0": y0,
        "g_ad": g_ad,
        "step_sizes": np.asarray(step_sizes, dtype=np.float64),
        "rel_errors": rel_errors_arr,
        "max_comp_rel_errors": np.array(max_comp_rel_errors, dtype=np.float64),
        "fd_gradients": np.array(fd_gradients, dtype=np.float64),
        "valid_flags": np.array(valid_flags, dtype=bool),
        "min_rel_error": float(rel_errors_arr[best_idx]),
        "optimal_h": float(step_sizes[best_idx]),
        "ineq_margins": ineq_margins,
        "timings": {
            "import_s": t_import,
            "fwd_compile_s": t_fwd_compile,
            "ad_compile_eval_s": t_ad,
            "fd_sweep_s": t_sweep,
        },
    }

    cache_path = _get_cache_path(case_key)
    with open(cache_path, "wb") as f:
        pickle.dump(result, f)
    print(f"\nSaved verification results to '{cache_path}' (FD sweep took {t_sweep:.2f} s).")
    print(f"Minimum relative gradient error: {result['min_rel_error']:.4e} at h = {result['optimal_h']:.3e}\n")
    return result


def generate_combined_plot(results_by_key: dict[str, dict]) -> tuple[str, str]:
    """Generates a single combined error vs. finite-difference step-size log-log figure."""
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Helvetica", "Arial", "Liberation Sans"],
        "font.size": 10,
        "axes.labelsize": 11,
        "axes.titlesize": 11.5,
        "xtick.labelsize": 9.5,
        "ytick.labelsize": 9.5,
        "legend.fontsize": 9.0,
        "mathtext.fontset": "dejavusans",
        "axes.linewidth": 0.8,
        "grid.linewidth": 0.5,
        "lines.linewidth": 1.6,
    })

    fig, ax = plt.subplots(figsize=(7.2, 4.8), dpi=300)

    all_steps = []
    for spec in CASE_SPECS:
        key = spec["key"]
        if key not in results_by_key:
            continue
        res = results_by_key[key]
        h = np.asarray(res["step_sizes"], dtype=np.float64)
        err = np.asarray(res["rel_errors"], dtype=np.float64)
        mask = np.isfinite(err) & (err > 0.0)
        all_steps.append(h[mask])
        ax.loglog(
            h[mask],
            err[mask],
            color=spec["color"],
            marker=spec["marker"],
            linestyle=spec["linestyle"],
            markersize=5.5,
            markeredgecolor="white",
            markeredgewidth=0.6,
            linewidth=1.8,
            label=spec["legend_label"],
            zorder=4,
        )

    ax.set_xlabel(r"Relative finite-difference step size, $h$", fontsize=11)
    ax.set_ylabel("Relative gradient error", fontsize=11)
    ax.grid(True, which="major", linestyle="--", alpha=0.35, color="#b0b0b0")
    ax.grid(True, which="minor", linestyle=":", alpha=0.20, color="#d0d0d0")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="upper center", frameon=True, facecolor="white", edgecolor="#d0d0d0", framealpha=0.94, ncol=1)

    plt.tight_layout()
    base_dir = os.path.dirname(os.path.abspath(__file__))
    png_path = os.path.join(base_dir, "derivative_verification_comparison.png")
    pdf_path = os.path.join(base_dir, "derivative_verification_comparison.pdf")
    plt.savefig(png_path, dpi=300, bbox_inches="tight")
    plt.savefig(pdf_path, bbox_inches="tight")
    plt.close(fig)

    print("Combined derivative verification figure saved:")
    print(f"  PNG: {png_path}")
    print(f"  PDF: {pdf_path}")
    return png_path, pdf_path


def print_summary_table(results_by_key: dict[str, dict]) -> None:
    print("\n" + "=" * 88)
    print("DERIVATIVE VERIFICATION SUMMARY (Geometry Coefficient L2 Norm vs. All Inputs)")
    print("=" * 88)
    print(f"{'Case':32s} | {'Inputs':>6s} | {'Min Rel Err':>12s} | {'Opt h':>10s} | {'Trunc Slope':>11s}")
    print("-" * 88)
    for spec in CASE_SPECS:
        key = spec["key"]
        if key not in results_by_key:
            continue
        res = results_by_key[key]
        h = res["step_sizes"]
        err = res["rel_errors"]
        best_idx = int(np.nanargmin(err))
        # Estimate log-log truncation slope on the right branch (h >= max(opt_h, 1e-3))
        right_mask = np.isfinite(err) & (err > 0.0) & (h >= max(res["optimal_h"], 1e-3))
        if np.sum(right_mask) >= 2:
            slope = float(np.polyfit(np.log10(h[right_mask]), np.log10(err[right_mask]), 1)[0])
            slope_str = f"{slope:+.2f}"
        else:
            slope_str = "N/A"
        print(
            f"{spec['name']:32s} | {len(res['variable_names']):6d} | "
            f"{res['min_rel_error']:12.3e} | {res['optimal_h']:10.2e} | {slope_str:>11s}"
        )
    print("=" * 88 + "\n")


def main():
    parser = argparse.ArgumentParser(description="Derivative verification study for lsdo_geo showcase examples.")
    parser.add_argument(
        "--case",
        choices=["all", "uav", "quadruped", "lpc_eq", "lpc_ineq"],
        default="all",
        help="Run a single case in-process, or 'all' (default) via isolated subprocesses.",
    )
    parser.add_argument(
        "--figures-only",
        action="store_true",
        help="Regenerate the combined plot from cached .pkl result files without re-running.",
    )
    args = parser.parse_args()

    if args.figures_only:
        results_by_key = {}
        for spec in CASE_SPECS:
            cache_path = _get_cache_path(spec["key"])
            if os.path.exists(cache_path):
                with open(cache_path, "rb") as f:
                    results_by_key[spec["key"]] = pickle.load(f)
        if not results_by_key:
            raise FileNotFoundError("No cached derivative verification .pkl files found.")
        print_summary_table(results_by_key)
        generate_combined_plot(results_by_key)
        return

    if args.case != "all":
        run_single_case(args.case, DEFAULT_STEP_SIZES)
        return

    # Run all 4 cases in clean, isolated subprocesses of this same file
    script_path = os.path.abspath(__file__)
    repo_root = os.path.abspath(os.path.join(os.path.dirname(script_path), "../.."))
    results_by_key = {}

    for spec in CASE_SPECS:
        key = spec["key"]
        print(f"\n>>> Launching isolated subprocess for case '{key}' ({spec['name']})...")
        t0 = time.perf_counter()
        ret = subprocess.run(
            [sys.executable, script_path, "--case", key],
            cwd=repo_root,
        )
        elapsed = time.perf_counter() - t0
        if ret.returncode != 0:
            raise RuntimeError(f"Derivative verification failed for case '{key}' (exit code {ret.returncode}).")
        print(f"<<< Completed case '{key}' in {elapsed:.2f} s.")
        with open(_get_cache_path(key), "rb") as f:
            results_by_key[key] = pickle.load(f)

    print_summary_table(results_by_key)
    generate_combined_plot(results_by_key)


if __name__ == "__main__":
    main()
