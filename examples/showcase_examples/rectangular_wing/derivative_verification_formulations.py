#!/usr/bin/env python3
"""Verify rectangular-wing objective gradients across parameterization formulations.

At one variation's initial design point, compare CSDL/JAX total derivatives of
the scalar ``CD_total`` objective with centered finite differences for every
selected design-variable component. No optimization is run.

The default variation is ``aerostructural`` and the default formulation set is
all names in ``VALID_FORMULATIONS``. In the current model builder, ``mdf`` and
``ar_area`` follow the same implementation branch; both are included so the
verification covers the public formulation names.

Examples
--------
Run all formulations at the aerostructural initial point::

    python examples/showcase_examples/rectangular_wing/derivative_verification_formulations.py

Run only the explicit chord/span formulation, or use another variation::

    python examples/showcase_examples/rectangular_wing/derivative_verification_formulations.py --formulations chord_span
    python examples/showcase_examples/rectangular_wing/derivative_verification_formulations.py --variation chord_profile

Regenerate the plot from saved results::

    python examples/showcase_examples/rectangular_wing/derivative_verification_formulations.py --figures-only
"""

from __future__ import annotations

import os
os.environ["JAX_PLATFORMS"] = "cpu"
os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib-cache-rect-wing-derivatives")

import sys
import time
import pickle
import argparse
from typing import Any

import numpy as np
import matplotlib.pyplot as plt


script_dir = os.path.dirname(os.path.abspath(__file__))
if script_dir not in sys.path:
    sys.path.insert(0, script_dir)

# Import the variation module through its benchmark runner so its NumPy pickle
# compatibility setup runs before the cached CAD geometry is loaded.
import run_benchmark_variations as benchmark_runner

# Some installed NumPy versions expose numpy._core but omit its numeric alias,
# while the cached geometry pickle refers to numpy._core.numeric.
import numpy.core.numeric as numpy_numeric
sys.modules["numpy._core.numeric"] = numpy_numeric
if "numpy._core" in sys.modules:
    setattr(sys.modules["numpy._core"], "numeric", numpy_numeric)

from ex_rectangular_wing_variations import VALID_FORMULATIONS, VALID_VARIATIONS

import jax
import csdl_alpha as csdl

jax.config.update("jax_enable_x64", True)


DEFAULT_STEP_SIZES = np.logspace(-11, -1, 15)
FORMULATION_STYLE = {
    "ar_area": {"color": "#1f4e79", "marker": "o", "linestyle": "-"},
    "mdf": {"color": "#7a5195", "marker": "s", "linestyle": "--"},
    "chord_span": {"color": "#d9534f", "marker": "^", "linestyle": "-"},
    "sand": {
        "color": "#16a085",
        "marker": "D",
        "linestyle": "--",
        "markerfacecolor": "none",
        "markeredgecolor": "#16a085",
    },
    "direct_manipulation": {"color": "#d18b00", "marker": "P", "linestyle": "-"},
}


def _cache_path(variation: str, formulation: str) -> str:
    return os.path.join(
        script_dir,
        f"derivative_verification_formulations_{variation}_{formulation}.pkl",
    )


def _objective_value(sim: Any, objective: Any) -> float:
    outputs = sim.run()
    values = np.asarray(outputs[objective], dtype=np.float64).reshape(-1)
    if values.size != 1:
        raise ValueError(f"Expected scalar CD_total objective, got shape {values.shape}.")
    return float(values[0])


def run_single_formulation(
    variation: str,
    formulation: str,
    step_sizes: np.ndarray,
) -> dict[str, Any]:
    """Build one model and verify d(CD_total)/d(DVs) at its declared initial point."""
    print("=" * 84)
    print(f"OBJECTIVE DERIVATIVE CHECK: variation={variation} | formulation={formulation}")
    print("=" * 84)

    t_build_start = time.perf_counter()
    obj_scaler = benchmark_runner.VARIATION_DEFAULTS[variation]["obj_scaler"]
    model_sim, design_variables, outputs, _, _ = benchmark_runner.build_variation_model(
        variation=variation,
        formulation=formulation,
        obj_scaler=obj_scaler,
    )
    build_time = time.perf_counter() - t_build_start

    objective = outputs["CD_total"]
    dv_names = list(design_variables)
    dv_vars = [design_variables[name].variable for name in dv_names]
    x0_by_name = {
        name: np.asarray(dv.variable.value, dtype=np.float64).copy()
        for name, dv in design_variables.items()
    }
    x0_sizes = [int(x0_by_name[name].size) for name in dv_names]
    x0_flat = np.concatenate([x0_by_name[name].reshape(-1) for name in dv_names])
    fd_scales = np.maximum(np.abs(x0_flat), 1.0)

    # The builder's simulator publishes many diagnostics. Use a second simulator
    # with only the requested objective so total-derivative work stays focused.
    objective_sim = csdl.experimental.JaxSimulator(
        recorder=model_sim.recorder,
        additional_inputs=dv_vars,
        additional_outputs=[objective],
        gpu=False,
        f64=True,
    )
    del model_sim

    for name, dv_var in zip(dv_names, dv_vars):
        objective_sim[dv_var] = x0_by_name[name]

    t_forward_start = time.perf_counter()
    objective_x0 = _objective_value(objective_sim, objective)
    forward_time = time.perf_counter() - t_forward_start

    t_ad_start = time.perf_counter()
    totals = objective_sim.compute_totals()
    ad_time = time.perf_counter() - t_ad_start
    g_ad = np.concatenate([
        np.asarray(totals[(objective, dv_var)], dtype=np.float64).reshape(-1)
        for dv_var in dv_vars
    ])
    if g_ad.size != x0_flat.size:
        raise RuntimeError(
            f"Objective gradient has {g_ad.size} components, expected {x0_flat.size}."
        )
    ad_norm = float(np.linalg.norm(g_ad))

    print(f"Built model in {build_time:.2f} s; initial objective CD_total={objective_x0:.10e}")
    print(f"Forward compile/evaluation: {forward_time:.2f} s | AD compile/evaluation: {ad_time:.2f} s")
    print("Initial design variables and objective-gradient components:")
    cursor = 0
    for name, size in zip(dv_names, x0_sizes):
        values = x0_by_name[name].reshape(-1)
        grads = g_ad[cursor:cursor + size]
        for k, (value, grad) in enumerate(zip(values, grads)):
            suffix = f"[{k}]" if size > 1 else ""
            print(f"  {name}{suffix:>4s}: x0={value:+.8e} | dCD_total/dx={grad:+.8e}")
        cursor += size

    rel_errors: list[float] = []
    max_component_errors: list[float] = []
    fd_gradients: list[np.ndarray] = []
    t_fd_start = time.perf_counter()

    # Initial values can lie on optimizer bounds (for example taper controls at
    # 1.0). These centered probes intentionally evaluate the smooth objective
    # graph on both sides of x0, even if one side is outside the optimizer bounds.
    for h in step_sizes:
        g_fd = np.empty_like(g_ad)
        cursor = 0
        for name, dv_var, size in zip(dv_names, dv_vars, x0_sizes):
            x0_var = x0_by_name[name]
            flat0 = x0_var.reshape(-1)
            for k in range(size):
                delta = float(h * fd_scales[cursor + k])
                x_plus = flat0.copy()
                x_minus = flat0.copy()
                x_plus[k] += delta
                x_minus[k] -= delta

                objective_sim[dv_var] = x_plus.reshape(dv_var.shape)
                f_plus = _objective_value(objective_sim, objective)
                objective_sim[dv_var] = x_minus.reshape(dv_var.shape)
                f_minus = _objective_value(objective_sim, objective)
                g_fd[cursor + k] = (f_plus - f_minus) / (2.0 * delta)

            objective_sim[dv_var] = x0_var
            cursor += size

        difference = g_ad - g_fd
        if np.all(np.isfinite(g_fd)) and np.all(np.isfinite(g_ad)):
            rel_error = float(np.linalg.norm(difference) / max(ad_norm, 1.0e-30))
            denominators = np.maximum(np.abs(g_ad), 1.0e-12 * max(ad_norm, 1.0e-30))
            max_component_error = float(np.max(np.abs(difference) / denominators))
        else:
            rel_error = np.nan
            max_component_error = np.nan
        rel_errors.append(rel_error)
        max_component_errors.append(max_component_error)
        fd_gradients.append(g_fd)
        print(
            f"  h={h:.3e} | relative gradient error={rel_error:.4e} "
            f"| max component relative error={max_component_error:.4e}"
        )

    fd_time = time.perf_counter() - t_fd_start
    # Leave the simulator at the requested initial design point.
    for name, dv_var in zip(dv_names, dv_vars):
        objective_sim[dv_var] = x0_by_name[name]
    _objective_value(objective_sim, objective)

    rel_errors_arr = np.asarray(rel_errors, dtype=np.float64)
    finite = np.isfinite(rel_errors_arr)
    best_idx = int(np.nanargmin(rel_errors_arr)) if np.any(finite) else 0
    result = {
        "variation": variation,
        "formulation": formulation,
        "objective_name": "CD_total",
        "objective_x0": objective_x0,
        "dv_names": dv_names,
        "dv_initial_values": x0_by_name,
        "dv_sizes": x0_sizes,
        "ad_gradient": g_ad,
        "ad_gradient_norm": ad_norm,
        "step_sizes": np.asarray(step_sizes, dtype=np.float64),
        "fd_gradients": np.asarray(fd_gradients, dtype=np.float64),
        "relative_errors": rel_errors_arr,
        "max_component_relative_errors": np.asarray(max_component_errors, dtype=np.float64),
        "minimum_relative_error": float(rel_errors_arr[best_idx]),
        "best_step_size": float(step_sizes[best_idx]),
        "timings_s": {
            "build": build_time,
            "forward_compile_eval": forward_time,
            "ad_compile_eval": ad_time,
            "finite_difference_sweep": fd_time,
        },
    }

    path = _cache_path(variation, formulation)
    with open(path, "wb") as f:
        pickle.dump(result, f)
    print(f"Saved result: {path} (finite-difference sweep: {fd_time:.2f} s)\n")
    return result


def load_cached_results(variation: str, formulations: list[str]) -> dict[str, dict[str, Any]]:
    results = {}
    for formulation in formulations:
        path = _cache_path(variation, formulation)
        if os.path.exists(path):
            with open(path, "rb") as f:
                results[formulation] = pickle.load(f)
    if not results:
        raise FileNotFoundError(f"No cached derivative results found for variation '{variation}'.")
    return results


def print_summary(results: dict[str, dict[str, Any]]) -> None:
    print("\n" + "=" * 102)
    print("INITIAL-POINT OBJECTIVE DERIVATIVE SUMMARY (CD_total)")
    print("=" * 102)
    print(f"{'Formulation':24s} | {'Scalars':>7s} | {'CD_total(x0)':>15s} | {'||g_AD||':>12s} | {'Min rel err':>12s} | {'Best h':>10s}")
    print("-" * 102)
    for formulation in VALID_FORMULATIONS:
        if formulation not in results:
            continue
        result = results[formulation]
        n_scalars = int(sum(result["dv_sizes"]))
        print(
            f"{formulation:24s} | {n_scalars:7d} | {result['objective_x0']:15.7e} | "
            f"{result['ad_gradient_norm']:12.4e} | {result['minimum_relative_error']:12.4e} | "
            f"{result['best_step_size']:10.2e}"
        )
    print("=" * 102 + "\n")


FORMULATION_LABELS = {
    "ar_area": "Implicit (RS)",
    "mdf": "Implicit (RS)",
    "chord_span": "Explicit",
    "sand": "Implicit (FS)",
    "direct_manipulation": "Direct Manipulation",
}


def generate_plot(variation: str, results: dict[str, dict[str, Any]]) -> str:
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Helvetica", "Arial", "Liberation Sans"],
        "font.size": 10,
        "axes.labelsize": 11,
        "axes.titlesize": 12,
        "legend.fontsize": 9,
        "axes.linewidth": 0.8,
    })
    fig, ax = plt.subplots(figsize=(7.8, 5.0), dpi=250)
    for formulation in VALID_FORMULATIONS:
        if formulation not in results:
            continue
        if formulation == "mdf" and "ar_area" in results:
            # These public names currently route through the same model branch
            # and produce exactly the same derivative curve.
            continue
        result = results[formulation]
        h = np.asarray(result["step_sizes"], dtype=np.float64)
        error = np.asarray(result["relative_errors"], dtype=np.float64)
        order = np.argsort(h)
        if order.size > 2:
            order = order[2:]
        h = h[order]
        error = error[order]
        mask = np.isfinite(error) & (error > 0.0)
        if not np.any(mask):
            continue
        style = FORMULATION_STYLE[formulation]
        label = FORMULATION_LABELS.get(formulation, formulation)
        ax.loglog(
            h[mask], error[mask],
            color=style["color"],
            marker=style["marker"],
            linestyle=style["linestyle"],
            markersize=5.2,
            markerfacecolor=style.get("markerfacecolor", style["color"]),
            markeredgecolor=style.get("markeredgecolor", "white"),
            markeredgewidth=0.5,
            linewidth=1.7,
            label=label,
        )

    ax.set_xlabel("Relative finite-difference step, h")
    ax.set_ylabel("Relative gradient error")
    ax.grid(True, which="major", linestyle="--", alpha=0.35, color="#aeb7bf")
    ax.grid(True, which="minor", linestyle=":", alpha=0.2, color="#c8cfd5")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="upper center", frameon=True, facecolor="white", edgecolor="#d0d0d0", framealpha=0.95)
    fig.tight_layout()

    png_path = os.path.join(script_dir, f"derivative_verification_formulations_{variation}.png")
    pdf_path = os.path.join(script_dir, f"derivative_verification_formulations_{variation}.pdf")
    fig.savefig(png_path, bbox_inches="tight", dpi=250)
    fig.savefig(pdf_path, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved derivative comparison plot: {png_path}")
    return png_path


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Compare initial-point CD_total derivatives across rectangular-wing formulations."
    )
    parser.add_argument(
        "--variation",
        choices=list(VALID_VARIATIONS),
        default="aerostructural",
        help="Rectangular-wing problem variation to build (default: aerostructural).",
    )
    parser.add_argument(
        "--formulations",
        nargs="+",
        choices=["all", *VALID_FORMULATIONS],
        default=["all"],
        help="One or more formulations, or 'all' (default).",
    )
    parser.add_argument(
        "--step-sizes",
        nargs="+",
        type=float,
        default=DEFAULT_STEP_SIZES.tolist(),
        help="Positive relative finite-difference steps; default sweeps 1e-11 through 1e-1.",
    )
    parser.add_argument(
        "--figures-only",
        action="store_true",
        help="Regenerate the plot and summary from cached result files.",
    )
    args = parser.parse_args()

    step_sizes = np.asarray(args.step_sizes, dtype=np.float64)
    if step_sizes.ndim != 1 or step_sizes.size == 0 or np.any(~np.isfinite(step_sizes)) or np.any(step_sizes <= 0.0):
        raise ValueError("--step-sizes must be a non-empty list of finite positive values.")
    formulations = list(VALID_FORMULATIONS) if "all" in args.formulations else args.formulations

    if args.figures_only:
        results = load_cached_results(args.variation, formulations)
    else:
        results = {}
        for formulation in formulations:
            results[formulation] = run_single_formulation(
                variation=args.variation,
                formulation=formulation,
                step_sizes=step_sizes,
            )

    if "ar_area" in results and "mdf" in results:
        print("Note: the current model builder routes 'ar_area' and 'mdf' through the same implementation branch.")
    print_summary(results)
    generate_plot(args.variation, results)


if __name__ == "__main__":
    main()
