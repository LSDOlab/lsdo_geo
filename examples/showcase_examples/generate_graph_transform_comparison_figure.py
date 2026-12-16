"""
Graph Transformation Benchmark Figure Generator
===============================================
Generates publication-ready comparison figures evaluating all four showcase
geometry parameterization benchmarks WITH vs. WITHOUT CSDL EqualityInversion
graph transformation across 100 LHS samples each:
  1. Laser-Powered UAV
  2. Quadruped Robot
  3. Lift+Cruise (Equality-Only)
  4. Lift+Cruise (With Inequality Constraints)

Outputs (saved in examples/showcase_examples/):
  Individual title-less iteration histogram plots (PNG & PDF for LaTeX subfigures):
    - benchmark_graph_transform_iterations_uav.png / .pdf
    - benchmark_graph_transform_iterations_quadruped.png / .pdf
    - benchmark_graph_transform_iterations_lpc_eq.png / .pdf
    - benchmark_graph_transform_iterations_lpc_ineq.png / .pdf
  Standalone solve time comparison (PNG & PDF):
    - benchmark_graph_transform_solve_time.png / .pdf
"""

import os
import sys
import pickle
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

# Compatibility shim for pickles created across numpy 1.x / 2.x
if "numpy._core" not in sys.modules:
    try:
        import numpy._core
    except ImportError:
        import numpy.core as _core
        sys.modules["numpy._core"] = _core
        sys.modules["numpy._core.numeric"] = _core.numeric

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Helvetica", "Arial", "Liberation Sans"],
    "font.size": 10,
    "axes.labelsize": 11,
    "axes.titlesize": 11.5,
    "xtick.labelsize": 9.5,
    "ytick.labelsize": 9.5,
    "legend.fontsize": 8.5,
    "figure.titlesize": 12,
    "mathtext.fontset": "dejavusans",
    "axes.linewidth": 0.8,
    "grid.linewidth": 0.5,
    "lines.linewidth": 1.2,
})

COLOR_NO_GT = "#6c757d"
FILL_NO_GT = "#e2e6ea"
COLOR_GT = "#1f6feb"
FILL_GT = "#cfe2ff"


def load_comparison_cases():
    base_dir = os.path.dirname(os.path.abspath(__file__))
    specs = [
        {
            "key": "uav",
            "label": "Laser-Powered UAV\n(8 vars,\n4 eq)",
            "no_gt_path": os.path.join(base_dir, "laser_powered_uav", "laser_powered_uav_lhs_timing_results.pkl"),
            "gt_path": os.path.join(base_dir, "laser_powered_uav", "laser_powered_uav_with_graph_transform_lhs_timing_results.pkl"),
        },
        {
            "key": "quadruped",
            "label": "Quadruped Robot\n(14 vars,\n22 eq)",
            "no_gt_path": os.path.join(base_dir, "quadruped_robot", "quadruped_robot_lhs_timing_results.pkl"),
            "gt_path": os.path.join(base_dir, "quadruped_robot", "quadruped_robot_with_graph_transform_lhs_timing_results.pkl"),
        },
        {
            "key": "lpc_eq",
            "label": "Lift+Cruise (Eq)\n(19 vars,\n34 eq)",
            "no_gt_path": os.path.join(base_dir, "lift_plus_cruise", "lift_plus_cruise_lhs_timing_results.pkl"),
            "gt_path": os.path.join(base_dir, "lift_plus_cruise", "lift_plus_cruise_with_graph_transform_lhs_timing_results.pkl"),
        },
        {
            "key": "lpc_ineq",
            "label": "Lift+Cruise (Ineq)\n(19 vars,\n34 eq + 6 ineq)",
            "no_gt_path": os.path.join(base_dir, "lift_plus_cruise", "lift_plus_cruise_with_inequalities_log_barrier_lhs_timing_results.pkl"),
            "gt_path": os.path.join(base_dir, "lift_plus_cruise", "lift_plus_cruise_with_inequalities_log_barrier_with_graph_transform_lhs_timing_results.pkl"),
        },
    ]

    cases = []
    for spec in specs:
        for pkey in ("no_gt_path", "gt_path"):
            if not os.path.exists(spec[pkey]):
                raise FileNotFoundError(f"Missing benchmark data file: {spec[pkey]}")
        with open(spec["no_gt_path"], "rb") as f:
            d_no = pickle.load(f)
        with open(spec["gt_path"], "rb") as f:
            d_gt = pickle.load(f)

        cases.append({
            "key": spec["key"],
            "label": spec["label"],
            "no_gt_ms": np.array(d_no["sample_timings"]) * 1000.0,
            "gt_ms": np.array(d_gt["sample_timings"]) * 1000.0,
            "no_gt_iters": np.array(d_no["sample_iterations"]),
            "gt_iters": np.array(d_gt["sample_iterations"]),
        })
    return cases


def draw_solve_time_panel(ax, cases):
    """Draws paired boxplots and LHS scatter for solve time (ms)."""
    centers = np.arange(1, len(cases) + 1)
    offset = 0.18
    width = 0.28
    rng = np.random.default_rng(42)

    all_ms = []
    for i, c in enumerate(cases):
        cx = centers[i]
        x_no = cx - offset
        x_gt = cx + offset
        t_no = c["no_gt_ms"]
        t_gt = c["gt_ms"]
        all_ms.extend([t_no, t_gt])

        ax.scatter(
            x_no + rng.normal(0.0, 0.028, size=len(t_no)), t_no,
            color=COLOR_NO_GT, alpha=0.35, s=18, edgecolors="none", zorder=2,
        )
        ax.scatter(
            x_gt + rng.normal(0.0, 0.028, size=len(t_gt)), t_gt,
            color=COLOR_GT, alpha=0.35, s=18, edgecolors="none", zorder=2,
        )

        ax.boxplot(
            t_no, positions=[x_no], widths=width, patch_artist=True,
            showmeans=True, showfliers=False, zorder=3,
            boxprops=dict(facecolor=FILL_NO_GT, edgecolor=COLOR_NO_GT, linewidth=1.4, alpha=0.88),
            medianprops=dict(color="black", linewidth=1.8),
            whiskerprops=dict(color=COLOR_NO_GT, linewidth=1.3, linestyle="--"),
            capprops=dict(color=COLOR_NO_GT, linewidth=1.3),
            meanprops=dict(marker="D", markerfacecolor="#f1c40f", markeredgecolor="black", markersize=5.5, zorder=4),
        )
        ax.boxplot(
            t_gt, positions=[x_gt], widths=width, patch_artist=True,
            showmeans=True, showfliers=False, zorder=3,
            boxprops=dict(facecolor=FILL_GT, edgecolor=COLOR_GT, linewidth=1.4, alpha=0.88),
            medianprops=dict(color="black", linewidth=1.8),
            whiskerprops=dict(color=COLOR_GT, linewidth=1.3, linestyle="--"),
            capprops=dict(color=COLOR_GT, linewidth=1.3),
            meanprops=dict(marker="D", markerfacecolor="#f1c40f", markeredgecolor="black", markersize=5.5, zorder=4),
        )

        mean_no = float(np.mean(t_no))
        mean_gt = float(np.mean(t_gt))
        pct_change = 100.0 * (mean_gt - mean_no) / mean_no
        pair_top = max(float(np.max(t_no)), float(np.max(t_gt)))
        ax.text(
            cx, pair_top + 10.0, f"{pct_change:+.1f}%",
            ha="center", va="bottom", fontsize=8.5, fontweight="bold",
            color="#0d5c2f" if pct_change < -2.0 else "#495057",
        )

    legend_handles = [
        Patch(facecolor=FILL_NO_GT, edgecolor=COLOR_NO_GT, linewidth=1.4, label="Without graph transform"),
        Patch(facecolor=FILL_GT, edgecolor=COLOR_GT, linewidth=1.4, label="With graph transform (EqualityInversion)"),
        plt.Line2D([], [], marker="D", color="#f1c40f", markeredgecolor="black", linestyle="None", markersize=5.5, label=r"Mean ($\mu$)"),
        plt.Line2D([], [], color="black", linewidth=1.8, linestyle="-", label=r"Median ($M$)"),
    ]

    ax.set_xticks(centers)
    ax.set_xticklabels([c["label"] for c in cases], fontsize=8.6)
    ax.set_ylabel("Parameterization solve time [ms]", fontsize=11)
    max_y = float(np.max(np.concatenate(all_ms)))
    ax.set_ylim(0.0, np.ceil((max_y + 42.0) / 50.0) * 50.0)
    ax.grid(axis="y", linestyle="--", alpha=0.35, color="#b0b0b0")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(handles=legend_handles, loc="upper left", frameon=True, facecolor="white", edgecolor="#d0d0d0", framealpha=0.92, fontsize=8.2)


def draw_individual_iteration_histogram(ax, case):
    """Draws a standalone paired iteration-count histogram for one benchmark (no title)."""
    it_no = case["no_gt_iters"]
    it_gt = case["gt_iters"]
    k_min = min(int(it_no.min()), int(it_gt.min()))
    k_max = max(int(it_no.max()), int(it_gt.max()))
    ks = np.arange(k_min, k_max + 1)

    cnt_no = [int(np.sum(it_no == k)) for k in ks]
    cnt_gt = [int(np.sum(it_gt == k)) for k in ks]

    w = 0.36
    bars_no = ax.bar(
        ks - w / 2.0, cnt_no, width=w * 0.90,
        color=FILL_NO_GT, edgecolor=COLOR_NO_GT, linewidth=1.2,
        label="Without graph transform", zorder=3,
    )
    bars_gt = ax.bar(
        ks + w / 2.0, cnt_gt, width=w * 0.90,
        color=FILL_GT, edgecolor=COLOR_GT, linewidth=1.2,
        label="With graph transform", zorder=3,
    )

    for bar, cnt in zip(bars_no, cnt_no):
        if cnt > 0:
            ax.text(
                bar.get_x() + bar.get_width() / 2.0, cnt + 1.5,
                str(cnt), ha="center", va="bottom",
                fontsize=9.0, fontweight="bold", color="#495057",
            )
    for bar, cnt in zip(bars_gt, cnt_gt):
        if cnt > 0:
            ax.text(
                bar.get_x() + bar.get_width() / 2.0, cnt + 1.5,
                str(cnt), ha="center", va="bottom",
                fontsize=9.0, fontweight="bold", color="#0b3d91",
            )

    ax.set_xticks(ks)
    ax.set_xticklabels([str(k) for k in ks], fontsize=11.0)
    ax.tick_params(axis="y", labelsize=11.0)
    ax.set_xlabel("Newton iterations to convergence", fontsize=12.5)
    ax.set_ylabel("Number of samples", fontsize=12.5)
    ax.set_ylim(0, 114)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.grid(axis="y", linestyle="--", alpha=0.35, color="#b0b0b0")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    if case["key"] == "quadruped":
        ax.legend(
            loc="upper right",
            ncol=1,
            frameon=True,
            facecolor="white",
            edgecolor="#d0d0d0",
            framealpha=0.92,
            fontsize=9.8,
        )


def generate_figures():
    cases = load_comparison_cases()
    base_dir = os.path.dirname(os.path.abspath(__file__))
    saved_paths = []

    # 1. Individual title-less iteration histogram plots (Option 2) for LaTeX subfigures
    for case in cases:
        fig, ax = plt.subplots(figsize=(6.0, 2.4), dpi=300)
        draw_individual_iteration_histogram(ax, case)
        plt.tight_layout()
        png_path = os.path.join(base_dir, f"benchmark_graph_transform_iterations_{case['key']}.png")
        pdf_path = os.path.join(base_dir, f"benchmark_graph_transform_iterations_{case['key']}.pdf")
        plt.savefig(png_path, dpi=300, bbox_inches="tight")
        plt.savefig(pdf_path, bbox_inches="tight")
        plt.close(fig)
        saved_paths.extend([png_path, pdf_path])

    # 2. Standalone Solve Time figure (no title)
    fig_a, ax_a = plt.subplots(figsize=(6.4, 4.6), dpi=300)
    draw_solve_time_panel(ax_a, cases)
    plt.tight_layout()
    time_png = os.path.join(base_dir, "benchmark_graph_transform_solve_time.png")
    time_pdf = os.path.join(base_dir, "benchmark_graph_transform_solve_time.pdf")
    plt.savefig(time_png, dpi=300, bbox_inches="tight")
    plt.savefig(time_pdf, bbox_inches="tight")
    plt.close(fig_a)
    saved_paths.extend([time_png, time_pdf])

    print("Saved graph transformation benchmark figures:")
    for p in saved_paths:
        print(f"  {p}")


if __name__ == "__main__":
    generate_figures()
