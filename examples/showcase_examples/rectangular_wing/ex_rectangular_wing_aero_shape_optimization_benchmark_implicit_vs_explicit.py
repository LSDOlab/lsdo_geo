"""
Benchmarking Script: Implicit vs. Explicit vs. Direct Manipulation Geometry Parameterization
===========================================================================================
Experimental Platform: ex_rectangular_wing_aero_shape_optimization.py

Isolated Parameterization Benchmark:
- Pitch angle fixed at 5.0 degrees (not a design variable)
- CL constraint removed

Compares:
1. Implicit Formulation ('ar_area'):
   - Geometric variables: Aspect Ratio (AR) and Planform Area (S = 10.0 m^2)
   - Solved via ParameterizationSolver (internal Newton solver)
   - Optimizer design variables: aspect_ratio (1 DV, bounds [2.0, 15.0])
   - Optimizer constraints: None (0 constraints)

2. Explicit Formulation ('chord_span'):
   - Direct FFD sectional parameters: chord stretch and span stretch
   - Optimizer design variables: chord_stretch_dv, span_stretch_dv (2 DVs)
   - Optimizer constraints: planform_area == 10.0, AR <= 15.0 (2 constraints)

3. Direct Manipulation Formulation ('direct_manipulation'):
   - Implicit ParameterizationSolver enforcing two pilot point coordinates:
     wing tip y-coordinate and root chord trailing edge x-coordinate
   - Optimizer design variables: wing_tip_y_dv, root_te_x_dv (2 DVs)
   - Optimizer constraints: planform_area == 10.0, AR <= 15.0 (2 constraints)

Metrics tracked:
- Number of major optimization iterations
- Number of function evaluations (nfev)
- Number of gradient/derivative evaluations (ngev)
- Total optimization solve time (seconds)
- Convergence success rate and final optimality/feasibility
- Final aerodynamic metrics (CL, CDi, AR, S_ref)

Tests:
- Part 1: Baseline comparison starting from initial un-deformed geometry
- Part 2: Statistical comparison over Latin Hypercube Sampling (LHS) of initial conditions
"""

import os
os.environ["JAX_PLATFORMS"] = "cpu"
import sys
import argparse
import time
import pickle
import json
import numpy as np
from scipy.stats import qmc
import matplotlib.pyplot as plt

# Ensure local script directory is on sys.path
script_dir = os.path.dirname(os.path.abspath(__file__))
if script_dir not in sys.path:
    sys.path.insert(0, script_dir)

# Import model builder from isolated rectangular wing optimization script
from ex_rectangular_wing_aero_shape_optimization import build_optimization_model
import modopt


FORMULATION_CONFIGS = {
    'ar_area': {
        'key': 'implicit',
        'label': 'Implicit (ar_area)',
        'short_label': 'Implicit',
        'baseline_x0': {'aspect_ratio': 10.0},
        'lhs_names': ['aspect_ratio'],
        'lhs_low': np.array([5.0]),
        'lhs_high': np.array([13.0]),
        'seed_offset': 0,
        'color': '#1f4e79',
        'facecolor': '#d0e1fd',
    },
    'chord_span': {
        'key': 'explicit',
        'label': 'Explicit (chord_span)',
        'short_label': 'Explicit',
        'baseline_x0': {'chord_stretch_dv': 0.0, 'span_stretch_dv': 0.0},
        'lhs_names': ['chord_stretch_dv', 'span_stretch_dv'],
        'lhs_low': np.array([-0.25, -1.5]),
        'lhs_high': np.array([0.35, 1.5]),
        'seed_offset': 100,
        'color': '#c0392b',
        'facecolor': '#f8d7da',
    },
    'direct_manipulation': {
        'key': 'direct_manipulation',
        'label': 'Direct Manipulation',
        'short_label': 'DirectManip',
        'baseline_x0': {'wing_tip_y_dv': 5.0, 'root_te_x_dv': 1.0},
        'lhs_names': ['wing_tip_y_dv', 'root_te_x_dv'],
        'lhs_low': np.array([3.5, 0.875]),
        'lhs_high': np.array([6.5, 1.175]),
        'seed_offset': 200,
        'color': '#8e44ad',
        'facecolor': '#eadcf3',
    },
}

FORMULATION_ALIASES = {
    'implicit': 'ar_area',
    'explicit': 'chord_span',
}


def run_single_optimization(sim, design_variables, outputs_dict, formulation, x0_dict, problem_name="opt", solver_acc=1e-7, maxiter=100):
    """
    Executes a single PySLSQP optimization starting from specified physical x0 values
    using an already-compiled JaxSimulator.
    """
    prob = modopt.CSDLAlphaProblem(problem_name=problem_name, simulator=sim)

    # Compute scaled x0 vector
    x0_unscaled_list = []
    x0_scaled_list = []
    curr_idx = 0
    for dv_name, dv_info in design_variables.items():
        var_size = dv_info.variable.shape[0] if len(dv_info.variable.shape) > 0 else 1
        if dv_name in x0_dict:
            val = np.atleast_1d(np.asarray(x0_dict[dv_name], dtype=float))
        else:
            val = np.atleast_1d(np.asarray(dv_info.variable.value, dtype=float))

        x0_unscaled_list.append(val)
        x0_scaled_list.append((val + prob.x_adder[curr_idx:curr_idx+var_size]) * prob.x_scaler[curr_idx:curr_idx+var_size])
        curr_idx += var_size

    x0_scaled = np.concatenate(x0_scaled_list)

    # Set x0 in problem and ensure cache is reset
    prob.x0 = x0_scaled.copy()
    prob.warm_x = x0_scaled.copy() - 1.0
    prob.warm_x_deriv = x0_scaled.copy() - 2.0

    optimizer = modopt.PySLSQP(
        prob,
        solver_options={'maxiter': maxiter, 'acc': solver_acc, 'iprint': 0},
        turn_off_outputs=True
    )
    optimizer.x0 = x0_scaled.copy()

    t_start = time.perf_counter()
    optimizer.solve()
    t_end = time.perf_counter()
    wall_time = t_end - t_start

    res = optimizer.results

    # Unpack optimal solution
    opt_x_scaled = res.get('x', x0_scaled)
    opt_x_dict = {}
    curr_idx = 0
    for dv_name, dv_info in design_variables.items():
        var_size = dv_info.variable.shape[0] if len(dv_info.variable.shape) > 0 else 1
        sc = prob.x_scaler[curr_idx:curr_idx+var_size]
        ad = prob.x_adder[curr_idx:curr_idx+var_size]
        unscaled_val = opt_x_scaled[curr_idx:curr_idx+var_size] / sc - ad
        opt_x_dict[dv_name] = unscaled_val[0] if var_size == 1 else unscaled_val
        sim[dv_info.variable] = unscaled_val
        curr_idx += var_size

    # Evaluate simulator at optimal point to retrieve final physical telemetry
    sim.run()

    # Retrieve telemetry from simulator using CSDL Variable keys
    cdi_var = outputs_dict.get('CDi')
    cl_var = outputs_dict.get('CL')
    s_var = outputs_dict.get('planform_area')
    ar_var = outputs_dict.get('aspect_ratio_calc')

    cdi_val = float(sim[cdi_var][0]) if cdi_var is not None else 0.0
    cl_val = float(sim[cl_var][0]) if cl_var is not None else 0.0
    s_val = float(sim[s_var][0]) if s_var is not None else 10.0
    ar_val = float(sim[ar_var][0]) if ar_var is not None else 10.0

    record = {
        'formulation': formulation,
        'success': bool(res.get('success', False)),
        'status': int(res.get('status', -1)),
        'message': str(res.get('message', '')),
        'iterations': int(res.get('num_majiter', 0)),
        'nfev': int(res.get('nfev', 0)),
        'ngev': int(res.get('ngev', 0)),
        'time': float(wall_time),
        'fev_time': float(res.get('fev_time', 0.0)),
        'gev_time': float(res.get('gev_time', 0.0)),
        'objective': float(res.get('objective', 0.0)),
        'optimality': float(res.get('optimality', 0.0)),
        'feasibility': float(res.get('feasibility', 0.0)),
        'initial_x': {k: (float(v[0]) if hasattr(v, '__len__') else float(v)) for k, v in x0_dict.items()},
        'optimal_x': {k: (float(v[0]) if hasattr(v, '__len__') else float(v)) for k, v in opt_x_dict.items()},
        'cl': cl_val,
        'cdi_counts': cdi_val * 1e4,
        'planform_area': s_val,
        'aspect_ratio': ar_val,
    }

    return record


def run_benchmark(
    n_samples=100,
    random_seed=42,
    formulations=('ar_area', 'chord_span', 'direct_manipulation'),
):
    """
    Runs the benchmark suite across any subset of supported formulations
    ('ar_area', 'chord_span', 'direct_manipulation'):
    - Baseline from initial geometry
    - Latin Hypercube Sampling across initial conditions
    """
    selected_formulations = []
    for f_name in formulations:
        canonical = FORMULATION_ALIASES.get(f_name, f_name)
        if canonical not in FORMULATION_CONFIGS:
            raise ValueError(
                f"Unknown formulation '{f_name}'. Choose from {list(FORMULATION_CONFIGS.keys())}."
            )
        if canonical not in selected_formulations:
            selected_formulations.append(canonical)

    print("=" * 80)
    print("RECTANGULAR WING GEOMETRY PARAMETERIZATION BENCHMARK")
    print("=" * 80)
    print(f"Formulations:                {selected_formulations}")
    print(f"LHS Samples per Formulation: {n_samples}")
    print(f"Random Seed:                 {random_seed}")
    print(f"Refined Objective Scaler:    1.0e3 (CDi)")
    print(f"Refined CL Scaler:           1.0e1 (equals=0.5)")
    print("=" * 80)

    # -------------------------------------------------------------------------
    # 1. BUILD MODELS (ONE-TIME COMPILATION FOR EACH FORMULATION)
    # -------------------------------------------------------------------------
    models = {}
    for idx, form_name in enumerate(selected_formulations, start=1):
        cfg = FORMULATION_CONFIGS[form_name]
        print(f"\n[{idx}/{len(selected_formulations)}] Building and compiling {cfg['label']} Model...")
        t0 = time.perf_counter()
        sim, dvs, outs, geo, ffd = build_optimization_model(formulation=form_name, obj_scaler=1e3)
        prob_warmup = modopt.CSDLAlphaProblem(problem_name=f"warmup_{cfg['key']}", simulator=sim)
        opt_warmup = modopt.PySLSQP(prob_warmup, solver_options={'maxiter': 1, 'iprint': 0}, turn_off_outputs=True)
        opt_warmup.solve()
        t_compile = time.perf_counter() - t0
        print(f"  {cfg['label']} model ready and compiled in {t_compile:.2f} s.")
        models[form_name] = {'sim': sim, 'dvs': dvs, 'outs': outs, 'geo': geo, 'ffd': ffd}

    # -------------------------------------------------------------------------
    # 2. BASELINE COMPARISON FROM INITIAL GEOMETRY
    # -------------------------------------------------------------------------
    print("\n" + "=" * 80)
    print("BENCHMARK PART 1: BASELINE (STARTING FROM INITIAL GEOMETRY)")
    print("=" * 80)

    baseline_results = {}
    for form_name in selected_formulations:
        cfg = FORMULATION_CONFIGS[form_name]
        mdl = models[form_name]
        print(f"\nRunning Baseline {cfg['label']}...")
        res_base = run_single_optimization(
            sim=mdl['sim'],
            design_variables=mdl['dvs'],
            outputs_dict=mdl['outs'],
            formulation=form_name,
            x0_dict=cfg['baseline_x0'],
            problem_name=f"baseline_{cfg['key']}",
        )
        baseline_results[form_name] = res_base
        print(f"  {cfg['label']} Baseline: Iters={res_base['iterations']}, Fev={res_base['nfev']}, Time={res_base['time']:.2f}s, CDi={res_base['cdi_counts']:.2f} counts, CL={res_base['cl']:.4f}")

    # Baseline summary table
    sep_len = 33 + 24 * len(selected_formulations)
    print("\n" + "-" * sep_len)
    header = f"{'Metric':<30}" + "".join(f" | {FORMULATION_CONFIGS[f]['label']:<21}" for f in selected_formulations)
    print(header)
    print("-" * sep_len)
    for label, key, fmt in [
        ('Major Iterations', 'iterations', 'd'),
        ('Function Evaluations (nfev)', 'nfev', 'd'),
        ('Gradient Evaluations (ngev)', 'ngev', 'd'),
        ('Optimization Time (s)', 'time', '.2f'),
        ('Final Trefftz CDi (counts)', 'cdi_counts', '.2f'),
        ('Final CL', 'cl', '.4f'),
        ('Final Aspect Ratio', 'aspect_ratio', '.2f'),
        ('Final Planform Area (m^2)', 'planform_area', '.3f'),
    ]:
        row = f"{label:<30}" + "".join(
            f" | {format(baseline_results[f][key], fmt):<21}" for f in selected_formulations
        )
        print(row)
    print("-" * sep_len)

    # -------------------------------------------------------------------------
    # 3. LATIN HYPERCUBE SAMPLING (LHS) COMPARISON
    # -------------------------------------------------------------------------
    print("\n" + "=" * 80)
    print(f"BENCHMARK PART 2: LATIN HYPERCUBE SAMPLING ({n_samples} SAMPLES EACH)")
    print("=" * 80)

    lhs_results = {}
    for form_name in selected_formulations:
        cfg = FORMULATION_CONFIGS[form_name]
        mdl = models[form_name]
        dim = len(cfg['lhs_names'])
        sampler = qmc.LatinHypercube(d=dim, seed=random_seed + cfg['seed_offset'])
        lhs_samples = qmc.scale(sampler.random(n=n_samples), cfg['lhs_low'], cfg['lhs_high'])

        print(f"\n--- Running {cfg['label']} LHS ({n_samples} samples) ---")
        t_lhs_start = time.perf_counter()
        records = []
        for i, sample in enumerate(lhs_samples):
            x0_s = {name: sample[j] for j, name in enumerate(cfg['lhs_names'])}
            res = run_single_optimization(
                sim=mdl['sim'],
                design_variables=mdl['dvs'],
                outputs_dict=mdl['outs'],
                formulation=form_name,
                x0_dict=x0_s,
                problem_name=f"lhs_{cfg['key']}_{i}",
            )
            records.append(res)
            status_str = "SUCCESS" if res['success'] else f"FAILED({res['status']})"
            if (i + 1) % 10 == 0 or (i + 1) == n_samples or not res['success']:
                x0_str = " ".join(f"{n}={sample[j]:.3f}" for j, n in enumerate(cfg['lhs_names']))
                print(f"  [{cfg['short_label']} {i+1:3d}/{n_samples}] {x0_str} | Iters={res['iterations']:2d} Fev={res['nfev']:2d} Time={res['time']:5.2f}s | CDi={res['cdi_counts']:5.2f} counts | {status_str}")
        t_lhs_total = time.perf_counter() - t_lhs_start
        print(f"{cfg['label']} LHS completed in {t_lhs_total:.2f} s ({t_lhs_total/n_samples:.2f} s/solve).")
        lhs_results[form_name] = records

    # -------------------------------------------------------------------------
    # 4. SAVE & MERGE DATA FILES
    # -------------------------------------------------------------------------
    pkl_path = os.path.join(script_dir, 'benchmark_results_implicit_vs_explicit.pkl')
    if len(selected_formulations) < len(FORMULATION_CONFIGS) and os.path.exists(pkl_path):
        with open(pkl_path, 'rb') as f:
            results_payload = pickle.load(f)
        results_payload.setdefault('metadata', {})['last_updated'] = time.strftime("%Y-%m-%d %H:%M:%S")
    else:
        results_payload = {
            'metadata': {
                'n_samples': n_samples,
                'random_seed': random_seed,
                'timestamp': time.strftime("%Y-%m-%d %H:%M:%S"),
            },
            'baseline': {},
            'lhs': {},
            'summary': {
                'iterations': {},
                'function_evals': {},
                'solve_time': {},
                'convergence_rate': {},
            },
        }

    for form_name in selected_formulations:
        key = FORMULATION_CONFIGS[form_name]['key']
        results_payload['baseline'][key] = baseline_results[form_name]
        results_payload['lhs'][key] = lhs_results[form_name]

    summary = results_payload.setdefault('summary', {
        'iterations': {},
        'function_evals': {},
        'solve_time': {},
        'convergence_rate': {},
    })
    for form_name, cfg in FORMULATION_CONFIGS.items():
        key = cfg['key']
        if key not in results_payload['lhs']:
            continue
        records = results_payload['lhs'][key]
        iters_arr = np.array([r['iterations'] for r in records])
        fev_arr = np.array([r['nfev'] for r in records])
        time_arr = np.array([r['time'] for r in records])
        conv_arr = np.array([r['success'] for r in records])
        cdi_arr = np.array([r['cdi_counts'] for r in records if r['success']])

        summary['iterations'][f'{key}_mean'] = float(np.mean(iters_arr))
        summary['iterations'][f'{key}_median'] = float(np.median(iters_arr))
        summary['function_evals'][f'{key}_mean'] = float(np.mean(fev_arr))
        summary['function_evals'][f'{key}_median'] = float(np.median(fev_arr))
        summary['solve_time'][f'{key}_mean'] = float(np.mean(time_arr))
        summary['solve_time'][f'{key}_median'] = float(np.median(time_arr))
        summary['convergence_rate'][key] = float(np.mean(conv_arr))

        print(f"\n[{key}] Converged: {np.sum(conv_arr)}/{len(records)} ({np.mean(conv_arr)*100:.1f}%) | "
              f"Iters mean={np.mean(iters_arr):.2f} med={np.median(iters_arr):.1f} | "
              f"Fev mean={np.mean(fev_arr):.2f} | "
              f"Time mean={np.mean(time_arr):.2f}s med={np.median(time_arr):.2f}s"
              + (f" | CDi mean={np.mean(cdi_arr):.2f} counts" if len(cdi_arr) > 0 else ""))

    with open(pkl_path, 'wb') as f:
        pickle.dump(results_payload, f)
    print(f"\nRaw benchmark data saved to: {pkl_path}")

    if 'direct_manipulation' in selected_formulations:
        dm_pkl_path = os.path.join(script_dir, 'benchmark_results_direct_manipulation.pkl')
        dm_payload = {
            'metadata': {
                'n_samples': n_samples,
                'random_seed': random_seed,
                'timestamp': time.strftime("%Y-%m-%d %H:%M:%S"),
            },
            'baseline': {'direct_manipulation': baseline_results['direct_manipulation']},
            'lhs': {'direct_manipulation': lhs_results['direct_manipulation']},
            'summary': {
                k: {sk: sv for sk, sv in v.items() if 'direct_manipulation' in sk}
                for k, v in summary.items()
            },
        }
        with open(dm_pkl_path, 'wb') as f:
            pickle.dump(dm_payload, f)
        print(f"Direct Manipulation data saved to: {dm_pkl_path}")

    json_path = os.path.join(script_dir, 'benchmark_summary.json')
    with open(json_path, 'w') as f:
        json.dump(results_payload['summary'], f, indent=4)
    print(f"Summary JSON saved to:       {json_path}")

    # -------------------------------------------------------------------------
    # 5. GENERATE VISUALIZATION FIGURE
    # -------------------------------------------------------------------------
    plot_specs = [
        (cfg['key'], cfg['label'], cfg['color'], cfg['facecolor'])
        for cfg in FORMULATION_CONFIGS.values()
        if cfg['key'] in results_payload['lhs']
    ]
    if len(plot_specs) >= 2:
        print("\nGenerating publication-quality comparison figure...")
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.0), dpi=300)

        iters_by_key = {k: np.array([r['iterations'] for r in results_payload['lhs'][k]]) for k, _, _, _ in plot_specs}
        times_by_key = {k: np.array([r['time'] for r in results_payload['lhs'][k]]) for k, _, _, _ in plot_specs}
        base_by_key = {k: results_payload['baseline'][k] for k, _, _, _ in plot_specs}

        min_it = min(int(np.min(v)) for v in iters_by_key.values())
        max_it = max(int(np.max(v)) for v in iters_by_key.values())
        all_iters = np.arange(min_it, max_it + 2)
        x_indices = np.arange(len(all_iters))

        n_bars = len(plot_specs)
        w = 0.76 / n_bars
        offsets = (np.arange(n_bars) - (n_bars - 1) / 2.0) * w

        for idx_s, (k, label, col, _) in enumerate(plot_specs):
            it_arr = iters_by_key[k]
            counts = [np.sum(it_arr == it_val) / len(it_arr) * 100 for it_val in all_iters]
            ax1.bar(x_indices + offsets[idx_s], counts, width=w, color=col,
                    label=label, alpha=0.9, edgecolor='black', linewidth=0.8)
            base_it = base_by_key[k]['iterations']
            base_idx = np.where(all_iters == base_it)[0][0]
            y_mark = min(counts[base_idx] + 6, 105)
            ax1.scatter(base_idx + offsets[idx_s], y_mark, color='#ffd700', edgecolor='black',
                        s=65, marker='D', zorder=5, label='Baseline Geometry' if idx_s == n_bars - 1 else None)

        ax1.set_xticks(x_indices)
        ax1.set_xticklabels(all_iters, fontsize=10.5)
        ax1.set_xlabel('Major optimization iterations', fontsize=11)
        ax1.set_ylabel('Percentage of LHS runs [%]', fontsize=11)
        ax1.set_ylim(0, 115)
        ax1.grid(axis='y', linestyle='--', alpha=0.35, color='#cccccc')
        ax1.spines['top'].set_visible(False)
        ax1.spines['right'].set_visible(False)
        ax1.set_title('Major Optimization Iterations', fontsize=11, fontweight='bold', pad=10)
        ax1.legend(loc='upper right', frameon=True, facecolor='white', edgecolor='#cccccc', framealpha=0.95, fontsize=9.5)

        np.random.seed(42)
        positions = np.arange(1, n_bars + 1)
        time_lists = [times_by_key[k] for k, _, _, _ in plot_specs]
        for idx_s, (k, label, col, fc) in enumerate(plot_specs):
            jit = np.random.normal(positions[idx_s], 0.04, size=len(times_by_key[k]))
            ax2.scatter(jit, times_by_key[k], color=col, alpha=0.35, s=22, edgecolors='none', zorder=2)

        bp = ax2.boxplot(
            time_lists, positions=positions, widths=0.46, patch_artist=True,
            showmeans=False, showfliers=False, zorder=3,
            medianprops=dict(color='black', linewidth=2.0),
            whiskerprops=dict(linewidth=1.2, linestyle='--'),
            capprops=dict(linewidth=1.2)
        )
        for idx_s, (k, label, col, fc) in enumerate(plot_specs):
            bp['boxes'][idx_s].set(facecolor=fc, edgecolor=col, linewidth=1.4, alpha=0.85)
            bp['whiskers'][2 * idx_s].set(color=col)
            bp['whiskers'][2 * idx_s + 1].set(color=col)
            bp['caps'][2 * idx_s].set(color=col)
            bp['caps'][2 * idx_s + 1].set(color=col)
            ax2.scatter(positions[idx_s], base_by_key[k]['time'], color='#ffd700', edgecolor='black',
                        s=80, marker='D', zorder=5, label='Baseline Geometry' if idx_s == 0 else None)
            ax2.text(positions[idx_s], np.max(times_by_key[k]) + 0.45, f"{np.mean(times_by_key[k]):.2f} s",
                     ha='center', va='bottom', fontsize=8.8, fontweight='bold', color=col)

        ax2.set_xticks(positions)
        ax2.set_xticklabels([lbl for _, lbl, _, _ in plot_specs], fontsize=9.5)
        ax2.set_ylabel('Optimization solve time [s]', fontsize=11)
        ax2.set_ylim(0, max(float(np.max(t)) for t in time_lists) * 1.25)
        ax2.grid(axis='y', linestyle='--', alpha=0.35, color='#cccccc')
        ax2.spines['top'].set_visible(False)
        ax2.spines['right'].set_visible(False)
        ax2.set_title('Optimization Solve Time', fontsize=11, fontweight='bold', pad=10)
        ax2.legend(loc='upper left', frameon=True, facecolor='white', edgecolor='#cccccc', framealpha=0.95, fontsize=9.5)

        plt.tight_layout()
        fig_path = os.path.join(script_dir, 'benchmark_comparison_implicit_vs_explicit.png')
        plt.savefig(fig_path, bbox_inches='tight', dpi=300)
        plt.close()
        print(f"Comparison figure saved to: {fig_path}")

    print("\n" + "=" * 80)
    print("BENCHMARK COMPLETED SUCCESSFULLY!")
    print("=" * 80)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Rectangular wing aerodynamic shape optimization benchmark.')
    parser.add_argument('samples', nargs='?', type=int, default=100, help='Number of LHS samples per formulation')
    parser.add_argument(
        '--formulations',
        nargs='+',
        default=['ar_area', 'chord_span', 'direct_manipulation'],
        help="Formulations to benchmark (e.g. ar_area chord_span direct_manipulation)",
    )
    parser.add_argument('--seed', type=int, default=42, help='Random seed for LHS')
    args = parser.parse_args()
    run_benchmark(
        n_samples=args.samples,
        random_seed=args.seed,
        formulations=args.formulations,
    )
