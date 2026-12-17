"""
Unified Multi-Variation Benchmarking Suite & 4-Way Publication Plotter
======================================================================
Runs baseline + 50-sample LHS benchmarks across all 4 geometric parameterization
formulations:
  1. Implicit (RS)       ('ar_area')
  2. Explicit            ('chord_span')
  3. Implicit (FS)       ('sand')
  4. Direct Manipulation ('direct_manipulation')

across any subset of the 5 problem variations:
  1. 'cl_pitch_dv'       : Aero shape opt, CL == 0.5 constraint + pitch DV
  2. 'cl_implicit_pitch' : Aero shape opt, inner implicit CL == 0.5 pitch trim
  3. 'aerostructural'    : Implicit pitch + aframe beam solver (interior AR optimum)
  4. 'chord_profile'     : Aerostructural + 5-station chord/taper profile
  5. 'camber_thickness'  : Aerostructural + 8-station chord, 4 camber + 5 thick DVs,
                           45x40 panel mesh, viscous IBL, Stratford constraints

Supports per-formulation incremental checkpointing and merging so formulations can
run sequentially or in parallel processes and be plotted cleanly with `--plot-only`.
"""

from __future__ import annotations
import os
os.environ.setdefault("JAX_PLATFORMS", "cpu")
import sys
import argparse
import json
import pickle
import time
from typing import Any, Dict, List, Sequence
import numpy as np
from scipy.stats import qmc
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# Compatibility shim for numpy pickles across numpy versions
if 'numpy._core' not in sys.modules:
    try:
        import numpy._core
    except ImportError:
        import numpy.core as _core
        sys.modules['numpy._core'] = _core
        sys.modules['numpy._core.numeric'] = _core.numeric


class _NumpyCompatUnpickler(pickle.Unpickler):
    """Load NumPy 2.x pickles that reference NumPy 1.x core module paths."""

    def find_class(self, module, name):
        if module.startswith('numpy._core'):
            module = module.replace('numpy._core', 'numpy.core', 1)
        return super().find_class(module, name)


def _compat_pickle_load(file, **kwargs):
    return _NumpyCompatUnpickler(file, **kwargs).load()


pickle.load = _compat_pickle_load

script_dir = os.path.dirname(os.path.abspath(__file__))
if script_dir not in sys.path:
    sys.path.insert(0, script_dir)

from ex_rectangular_wing_variations import (
    CAMBER_THICKNESS_NUM_CAMBER_ROWS,
    CAMBER_THICKNESS_NUM_THICKNESS_ROWS,
    VALID_VARIATIONS,
    build_variation_model,
)
import modopt


CANONICAL_FORMULATIONS = ('ar_area', 'chord_span', 'direct_manipulation', 'sand')

FORMULATION_META = {
    'ar_area': {
        'key': 'implicit_rs',
        'label': 'Implicit (RS)',
        'tick_label': 'Implicit (RS)',
        'color': '#1f4e79',
        'facecolor': '#d0e1fd',
        'seed_offset': 0,
    },
    'chord_span': {
        'key': 'explicit',
        'label': 'Explicit',
        'tick_label': 'Explicit',
        'color': '#d9534f',
        'facecolor': '#fcd0d0',
        'seed_offset': 100,
    },
    'sand': {
        'key': 'implicit_fs',
        'label': 'Implicit (FS)',
        'tick_label': 'Implicit (FS)',
        'color': '#16a085',
        'facecolor': '#d1f2eb',
        'seed_offset': 200,
    },
    'direct_manipulation': {
        'key': 'direct_manipulation',
        'label': 'Direct Manipulation',
        'tick_label': 'Direct\nManipulation',
        'color': '#8e44ad',
        'facecolor': '#eadcf3',
        'seed_offset': 300,
    },
}

VARIATION_DEFAULTS = {
    'cl_pitch_dv': {
        'obj_scaler': 1.0e3,
        'maxiter': 80,
        'solver_acc': 1.0e-7,
        'num_chord_stations': 1,
    },
    'cl_implicit_pitch': {
        'obj_scaler': 1.0e3,
        'maxiter': 80,
        'solver_acc': 1.0e-7,
        'num_chord_stations': 1,
    },
    'aerostructural': {
        'obj_scaler': 1.0e2,
        'maxiter': 80,
        'solver_acc': 1.0e-6,
        'num_chord_stations': 1,
    },
    'chord_profile': {
        'obj_scaler': 1.0e2,
        'maxiter': 60,
        'solver_acc': 1.0e-6,
        'num_chord_stations': 5,
    },
    'camber_thickness': {
        'obj_scaler': 1.0e2,
        'maxiter': 35,
        'solver_acc': 1.0e-5,
        'num_chord_stations': 5,
    },
}


def get_lhs_spec(variation: str, formulation: str) -> Dict[str, Any]:
    """Return baseline x0 dict and ordered list of (dv_name, low_arr, high_arr) for LHS."""
    n_st = VARIATION_DEFAULTS[variation]['num_chord_stations']
    include_pitch = (variation == 'cl_pitch_dv')
    with_camber_thick = (variation == 'camber_thickness')

    baseline_x0: Dict[str, Any] = {}
    lhs_blocks: List[tuple[str, np.ndarray, np.ndarray]] = []

    if n_st == 1:
        if formulation == 'ar_area':
            baseline_x0['aspect_ratio'] = np.array([10.0])
            lhs_blocks.append(('aspect_ratio', np.array([5.0]), np.array([13.0])))
        elif formulation == 'chord_span':
            baseline_x0['chord_stretch_dv'] = np.array([0.0])
            baseline_x0['span_stretch_dv'] = np.array([0.0])
            lhs_blocks.append(('chord_stretch_dv', np.array([-0.25]), np.array([0.35])))
            lhs_blocks.append(('span_stretch_dv', np.array([-1.5]), np.array([1.5])))
        elif formulation == 'sand':
            baseline_x0['aspect_ratio'] = np.array([10.0])
            baseline_x0['chord_stretch_state'] = np.array([0.0])
            baseline_x0['span_stretch_state'] = np.array([0.0])
            lhs_blocks.append(('aspect_ratio', np.array([5.0]), np.array([13.0])))
            lhs_blocks.append(('chord_stretch_state', np.array([-0.25]), np.array([0.35])))
            lhs_blocks.append(('span_stretch_state', np.array([-1.5]), np.array([1.5])))
        elif formulation == 'direct_manipulation':
            baseline_x0['wing_tip_y_dv'] = np.array([5.0])
            baseline_x0['root_te_x_dv'] = np.array([1.0])
            lhs_blocks.append(('wing_tip_y_dv', np.array([3.5]), np.array([6.5])))
            lhs_blocks.append(('root_te_x_dv', np.array([0.875]), np.array([1.175])))
    else:
        n_taper = n_st - 1
        taper_low = np.full(n_taper, 0.65)
        taper_high = np.full(n_taper, 1.15)
        chord_low = np.full(n_st, -0.25)
        chord_high = np.full(n_st, 0.25)
        te_low = np.full(n_st, 0.875)
        te_high = np.full(n_st, 1.125)

        if formulation == 'ar_area':
            baseline_x0['taper_control_points'] = np.ones(n_taper)
            baseline_x0['aspect_ratio'] = np.array([10.0])
            lhs_blocks.append(('taper_control_points', taper_low, taper_high))
            lhs_blocks.append(('aspect_ratio', np.array([6.0]), np.array([13.0])))
        elif formulation == 'chord_span':
            baseline_x0['chord_stretch_dvs'] = np.zeros(n_st)
            baseline_x0['span_stretch_dv'] = np.array([0.0])
            lhs_blocks.append(('chord_stretch_dvs', chord_low, chord_high))
            lhs_blocks.append(('span_stretch_dv', np.array([-1.5]), np.array([1.5])))
        elif formulation == 'sand':
            baseline_x0['taper_control_points'] = np.ones(n_taper)
            baseline_x0['aspect_ratio'] = np.array([10.0])
            baseline_x0['chord_stretch_states'] = np.zeros(n_st)
            baseline_x0['span_stretch_state'] = np.array([0.0])
            lhs_blocks.append(('taper_control_points', taper_low, taper_high))
            lhs_blocks.append(('aspect_ratio', np.array([6.0]), np.array([13.0])))
            lhs_blocks.append(('chord_stretch_states', chord_low, chord_high))
            lhs_blocks.append(('span_stretch_state', np.array([-1.5]), np.array([1.5])))
        elif formulation == 'direct_manipulation':
            baseline_x0['wing_tip_y_dv'] = np.array([5.0])
            baseline_x0['station_te_x_dvs'] = np.ones(n_st)
            lhs_blocks.append(('wing_tip_y_dv', np.array([3.5]), np.array([6.5])))
            lhs_blocks.append(('station_te_x_dvs', te_low, te_high))

    if include_pitch:
        baseline_x0['pitch'] = np.array([5.0 * np.pi / 180.0])
        lhs_blocks.append(('pitch', np.array([2.0 * np.pi / 180.0]), np.array([8.0 * np.pi / 180.0])))

    if with_camber_thick:
        cam_zeros = np.zeros((CAMBER_THICKNESS_NUM_CAMBER_ROWS, n_st))
        thk_zeros = np.zeros((CAMBER_THICKNESS_NUM_THICKNESS_ROWS, n_st))
        baseline_x0['camber_dvs'] = cam_zeros
        baseline_x0['thickness_shape_dvs'] = thk_zeros
        cam_low = np.full(CAMBER_THICKNESS_NUM_CAMBER_ROWS * n_st, -1.5)
        cam_high = np.full(CAMBER_THICKNESS_NUM_CAMBER_ROWS * n_st, 1.5)
        # The FFD trailing-edge row is fixed and therefore absent from this DV block.
        thk_low = np.full((CAMBER_THICKNESS_NUM_THICKNESS_ROWS, n_st), -10.0)
        thk_high = np.full((CAMBER_THICKNESS_NUM_THICKNESS_ROWS, n_st), 10.0)
        lhs_blocks.append(('camber_dvs', cam_low, cam_high))
        lhs_blocks.append(('thickness_shape_dvs', thk_low.ravel(), thk_high.ravel()))

    return {'baseline_x0': baseline_x0, 'lhs_blocks': lhs_blocks}


def generate_lhs_x0_dicts(
    variation: str,
    formulation: str,
    n_samples: int,
    random_seed: int,
) -> List[Dict[str, np.ndarray]]:
    """Generate LHS list of initial DV dicts matching each DV's shape."""
    spec = get_lhs_spec(variation, formulation)
    lhs_blocks = spec['lhs_blocks']
    shapes = {k: np.asarray(v).shape for k, v in spec['baseline_x0'].items()}

    low_vec = np.concatenate([blk[1].ravel() for blk in lhs_blocks])
    high_vec = np.concatenate([blk[2].ravel() for blk in lhs_blocks])
    dim = len(low_vec)

    seed = random_seed + FORMULATION_META[formulation]['seed_offset']
    sampler = qmc.LatinHypercube(d=dim, seed=seed)
    unit_samples = sampler.random(n=n_samples)
    scaled_samples = qmc.scale(unit_samples, low_vec, high_vec)

    x0_list: List[Dict[str, np.ndarray]] = []
    for row in scaled_samples:
        x0_dict: Dict[str, np.ndarray] = {}
        idx = 0
        for name, lo, _hi in lhs_blocks:
            sz = lo.size
            x0_dict[name] = row[idx:idx + sz].reshape(shapes[name])
            idx += sz
        x0_list.append(x0_dict)
    return x0_list


def run_single_optimization(
    sim,
    design_variables: Dict[str, Any],
    outputs_dict: Dict[str, Any],
    variation: str,
    formulation: str,
    x0_dict: Dict[str, Any],
    problem_name: str = 'opt',
    solver_acc: float = 1.0e-6,
    maxiter: int = 80,
) -> Dict[str, Any]:
    """Execute one PySLSQP solve on an already-compiled JaxSimulator."""
    prob = modopt.CSDLAlphaProblem(problem_name=problem_name, simulator=sim)

    x0_scaled_list = []
    curr_idx = 0
    for dv_name, dv_info in design_variables.items():
        var_size = int(dv_info.variable.size)
        if dv_name in x0_dict:
            raw_val = np.asarray(x0_dict[dv_name], dtype=float).ravel()
        else:
            raw_val = np.asarray(dv_info.variable.value, dtype=float).ravel()
        x0_scaled_list.append(
            (raw_val + prob.x_adder[curr_idx:curr_idx + var_size])
            * prob.x_scaler[curr_idx:curr_idx + var_size]
        )
        curr_idx += var_size

    x0_scaled = np.concatenate(x0_scaled_list)
    prob.x0 = x0_scaled.copy()
    prob.warm_x = x0_scaled.copy() - 1.0
    prob.warm_x_deriv = x0_scaled.copy() - 2.0

    optimizer = modopt.PySLSQP(
        prob,
        solver_options={'maxiter': maxiter, 'acc': solver_acc, 'iprint': 0},
        turn_off_outputs=True,
    )
    optimizer.x0 = x0_scaled.copy()

    t_start = time.perf_counter()
    optimizer.solve()
    wall_time = time.perf_counter() - t_start
    res = optimizer.results

    opt_x_scaled = res.get('x', x0_scaled)
    opt_x_dict: Dict[str, np.ndarray] = {}
    curr_idx = 0
    for dv_name, dv_info in design_variables.items():
        var_size = int(dv_info.variable.size)
        var_shape = dv_info.variable.shape
        sc = prob.x_scaler[curr_idx:curr_idx + var_size]
        ad = prob.x_adder[curr_idx:curr_idx + var_size]
        unscaled_flat = opt_x_scaled[curr_idx:curr_idx + var_size] / sc - ad
        unscaled_shaped = unscaled_flat.reshape(var_shape) if len(var_shape) > 0 else unscaled_flat[0]
        opt_x_dict[dv_name] = unscaled_shaped
        sim[dv_info.variable] = unscaled_shaped
        curr_idx += var_size

    sim.run()

    cdi_val = float(sim[outputs_dict['CDi']][0])
    cd_tot_val = float(sim[outputs_dict['CD_total']][0])
    cl_val = float(sim[outputs_dict['CL']][0])
    s_val = float(sim[outputs_dict['planform_area']][0])
    ar_val = float(sim[outputs_dict['aspect_ratio_calc']][0])
    pitch_deg = float(np.degrees(float(sim[outputs_dict['pitch']][0])))
    chords = np.asarray(sim[outputs_dict['local_chords']], dtype=float)
    mono = bool(np.all(np.diff(chords) <= 1e-6))

    record: Dict[str, Any] = {
        'variation': variation,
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
        'cl': cl_val,
        'cdi_counts': cdi_val * 1.0e4,
        'cd_total_counts': cd_tot_val * 1.0e4,
        'planform_area': s_val,
        'aspect_ratio': ar_val,
        'pitch_deg': pitch_deg,
        'local_chords': chords.tolist(),
        'monotonic_chords': mono,
        'initial_x': {k: np.asarray(v, dtype=float).tolist() for k, v in x0_dict.items()},
        'optimal_x': {k: np.asarray(v, dtype=float).tolist() for k, v in opt_x_dict.items()},
    }
    if 'tip_deflection' in outputs_dict:
        record['tip_deflection_mm'] = float(sim[outputs_dict['tip_deflection']][0]) * 1.0e3
    if 'CD_viscous' in outputs_dict:
        record['cd_viscous_counts'] = float(sim[outputs_dict['CD_viscous']][0]) * 1.0e4
    if 'max_stratford' in outputs_dict:
        record['max_stratford'] = float(sim[outputs_dict['max_stratford']][0])
    if variation == 'camber_thickness' and problem_name.startswith('base_'):
        record['panel_mesh'] = np.asarray(sim[outputs_dict['panel_mesh']][0], dtype=np.float32)

    return record


def _formulation_pkl_path(variation: str, formulation: str) -> str:
    return os.path.join(script_dir, f'benchmark_results_{variation}_{formulation}.pkl')


def _merged_pkl_path(variation: str) -> str:
    return os.path.join(script_dir, f'benchmark_results_{variation}.pkl')


def _summary_json_path(variation: str) -> str:
    return os.path.join(script_dir, f'benchmark_summary_{variation}.json')


def run_variation_formulation(
    variation: str,
    formulation: str,
    n_samples: int = 50,
    random_seed: int = 42,
    maxiter_override: int | None = None,
    obj_scaler_override: float | None = None,
    checkpoint_every: int = 5,
) -> Dict[str, Any]:
    """Run compile warmup + baseline + LHS benchmark for one (variation, formulation)."""
    meta = FORMULATION_META[formulation]
    vdef = VARIATION_DEFAULTS[variation]
    obj_scaler = vdef['obj_scaler'] if obj_scaler_override is None else obj_scaler_override
    maxiter = vdef['maxiter'] if maxiter_override is None else maxiter_override
    solver_acc = vdef['solver_acc']

    print("=" * 80)
    print(f"BENCHMARK: variation='{variation}' | formulation='{formulation}' ({meta['label']}) | n_samples={n_samples}")
    print("=" * 80)

    t0 = time.perf_counter()
    sim, dvs, outs, _, _ = build_variation_model(
        variation=variation,
        formulation=formulation,
        obj_scaler=obj_scaler,
    )
    prob_warmup = modopt.CSDLAlphaProblem(
        problem_name=f"warmup_{variation}_{meta['key']}",
        simulator=sim,
    )
    opt_warmup = modopt.PySLSQP(
        prob_warmup,
        solver_options={'maxiter': 1, 'iprint': 0},
        turn_off_outputs=True,
    )
    opt_warmup.solve()
    compile_time = time.perf_counter() - t0
    print(f"  Model built & compiled in {compile_time:.2f} s", flush=True)

    spec = get_lhs_spec(variation, formulation)
    res_base = run_single_optimization(
        sim=sim,
        design_variables=dvs,
        outputs_dict=outs,
        variation=variation,
        formulation=formulation,
        x0_dict=spec['baseline_x0'],
        problem_name=f"base_{variation}_{meta['key']}",
        solver_acc=solver_acc,
        maxiter=maxiter,
    )
    print(
        f"  [Baseline {meta['label']:<19}] ok={res_base['success']} it={res_base['iterations']:2d} "
        f"nfev={res_base['nfev']:2d} t={res_base['time']:6.2f}s | AR={res_base['aspect_ratio']:.4f} "
        f"CL={res_base['cl']:.4f} CDi={res_base['cdi_counts']:.2f} CDtot={res_base['cd_total_counts']:.2f} "
        f"mono={res_base['monotonic_chords']}",
        flush=True,
    )

    lhs_x0s = generate_lhs_x0_dicts(
        variation=variation,
        formulation=formulation,
        n_samples=n_samples,
        random_seed=random_seed,
    )
    lhs_records: List[Dict[str, Any]] = []
    pkl_path = _formulation_pkl_path(variation, formulation)
    if variation == 'camber_thickness':
        checkpoint_every = 1
        payload_init = {
            'variation': variation,
            'formulation': formulation,
            'compile_time_s': compile_time,
            'n_samples_target': n_samples,
            'random_seed': random_seed,
            'obj_scaler': obj_scaler,
            'baseline': res_base,
            'lhs': lhs_records,
        }
        with open(pkl_path, 'wb') as f:
            pickle.dump(payload_init, f)

    t_lhs0 = time.perf_counter()
    for i, x0_dict in enumerate(lhs_x0s):
        rec = run_single_optimization(
            sim=sim,
            design_variables=dvs,
            outputs_dict=outs,
            variation=variation,
            formulation=formulation,
            x0_dict=x0_dict,
            problem_name=f"lhs_{variation}_{meta['key']}_{i}",
            solver_acc=solver_acc,
            maxiter=maxiter,
        )
        lhs_records.append(rec)
        if (i + 1) % 5 == 0 or (i + 1) == n_samples or not rec['success']:
            print(
                f"  [{meta['label']:<19} {i+1:2d}/{n_samples}] ok={rec['success']} "
                f"it={rec['iterations']:2d} nfev={rec['nfev']:2d} t={rec['time']:6.2f}s | "
                f"AR={rec['aspect_ratio']:.3f} CDtot={rec['cd_total_counts']:.2f}",
                flush=True,
            )
        if ((i + 1) % checkpoint_every == 0) or ((i + 1) == n_samples):
            payload = {
                'variation': variation,
                'formulation': formulation,
                'compile_time_s': compile_time,
                'n_samples_target': n_samples,
                'random_seed': random_seed,
                'obj_scaler': obj_scaler,
                'baseline': res_base,
                'lhs': lhs_records,
            }
            with open(pkl_path, 'wb') as f:
                pickle.dump(payload, f)

    t_lhs_total = time.perf_counter() - t_lhs0
    payload = {
        'variation': variation,
        'formulation': formulation,
        'compile_time_s': compile_time,
        'lhs_total_time_s': t_lhs_total,
        'n_samples_target': n_samples,
        'random_seed': random_seed,
        'obj_scaler': obj_scaler,
        'baseline': res_base,
        'lhs': lhs_records,
    }
    with open(pkl_path, 'wb') as f:
        pickle.dump(payload, f)
    print(f"Saved checkpoint: {pkl_path} ({t_lhs_total:.1f} s total LHS)", flush=True)
    return payload


def merge_and_summarize(variation: str, formulations: Sequence[str] = CANONICAL_FORMULATIONS) -> Dict[str, Any]:
    """Merge per-formulation pickle files into benchmark_results_<var>.pkl and JSON summary."""
    merged = {
        'variation': variation,
        'baseline': {},
        'lhs': {},
        'meta': {},
    }
    summary: Dict[str, Any] = {
        'variation': variation,
        'formulations': {},
    }

    for form in formulations:
        pkl_f = _formulation_pkl_path(variation, form)
        if os.path.exists(pkl_f):
            with open(pkl_f, 'rb') as f:
                d = pickle.load(f)
            merged['baseline'][form] = d['baseline']
            merged['lhs'][form] = d['lhs']
            merged['meta'][form] = {
                'compile_time_s': d.get('compile_time_s'),
                'n_samples_target': d.get('n_samples_target'),
                'random_seed': d.get('random_seed'),
            }

    if not merged['lhs'] and os.path.exists(_merged_pkl_path(variation)):
        with open(_merged_pkl_path(variation), 'rb') as f:
            merged = pickle.load(f)

    with open(_merged_pkl_path(variation), 'wb') as f:
        pickle.dump(merged, f)

    for form, lhs_list in merged['lhs'].items():
        if len(lhs_list) == 0:
            continue
        iters = np.array([r['iterations'] for r in lhs_list], dtype=float)
        fevs = np.array([r['nfev'] for r in lhs_list], dtype=float)
        gevs = np.array([r['ngev'] for r in lhs_list], dtype=float)
        times = np.array([r['time'] for r in lhs_list], dtype=float)
        conv = np.array([1 if r['success'] else 0 for r in lhs_list], dtype=int)
        cd_tot = np.array([r['cd_total_counts'] for r in lhs_list], dtype=float)
        ar_vals = np.array([r['aspect_ratio'] for r in lhs_list], dtype=float)
        base = merged['baseline'][form]

        summary['formulations'][form] = {
            'label': FORMULATION_META[form]['label'],
            'n_samples': int(len(lhs_list)),
            'convergence_rate_pct': float(np.mean(conv) * 100.0),
            'baseline': {
                'success': bool(base['success']),
                'iterations': int(base['iterations']),
                'nfev': int(base['nfev']),
                'ngev': int(base['ngev']),
                'time': float(base['time']),
                'aspect_ratio': float(base['aspect_ratio']),
                'cl': float(base['cl']),
                'cdi_counts': float(base['cdi_counts']),
                'cd_total_counts': float(base['cd_total_counts']),
                'monotonic_chords': bool(base['monotonic_chords']),
            },
            'lhs_stats': {
                'iterations': {
                    'mean': float(np.mean(iters)),
                    'median': float(np.median(iters)),
                    'min': int(np.min(iters)),
                    'max': int(np.max(iters)),
                },
                'nfev': {
                    'mean': float(np.mean(fevs)),
                    'median': float(np.median(fevs)),
                },
                'ngev': {
                    'mean': float(np.mean(gevs)),
                    'median': float(np.median(gevs)),
                },
                'time_s': {
                    'mean': float(np.mean(times)),
                    'median': float(np.median(times)),
                    'min': float(np.min(times)),
                    'max': float(np.max(times)),
                },
                'cd_total_counts': {
                    'mean': float(np.mean(cd_tot)),
                    'median': float(np.median(cd_tot)),
                },
                'aspect_ratio': {
                    'mean': float(np.mean(ar_vals)),
                    'median': float(np.median(ar_vals)),
                },
            },
        }

    with open(_summary_json_path(variation), 'w') as f:
        json.dump(summary, f, indent=2)

    return merged


def plot_variation_benchmark(variation: str, merged: Dict[str, Any] | None = None) -> str | None:
    """Generate 4-way comparison figures matching generate_stacked_benchmark_figure.py styling."""
    if merged is None:
        merged = merge_and_summarize(variation)

    available = [f for f in CANONICAL_FORMULATIONS if f in merged.get('lhs', {}) and len(merged['lhs'][f]) > 0]
    if not available:
        print(f"[{variation}] No LHS results available to plot.")
        return None

    c_base = '#ffd700'

    def _draw_iters(ax):
        all_it_vals = np.concatenate([
            np.array([r['iterations'] for r in merged['lhs'][f]], dtype=int) for f in available
        ])
        base_it_vals = [int(merged['baseline'][f]['iterations']) for f in available]
        it_min = int(min(np.min(all_it_vals), min(base_it_vals)))
        it_max = int(max(np.max(all_it_vals), max(base_it_vals)))
        bins = np.arange(it_min, it_max + 2)
        n_f = len(available)
        group_w = 0.80 / n_f
        offsets = (np.arange(n_f) - 0.5 * (n_f - 1)) * group_w
        x_idx = np.arange(len(bins))

        max_pct = 0.0
        pcts_by_form = {}
        for j, f in enumerate(available):
            meta = FORMULATION_META[f]
            it_arr = np.array([r['iterations'] for r in merged['lhs'][f]], dtype=int)
            pcts = [np.sum(it_arr == k) / len(it_arr) * 100.0 for k in bins]
            pcts_by_form[f] = pcts
            max_pct = max(max_pct, max(pcts))
            ax.bar(
                x_idx + offsets[j],
                pcts,
                width=group_w,
                color=meta['color'],
                label=meta['label'],
                alpha=0.9,
                edgecolor='black',
                linewidth=0.8,
            )

        if variation == 'cl_implicit_pitch':
            ylim_top = 112.0
        else:
            ylim_top = max(max_pct * 1.25, 115.0 if max_pct > 80.0 else max_pct * 1.35 + 8.0)
        for j, f in enumerate(available):
            b_it = int(merged['baseline'][f]['iterations'])
            idx_b = int(np.where(bins == b_it)[0][0])
            y_dot = min(pcts_by_form[f][idx_b] + 0.06 * ylim_top, ylim_top * 0.94)
            ax.scatter(
                idx_b + offsets[j],
                y_dot,
                color=c_base,
                edgecolor='black',
                s=110,
                marker='*',
                zorder=5,
                label='Initial Geometry' if j == len(available) - 1 else None,
            )

        ax.set_xticks(x_idx)
        if len(bins) > 16:
            step = max(2, int(np.ceil(len(bins) / 14)))
            labels = [str(k) if (idx % step == 0) else '' for idx, k in enumerate(bins)]
        else:
            labels = [str(k) for k in bins]
        ax.set_xticklabels(labels, fontsize=9.5)
        ax.set_xlabel('Major optimization iterations', fontsize=10.5)
        ax.set_ylabel('Percentage of LHS runs [%]', fontsize=10.5)
        ax.set_ylim(0, ylim_top)
        if variation == 'cl_implicit_pitch':
            ax.set_yticks([0, 20, 40, 60, 80, 100])
        ax.grid(axis='y', linestyle='--', alpha=0.35, color='#cccccc')
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        leg = ax.legend(loc='upper right', frameon=True, facecolor='white', edgecolor='#cccccc', framealpha=0.95, fontsize=9.0)
        for text in leg.get_texts():
            if 'Implicit (RS)' in text.get_text():
                text.set_fontweight('bold')

    def _draw_time(ax):
        rng = np.random.default_rng(42)
        times_list = []
        positions = list(range(1, len(available) + 1))
        for pos, f in zip(positions, available):
            meta = FORMULATION_META[f]
            t_arr = np.array([r['time'] for r in merged['lhs'][f]], dtype=float)
            times_list.append(t_arr)
            jit = rng.normal(pos, 0.04, size=len(t_arr))
            ax.scatter(jit, t_arr, color=meta['color'], alpha=0.35, s=22, edgecolors='none', zorder=2)

        bp = ax.boxplot(
            times_list,
            positions=positions,
            widths=0.46,
            patch_artist=True,
            showmeans=True,
            showfliers=False,
            zorder=3,
            medianprops=dict(color='black', linewidth=2.0),
            meanprops=dict(marker='D', markerfacecolor=c_base, markeredgecolor='black', markersize=6.5, zorder=4),
            whiskerprops=dict(linewidth=1.2, linestyle='--'),
            capprops=dict(linewidth=1.2),
        )
        for j, f in enumerate(available):
            meta = FORMULATION_META[f]
            bc = meta['color']
            fc = meta['facecolor']
            bp['boxes'][j].set(facecolor=fc, edgecolor=bc, linewidth=1.4, alpha=0.85)
            bp['whiskers'][2 * j].set(color=bc)
            bp['whiskers'][2 * j + 1].set(color=bc)
            bp['caps'][2 * j].set(color=bc)
            bp['caps'][2 * j + 1].set(color=bc)

        max_t = max(float(np.max(t)) for t in times_list)
        for pos, f in zip(positions, available):
            b_t = float(merged['baseline'][f]['time'])
            max_t = max(max_t, b_t)
            ax.scatter(
                pos + 0.14,
                b_t,
                color=c_base,
                edgecolor='black',
                s=130,
                marker='*',
                zorder=5,
                label='Initial Geometry' if pos == positions[0] else None,
            )

        ax.plot([], [], marker='D', color=c_base, markeredgecolor='black', linestyle='None', markersize=6.5, label='Mean')
        ax.plot([], [], color='black', linewidth=2.0, linestyle='-', label='Median')
        ax.plot([], [], marker='o', color='gray', markeredgecolor='none', linestyle='None', markersize=5, alpha=0.5, label='LHS samples')

        ax.set_xticks(positions)
        ax.set_xticklabels([FORMULATION_META[f]['tick_label'] for f in available], fontsize=9.5)
        for tick in ax.get_xticklabels():
            if 'Implicit (RS)' in tick.get_text():
                tick.set_fontweight('bold')

        ax.set_ylabel('Optimization solve time [s]', fontsize=10.5)
        ax.set_ylim(0, max_t * 1.25)
        ax.grid(axis='y', linestyle='--', alpha=0.35, color='#cccccc')
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        ax.legend(loc='upper left', frameon=True, facecolor='white', edgecolor='#cccccc', framealpha=0.95, fontsize=9.5)

    # Combined 1x2 figure
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.2), dpi=300)
    _draw_iters(ax1)
    _draw_time(ax2)
    plt.tight_layout(w_pad=2.5)
    out_comb_png = os.path.join(script_dir, f'benchmark_comparison_{variation}.png')
    out_comb_pdf = os.path.join(script_dir, f'benchmark_comparison_{variation}.pdf')
    plt.savefig(out_comb_png, bbox_inches='tight', dpi=300)
    plt.savefig(out_comb_pdf, bbox_inches='tight')
    plt.close(fig)

    # Standalone panels
    fig_i, ax_i = plt.subplots(figsize=(5.5, 4.0), dpi=300)
    _draw_iters(ax_i)
    plt.tight_layout()
    plt.savefig(os.path.join(script_dir, f'benchmark_iterations_{variation}.png'), bbox_inches='tight', dpi=300)
    plt.savefig(os.path.join(script_dir, f'benchmark_iterations_{variation}.pdf'), bbox_inches='tight')
    plt.close(fig_i)

    fig_t, ax_t = plt.subplots(figsize=(5.5, 4.0), dpi=300)
    _draw_time(ax_t)
    plt.tight_layout()
    plt.savefig(os.path.join(script_dir, f'benchmark_time_{variation}.png'), bbox_inches='tight', dpi=300)
    plt.savefig(os.path.join(script_dir, f'benchmark_time_{variation}.pdf'), bbox_inches='tight')
    plt.close(fig_t)

    print(f"Generated benchmark plots for '{variation}': {out_comb_png}", flush=True)
    return out_comb_png


def main():
    parser = argparse.ArgumentParser(description='Run rectangular wing benchmark variations.')
    parser.add_argument(
        '--variations',
        nargs='+',
        default=list(VALID_VARIATIONS),
        choices=list(VALID_VARIATIONS),
        help='Subset of variations to run.',
    )
    parser.add_argument(
        '--formulations',
        nargs='+',
        default=list(CANONICAL_FORMULATIONS),
        choices=list(CANONICAL_FORMULATIONS),
        help='Subset of formulations to run.',
    )
    parser.add_argument('--samples', type=int, default=50, help='Number of LHS samples per formulation.')
    parser.add_argument('--seed', type=int, default=42, help='Base random seed for LHS.')
    parser.add_argument('--maxiter', type=int, default=None, help='Override SLSQP maxiter.')
    parser.add_argument('--obj-scaler', type=float, default=None, help='Override objective scaler.')
    parser.add_argument('--plot-only', action='store_true', help='Merge existing checkpoints and regenerate plots.')
    args = parser.parse_args()

    for var in args.variations:
        if not args.plot_only:
            for form in args.formulations:
                run_variation_formulation(
                    variation=var,
                    formulation=form,
                    n_samples=args.samples,
                    random_seed=args.seed,
                    maxiter_override=args.maxiter,
                    obj_scaler_override=args.obj_scaler,
                )
        merged = merge_and_summarize(var, formulations=CANONICAL_FORMULATIONS)
        plot_variation_benchmark(var, merged=merged)


if __name__ == '__main__':
    main()
