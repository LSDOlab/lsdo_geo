import os
os.environ.setdefault("JAX_PLATFORMS", "cpu")
import pytest
import numpy as np
import meshio
import csdl_alpha as csdl
from examples.showcase_examples.rectangular_wing.optimization_analyses.stratford_separation import (
    build_stratford_topology,
    evaluate_stratford_separation,
    S_CRIT,
)


@pytest.fixture(scope="module")
def fast_mesh():
    p = "examples/example_geometries/rectangular_wing/rectangular_wing_naca0012_10ar.msh"
    if not os.path.exists(p):
        p = "examples/example_geometries/rectangular_wing_naca0012_10ar.msh"
    return meshio.read(p)


@pytest.fixture(scope="module")
def full_mesh():
    p = "examples/example_geometries/rectangular_wing/rectangular_wing_naca0012_35sect.msh"
    if not os.path.exists(p):
        p = "examples/example_geometries/rectangular_wing_naca0012_35sect.msh"
    return meshio.read(p)


def test_stratford_topology_shapes(fast_mesh, full_mesh):
    """Verify static topology, B-spline matrices, and slice counts for fast and full."""
    # Fast resolution (chordwise aggregated): 5 FFD stations -> 5 constraints
    topo_fast = build_stratford_topology(
        points=fast_mesh.points * 7.5,
        cells_dict=fast_mesh.cells_dict,
        num_ffd_stations=5,
        scale_factor=1.0,
    )
    assert topo_fast['num_ffd_stations'] == 5
    assert topo_fast['num_mesh_stations'] == 14
    assert topo_fast['num_constraints'] == 5
    assert len(topo_fast['u_slices']) == 4
    assert len(topo_fast['v_slices']) == 5
    assert topo_fast['valid_station_limit'] == 13
    assert topo_fast['n_cp_u'] == 20
    assert topo_fast['n_cp_v'] == 14
    assert topo_fast['Mu_inv'].shape == (20, 20)
    assert topo_fast['Mv_inv_T'].shape == (14, 14)
    assert topo_fast['B_dense'].shape == (31 * 41, 20 * 14)

    # Fast resolution (unaggregated regional): 4 chordwise x 5 spanwise = 20 constraints
    topo_fast_reg = build_stratford_topology(
        points=fast_mesh.points * 7.5,
        cells_dict=fast_mesh.cells_dict,
        num_ffd_stations=5,
        scale_factor=1.0,
        aggregate_chordwise=False,
    )
    assert topo_fast_reg['num_constraints'] == 20

    # Full resolution (chordwise aggregated): 8 FFD stations -> 8 constraints
    topo_full = build_stratford_topology(
        points=full_mesh.points * 7.5,
        cells_dict=full_mesh.cells_dict,
        num_ffd_stations=8,
        scale_factor=1.0,
    )
    assert topo_full['num_ffd_stations'] == 8
    assert topo_full['num_mesh_stations'] == 34
    assert topo_full['num_constraints'] == 8
    assert len(topo_full['u_slices']) == 4
    assert len(topo_full['v_slices']) == 8
    assert topo_full['valid_station_limit'] == 33
    assert topo_full['n_cp_u'] == 20
    assert topo_full['n_cp_v'] == 34
    assert topo_full['Mu_inv'].shape == (20, 20)
    assert topo_full['Mv_inv_T'].shape == (34, 34)
    assert topo_full['B_dense'].shape == (31 * 41, 20 * 34)


def test_stratford_evaluation_and_derivatives(fast_mesh):
    """Verify evaluation outputs and exact JAX analytical derivatives vs finite differences."""
    topo = build_stratford_topology(
        points=fast_mesh.points * 7.5,
        cells_dict=fast_mesh.cells_dict,
        num_ffd_stations=5,
        scale_factor=1.0,
    )

    pts = fast_mesh.points * 7.5
    quads = fast_mesh.cells_dict['quad']
    total_quads = len(quads)
    centers = pts[quads].mean(axis=1)

    # Synthetic Cp with mild adverse recovery (attached flow: Cp from -0.3 to 0.0)
    cp_init = np.zeros(total_quads)
    for st in range(topo['num_mesh_stations']):
        u_idx = topo['ibl_topology']['upper_indices'][st]
        cp_init[u_idx] = np.linspace(-0.3, 0.0, 20)

    recorder = csdl.Recorder()
    recorder.start()

    cp_var = csdl.Variable(value=cp_init)
    centers_var = csdl.Variable(value=centers)
    v_cruise = csdl.Variable(value=230.0)
    rho_cruise = csdl.Variable(value=0.38)
    mu_air = csdl.Variable(value=1.4e-5)

    res = evaluate_stratford_separation(
        cp_node0=cp_var,
        dynamic_panel_centers=centers_var,
        v_cruise=v_cruise,
        rho_cruise=rho_cruise,
        mu_air=mu_air,
        stratford_topology=topo,
    )

    constrs = res['dv_stratford_constraints']
    margin = res['stratford_margin']
    max_s = res['max_stratford']

    recorder.stop()

    sim = csdl.experimental.JaxSimulator(
        recorder=recorder,
        additional_inputs=[cp_var],
        additional_outputs=[constrs, margin, max_s],
        gpu=False,
    )
    sim[cp_var] = cp_init
    sim.run()

    constrs_val = sim[constrs]
    margin_val = float(np.asarray(sim[margin]).flatten()[0])
    max_s_val = float(np.asarray(sim[max_s]).flatten()[0])

    assert constrs_val.shape == (5,)
    assert np.all(np.isfinite(constrs_val))
    assert np.isfinite(margin_val)
    assert np.isfinite(max_s_val)
    # Mild attached flow: max_s < S_CRIT (0.39), margin > 0
    assert max_s_val < S_CRIT
    assert margin_val > 0.0

    # Total derivative verification vs centered finite difference
    totals = sim.check_totals(step_size=1e-5, print_results=False)
    for (of_var, wrt_var), info in totals.items():
        rel_err = float(info['rel_error'])
        assert rel_err < 1e-3, f"Derivative error too high for {info.get('of_name')} wrt {info.get('wrt_name')}: {rel_err}"


def test_stratford_favorable_gradient_derivatives(fast_mesh):
    """Verify that accelerating flow / favorable pressure gradients do not produce NaN/Inf in derivatives."""
    topo = build_stratford_topology(
        points=fast_mesh.points * 7.5,
        cells_dict=fast_mesh.cells_dict,
        num_ffd_stations=5,
        scale_factor=1.0,
    )

    pts = fast_mesh.points * 7.5
    quads = fast_mesh.cells_dict['quad']
    total_quads = len(quads)
    centers = pts[quads].mean(axis=1)

    # Cp profile with strong acceleration (favorable gradient, grad < 0) over front 4 panels
    cp_init = np.zeros(total_quads)
    for st in range(topo['num_mesh_stations']):
        u_idx = topo['ibl_topology']['upper_indices'][st]
        cp_prof = np.zeros(20)
        cp_prof[:4] = np.linspace(0.8, -1.5, 4)
        cp_prof[4:] = np.linspace(-1.5, 0.1, 16)
        cp_init[u_idx] = cp_prof

    recorder = csdl.Recorder()
    recorder.start()

    cp_var = csdl.Variable(value=cp_init)
    centers_var = csdl.Variable(value=centers)
    v_cruise = csdl.Variable(value=230.0)
    rho_cruise = csdl.Variable(value=0.38)
    mu_air = csdl.Variable(value=1.4e-5)

    res = evaluate_stratford_separation(
        cp_node0=cp_var,
        dynamic_panel_centers=centers_var,
        v_cruise=v_cruise,
        rho_cruise=rho_cruise,
        mu_air=mu_air,
        stratford_topology=topo,
    )

    constrs = res['dv_stratford_constraints']
    constrs.set_as_constraint(upper=S_CRIT)
    recorder.stop()

    sim = csdl.experimental.JaxSimulator(
        recorder=recorder,
        additional_inputs=[cp_var],
        additional_outputs=[constrs],
        gpu=False,
    )
    sim[cp_var] = cp_init
    sim.run()

    constrs_val = sim[constrs]
    assert np.all(np.isfinite(constrs_val))

    totals = sim.compute_totals()
    for (of_var, wrt_var), v in totals.items():
        assert not np.isnan(v).any(), f"NaN in {of_var.name} wrt {wrt_var.name}"
        assert not np.isinf(v).any(), f"Inf in {of_var.name} wrt {wrt_var.name}"


def test_stratford_sharp_te_and_lower_surface_detection(fast_mesh):
    """Verify sharp TE separation is unblurred and real lower suction stall is caught while stagnation is ignored."""
    topo = build_stratford_topology(
        points=fast_mesh.points,
        cells_dict=fast_mesh.cells_dict,
        num_ffd_stations=5,
        scale_factor=1.0,
    )
    pts = fast_mesh.points * 7.5
    quads = fast_mesh.cells_dict['quad']
    total_quads = len(quads)
    centers = pts[quads].mean(axis=1)

    # Case A: clean upper & lower with nose stagnation into benign recovery -> feasible
    cp_clean = np.zeros(total_quads)
    for st in range(topo['num_mesh_stations']):
        u_idx = topo['ibl_topology']['upper_indices'][st]
        l_idx = topo['ibl_topology']['lower_indices'][st]
        cp_clean[u_idx] = np.linspace(-0.55, 0.10, 20)
        # Normal lifting lower surface: stagnation Cp=+0.85 at panel 1 before mild suction Cp=-0.25
        l_prof = np.full(20, -0.20)
        l_prof[0] = 0.20
        l_prof[1] = 0.85
        l_prof[2:10] = np.linspace(0.5, -0.25, 8)
        l_prof[10:] = np.linspace(-0.25, 0.05, 10)
        cp_clean[l_idx] = l_prof

    # Case B: sharp TE spike on last 2 upper panels only
    cp_te_spike = cp_clean.copy()
    st_mid = 3
    u_mid = topo['ibl_topology']['upper_indices'][st_mid]
    cp_te_spike[u_mid] = np.concatenate([np.full(17, -1.2), np.linspace(-1.2, 0.35, 3)])

    # Case C: severe lower-surface LE suction stall (negative AoA / negative droop)
    cp_lower_stall = cp_clean.copy()
    l_mid = topo['ibl_topology']['lower_indices'][st_mid]
    cp_lower_stall[l_mid] = np.linspace(-1.8, 0.2, 20)

    def eval_max(cp_arr):
        rec = csdl.Recorder()
        rec.start()
        cp_v = csdl.Variable(value=cp_arr)
        res = evaluate_stratford_separation(
            cp_node0=cp_v,
            dynamic_panel_centers=csdl.Variable(value=centers),
            v_cruise=csdl.Variable(value=230.0),
            rho_cruise=csdl.Variable(value=0.38),
            mu_air=csdl.Variable(value=1.4e-5),
            stratford_topology=topo,
        )
        rec.stop()
        sim = csdl.experimental.JaxSimulator(recorder=rec, additional_inputs=[cp_v], additional_outputs=[res['max_stratford'], res['S_grid_lower']], gpu=False)
        sim.run()
        return float(np.asarray(sim[res['max_stratford']]).item()), float(np.max(sim[res['S_grid_lower']]))

    s_clean, s_clean_low = eval_max(cp_clean)
    s_te, _ = eval_max(cp_te_spike)
    s_low, _ = eval_max(cp_lower_stall)
    assert s_clean < S_CRIT, f"Clean attached flow exceeded S_crit: S={s_clean}"
    assert s_clean_low < 0.25, f"Lower nose stagnation falsely triggered separation: S_lower={s_clean_low}"
    assert s_te > S_CRIT, f"Sharp TE spike should exceed 0.39 without blurring: S={s_te}"
    assert s_low > S_CRIT, f"Lower-surface LE suction stall should exceed 0.39: S={s_low}"


def test_stratford_causal_multi_hump_detection(fast_mesh):
    """Verify causal prefix suction tracking detects adverse recovery upstream of a deeper aft hump."""
    topo = build_stratford_topology(
        points=fast_mesh.points,
        cells_dict=fast_mesh.cells_dict,
        num_ffd_stations=5,
        scale_factor=1.0,
    )
    pts = fast_mesh.points * 7.5
    quads = fast_mesh.cells_dict['quad']
    total_quads = len(quads)
    centers = pts[quads].mean(axis=1)

    cp_double = np.zeros(total_quads)
    for st in range(topo['num_mesh_stations']):
        u_idx = topo['ibl_topology']['upper_indices'][st]
        l_idx = topo['ibl_topology']['lower_indices'][st]
        cp_double[u_idx] = np.linspace(-0.2, 0.0, 20)
        cp_double[l_idx] = np.full(20, 0.0)

    # Multi-hump upper profile at st_mid: strong adverse recovery (-1.5 -> +0.30) over p5..p7
    # BEFORE an even deeper aft hump (-1.8) at p12
    st_mid = 3
    u_mid = topo['ibl_topology']['upper_indices'][st_mid]
    prof = np.full(20, 0.0)
    prof[:5] = np.linspace(0.5, -1.5, 5)
    prof[5:8] = np.linspace(-1.2, 0.30, 3)
    prof[8:13] = np.linspace(0.30, -1.8, 5)
    prof[13:] = np.linspace(-1.8, -1.6, 7)
    cp_double[u_mid] = prof

    rec = csdl.Recorder()
    rec.start()
    cp_v = csdl.Variable(value=cp_double)
    res = evaluate_stratford_separation(
        cp_node0=cp_v,
        dynamic_panel_centers=csdl.Variable(value=centers),
        v_cruise=csdl.Variable(value=230.0),
        rho_cruise=csdl.Variable(value=0.38),
        mu_air=csdl.Variable(value=1.4e-5),
        stratford_topology=topo,
    )
    rec.stop()
    sim = csdl.experimental.JaxSimulator(
        recorder=rec,
        additional_inputs=[cp_v],
        additional_outputs=[res['S_grid_upper'], res['max_stratford']],
        gpu=False,
    )
    sim.run()
    s_up = np.asarray(sim[res['S_grid_upper']])[:, st_mid]
    # Recovery between p5..p7 must already trigger separation before p12 arrives
    assert s_up[7] > S_CRIT, f"Upstream adverse recovery was masked by aft hump: S[7]={s_up[7]}"


def test_stratford_swept_normal_plane_and_derivatives(fast_mesh):
    """Verify simple-sweep normal-plane transformation catches 60 deg separation and matches JAX FD."""
    topo = build_stratford_topology(
        points=fast_mesh.points,
        cells_dict=fast_mesh.cells_dict,
        num_ffd_stations=5,
        scale_factor=1.0,
    )
    pts = fast_mesh.points * 7.5
    quads = fast_mesh.cells_dict['quad']
    total_quads = len(quads)
    centers = pts[quads].mean(axis=1)
    n_st = topo['num_mesh_stations']

    # Normal-plane adverse Cp recovery (-1.4 -> +0.20) would separate on a 2D section;
    # at Lambda = 60 deg, 3D Cp is attenuated by cos^2(60 deg) = 0.25 -> (-0.35 -> +0.05).
    cp_3d_60 = np.zeros(total_quads)
    cos2_60 = 0.25
    for st in range(n_st):
        u_idx = topo['ibl_topology']['upper_indices'][st]
        prof = np.full(20, 0.0)
        prof[:6] = np.linspace(1.0, -1.4, 6) * cos2_60
        prof[6:] = np.linspace(-1.4, 0.2, 14) * cos2_60
        cp_3d_60[u_idx] = prof

    rec_unswept = csdl.Recorder()
    rec_unswept.start()
    cp_u_v = csdl.Variable(value=cp_3d_60)
    res_unswept = evaluate_stratford_separation(
        cp_node0=cp_u_v,
        dynamic_panel_centers=csdl.Variable(value=centers),
        v_cruise=csdl.Variable(value=230.0),
        rho_cruise=csdl.Variable(value=0.38),
        mu_air=csdl.Variable(value=1.4e-5),
        stratford_topology=topo,
        check_lower_surface=False,
    )
    rec_unswept.stop()
    sim_u = csdl.experimental.JaxSimulator(recorder=rec_unswept, additional_inputs=[cp_u_v], additional_outputs=[res_unswept['max_stratford']], gpu=False)
    sim_u.run()
    s_no_sweep = float(np.asarray(sim_u[res_unswept['max_stratford']]).item())
    # Without normal-plane sweep transformation, attenuated 3D Cp falsely appears attached
    assert s_no_sweep < S_CRIT

    rec_swept = csdl.Recorder()
    rec_swept.start()
    cos_v = csdl.Variable(value=np.full((n_st,), np.cos(np.radians(60.0))))
    res_swept = evaluate_stratford_separation(
        cp_node0=csdl.Variable(value=cp_3d_60),
        dynamic_panel_centers=csdl.Variable(value=centers),
        v_cruise=csdl.Variable(value=230.0),
        rho_cruise=csdl.Variable(value=0.38),
        mu_air=csdl.Variable(value=1.4e-5),
        stratford_topology=topo,
        check_lower_surface=False,
        cos_sweep_stations=cos_v,
    )
    max_s_v = res_swept['max_stratford']
    rec_swept.stop()
    sim_s = csdl.experimental.JaxSimulator(recorder=rec_swept, additional_inputs=[cos_v], additional_outputs=[max_s_v], gpu=False)
    sim_s.run()
    s_with_sweep = float(np.asarray(sim_s[max_s_v]).item())
    # With normal-plane transformation, 60-deg swept adverse recovery clearly separates (> S_crit)
    assert s_with_sweep > S_CRIT

    # Check exact analytical gradient w.r.t. cos_sweep_stations
    totals = sim_s.compute_totals()
    eps = 1e-6
    cos0 = np.full((n_st,), np.cos(np.radians(60.0)))
    sim_s[cos_v] = cos0 + eps
    sim_s.run()
    sp_p = float(np.asarray(sim_s[max_s_v]).item())
    sim_s[cos_v] = cos0 - eps
    sim_s.run()
    sp_m = float(np.asarray(sim_s[max_s_v]).item())
    fd_sum = (sp_p - sp_m) / (2.0 * eps)
    ad_sum = float(np.sum(totals[(max_s_v, cos_v)]))
    assert ad_sum == pytest.approx(fd_sum, rel=1e-4)


def test_stratford_te_stagnation_and_tip_cap_immunity(fast_mesh):
    """Verify final TE Kutta stagnation panel and tip-cap junction strip do not falsely trigger separation."""
    topo = build_stratford_topology(
        points=fast_mesh.points * 7.5,
        cells_dict=fast_mesh.cells_dict,
        num_ffd_stations=5,
        scale_factor=1.0,
    )
    pts = fast_mesh.points * 7.5
    quads = fast_mesh.cells_dict['quad']
    total_quads = len(quads)
    centers = pts[quads].mean(axis=1)
    n_st = topo['num_mesh_stations']

    # Clean attached upper & lower Cp up to panel -2, plus a sharp final TE panel Kutta stagnation jump (+0.55)
    cp_kutta = np.zeros(total_quads)
    for st in range(n_st):
        u_idx = topo['ibl_topology']['upper_indices'][st]
        l_idx = topo['ibl_topology']['lower_indices'][st]
        u_prof = np.linspace(-0.45, 0.12, 20)
        u_prof[-1] = 0.55  # Invscid wedge stagnation on final panel (k = K-1)
        l_prof = np.linspace(-0.20, 0.10, 20)
        l_prof[-1] = 0.50
        cp_kutta[u_idx] = u_prof
        cp_kutta[l_idx] = l_prof

    # Also add a severe tip-cap junction lower-surface jump confined to the outermost strip (st = n_st - 1)
    l_tip = topo['ibl_topology']['lower_indices'][n_st - 1]
    cp_kutta[l_tip] = np.linspace(-1.2, 0.65, 20)

    rec = csdl.Recorder()
    rec.start()
    res = evaluate_stratford_separation(
        cp_node0=csdl.Variable(value=cp_kutta),
        dynamic_panel_centers=csdl.Variable(value=centers),
        v_cruise=csdl.Variable(value=230.0),
        rho_cruise=csdl.Variable(value=0.38),
        mu_air=csdl.Variable(value=1.4e-5),
        stratford_topology=topo,
        check_lower_surface=True,
    )
    constrs_v = res['dv_stratford_constraints']
    max_s_v = res['max_stratford']
    rec.stop()

    sim = csdl.experimental.PySimulator(rec)
    sim.run()
    constrs_val = np.asarray(sim[constrs_v])
    max_s_val = float(np.asarray(sim[max_s_v]).item())

    assert constrs_val.shape == (5,)
    assert np.all(np.isfinite(constrs_val))
    assert np.all(constrs_val < S_CRIT), f"TE stagnation / tip-cap corner falsely tripped Stratford: {constrs_val}"
    assert max_s_val < S_CRIT


@pytest.mark.parametrize("mesh_fixture", ["fast_mesh", "full_mesh"])
def test_stratford_bspline_interpolation_fidelity(request, mesh_fixture):
    """Verify 2D B-spline fit interpolates panel-grid S without Runge blowup or spike blurring."""
    mesh = request.getfixturevalue(mesh_fixture)
    pts = mesh.points * 7.5
    quads = mesh.cells_dict['quad']
    centers = pts[quads].mean(axis=1)
    topo = build_stratford_topology(
        points=pts,
        cells_dict=mesh.cells_dict,
        num_ffd_stations=5,
        scale_factor=7.5,
    )
    n_st = topo['num_mesh_stations']
    valid = topo['valid_station_limit']
    total_quads = len(quads)

    cp_base = np.zeros(total_quads)
    for st in range(n_st):
        u_idx = topo['ibl_topology']['upper_indices'][st]
        l_idx = topo['ibl_topology']['lower_indices'][st]
        cp_base[u_idx] = np.linspace(-0.45, 0.10, 20)
        cp_base[l_idx] = np.linspace(-0.20, 0.08, 20)

    st_mid = valid // 2
    cp_spike = cp_base.copy()
    u_mid = topo['ibl_topology']['upper_indices'][st_mid]
    cp_spike[u_mid] = np.concatenate([np.linspace(-1.6, -1.3, 14), np.linspace(-0.8, 0.35, 6)])

    def run_eval(cp_arr):
        rec = csdl.Recorder()
        rec.start()
        res = evaluate_stratford_separation(
            cp_node0=csdl.Variable(value=cp_arr),
            dynamic_panel_centers=csdl.Variable(value=centers),
            v_cruise=csdl.Variable(value=230.0),
            rho_cruise=csdl.Variable(value=0.38),
            mu_air=csdl.Variable(value=1.4e-5),
            stratford_topology=topo,
            check_lower_surface=True,
        )
        s_grid = res['S_grid']
        s_dense = res['S_dense_2d']
        constrs = res['dv_stratford_constraints']
        max_s = res['max_stratford']
        rec.stop()
        sim = csdl.experimental.PySimulator(rec)
        sim.run()
        return (
            np.asarray(sim[s_grid]),
            np.asarray(sim[s_dense]),
            np.asarray(sim[constrs]),
            float(np.asarray(sim[max_s]).item()),
        )

    s_grid_base, s_dense_base, constrs_base, max_base = run_eval(cp_base)
    assert s_dense_base.shape == (len(topo['u_dense']), len(topo['v_dense']))
    assert np.all(np.isfinite(s_dense_base))
    assert np.linalg.cond(topo['Mu_inv']) < 20.0
    assert np.linalg.cond(topo['Mv_inv_T']) < 20.0
    assert float(s_dense_base[0, -1]) == pytest.approx(float(s_grid_base[0, valid - 1]), abs=1e-10)
    assert float(s_dense_base[-1, -1]) == pytest.approx(float(s_grid_base[-1, valid - 1]), abs=1e-10)
    assert float(np.max(np.abs(s_dense_base[:, 1] - s_dense_base[:, 0]))) < 1e-3
    assert float(np.min(s_dense_base)) >= -0.03
    assert float(np.max(s_dense_base)) <= float(np.max(s_grid_base[:, :valid])) + 0.03
    assert np.all(constrs_base < S_CRIT)
    assert max_base < S_CRIT

    s_grid_spike, s_dense_spike, constrs_spike, max_spike = run_eval(cp_spike)
    spike_grid_val = float(s_grid_spike[-1, st_mid])
    assert spike_grid_val > 0.55
    assert float(s_dense_spike[-1, -1]) == pytest.approx(float(s_grid_spike[-1, valid - 1]), abs=1e-10)
    # Single-station Kronecker spike sits between v_dense samples on full_mesh,
    # so dense sampling still recovers >90% of peak (> S_CRIT) without blurring.
    assert float(np.max(s_dense_spike[-1, :])) >= 0.90 * spike_grid_val
    assert float(np.max(constrs_spike)) > S_CRIT
    assert float(constrs_spike[0]) < S_CRIT
    assert max_spike > S_CRIT


def test_stratford_scamber_virtual_origin_and_cosine_te_cushion(fast_mesh):
    """Verify Change 6: aft-loaded S-camber + half-cosine TE cusp stays attached (< S_crit) cleanly."""
    topo = build_stratford_topology(
        points=fast_mesh.points * 7.5,
        cells_dict=fast_mesh.cells_dict,
        num_ffd_stations=5,
        scale_factor=1.0,
    )
    pts = fast_mesh.points * 7.5
    quads = fast_mesh.cells_dict['quad']
    total_quads = len(quads)
    centers = pts[quads].mean(axis=1)
    n_st = topo['num_mesh_stations']

    # S-cambered centerbody Cp profile (gentle forward -0.22 -> aft reflex suction -0.39 -> smooth TE +0.22)
    # on a 30m centerbody chord, verifying virtual origin + smooth TE cusp taper keep S attached.
    centers_30m = centers * 4.0  # 30 m chord, 20 panels
    cp_scamber = np.zeros(total_quads)
    u_ref = np.array([
        0.84, 0.72, 0.45, 0.10, -0.20, -0.37, -0.35, -0.30, -0.25, -0.20,
        -0.16, -0.22, -0.35, -0.39, -0.23, -0.04, 0.06, 0.12, 0.17, 0.22,
    ])
    l_ref = np.linspace(0.75, 0.16, 20)
    for st in range(n_st):
        u_idx = topo['ibl_topology']['upper_indices'][st]
        l_idx = topo['ibl_topology']['lower_indices'][st]
        cp_scamber[u_idx] = u_ref
        cp_scamber[l_idx] = l_ref

    rec = csdl.Recorder()
    rec.start()
    res = evaluate_stratford_separation(
        cp_node0=csdl.Variable(value=cp_scamber),
        dynamic_panel_centers=csdl.Variable(value=centers_30m),
        v_cruise=csdl.Variable(value=250.0),
        rho_cruise=csdl.Variable(value=0.38),
        mu_air=csdl.Variable(value=1.4e-5),
        stratford_topology=topo,
        check_lower_surface=True,
    )
    rec.stop()
    sim = csdl.experimental.PySimulator(rec)
    sim.run()
    max_s = float(np.asarray(sim[res['max_stratford']]).item())
    assert max_s < S_CRIT, f"Attached S-camber profile falsely exceeded S_crit: S={max_s}"




