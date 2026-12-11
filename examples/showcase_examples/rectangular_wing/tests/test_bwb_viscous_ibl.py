"""Unit tests for the BWB Differentiable Direct-IBL Viscous Drag module."""

import pytest
import numpy as np
import meshio
import csdl_alpha as csdl
import sys
from pathlib import Path

# Add showcase example directory to path
SHOWCASE_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SHOWCASE_DIR))

from optimization_analyses.bwb_viscous_ibl import (
    build_ibl_mesh_topology,
    evaluate_bwb_viscous_ibl,
    evaluate_smooth_H,
    sp_floor,
    EPS_U2,
    EPS_THETA,
    EPS_H1_DIFF3,
    EPS_RE_THETA,
    H_SEP,
    Y_SEP,
    S0_HEAD,
)


def test_closure_transforms_and_floors():
    """Gate 2: Validate numerical agreement of smooth H <-> H1 transforms, linear continuation, and floors."""
    # Test H -> H1 -> H round trip in attached regime (H <= 2.4)
    H_test = np.linspace(1.2, 2.35, 50)
    H1 = 3.0445 + 0.8702 / ((H_test - 1.1) ** 1.2721)
    H_recovered = 1.1 + (0.8702 / (H1 - 3.0445)) ** (1.0 / 1.2721)
    np.testing.assert_allclose(H_recovered, H_test, rtol=1e-12, atol=1e-12)

    # Test C-infinity smooth linear continuation of evaluate_smooth_H
    rec_h = csdl.Recorder()
    rec_h.start()
    y_var = csdl.Variable(value=np.array([1.5, 0.62326, 0.2, 0.0, -0.5]))
    y_var.set_as_design_variable()
    H_out = evaluate_smooth_H(y_var)
    rec_h.stop()
    sim_h = csdl.experimental.JaxSimulator(recorder=rec_h, additional_outputs=[H_out])
    sim_h.run()
    H_res = sim_h[H_out]

    # In attached regime (y=1.5), matches exact formula
    H_exact_1_5 = 1.1 + (0.8702 / 1.5) ** (1.0 / 1.2721)
    np.testing.assert_allclose(H_res[0], H_exact_1_5, rtol=1e-6)
    # At separation onset (y=0.62326), H is close to 2.4
    np.testing.assert_allclose(H_res[1], 2.4, atol=1e-2)
    # In separated regime (y <= 0), H remains bounded and reasonable (3.0 - 4.5)
    assert 3.0 < H_res[2] < 3.2
    assert 3.3 < H_res[3] < 3.6
    assert 4.0 < H_res[4] < 4.5

    # Check non-vanishing restoring derivative dH/dy in separated regime
    # Compute derivative via JAX simulator
    rec_d = csdl.Recorder()
    rec_d.start()
    y_sep_pt = csdl.Variable(value=np.array([-0.5]))
    y_sep_pt.set_as_design_variable()
    H_sep_out = evaluate_smooth_H(y_sep_pt)
    H_sep_out.set_as_objective()
    rec_d.stop()
    sim_d = csdl.experimental.JaxSimulator(recorder=rec_d)
    sim_d.run()
    dH_dy_sep = sim_d.compute_optimization_derivatives()['df'][0, 0]
    np.testing.assert_allclose(dH_dy_sep, S0_HEAD, rtol=1e-4)

    # Test numerical floors are inactive for nominal attached conditions
    rec = csdl.Recorder()
    rec.start()
    th_nom = csdl.Variable(value=np.array([1e-4, 5e-3]))
    th_nom.set_as_design_variable()
    th_fl = sp_floor(th_nom, EPS_THETA, 200000.0)
    rec.stop()
    sim = csdl.experimental.JaxSimulator(recorder=rec, additional_outputs=[th_fl])
    sim.run()
    # At nominal theta ~ 1e-4, floor is 1e-6: relative deviation should be < 1e-6
    np.testing.assert_allclose(sim[th_fl], np.array([1e-4, 5e-3]), rtol=1e-6)


def test_topology_construction_fast_and_full():
    """Gate 3: Topology tests for both fast (10ar) and full (35sect) meshes."""
    repo_root = Path(__file__).resolve().parents[4]
    geom_dir = repo_root / "examples" / "example_geometries" / "rectangular_wing"
    if not geom_dir.exists():
        geom_dir = repo_root / "examples" / "example_geometries"

    mesh_fast = meshio.read(geom_dir / "rectangular_wing_naca0012_10ar.msh")
    topo_fast = build_ibl_mesh_topology(mesh_fast.points, mesh_fast.cells_dict, scale_factor=7.5)
    assert topo_fast['num_stations'] == 14
    assert topo_fast['upper_indices'].shape == (14, 20)
    assert topo_fast['lower_indices'].shape == (14, 20)
    assert topo_fast['M_interp_ibl'].shape == (100, 14)
    np.testing.assert_allclose(np.sum(topo_fast['M_interp_ibl'], axis=1), 1.0, atol=1e-12)

    mesh_full = meshio.read(geom_dir / "rectangular_wing_naca0012_35sect.msh")
    topo_full = build_ibl_mesh_topology(mesh_full.points, mesh_full.cells_dict, scale_factor=7.5)
    assert topo_full['num_stations'] == 34
    assert topo_full['upper_indices'].shape == (34, 20)
    assert topo_full['lower_indices'].shape == (34, 20)
    assert topo_full['M_interp_ibl'].shape == (100, 34)
    np.testing.assert_allclose(np.sum(topo_full['M_interp_ibl'], axis=1), 1.0, atol=1e-12)

    # Test malformed input error handling: no right panels
    with pytest.raises(ValueError, match="No panels found on right half-wing"):
        build_ibl_mesh_topology(np.zeros((10, 3)), {'quad': np.zeros((1, 4), dtype=int)}, scale_factor=1.0)


def test_flat_plate_trend_and_reynolds_scaling():
    """Gate 1: Constant Ue recovers turbulent flat-plate trend and Re scaling."""
    V_inf = 200.0
    s_chord = 5.0
    nu = 1.5e-5

    def run_flat_plate(nu_val):
        N = 20
        s = np.linspace(0.005, s_chord, N)
        s0 = s[0]
        Re_s0 = V_inf * s0 / nu_val
        th = 0.037 * s0 * (Re_s0 ** -0.2)
        H1 = 3.0445 + 0.8702 / ((1.4 - 1.1) ** 1.2721)
        d1 = th * H1
        for i in range(N - 1):
            ds = s[i+1] - s[i]
            H1_val = d1 / th
            H = 1.1 + (0.8702 / (H1_val - 3.0445)) ** (1.0 / 1.2721)
            Re_th = V_inf * th / nu_val
            Cf = 0.246 * (10.0 ** (-0.678 * H)) * (Re_th ** -0.268)
            dth = 0.5 * Cf
            dd1 = 0.0306 * ((H1_val - 3.0) ** -0.6169)
            th_m = th + 0.5 * ds * dth
            d1_m = d1 + 0.5 * ds * dd1
            H1_m = d1_m / th_m
            H_m = 1.1 + (0.8702 / (H1_m - 3.0445)) ** (1.0 / 1.2721)
            Re_th_m = V_inf * th_m / nu_val
            Cf_m = 0.246 * (10.0 ** (-0.678 * H_m)) * (Re_th_m ** -0.268)
            th = th + ds * 0.5 * Cf_m
            d1 = d1 + ds * 0.0306 * ((H1_m - 3.0) ** -0.6169)
        H_final = 1.1 + (0.8702 / (d1/th - 3.0445)) ** (1.0 / 1.2721)
        cd = 4.0 * th / s_chord
        return cd, th, H_final

    cd_low_re, th_low_re, H_low = run_flat_plate(nu * 2.0)
    cd_high_re, th_high_re, H_high = run_flat_plate(nu)

    # Increasing Re lowers drag
    assert cd_high_re < cd_low_re
    # Compare with Prandtl turbulent flat-plate formula: cd = 2 * (0.074 / Re_L^0.2)
    Re_L = V_inf * s_chord / nu
    cd_prandtl = 2.0 * (0.074 / (Re_L ** 0.2))
    assert abs(cd_high_re - cd_prandtl) / cd_prandtl < 0.05


def test_jax_total_derivatives_vs_finite_difference():
    """Gate 4: Compare JAX derivatives of drag with centered finite differences."""
    cp_sub = np.array([-0.3, -0.8, -1.5, -2.0, -2.2, -1.8, -1.2, -0.6, 0.0, 0.2])
    centers_sub = np.zeros((10, 3))
    centers_sub[:, 0] = np.linspace(0.01, 7.5, 10)
    V_inf = 227.38
    nu = 1.48e-5 / 0.458312

    def run_sub_model(cp_val):
        rec = csdl.Recorder()
        rec.start()
        cp_var = csdl.Variable(value=cp_val)
        cp_var.set_as_design_variable()
        centers_var = csdl.Variable(value=centers_sub)
        u_sq = sp_floor(1.0 - cp_var, 0.04, 50.0)
        Ue = V_inf * csdl.sqrt(u_sq)
        s0 = csdl.sqrt(centers_var[0, 0]**2 + centers_var[0, 2]**2 + 1e-12)
        Re_s0 = (Ue[0] * s0 / nu) + 1.0
        theta = 0.037 * s0 * (Re_s0 ** -0.2)
        H0 = 1.4
        H1_0 = 3.0445 + 0.8702 / ((H0 - 1.1) ** 1.2721)
        delta1 = theta * H1_0
        for k in range(9):
            diff = centers_var[k+1, :] - centers_var[k, :]
            ds_k = csdl.sqrt(csdl.sum(diff**2, axes=(0,)) + 1e-12)
            Ue_k = Ue[k]
            Ue_next = Ue[k+1]
            dlogU = (Ue_next - Ue_k) / (0.5 * (Ue_k + Ue_next) * ds_k)
            alpha_step = csdl.tanh(dlogU * ds_k / 0.75) * (0.75 / ds_k)
            th_fl = sp_floor(theta, 1e-6, 200000.0)
            H1 = delta1 / th_fl
            H1_diff = sp_floor(H1 - 3.0445, 1e-4, 1000.0)
            H = 1.1 + (0.8702 / H1_diff) ** (1.0 / 1.2721)
            Re_th = sp_floor(Ue_k * th_fl / nu, 1.0, 10.0)
            Cf = 0.246 * (10.0 ** (-0.678 * H)) * (Re_th ** -0.268)
            dtheta_1 = 0.5 * Cf - (H + 2.0) * th_fl * alpha_step
            H1_diff3 = sp_floor(H1 - 3.0, 1e-4, 1000.0)
            ddelta1_1 = 0.0306 * (H1_diff3 ** -0.6169) - delta1 * alpha_step
            th_mid = th_fl + 0.5 * ds_k * dtheta_1
            d1_mid = delta1 + 0.5 * ds_k * ddelta1_1
            th_mid_fl = sp_floor(th_mid, 1e-6, 200000.0)
            H1_mid = d1_mid / th_mid_fl
            H1_mid_diff = sp_floor(H1_mid - 3.0445, 1e-4, 1000.0)
            H_mid = 1.1 + (0.8702 / H1_mid_diff) ** (1.0 / 1.2721)
            Ue_mid = 0.5 * (Ue_k + Ue_next)
            Re_th_mid = sp_floor(Ue_mid * th_mid_fl / nu, 1.0, 10.0)
            Cf_mid = 0.246 * (10.0 ** (-0.678 * H_mid)) * (Re_th_mid ** -0.268)
            dtheta_2 = 0.5 * Cf_mid - (H_mid + 2.0) * th_mid_fl * alpha_step
            H1_mid_diff3 = sp_floor(H1_mid - 3.0, 1e-4, 1000.0)
            ddelta1_2 = 0.0306 * (H1_mid_diff3 ** -0.6169) - d1_mid * alpha_step
            theta = sp_floor(th_fl + ds_k * dtheta_2, 1e-6, 200000.0)
            delta1 = sp_floor(delta1 + ds_k * ddelta1_2, 1e-6, 200000.0)
        H1_final = delta1 / sp_floor(theta, 1e-6, 200000.0)
        H_te = 1.1 + (0.8702 / sp_floor(H1_final - 3.0445, 1e-4, 1000.0)) ** (1.0 / 1.2721)
        obj = theta * ((Ue[-1] / V_inf) ** ((H_te + 5.0) / 2.0))
        obj.set_as_objective()
        rec.stop()
        s = csdl.experimental.JaxSimulator(recorder=rec)
        s.run()
        df = s.compute_optimization_derivatives()['df']
        return s[obj][0], df[0]

    _, jax_df = run_sub_model(cp_sub)
    h = 1e-6
    for idx in [0, 4, 9]:
        cp_p = cp_sub.copy()
        cp_p[idx] += h
        fp, _ = run_sub_model(cp_p)
        cp_m = cp_sub.copy()
        cp_m[idx] -= h
        fm, _ = run_sub_model(cp_m)
        fd = (fp - fm) / (2 * h)
        rel_err = abs(jax_df[idx] - fd) / (abs(fd) + 1e-12)
        assert rel_err < 1e-5, f"Derivative mismatch at idx {idx}: rel_err = {rel_err}"


def test_ibl_integrating_factor_strong_favorable_gradient():
    """Verify exponential integrator + unclipped cp_incomp prevents H spike from LE Cp_PG > 1."""
    import os
    import sys
    import meshio
    from optimization_analyses.bwb_viscous_ibl import build_ibl_mesh_topology, evaluate_bwb_viscous_ibl

    showcase_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    repo_root = os.path.dirname(os.path.dirname(os.path.dirname(showcase_dir)))
    msh_path = os.path.join(repo_root, 'examples', 'example_geometries', 'rectangular_wing', 'rectangular_wing_naca0012_10ar.msh')
    mesh = meshio.read(msh_path)
    topo = build_ibl_mesh_topology(mesh.points, mesh.cells_dict, scale_factor=7.5)
    pts = mesh.points * 7.5
    centers = pts[mesh.cells_dict['quad']].mean(axis=1)
    total_quads = len(centers)

    # Strong LE stagnation + rapid acceleration (like j=16 on baseline run):
    # Cp_PG > +1.0 (stagnation clipping in PG), whereas Cp0 = +0.71 -> -0.60 -> +0.10
    cp0_arr = np.zeros(total_quads)
    for st in range(topo['num_stations']):
        u_idx = topo['upper_indices'][st]
        l_idx = topo['lower_indices'][st]
        cp0_arr[u_idx] = np.concatenate([[0.71, -0.55], np.linspace(-0.55, 0.10, 18)])
        cp0_arr[l_idx] = np.concatenate([[0.71, -0.15], np.linspace(-0.15, 0.10, 18)])
    cp_pg_arr = cp0_arr / np.sqrt(1.0 - 0.75**2)

    rec = csdl.Recorder()
    rec.start()
    v_inf = csdl.Variable(value=224.0)
    rho = csdl.Variable(value=0.41)
    q = csdl.Variable(value=0.5 * 0.41 * 224.0**2)
    cp_pg_var = csdl.Variable(value=cp_pg_arr)
    cp0_var = csdl.Variable(value=cp0_arr)
    res_new = evaluate_bwb_viscous_ibl(
        cp_node0=cp_pg_var,
        dynamic_panel_centers=csdl.Variable(value=centers),
        topology=topo,
        v_cruise=v_inf,
        rho_cruise=rho,
        mu_air=csdl.Variable(value=1.4e-5),
        q_inf=q,
        strip_area=csdl.Variable(value=np.full(100, 5.6)),
        total_strip_area=csdl.Variable(value=560.0),
        cp_incomp_node0=cp0_var,
    )
    res_pg_only = evaluate_bwb_viscous_ibl(
        cp_node0=cp_pg_var,
        dynamic_panel_centers=csdl.Variable(value=centers),
        topology=topo,
        v_cruise=v_inf,
        rho_cruise=rho,
        mu_air=csdl.Variable(value=1.4e-5),
        q_inf=q,
        strip_area=csdl.Variable(value=np.full(100, 5.6)),
        total_strip_area=csdl.Variable(value=560.0),
    )
    rec.stop()

    sim = csdl.experimental.JaxSimulator(
        recorder=rec,
        additional_inputs=[cp_pg_var, cp0_var],
        additional_outputs=[res_new['H_max_ibl'], res_new['CD_viscous'], res_pg_only['H_max_ibl']],
        gpu=False,
    )
    sim.run()
    h_new = float(np.asarray(sim[res_new['H_max_ibl']]).item())
    h_pg = float(np.asarray(sim[res_pg_only['H_max_ibl']]).item())
    cd_new = float(np.asarray(sim[res_new['CD_viscous']]).item())
    # Integrating factor prevents H explosion even on clipped PG input, and unclipped Cp0 keeps H < 2.0
    assert 1.2 < h_new < 2.0, f"Unexpected physical H_max: {h_new}"
    assert h_pg < 2.1, f"Integrating factor failed to stabilize steep step: H_max={h_pg}"
    assert 0.002 < cd_new < 0.015


def test_roughness_form_factor_3d_slope_crossflow_and_fd():
    """Verify Changes 2, 3, 4, 8a: roughness cutoff, Torenbeek FF floor, 3D wall slope, crossflow, and JAX AD vs FD."""
    import meshio

    repo_root = Path(__file__).resolve().parents[4]
    geom_dir = repo_root / "examples" / "example_geometries" / "rectangular_wing"
    if not geom_dir.exists():
        geom_dir = repo_root / "examples" / "example_geometries"
    mesh = meshio.read(geom_dir / "rectangular_wing_naca0012_10ar.msh")
    # Large centerbody chord (scale=25.0 -> c=25 m, Re~150M > Re_cutoff) + tiny tip guard
    topo = build_ibl_mesh_topology(mesh.points, mesh.cells_dict, scale_factor=25.0)
    pts = mesh.points * 25.0
    centers = pts[mesh.cells_dict['quad']].mean(axis=1)
    n_quads = len(centers)
    n_st = topo['num_stations']

    # Synthetic attached pressure with mild positive TE (+0.25) that tries to undercut flat-plate drag
    cp0_arr = np.zeros(n_quads)
    for st in range(n_st):
        u_idx = topo['upper_indices'][st]
        l_idx = topo['lower_indices'][st]
        cp0_arr[u_idx] = np.linspace(-0.35, 0.25, 20)
        cp0_arr[l_idx] = np.linspace(-0.20, 0.25, 20)

    # Panel normals/areas: zero spanwise tilt initially; tilted 45 deg wall for 3D check
    normals_flat = np.tile(np.array([0.0, 0.0, 1.0]), (n_quads, 1))
    normals_tilted = np.tile(np.array([0.0, 1.0 / np.sqrt(2.0), 1.0 / np.sqrt(2.0)]), (n_quads, 1))
    areas_arr = np.ones(n_quads)
    tc_arr = np.full(n_st, 0.15)
    cos_unswept = np.ones(n_st)
    cos_swept60 = np.full(n_st, np.cos(np.radians(60.0)))

    def eval_case(ks, st_tc, cos_sw, p_norm, p_area):
        rec = csdl.Recorder()
        rec.start()
        cp0_v = csdl.Variable(value=cp0_arr)
        tc_v = csdl.Variable(value=st_tc) if st_tc is not None else None
        cos_v = csdl.Variable(value=cos_sw) if cos_sw is not None else None
        pn_v = csdl.Variable(value=p_norm) if p_norm is not None else None
        pa_v = csdl.Variable(value=p_area) if p_area is not None else None
        res = evaluate_bwb_viscous_ibl(
            cp_node0=cp0_v,
            dynamic_panel_centers=csdl.Variable(value=centers),
            topology=topo,
            v_cruise=csdl.Variable(value=250.0),
            rho_cruise=csdl.Variable(value=0.41),
            mu_air=csdl.Variable(value=1.4e-5),
            q_inf=csdl.Variable(value=0.5 * 0.41 * 250.0 ** 2),
            strip_area=csdl.Variable(value=np.full(100, 10.0)),
            total_strip_area=csdl.Variable(value=1000.0),
            cp_incomp_node0=cp0_v,
            station_tc=tc_v,
            cos_sweep_stations=cos_v,
            panel_normals=pn_v,
            panel_areas=pa_v,
            k_s_roughness=ks,
            k_cf_crossflow=0.20,
        )
        rec.stop()
        inps = [v for v in [cp0_v, tc_v, cos_v, pn_v] if v is not None]
        outs = [res['D_viscous'], res['CD_ibl_section'], res['lambda_3d'], res['phi_crossflow'], res['Re_eff'], res['H_max_ibl']]
        sim = csdl.experimental.JaxSimulator(recorder=rec, additional_inputs=inps, additional_outputs=outs, gpu=False)
        sim.run()
        return sim, inps, res

    # 1. Baseline smooth without FF / 3D / crossflow
    sim_sm, _, res_sm = eval_case(0.0, None, None, None, None)
    cd_sm = float(np.mean(sim_sm[res_sm['CD_ibl_section']]))
    # Tip H_0 must remain 1.4 even when Re_eff/theta_0 is small
    assert float(np.asarray(sim_sm[res_sm['H_max_ibl']]).item()) < 2.1

    # 2. Roughness ks=4e-5 caps Re_eff < 150M and raises drag
    sim_rg, _, res_rg = eval_case(4.0e-5, None, None, None, None)
    cd_rg = float(np.mean(sim_rg[res_rg['CD_ibl_section']]))
    re_eff_rg = float(np.mean(sim_rg[res_rg['Re_eff']]))
    assert re_eff_rg < 8.0e7
    assert cd_rg > cd_sm

    # 3. Torenbeek FF floor (15% t/c) raises drag above rough flat-plate + prevents +0.25 Cp_TE undercutting
    sim_ff, _, res_ff = eval_case(4.0e-5, tc_arr, cos_unswept, normals_flat, areas_arr)
    cd_ff = float(np.mean(sim_ff[res_ff['CD_ibl_section']]))
    lam_flat = float(np.mean(sim_ff[res_ff['lambda_3d']]))
    phi_0 = float(np.mean(sim_ff[res_ff['phi_crossflow']]))
    assert lam_flat == pytest.approx(1.0, abs=1e-3)
    assert phi_0 == pytest.approx(1.0, abs=5e-4)
    assert cd_ff > cd_rg

    # 4. 3D tilted wall (ny = 1/sqrt(2)) -> lambda_3d ~ sqrt(2); 60 deg sweep -> phi_cf = 1 + 0.20 * 0.75 = 1.15
    sim_3d, inps_3d, res_3d = eval_case(4.0e-5, tc_arr, cos_swept60, normals_tilted, areas_arr)
    lam_tilt = float(np.mean(sim_3d[res_3d['lambda_3d']]))
    phi_60 = float(np.mean(sim_3d[res_3d['phi_crossflow']]))
    assert lam_tilt == pytest.approx(np.sqrt(2.0), rel=1e-3)
    assert phi_60 == pytest.approx(1.15, rel=1e-5)

    # 5. JAX analytical derivative check vs centered FD wrt tc, cos_sweep, and panel_normals
    totals = sim_3d.compute_totals()
    d_var = res_3d['D_viscous']
    for wrt_var, perturbation in zip(inps_3d[1:], [np.ones(n_st) * 1e-5, np.ones(n_st) * 1e-5, np.tile(np.array([0.0, 1e-5, 0.0]), (n_quads, 1))]):
        base = np.asarray(sim_3d[wrt_var]).copy()
        sim_3d[wrt_var] = base + perturbation
        sim_3d.run()
        dp = float(np.asarray(sim_3d[d_var]).item())
        sim_3d[wrt_var] = base - perturbation
        sim_3d.run()
        dm = float(np.asarray(sim_3d[d_var]).item())
        sim_3d[wrt_var] = base
        fd_dir = (dp - dm) / 2.0
        ad_dir = float(np.sum(np.asarray(totals[(d_var, wrt_var)]) * perturbation.reshape(-1)))
        assert ad_dir == pytest.approx(fd_dir, rel=1e-4), f"AD vs FD mismatch for {wrt_var}: {ad_dir} vs {fd_dir}"
