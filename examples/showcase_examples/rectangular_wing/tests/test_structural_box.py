"""Tests for BredtCSBox closed-cell torsion constant and shear stresses."""

import os
import sys

SHOWCASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if SHOWCASE_DIR not in sys.path:
    sys.path.insert(0, SHOWCASE_DIR)

import numpy as np
import csdl_alpha as csdl
import aframe
import pytest

from physics_models.structural_box import BredtCSBox, compute_effective_box_height, compute_swept_box_width


def test_bredt_csbox_torsion_constant_and_stress():
    """Verify closed-cell Bredt-Batho J, shear stress, and additive/subtractive webs."""
    width = 2.0
    height = 0.4
    ttop = 0.02
    tbot = 0.02
    tweb = 0.015
    M_x_val = 2.0e5
    F_z_val = 1.0e5

    recorder = csdl.Recorder()
    recorder.start()
    w_var = csdl.Variable(value=np.array([width]))
    h_var = csdl.Variable(value=np.array([height]))
    tt_var = csdl.Variable(value=np.array([ttop]))
    tb_var = csdl.Variable(value=np.array([tbot]))
    tw_var = csdl.Variable(value=np.array([tweb]))

    # Symmetric equal-opposite nodal loads so mid-element resultant equals M_x_val, F_z_val
    loads_np = np.zeros((1, 12))
    loads_np[0, 2] = F_z_val
    loads_np[0, 8] = -F_z_val
    loads_np[0, 3] = M_x_val
    loads_np[0, 9] = -M_x_val
    loads_var = csdl.Variable(value=loads_np)

    box_bredt = BredtCSBox(ttop=tt_var, tbot=tb_var, tweb=tw_var, height=h_var, width=w_var)
    box_legacy = aframe.CSBox(ttop=tt_var, tbot=tb_var, tweb=tw_var, height=h_var, width=w_var)

    stress_bredt = box_bredt.stress(loads_var)
    j_bredt = box_bredt.ix
    j_legacy = box_legacy.ix
    iy_bredt = box_bredt.iy
    recorder.stop()

    sim = csdl.experimental.JaxSimulator(
        recorder=recorder,
        additional_inputs=[w_var, h_var, tt_var, tb_var, tw_var],
        additional_outputs=[j_bredt, j_legacy, iy_bredt, stress_bredt],
        gpu=False,
    )
    sim.run()

    w_m = width - tweb
    h_m = height - ttop
    a_m = w_m * h_m
    j_analytic = 4.0 * a_m**2 / (w_m / ttop + w_m / tbot + 2.0 * h_m / tweb)

    j_b_val = float(sim[j_bredt][0])
    j_l_val = float(sim[j_legacy][0])
    assert j_b_val == pytest.approx(j_analytic, rel=1e-4)
    # Legacy iy + iz greatly overestimates flat wingbox torsion constant
    assert j_l_val > 4.0 * j_b_val

    s_val = np.asarray(sim[stress_bredt])[0]
    assert s_val.shape == (6,)

    # Analytical skin Bredt von Mises: sqrt(3) * M_x / (2 * A_m * t_top)
    tau_skin = M_x_val / (2.0 * a_m * ttop)
    vm_skin = np.sqrt(3.0 * tau_skin**2 + 1e-8)
    assert s_val[0] == pytest.approx(vm_skin, rel=1e-3)
    assert s_val[1] == pytest.approx(vm_skin, rel=1e-3)
    assert s_val[2] == pytest.approx(vm_skin, rel=1e-3)
    assert s_val[3] == pytest.approx(vm_skin, rel=1e-3)

    # Front and rear webs should capture both |tau_tor + tau_shear| and |-tau_tor + tau_shear|
    tau_tor_web = M_x_val / (2.0 * a_m * tweb)
    iy_val = float(sim[iy_bredt][0])
    Q_val = width * ttop * (height / 2.0) + 2.0 * (height / 2.0) * tweb * (height / 4.0)
    tau_shear = F_z_val * Q_val / (iy_val * 2.0 * tweb + 1e-8)
    assert s_val[4] == pytest.approx(np.sqrt(3.0 * (tau_tor_web + tau_shear) ** 2 + 1e-8), rel=1e-4)
    assert s_val[5] == pytest.approx(np.sqrt(3.0 * (-tau_tor_web + tau_shear) ** 2 + 1e-8), rel=1e-4)
    assert np.max(s_val[4:6]) > np.min(s_val[4:6])


def test_bredt_csbox_derivatives():
    """Verify JAX derivatives of J and peak web stress match finite differences."""
    recorder = csdl.Recorder()
    recorder.start()
    w_var = csdl.Variable(value=np.array([1.8]))
    h_var = csdl.Variable(value=np.array([0.25]))
    tt_var = csdl.Variable(value=np.array([0.015]))
    tb_var = csdl.Variable(value=np.array([0.015]))
    tw_var = csdl.Variable(value=np.array([0.012]))
    loads_np = np.zeros((1, 12))
    loads_np[0, 2] = 8.0e4
    loads_np[0, 8] = -8.0e4
    loads_np[0, 3] = 1.5e5
    loads_np[0, 9] = -1.5e5
    loads_np[0, 4] = 3.0e5
    loads_np[0, 10] = -3.0e5
    loads_var = csdl.Variable(value=loads_np)

    box = BredtCSBox(ttop=tt_var, tbot=tb_var, tweb=tw_var, height=h_var, width=w_var)
    stress = box.stress(loads_var)
    max_vm = csdl.maximum(stress, axes=(1,), rho=1.0)[0]
    j_val = box.ix[0]
    recorder.stop()

    sim = csdl.experimental.JaxSimulator(
        recorder=recorder,
        additional_inputs=[h_var, tw_var, tt_var],
        additional_outputs=[j_val, max_vm],
        gpu=False,
    )
    sim.run()
    totals = sim.compute_totals()

    eps = 1e-6
    for inp_var in [h_var, tw_var, tt_var]:
        x0 = float(sim[inp_var][0])
        sim[inp_var] = np.array([x0 + eps])
        sim.run()
        j_p, s_p = float(np.asarray(sim[j_val]).item()), float(np.asarray(sim[max_vm]).item())
        sim[inp_var] = np.array([x0 - eps])
        sim.run()
        j_m, s_m = float(np.asarray(sim[j_val]).item()), float(np.asarray(sim[max_vm]).item())
        sim[inp_var] = np.array([x0])

        fd_j = (j_p - j_m) / (2 * eps)
        fd_s = (s_p - s_m) / (2 * eps)
        ad_j = float(totals[(j_val, inp_var)][0, 0])
        ad_s = float(totals[(max_vm, inp_var)][0, 0])
        assert ad_j == pytest.approx(fd_j, rel=1e-4)
        assert ad_s == pytest.approx(fd_s, rel=1e-4)


def test_effective_box_height_inscribed_cap_and_twist_invariance():
    """Verify inscribed clear height penalizes shoulder pinching while staying twist-invariant."""
    x_fracs = np.array([0.15, 0.2625, 0.375, 0.4875, 0.60])
    w_box = np.array([[1.0, 4.0, 2.0, 4.0, 1.0]]) / 12.0
    # Expand for 2 beam nodes
    W_box_mat = np.zeros((2, 10))
    for k in range(5):
        W_box_mat[0, k * 2] = w_box[0, k]
        W_box_mat[1, k * 2 + 1] = w_box[0, k]

    # Case 1: Uniform box height h=0.20c with S-camber vs symmetric
    chord = 2.0
    le_0 = np.array([[0.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    te_0 = np.array([[chord, 0.0, 0.0], [chord, 1.0, 0.0]])
    # Symmetric thickness 0.20 -> upper=+0.10, lower=-0.10 -> mean=0.20, 0.7*0.20=0.14
    u_sym = np.zeros((5, 2, 3))
    l_sym = np.zeros((5, 2, 3))
    for k, xf in enumerate(x_fracs):
        u_sym[k, :, 0] = xf * chord
        u_sym[k, :, 1] = [0.0, 1.0]
        u_sym[k, :, 2] = 0.10
        l_sym[k, :, 0] = xf * chord
        l_sym[k, :, 1] = [0.0, 1.0]
        l_sym[k, :, 2] = -0.10

    # Pinched/S-cambered section with IDENTICAL Simpson thickness 0.20
    # (camber z_c drops forward -0.08 at x=0.15 and rises +0.08 at x=0.60)
    u_pinch = u_sym.copy()
    l_pinch = l_sym.copy()
    camber_shift = np.linspace(-0.08, 0.08, 5)
    for k in range(5):
        u_pinch[k, :, 2] += camber_shift[k]
        l_pinch[k, :, 2] += camber_shift[k]

    # Twist rotated version of symmetric box by -8 deg
    ang = np.radians(-8.0)
    ca, sa = np.cos(ang), np.sin(ang)
    def rot_pts(pts):
        out = pts.copy()
        out[..., 0] = pts[..., 0] * ca + pts[..., 2] * sa
        out[..., 2] = -pts[..., 0] * sa + pts[..., 2] * ca
        return out

    rec = csdl.Recorder()
    rec.start()
    u_sym_v = csdl.Variable(value=u_sym.reshape((-1, 3)))
    h_sym, _ = compute_effective_box_height(
        u_sym_v,
        csdl.Variable(value=l_sym.reshape((-1, 3))),
        csdl.Variable(value=le_0),
        csdl.Variable(value=te_0),
        W_box_mat, 5, 2, 0.7, 1.0,
    )
    h_pinch, _ = compute_effective_box_height(
        csdl.Variable(value=u_pinch.reshape((-1, 3))),
        csdl.Variable(value=l_pinch.reshape((-1, 3))),
        csdl.Variable(value=le_0),
        csdl.Variable(value=te_0),
        W_box_mat, 5, 2, 0.7, 1.0,
    )
    h_rot, _ = compute_effective_box_height(
        csdl.Variable(value=rot_pts(u_sym).reshape((-1, 3))),
        csdl.Variable(value=rot_pts(l_sym).reshape((-1, 3))),
        csdl.Variable(value=rot_pts(le_0)),
        csdl.Variable(value=rot_pts(te_0)),
        W_box_mat, 5, 2, 0.7, 1.0,
    )
    rec.stop()

    sim = csdl.experimental.JaxSimulator(recorder=rec, additional_inputs=[u_sym_v], additional_outputs=[h_sym, h_pinch, h_rot], gpu=False)
    sim.run()
    v_sym = float(sim[h_sym][0])
    v_pinch = float(sim[h_pinch][0])
    v_rot = float(sim[h_rot][0])
    # Clean box uses 0.7*0.20 = 0.14 (since 0.85*0.20=0.17 > 0.14), invariant to rotation
    assert v_sym == pytest.approx(0.14, abs=2e-3)
    assert v_rot == pytest.approx(v_sym, rel=1e-6)
    # Pinched box clears only 0.04m inscribed height -> strongly penalized to ~0.034m
    assert v_pinch < 0.045


def test_bredt_csbox_buckling_allowables_and_derivatives():
    """Verify thin skin/web buckling catches high slenderness ratios with accurate JAX FD derivatives."""
    rec = csdl.Recorder()
    rec.start()
    w_v = csdl.Variable(value=np.array([10.0]))
    h_v = csdl.Variable(value=np.array([2.0]))
    # Ultra-thin 4mm skins and webs on a 10m x 2m centerbody box
    tt_v = csdl.Variable(value=np.array([0.004]))
    tb_v = csdl.Variable(value=np.array([0.004]))
    tw_v = csdl.Variable(value=np.array([0.004]))

    loads_np = np.zeros((1, 12))
    loads_np[0, 2] = 5.0e5   # shear F_z
    loads_np[0, 8] = -5.0e5
    loads_np[0, 4] = -2.0e7  # bending M_y compressing top or bottom flange
    loads_np[0, 10] = 2.0e7
    loads_v = csdl.Variable(value=loads_np)

    box_buck = BredtCSBox(
        ttop=tt_v, tbot=tb_v, tweb=tw_v, height=h_v, width=w_v,
        include_buckling=True, allowable_stress=184.0e6, rib_pitch=0.75, stiffener_pitch=0.25,
    )
    stress_all = box_buck.stress(loads_v)
    peak_buck = csdl.maximum(stress_all, axes=(1,), rho=1.0)[0]
    rec.stop()

    sim = csdl.experimental.JaxSimulator(
        recorder=rec,
        additional_inputs=[tt_v, tb_v, tw_v],
        additional_outputs=[stress_all, peak_buck],
        gpu=False,
    )
    sim.run()
    s_vals = np.asarray(sim[stress_all])[0]
    assert s_vals.shape == (8,)
    # Buckling equivalent stress (cols 6-7) must greatly exceed 184 MPa limit at 4mm thin gauge
    assert s_vals[6] > 184.0e6 or s_vals[7] > 184.0e6

    totals = sim.compute_totals()
    eps = 1e-6
    for inp in [tt_v, tw_v]:
        x0 = float(sim[inp][0])
        sim[inp] = np.array([x0 + eps])
        sim.run()
        p_p = float(np.asarray(sim[peak_buck]).item())
        sim[inp] = np.array([x0 - eps])
        sim.run()
        p_m = float(np.asarray(sim[peak_buck]).item())
        sim[inp] = np.array([x0])
        fd = (p_p - p_m) / (2.0 * eps)
        ad = float(totals[(peak_buck, inp)][0, 0])
        assert ad == pytest.approx(fd, rel=1e-4)


def test_compute_swept_box_width_projection_and_derivatives():
    """Verify spar-normal box width shrinks by cos(Lambda_beam) and matches JAX FD."""
    rec = csdl.Recorder()
    rec.start()
    chords_v = csdl.Variable(value=np.array([10.0, 10.0, 10.0]))
    # 3 elements (4 nodes): 0 deg, 45 deg (with vertical dihedral z offset), 60 deg
    dy = 5.0
    dx_1 = dy * np.tan(np.radians(45.0))
    dx_2 = dy * np.tan(np.radians(60.0))
    beam_np = np.array([
        [0.0, 0.0, 0.0],
        [0.0, dy, 0.0],
        [dx_1, 2.0 * dy, 1.5],
        [dx_1 + dx_2, 3.0 * dy, 1.5],
    ])
    beam_v = csdl.Variable(value=beam_np)
    widths_v = compute_swept_box_width(local_chord=chords_v, beam_mesh=beam_v, spar_chord_fraction=0.45)
    rec.stop()

    sim = csdl.experimental.JaxSimulator(
        recorder=rec,
        additional_inputs=[chords_v, beam_v],
        additional_outputs=[widths_v],
        gpu=False,
    )
    sim.run()
    w_vals = np.asarray(sim[widths_v])
    expected = 0.45 * 10.0 * np.cos(np.radians([0.0, 45.0, 60.0]))
    np.testing.assert_allclose(w_vals, expected, rtol=1e-6)

    totals = sim.compute_totals()
    eps = 1e-6
    x_sweep_node = beam_np.copy()
    x_sweep_node[3, 0] += eps
    sim[beam_v] = x_sweep_node
    sim.run()
    w_p = float(sim[widths_v][2])
    x_sweep_node[3, 0] -= 2.0 * eps
    sim[beam_v] = x_sweep_node
    sim.run()
    w_m = float(sim[widths_v][2])
    fd = (w_p - w_m) / (2.0 * eps)
    ad = float(totals[(widths_v, beam_v)][2, 3 * 3 + 0])
    assert ad == pytest.approx(fd, rel=1e-4)


def test_swept_spar_kinematics_parallel_and_wavy():
    """Verify parallel spars incur zero penalty while symmetric chord waves incur mass & stress."""
    from physics_models.structural_box import compute_swept_spar_kinematics, compute_swept_web_mass_delta

    n_nodes = 11
    y = np.linspace(0.0, 20.0, n_nodes)
    c_flat = np.full(n_nodes, 6.0)
    c_wavy = 6.0 + 2.5 * np.sin(2.0 * np.pi * y / 20.0)

    def _eval_case(chords_arr):
        rec = csdl.Recorder()
        rec.start()
        le_np = np.column_stack([-0.375 * chords_arr, y, np.zeros(n_nodes)])
        te_np = np.column_stack([0.625 * chords_arr, y, np.zeros(n_nodes)])
        bm_np = np.column_stack([np.zeros(n_nodes), y, np.zeros(n_nodes)])
        le_v = csdl.Variable(value=le_np)
        te_v = csdl.Variable(value=te_np)
        bm_v = csdl.Variable(value=bm_np)
        c_elem = csdl.Variable(value=0.5 * (chords_arr[:-1] + chords_arr[1:]))
        w_v = compute_swept_box_width(c_elem, bm_v, 0.45)
        h_v = csdl.Variable(value=np.full(n_nodes - 1, 0.6))
        tt_v = csdl.Variable(value=np.full(n_nodes - 1, 0.015))
        tw_v = csdl.Variable(value=np.full(n_nodes - 1, 0.010))

        kin = compute_swept_spar_kinematics(bm_v, le_v, te_v)
        dm_web = compute_swept_web_mass_delta(h_v, tt_v, tt_v, tw_v, kin['ds_beam'], kin['ds_fs'], kin['ds_rs'])
        box = BredtCSBox(
            ttop=tt_v, tbot=tt_v, tweb=tw_v, height=h_v, width=w_v,
            include_buckling=True,
            cos_psi_fs=kin['cos_psi_fs'], cos_psi_rs=kin['cos_psi_rs'],
            kappa_fs=kin['kappa_fs'], kappa_rs=kin['kappa_rs'],
        )
        loads_np = np.zeros((n_nodes - 1, 12))
        loads_np[:, 4] = 1.0e6
        loads_np[:, 10] = -1.0e6
        loads_np[:, 2] = 1.0e5
        loads_np[:, 8] = -1.0e5
        loads_v = csdl.Variable(value=loads_np)
        stress_v = box.stress(loads_v)
        dm_rib = box.compute_kick_rib_mass(loads_v, kin['ds_beam'])
        rec.stop()

        sim = csdl.experimental.JaxSimulator(
            recorder=rec,
            additional_inputs=[le_v, te_v, bm_v],
            additional_outputs=[kin['cos_psi_fs'], kin['cos_psi_rs'], kin['kappa_fs'], dm_web, dm_rib, stress_v],
            gpu=False,
        )
        sim.run()
        return {
            'cos_fs': np.asarray(sim[kin['cos_psi_fs']]),
            'cos_rs': np.asarray(sim[kin['cos_psi_rs']]),
            'kappa_fs': np.asarray(sim[kin['kappa_fs']]),
            'dm_web': float(sim[dm_web][0]),
            'dm_rib': float(sim[dm_rib][0]),
            'stress': np.asarray(sim[stress_v]),
        }

    flat = _eval_case(c_flat)
    wavy = _eval_case(c_wavy)

    np.testing.assert_allclose(flat['cos_fs'], 1.0, atol=1e-6)
    np.testing.assert_allclose(flat['cos_rs'], 1.0, atol=1e-6)
    assert flat['dm_web'] == pytest.approx(0.0, abs=1e-6)
    assert flat['dm_rib'] == pytest.approx(0.0, abs=1e-3)

    assert np.min(wavy['cos_fs']) < 0.99
    assert np.min(wavy['cos_rs']) < 0.99
    assert wavy['dm_web'] > 1.0
    assert wavy['dm_rib'] > 10.0
    assert np.max(wavy['stress']) > np.max(flat['stress']) * 1.05


def test_swept_spar_mesh_refinement_and_derivatives():
    """Verify mesh-count convergence (15->29->43) and FD-accurate derivatives."""
    from physics_models.structural_box import compute_swept_spar_kinematics, compute_swept_web_mass_delta

    def _run_curved(n_nodes: int, with_fd: bool = False):
        y = np.linspace(0.0, 25.0, n_nodes)
        chords = 10.0 - 4.0 * (y / 25.0) + 1.5 * np.sin(np.pi * y / 25.0)
        le_np = np.column_stack([-0.375 * chords + 0.1 * y, y, np.zeros(n_nodes)])
        te_np = np.column_stack([0.625 * chords + 0.1 * y, y, np.zeros(n_nodes)])
        bm_np = np.column_stack([0.1 * y, y, np.zeros(n_nodes)])

        rec = csdl.Recorder()
        rec.start()
        le_v = csdl.Variable(value=le_np)
        te_v = csdl.Variable(value=te_np)
        bm_v = csdl.Variable(value=bm_np)
        c_elem = csdl.Variable(value=0.5 * (chords[:-1] + chords[1:]))
        w_v = compute_swept_box_width(c_elem, bm_v, 0.45)
        h_v = csdl.Variable(value=np.full(n_nodes - 1, 0.7))
        tt_v = csdl.Variable(value=np.full(n_nodes - 1, 0.015))
        tw_v = csdl.Variable(value=np.full(n_nodes - 1, 0.010))

        kin = compute_swept_spar_kinematics(bm_v, le_v, te_v)
        dm_web = compute_swept_web_mass_delta(h_v, tt_v, tt_v, tw_v, kin['ds_beam'], kin['ds_fs'], kin['ds_rs'])
        box = BredtCSBox(
            ttop=tt_v, tbot=tt_v, tweb=tw_v, height=h_v, width=w_v,
            include_buckling=True,
            cos_psi_fs=kin['cos_psi_fs'], cos_psi_rs=kin['cos_psi_rs'],
            kappa_fs=kin['kappa_fs'], kappa_rs=kin['kappa_rs'],
        )
        loads_np = np.zeros((n_nodes - 1, 12))
        loads_np[:, 4] = 2.0e6
        loads_np[:, 10] = -2.0e6
        loads_v = csdl.Variable(value=loads_np)
        stress_v = box.stress(loads_v)
        max_stress = csdl.maximum(stress_v, axes=(0, 1), rho=5.0)
        dm_rib = box.compute_kick_rib_mass(loads_v, kin['ds_beam'])
        rec.stop()

        sim = csdl.experimental.JaxSimulator(
            recorder=rec,
            additional_inputs=[le_v, te_v],
            additional_outputs=[dm_web, dm_rib, max_stress],
            gpu=False,
        )
        sim.run()
        out = (float(sim[dm_web][0]), float(sim[dm_rib][0]), float(sim[max_stress][0]))
        if not with_fd:
            return out

        totals = sim.compute_totals()
        eps = 1e-5
        for idx in [(4, 0), (7, 0)]:
            le_p = le_np.copy(); le_p[idx] += eps
            sim[le_v] = le_p; sim.run()
            r_p = float(sim[dm_rib][0]); w_p = float(sim[dm_web][0])
            le_m = le_np.copy(); le_m[idx] -= eps
            sim[le_v] = le_m; sim.run()
            r_m = float(sim[dm_rib][0]); w_m = float(sim[dm_web][0])
            flat_idx = idx[0] * 3 + idx[1]
            assert float(totals[(dm_rib, le_v)][0, flat_idx]) == pytest.approx((r_p - r_m) / (2.0 * eps), rel=1e-3)
            assert float(totals[(dm_web, le_v)][0, flat_idx]) == pytest.approx((w_p - w_m) / (2.0 * eps), rel=1e-3)
        return out

    w15, r15, s15 = _run_curved(15)
    w29, r29, s29 = _run_curved(29)
    w43, r43, s43 = _run_curved(43)

    assert abs(w43 - w29) < abs(w29 - w15)
    assert abs(r43 - r29) < abs(r29 - r15)
    assert abs(s43 - s29) < abs(s29 - s15)
    _run_curved(15, with_fd=True)




