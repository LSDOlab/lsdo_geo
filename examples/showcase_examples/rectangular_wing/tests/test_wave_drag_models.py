"""Unit tests for transonic wave drag models (Korn-Lock and Karman-Tsien RH)."""

import os
import sys

SHOWCASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if SHOWCASE_DIR not in sys.path:
    sys.path.insert(0, SHOWCASE_DIR)

import numpy as np
import pytest
import csdl_alpha as csdl

from physics_models.wave_drag import (
    evaluate_wave_drag,
    build_panel_strip_wave_mapping,
    evaluate_wave_drag_karman_tsien_rh,
    make_gauss_legendre_mach_quadrature,
)


def test_build_panel_strip_wave_mapping():
    """Verify static mapping construction, dimensions, and partition of unity."""
    num_aero = 4
    num_panels_per_strip = 10
    num_panels = num_aero * num_panels_per_strip
    num_drag = 20

    # Build W_strip
    W_strip = np.zeros((num_aero, num_panels))
    for s in range(num_aero):
        W_strip[s, s * num_panels_per_strip:(s + 1) * num_panels_per_strip] = 1.0

    y_strip_centers = np.linspace(0.1, 0.9, num_aero)
    y_drag_centers = np.linspace(0.05, 0.95, num_drag)
    M_interp_drag = np.ones((num_drag, num_aero)) / num_aero

    mapping = build_panel_strip_wave_mapping(
        W_strip=W_strip,
        M_interp_drag=M_interp_drag,
        y_strip_centers=y_strip_centers,
        y_drag_centers=y_drag_centers,
    )

    M_drag_to_aero = mapping['M_drag_to_aero']
    M_drag_to_panel = mapping['M_drag_to_panel']
    strip_panel_slices = mapping['strip_panel_slices']
    M_smooth_drag = mapping['M_smooth_drag']

    assert M_drag_to_aero.shape == (num_aero, num_drag)
    assert M_drag_to_panel.shape == (num_panels, num_drag)
    assert M_smooth_drag.shape == (num_drag, num_aero)
    assert len(strip_panel_slices) == num_aero

    # Partition of unity: each row should sum to 1.0
    np.testing.assert_allclose(np.sum(M_drag_to_aero, axis=1), 1.0, atol=1e-12)
    np.testing.assert_allclose(np.sum(M_drag_to_panel, axis=1), 1.0, atol=1e-12)
    np.testing.assert_allclose(np.sum(M_smooth_drag, axis=1), 1.0, atol=1e-12)

    # Check slice indices
    for s, (start, end) in enumerate(strip_panel_slices):
        assert start == s * num_panels_per_strip
        assert end == (s + 1) * num_panels_per_strip


def test_karman_tsien_rh_numerical_robustness():
    """Verify Karman-Tsien RH model behaves smoothly without NaNs under extreme Cp."""
    num_aero = 2
    num_panels = 20
    num_drag = 10

    W_strip = np.zeros((num_aero, num_panels))
    W_strip[0, :10] = 1.0
    W_strip[1, 10:] = 1.0

    y_strip_centers = np.array([0.25, 0.75])
    y_drag_centers = np.linspace(0.1, 0.9, num_drag)
    M_interp_drag = np.ones((num_drag, num_aero)) / num_aero

    mapping = build_panel_strip_wave_mapping(
        W_strip=W_strip,
        M_interp_drag=M_interp_drag,
        y_strip_centers=y_strip_centers,
        y_drag_centers=y_drag_centers,
    )

    # Test extreme suction (Cp = -10.0), normal suction (Cp = -1.2), and stagnation (Cp = +1.2)
    cp_vals = np.array([-10.0] * 5 + [-1.2] * 5 + [0.0] * 5 + [1.2] * 5)
    areas = np.full(num_panels, 0.1)

    rec = csdl.Recorder()
    rec.start()

    cp_var = csdl.Variable(value=cp_vals)
    area_var = csdl.Variable(value=areas)
    sweep_var = csdl.Variable(value=np.full(num_drag, np.radians(25.0)))
    strip_area_var = csdl.Variable(value=np.full(num_drag, 1.0))
    total_area_var = csdl.Variable(value=np.array([10.0]))
    q_var = csdl.Variable(value=np.array([10000.0]))
    s_ref_var = csdl.Variable(value=np.array([10.0]))
    dy_dyn_var = csdl.Variable(value=np.array([0.5, 0.5]))
    chord_var = csdl.Variable(value=np.full(num_drag, 2.0))

    results = evaluate_wave_drag_karman_tsien_rh(
        cp_right=cp_var,
        panel_area_right=area_var,
        strip_sweep_halfchord=sweep_var,
        strip_area=strip_area_var,
        total_strip_area=total_area_var,
        mach_node=csdl.Variable(value=np.array([0.75])),
        q_node=q_var,
        planform_area=s_ref_var,
        wave_panel_mapping=mapping,
        M_interp_drag=M_interp_drag,
        W_strip=W_strip,
        dy_aero_dyn=dy_dyn_var,
        local_chord_drag=chord_var,
        c_cal=1.0,
    )
    rec.stop()

    sim = csdl.experimental.JaxSimulator(
        recorder=rec,
        additional_inputs=[cp_var],
        additional_outputs=[
            results['CD_wave'],
            results['D_wave'],
            results['cd_wave_strip'],
            results['M_dd'],
            results['M_crit'],
        ],
        gpu=False,
    )
    sim.run()

    cd_w = float(np.asarray(sim[results['CD_wave']]).flatten()[0])
    d_w = float(np.asarray(sim[results['D_wave']]).flatten()[0])
    cd_strip = np.asarray(sim[results['cd_wave_strip']])
    m_dd = np.asarray(sim[results['M_dd']])
    m_crit = np.asarray(sim[results['M_crit']])

    # Verify no NaNs or Infs
    assert np.isfinite(cd_w)
    assert np.isfinite(d_w)
    assert np.all(np.isfinite(cd_strip))
    assert np.all(np.isfinite(m_dd))
    assert np.all(np.isfinite(m_crit))
    assert cd_w > 0.0
    assert d_w > 0.0


def test_karman_tsien_rh_subcritical_zero_drag():
    """Verify that purely subcritical flow produces zero wave drag."""
    num_aero = 2
    num_panels = 20
    num_drag = 10

    W_strip = np.zeros((num_aero, num_panels))
    W_strip[0, :10] = 1.0
    W_strip[1, 10:] = 1.0

    y_strip_centers = np.array([0.25, 0.75])
    y_drag_centers = np.linspace(0.1, 0.9, num_drag)
    M_interp_drag = np.ones((num_drag, num_aero)) / num_aero

    mapping = build_panel_strip_wave_mapping(
        W_strip=W_strip,
        M_interp_drag=M_interp_drag,
        y_strip_centers=y_strip_centers,
        y_drag_centers=y_drag_centers,
    )

    # Subcritical flow at M = 0.30, mild suction Cp = -0.2
    cp_vals = np.full(num_panels, -0.2)
    areas = np.full(num_panels, 0.1)

    rec = csdl.Recorder()
    rec.start()

    cp_var = csdl.Variable(value=cp_vals)
    area_var = csdl.Variable(value=areas)
    sweep_var = csdl.Variable(value=np.full(num_drag, np.radians(20.0)))
    strip_area_var = csdl.Variable(value=np.full(num_drag, 1.0))
    total_area_var = csdl.Variable(value=np.array([10.0]))
    q_var = csdl.Variable(value=np.array([5000.0]))
    s_ref_var = csdl.Variable(value=np.array([10.0]))
    dy_dyn_var = csdl.Variable(value=np.array([0.5, 0.5]))
    chord_var = csdl.Variable(value=np.full(num_drag, 2.0))

    results = evaluate_wave_drag_karman_tsien_rh(
        cp_right=cp_var,
        panel_area_right=area_var,
        strip_sweep_halfchord=sweep_var,
        strip_area=strip_area_var,
        total_strip_area=total_area_var,
        mach_node=csdl.Variable(value=np.array([0.30])),
        q_node=q_var,
        planform_area=s_ref_var,
        wave_panel_mapping=mapping,
        M_interp_drag=M_interp_drag,
        W_strip=W_strip,
        dy_aero_dyn=dy_dyn_var,
        local_chord_drag=chord_var,
        c_cal=1.0,
    )

    rec.stop()

    sim = csdl.experimental.JaxSimulator(
        recorder=rec,
        additional_inputs=[cp_var],
        additional_outputs=[results['CD_wave']],
        gpu=False,
    )
    sim.run()

    cd_w = float(np.asarray(sim[results['CD_wave']]).flatten()[0])
    # In subcritical flow, wave drag should be virtually zero (< 1e-10)
    assert cd_w < 1e-8


def test_karman_tsien_rh_derivatives():
    """Verify exact JAX automatic differentiation against finite difference."""
    num_aero = 2
    num_panels = 10
    num_drag = 6

    W_strip = np.zeros((num_aero, num_panels))
    W_strip[0, :5] = 1.0
    W_strip[1, 5:] = 1.0

    y_strip_centers = np.array([0.25, 0.75])
    y_drag_centers = np.linspace(0.1, 0.9, num_drag)
    M_interp_drag = np.ones((num_drag, num_aero)) / num_aero

    mapping = build_panel_strip_wave_mapping(
        W_strip=W_strip,
        M_interp_drag=M_interp_drag,
        y_strip_centers=y_strip_centers,
        y_drag_centers=y_drag_centers,
    )

    # Base state with supersonic suction peak
    cp_base = np.array([-1.5, -1.2, -0.8, -0.4, 0.1, -1.6, -1.1, -0.7, -0.3, 0.2])
    areas = np.full(num_panels, 0.2)

    def eval_at_cp(cp_in):
        rec = csdl.Recorder()
        rec.start()
        cp_var = csdl.Variable(value=cp_in)
        area_var = csdl.Variable(value=areas)
        sweep_var = csdl.Variable(value=np.full(num_drag, np.radians(20.0)))
        strip_area_var = csdl.Variable(value=np.full(num_drag, 1.0))
        total_area_var = csdl.Variable(value=np.array([6.0]))
        q_var = csdl.Variable(value=np.array([10000.0]))
        s_ref_var = csdl.Variable(value=np.array([6.0]))
        dy_dyn_var = csdl.Variable(value=np.array([0.5, 0.5]))
        chord_var = csdl.Variable(value=np.full(num_drag, 2.0))

        res = evaluate_wave_drag_karman_tsien_rh(
            cp_right=cp_var,
            panel_area_right=area_var,
            strip_sweep_halfchord=sweep_var,
            strip_area=strip_area_var,
            total_strip_area=total_area_var,
            mach_node=csdl.Variable(value=np.array([0.72])),
            q_node=q_var,
            planform_area=s_ref_var,
            wave_panel_mapping=mapping,
            M_interp_drag=M_interp_drag,
            W_strip=W_strip,
            dy_aero_dyn=dy_dyn_var,
            local_chord_drag=chord_var,
            c_cal=1.0,
        )
        rec.stop()
        sim = csdl.experimental.JaxSimulator(
            recorder=rec,
            additional_inputs=[cp_var],
            additional_outputs=[res['CD_wave']],
            gpu=False,
        )
        sim.run()
        totals = sim.compute_totals()
        derivs = totals[(res['CD_wave'], cp_var)]
        return float(np.asarray(sim[res['CD_wave']]).flatten()[0]), np.asarray(derivs).flatten()

    cd0, dcd_dcp_analytic = eval_at_cp(cp_base)

    # Central finite differences with respect to Cp[0]
    eps = 1e-6
    cp_plus = cp_base.copy()
    cp_plus[0] += eps
    cd_plus, _ = eval_at_cp(cp_plus)

    cp_minus = cp_base.copy()
    cp_minus[0] -= eps
    cd_minus, _ = eval_at_cp(cp_minus)

    dcd_dcp0_fd = (cd_plus - cd_minus) / (2.0 * eps)

    # Relative difference check
    rel_err = abs(dcd_dcp_analytic[0] - dcd_dcp0_fd) / (abs(dcd_dcp0_fd) + 1e-12)
    assert rel_err < 1e-4, f"Derivative error: analytic={dcd_dcp_analytic[0]}, fd={dcd_dcp0_fd}, rel_err={rel_err}"


def test_karman_tsien_rh_swept_plane_consistency():
    """Verify swept-plane KT reduces compressibility inflation on highly swept panels."""
    num_aero = 2
    num_panels = 10
    num_drag = 6

    W_strip = np.zeros((num_aero, num_panels))
    W_strip[0, :5] = 1.0
    W_strip[1, 5:] = 1.0
    y_strip_centers = np.array([0.25, 0.75])
    y_drag_centers = np.linspace(0.1, 0.9, num_drag)
    M_interp_drag = np.ones((num_drag, num_aero)) / num_aero

    mapping = build_panel_strip_wave_mapping(
        W_strip=W_strip,
        M_interp_drag=M_interp_drag,
        y_strip_centers=y_strip_centers,
        y_drag_centers=y_drag_centers,
    )

    cp0_incomp = np.array([-0.45, -0.35, -0.25, -0.10, 0.10, -0.45, -0.35, -0.25, -0.10, 0.10])
    areas = np.full(num_panels, 0.2)

    def eval_mode(sweep_deg, swept_flag, cp0_vals):
        rec = csdl.Recorder()
        rec.start()
        cp0_var = csdl.Variable(value=cp0_vals)
        mach_v = 0.75
        beta_inf = np.sqrt(1.0 - mach_v**2)
        cp_var = csdl.Variable(value=cp0_vals / beta_inf)
        res = evaluate_wave_drag_karman_tsien_rh(
            cp_right=cp_var,
            panel_area_right=csdl.Variable(value=areas),
            strip_sweep_halfchord=csdl.Variable(value=np.full(num_drag, np.radians(sweep_deg))),
            strip_area=csdl.Variable(value=np.full(num_drag, 1.0)),
            total_strip_area=csdl.Variable(value=np.array([6.0])),
            mach_node=csdl.Variable(value=np.array([mach_v])),
            q_node=csdl.Variable(value=np.array([10000.0])),
            planform_area=csdl.Variable(value=np.array([6.0])),
            wave_panel_mapping=mapping,
            M_interp_drag=M_interp_drag,
            W_strip=W_strip,
            dy_aero_dyn=csdl.Variable(value=np.array([0.5, 0.5])),
            local_chord_drag=csdl.Variable(value=np.full(num_drag, 2.0)),
            cp_incomp_right=cp0_var,
            swept_kt=swept_flag,
        )
        rec.stop()
        sim = csdl.experimental.JaxSimulator(recorder=rec, additional_inputs=[cp0_var], additional_outputs=[res['CD_wave'], res['strip_M_n_max']], gpu=False)
        sim.run()
        return float(np.asarray(sim[res['CD_wave']]).item()), float(np.max(sim[res['strip_M_n_max']]))

    # 1. Zero sweep: swept_kt and isotropic KT must agree identically
    cd_0_swept, mn_0_swept = eval_mode(0.0, True, cp0_incomp)
    cd_0_iso, mn_0_iso = eval_mode(0.0, False, cp0_incomp)
    assert cd_0_swept == pytest.approx(cd_0_iso, rel=1e-4)
    assert mn_0_swept == pytest.approx(mn_0_iso, rel=1e-4)

    # 2. Fixed section normal pressure Cp0_n at 55 deg sweep -> Cp0 scales by cos^2(55 deg)
    cp0_yawed_55 = cp0_incomp * (np.cos(np.radians(55.0)) ** 2)
    cd_55_swept, mn_55_swept = eval_mode(55.0, True, cp0_yawed_55)
    assert mn_55_swept < 0.70
    assert cd_55_swept < 1e-6
    assert cd_55_swept < cd_0_swept

    # 3. At high sweep (55 deg) and fixed global suction spike Cp0 = -0.80 (Cp0_n = -2.43),
    # true constant-Vt normal-plane KT predicts higher M_n than naive M_loc * cos(Lambda)
    cp0_spike = np.full(num_panels, -0.80)
    _, mn_55_spike_swept = eval_mode(55.0, True, cp0_spike)
    _, mn_55_spike_iso = eval_mode(55.0, False, cp0_spike)
    assert mn_55_spike_swept > mn_55_spike_iso


def test_gauss_legendre_mach_quadrature_helper():
    """Verify Gauss-Legendre 3-point Mach quadrature exactness up to degree 5 and validation."""
    off0, w0 = make_gauss_legendre_mach_quadrature(0.0)
    assert off0 == (0.0,)
    assert w0 == (1.0,)

    delta_m = 0.025
    offsets, weights = make_gauss_legendre_mach_quadrature(delta_m)
    assert len(offsets) == 3
    assert sum(weights) == pytest.approx(1.0, abs=1e-15)
    # Exactness test for all polynomials up to degree 5 on [-delta_m, +delta_m]
    off_arr = np.asarray(offsets)
    w_arr = np.asarray(weights)
    for deg in range(6):
        quad_int = float(np.sum(w_arr * (off_arr ** deg)))
        exact_avg = ((delta_m ** (deg + 1) - (-delta_m) ** (deg + 1)) / (deg + 1)) / (2.0 * delta_m)
        assert quad_int == pytest.approx(exact_avg, abs=1e-15)

    with pytest.raises(ValueError):
        make_gauss_legendre_mach_quadrature(-0.01)


def test_karman_tsien_rh_multipoint_quadrature_and_derivatives():
    """Verify multipoint Mach quadrature identity, validation, onset sensitivity, and AD vs FD."""
    num_aero = 2
    num_panels = 12
    num_drag = 6

    W_strip = np.zeros((num_aero, num_panels))
    W_strip[0, :6] = 1.0
    W_strip[1, 6:] = 1.0
    y_strip_centers = np.array([0.25, 0.75])
    y_drag_centers = np.linspace(0.1, 0.9, num_drag)
    M_interp_drag = np.ones((num_drag, num_aero)) / num_aero

    mapping = build_panel_strip_wave_mapping(
        W_strip=W_strip,
        M_interp_drag=M_interp_drag,
        y_strip_centers=y_strip_centers,
        y_drag_centers=y_drag_centers,
    )

    # Suction near single-point cliff onset at M=0.75 (25 deg sweep)
    cp0_vals = np.array([-0.46, -0.44, -0.38, -0.25, -0.10, 0.10] * 2)
    areas = np.full(num_panels, 0.25)
    offsets, weights = make_gauss_legendre_mach_quadrature(0.025)

    def _run_eval(mach_val, cp0_in, sweep_in, q_offsets=None, q_weights=None, with_grad=False):
        rec = csdl.Recorder()
        rec.start()
        cp0_var = csdl.Variable(value=cp0_in)
        mach_v = float(mach_val)
        cp_var = csdl.Variable(value=cp0_in / np.sqrt(1.0 - mach_v ** 2))
        sweep_var = csdl.Variable(value=sweep_in)
        res = evaluate_wave_drag_karman_tsien_rh(
            cp_right=cp_var,
            panel_area_right=csdl.Variable(value=areas),
            strip_sweep_halfchord=sweep_var,
            strip_area=csdl.Variable(value=np.full(num_drag, 0.5)),
            total_strip_area=csdl.Variable(value=np.array([3.0])),
            mach_node=csdl.Variable(value=np.array([mach_v])),
            q_node=csdl.Variable(value=np.array([10000.0])),
            planform_area=csdl.Variable(value=np.array([3.0])),
            wave_panel_mapping=mapping,
            M_interp_drag=M_interp_drag,
            W_strip=W_strip,
            dy_aero_dyn=csdl.Variable(value=np.array([1.5, 1.5])),
            local_chord_drag=csdl.Variable(value=np.full(num_drag, 1.0)),
            cp_incomp_right=cp0_var,
            swept_kt=True,
            c_cal=8.5,
            mach_quadrature_offsets=q_offsets,
            mach_quadrature_weights=q_weights,
        )
        rec.stop()
        sim = csdl.experimental.JaxSimulator(
            recorder=rec,
            additional_inputs=[cp0_var, sweep_var],
            additional_outputs=[res['CD_wave'], res['D_wave'], res['strip_M_n_max'], res['M_crit'], res['CD_wave_quad_points']],
            gpu=False,
        )
        sim.run()
        cd_w = float(np.asarray(sim[res['CD_wave']]).item())
        d_w = float(np.asarray(sim[res['D_wave']]).item())
        mn = np.asarray(sim[res['strip_M_n_max']]).copy()
        mc = np.asarray(sim[res['M_crit']]).copy()
        qp = np.asarray(sim[res['CD_wave_quad_points']]).copy()
        if not with_grad:
            return cd_w, d_w, mn, mc, qp
        totals = sim.compute_totals()
        return (
            cd_w,
            np.asarray(totals[(res['CD_wave'], cp0_var)]).flatten(),
            np.asarray(totals[(res['CD_wave'], sweep_var)]).flatten(),
        )

    sweep_base = np.full(num_drag, np.radians(25.0))
    cd_1pt, _, mn_1pt, mc_1pt, _ = _run_eval(0.75, cp0_vals, sweep_base)
    cd_gl3, dw_gl3, mn_gl3, mc_gl3, qp_gl3 = _run_eval(0.75, cp0_vals, sweep_base, offsets, weights)

    # Verify quadrature equals weighted sum of independent single-point evaluations
    indep_cds = [_run_eval(0.75 + off, cp0_vals, sweep_base)[0] for off in offsets]
    assert np.allclose(qp_gl3, indep_cds, rtol=1e-11, atol=1e-14)
    assert cd_gl3 == pytest.approx(float(np.dot(weights, indep_cds)), rel=1e-11)
    assert dw_gl3 == pytest.approx(10000.0 * 3.0 * cd_gl3, rel=1e-11)

    # Nominal peak Mach and Mcrit diagnostics must remain evaluated at M=0.75
    np.testing.assert_allclose(mn_gl3, mn_1pt, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(mc_gl3, mc_1pt, rtol=1e-12, atol=1e-12)

    # Cliff-hugging check: multipoint integral strongly exceeds single-point knee value
    assert cd_gl3 > 2.0 * cd_1pt

    # Analytical AD derivatives vs centered finite differences (cp0 and sweep)
    _, dcd_dcp0_ad, dcd_dsw_ad = _run_eval(0.75, cp0_vals, sweep_base, offsets, weights, with_grad=True)
    eps = 1e-6
    for idx in (0, 6):
        cp_p = cp0_vals.copy(); cp_p[idx] += eps
        cp_m = cp0_vals.copy(); cp_m[idx] -= eps
        fd_cp = (_run_eval(0.75, cp_p, sweep_base, offsets, weights)[0] - _run_eval(0.75, cp_m, sweep_base, offsets, weights)[0]) / (2.0 * eps)
        assert abs(dcd_dcp0_ad[idx] - fd_cp) / (abs(fd_cp) + 1e-12) < 1e-4

    sw_p = sweep_base.copy(); sw_p[0] += eps
    sw_m = sweep_base.copy(); sw_m[0] -= eps
    fd_sw = (_run_eval(0.75, cp0_vals, sw_p, offsets, weights)[0] - _run_eval(0.75, cp0_vals, sw_m, offsets, weights)[0]) / (2.0 * eps)
    assert abs(dcd_dsw_ad[0] - fd_sw) / (abs(fd_sw) + 1e-12) < 1e-4
    # Positive sweep must reduce multipoint wave drag
    assert float(np.sum(dcd_dsw_ad)) < 0.0

    # Validation errors on bad quadrature specs
    rec_bad = csdl.Recorder(); rec_bad.start()
    with pytest.raises(ValueError):
        evaluate_wave_drag_karman_tsien_rh(
            cp_right=csdl.Variable(value=cp0_vals),
            panel_area_right=csdl.Variable(value=areas),
            strip_sweep_halfchord=csdl.Variable(value=sweep_base),
            strip_area=csdl.Variable(value=np.full(num_drag, 0.5)),
            total_strip_area=csdl.Variable(value=np.array([3.0])),
            mach_node=0.75,
            q_node=10000.0,
            planform_area=csdl.Variable(value=np.array([3.0])),
            wave_panel_mapping=mapping,
            M_interp_drag=M_interp_drag,
            W_strip=W_strip,
            dy_aero_dyn=csdl.Variable(value=np.array([1.5, 1.5])),
            local_chord_drag=csdl.Variable(value=np.full(num_drag, 1.0)),
            cp_incomp_right=csdl.Variable(value=cp0_vals),
            mach_quadrature_offsets=offsets,
            mach_quadrature_weights=None,
        )
    rec_bad.stop()
