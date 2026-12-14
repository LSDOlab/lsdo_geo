"""Differentiable Direct-IBL Viscous Drag post-processing analysis for BWB wings.

Implements Head's turbulent entrainment method with Ludwieg-Tillmann skin-friction
closure and Squire-Young momentum-deficit relation, fully vectorized in CSDL.
"""

from __future__ import annotations
import os
import numpy as np
import csdl_alpha as csdl
from typing import Dict, Any, Tuple


# Numerical guard constants
EPS_U2 = 0.04           # Velocity-squared floor for smooth_positive(1 - Cp)
BETA_U2 = 50.0          # Softplus sharpness for velocity-squared floor
EPS_THETA = 1.0e-6      # Momentum thickness floor [m]
BETA_THETA = 200000.0    # Sharpness for momentum thickness floor
EPS_H1_DIFF3 = 0.05   # Floor for (H1 - 3.0) to regularize entrainment derivative near separation
BETA_H1 = 50.0        # Sharpness for H1 differences
EPS_RE_THETA = 1.0      # Reynolds number Re_theta floor
BETA_RE_THETA = 10.0    # Sharpness for Re_theta floor
STEP_LIMIT_RATIO = 0.95 # Dimensionless convective velocity step limit for alpha_step (preserves physical gradients with algebraic limiter)

# Head correlation inverse constants for C-infinity smooth linear continuation
H_SEP = 2.4             # Turbulent separation threshold
P_HEAD = 1.0 / 1.2721   # Exponent 0.786086
Y_SEP = 0.8702 / ((H_SEP - 1.1) ** 1.2721)  # ~0.62326 (H1 - 3.0445 at H=2.4)
S0_HEAD = -P_HEAD * (H_SEP - 1.1) / Y_SEP   # ~ -1.63955 (dH/dy at separation onset)
BETA_CONTINUATION = 20.0  # Smooth transition sharpness for linear continuation

# Squire-Young trailing-edge wake parameters
U_TE_RATIO_FLOOR = 0.85 # Minimum physical trailing-edge velocity recovery ratio
BETA_U_TE = 30.0        # Softplus sharpness for trailing-edge velocity floor
EXP_SQUIRE_YOUNG = 3.20 # Classical attached-wake exponent (Squire & Young 1938, Young 1939)

# Surface roughness, form-factor floor, and swept crossflow parameters
K_S_ROUGHNESS_DEFAULT = float(os.environ.get('IBL_KS_ROUGHNESS', 4.0e-5))   # Sand-grain roughness [m] (40 um painted/riveted skin)
K_CF_CROSSFLOW_DEFAULT = float(os.environ.get('IBL_K_CF_CROSSFLOW', 0.04)) # Swept crossflow secondary wall-shear growth factor (~1% at 30 deg)
BETA_FORM_FACTOR_FLOOR = 2000.0  # Smooth-max sharpness for Torenbeek thickness form-factor cd floor
NY2_DENOM_FLOOR = 0.04           # Minimum (1 - n_y^2) for 3D spanwise wall slope factor (caps factor at 5.0)
RE_EFFECTIVE_FLOOR = 1.0e4       # Floor on Re_eff inside Prandtl-Schlichting log10 skin friction


def sp_floor(x, floor: float, beta: float):
    """Normalized smooth softplus floor: smooth_floor(x, floor) >= floor."""
    u = x - floor
    return floor + (1.0 / beta) * csdl.softplus(beta * u)


def _exp_step(
    y0: csdl.Variable,
    rate: csdl.Variable,
    source: csdl.Variable,
    ds: csdl.Variable,
) -> csdl.Variable:
    """Exact integrating-factor step for y' + rate * y = source on interval ds."""
    a = rate * ds
    a2 = a * a
    exp_neg_a = csdl.exp(-a)
    w_taylor = csdl.exp(-100.0 * a2)
    phi_taylor = 1.0 - 0.5 * a + a2 * ((1.0 / 6.0) - (1.0 / 24.0) * a)
    phi_exact = (1.0 - exp_neg_a) * (a / (a2 + 1e-10))
    phi1 = w_taylor * phi_taylor + (1.0 - w_taylor) * phi_exact
    return y0 * exp_neg_a + source * ds * phi1


def evaluate_smooth_H(H1_diff: csdl.Variable) -> csdl.Variable:
    """C-infinity smooth linear continuation of Head's shape factor H(H1).
    
    For attached flow (H1 - 3.0445 >= Y_SEP, i.e. H <= 2.4), this reproduces the
    exact physical Head correlation: H = 1.1 + (0.8702 / (H1 - 3.0445))^(1/1.2721).
    For separated flow (H1 - 3.0445 < Y_SEP), it continues along the tangent line
    with constant restoring slope dH/dH1 = -1.63955, guaranteeing non-vanishing
    gradients and bounded constraint scaling (H ~ 2.4 to 4.5).
    """
    y_smooth = Y_SEP + (1.0 / BETA_CONTINUATION) * csdl.softplus(BETA_CONTINUATION * (H1_diff - Y_SEP))
    f_smooth = 1.1 + (0.8702 / y_smooth) ** P_HEAD
    return f_smooth + S0_HEAD * (H1_diff - y_smooth)


def build_ibl_mesh_topology(
    points: np.ndarray,
    cells_dict: Dict[str, np.ndarray],
    scale_factor: float = 1.0,
    num_drag_strips: int = 100,
    y_drag_centers: np.ndarray | None = None,
    exclude_tip_junction: bool = False,
) -> Dict[str, Any]:
    """Construct immutable static topology index maps and interpolation matrices.
    
    Parameters
    ----------
    points : np.ndarray
        Mesh points (unscaled or scaled).
    cells_dict : dict
        Mesh cells dictionary containing 'quad' connectivity.
    scale_factor : float
        Wing scaling factor applied to points (default 1.0).
    num_drag_strips : int
        Number of spanwise drag strips (default 100).
    y_drag_centers : np.ndarray, optional
        Precomputed spanwise drag strip center coordinates. If None, derived from
        the full span of station_span_y.
    exclude_tip_junction : bool, optional
        When True and at least 4 span stations exist, drop the outermost panel
        strip immediately abutting the closed tip-cap corner so low-order panel
        junction Cp spikes do not corrupt Squire-Young / IBL drag.
        
    Returns
    -------
    topology : dict
        Dictionary containing index matrices, gather matrices, and interpolation map.
    """
    pts = points * scale_factor
    quad_cells = cells_dict['quad']
    total_quads = len(quad_cells)
    centers = pts[quad_cells].mean(axis=1)

    # Restrict to right half-wing (y > 0)
    right_indices = np.where(centers[:, 1] > 1e-4)[0]
    if len(right_indices) == 0:
        raise ValueError("No panels found on right half-wing (y > 0).")

    y_right = centers[right_indices, 1]
    y_round = np.round(y_right, 3)
    unique_y, counts = np.unique(y_round, return_counts=True)
    
    dominant_station_quads = int(np.max(counts))
    n_half = dominant_station_quads // 2
    station_ys = unique_y[counts == dominant_station_quads]
    if exclude_tip_junction and len(station_ys) >= 4:
        station_ys = station_ys[:-1]
    num_stations = len(station_ys)
    if num_stations < 2:
        raise ValueError(
            f"Expected at least 2 valid span stations with {dominant_station_quads} quads, found {num_stations}."
        )

    upper_indices = np.zeros((num_stations, n_half), dtype=int)
    lower_indices = np.zeros((num_stations, n_half), dtype=int)
    station_span_y = np.zeros(num_stations)

    for i, y_val in enumerate(station_ys):
        st_panels = right_indices[y_round == y_val]
        if len(st_panels) != dominant_station_quads:
            raise ValueError(
                f"Station at y={y_val} has {len(st_panels)} panels instead of {dominant_station_quads}."
            )
        c_st = centers[st_panels]
        station_span_y[i] = np.mean(c_st[:, 1])

        upper_mask = c_st[:, 2] >= 0.0
        lower_mask = c_st[:, 2] < 0.0

        u_idx = st_panels[upper_mask]
        l_idx = st_panels[lower_mask]

        if len(u_idx) != n_half or len(l_idx) != n_half:
            raise ValueError(
                f"Station at y={y_val} has {len(u_idx)} upper and {len(l_idx)} lower panels; expected {n_half} each."
            )

        # Sort from LE to TE (increasing x coordinate)
        u_sorted = u_idx[np.argsort(centers[u_idx, 0])]
        l_sorted = l_idx[np.argsort(centers[l_idx, 0])]

        upper_indices[i] = u_sorted
        lower_indices[i] = l_sorted

    # Construct static gather matrix M_gather of shape (2 * num_stations * n_half, total_quads)
    # paths_idx shape is (2, num_stations, n_half) where path 0 = upper, path 1 = lower
    paths_idx = np.stack([upper_indices, lower_indices], axis=0)
    flat_paths_idx = paths_idx.flatten()
    n_gathered = len(flat_paths_idx)

    M_gather = np.zeros((n_gathered, total_quads))
    for row_i, panel_idx in enumerate(flat_paths_idx):
        M_gather[row_i, panel_idx] = 1.0

    # Build interpolation matrix from IBL stations to refined drag strips
    if y_drag_centers is None:
        b_tip_ref = float(np.max(station_span_y))
        num_drag_nodes = num_drag_strips + 1
        eta_drag = np.sin(0.5 * np.pi * np.linspace(0.0, 1.0, num_drag_nodes))
        y_drag_span = eta_drag * b_tip_ref
        y_drag_centers = 0.5 * (y_drag_span[:-1] + y_drag_span[1:])
    else:
        y_drag_centers = np.asarray(y_drag_centers, dtype=float)

    M_interp_ibl = np.zeros((num_drag_strips, num_stations))
    for i, yd in enumerate(y_drag_centers):
        if yd <= station_span_y[0]:
            M_interp_ibl[i, 0] = 1.0
        elif yd >= station_span_y[-1]:
            M_interp_ibl[i, -1] = 1.0
        else:
            k = np.searchsorted(station_span_y, yd) - 1
            t = (yd - station_span_y[k]) / (station_span_y[k+1] - station_span_y[k])
            M_interp_ibl[i, k] = 1.0 - t
            M_interp_ibl[i, k+1] = t

    return {
        'num_stations': num_stations,
        'station_span_y': station_span_y,
        'upper_indices': upper_indices,
        'lower_indices': lower_indices,
        'paths_idx': paths_idx,
        'num_chord_panels': n_half,
        'M_gather': M_gather,
        'M_interp_ibl': M_interp_ibl,
    }


def evaluate_bwb_viscous_ibl(
    cp_node0: csdl.Variable,
    dynamic_panel_centers: csdl.Variable,
    topology: Dict[str, Any],
    v_cruise: csdl.Variable,
    rho_cruise: csdl.Variable,
    mu_air: csdl.Variable,
    q_inf: csdl.Variable,
    strip_area: csdl.Variable,
    total_strip_area: csdl.Variable,
    cp_incomp_node0: csdl.Variable | None = None,
    station_tc: csdl.Variable | None = None,
    cos_sweep_stations: csdl.Variable | None = None,
    panel_normals: csdl.Variable | None = None,
    panel_areas: csdl.Variable | None = None,
    k_s_roughness: float | None = K_S_ROUGHNESS_DEFAULT,
    k_cf_crossflow: float = K_CF_CROSSFLOW_DEFAULT,
) -> Dict[str, csdl.Variable]:
    """Evaluate CSDL-native direct Head integral boundary layer and profile drag.
    
    Parameters
    ----------
    cp_node0 : csdl.Variable
        VortexAD pressure coefficient array at cruise (node 0), shape (total_quads,).
    dynamic_panel_centers : csdl.Variable
        Deformed panel center coordinates, shape (total_quads, 3).
    topology : dict
        Static topology outputs from build_ibl_mesh_topology.
    v_cruise : csdl.Variable
        Freestream cruise speed [m/s].
    rho_cruise : csdl.Variable
        Cruise air density [kg/m^3].
    mu_air : csdl.Variable
        Dynamic air viscosity [Pa*s].
    q_inf : csdl.Variable
        Freestream dynamic pressure [Pa].
    strip_area : csdl.Variable
        Strip areas for the 100 drag strips [m^2].
    total_strip_area : csdl.Variable
        Total reference planform area of drag strips [m^2].
        
    Returns
    -------
    dict
        Dictionary of CSDL variables: CD_viscous, D_viscous, cd_viscous_elem,
        cd_section, H_max_ibl, ibl_attachment_margin, ibl_min_cp, ibl_cp_cutoff_margin,
        theta_te_upper, theta_te_lower.
    """
    num_stations = topology['num_stations']
    num_chord_panels = topology.get('num_chord_panels', 20)
    M_gather_var = csdl.Variable(value=topology['M_gather'])
    M_interp_var = csdl.Variable(value=topology['M_interp_ibl'])

    # Kinematic viscosity nu = mu / rho
    nu = mu_air / rho_cruise

    # Gather Cp and panel centers (use unclipped incompressible Cp0 for Ue when available)
    cp_source_ue = cp_incomp_node0 if cp_incomp_node0 is not None else cp_node0
    cp_flat = csdl.matvec(M_gather_var, cp_source_ue)
    cp_paths = csdl.reshape(cp_flat, (2, num_stations, num_chord_panels))

    centers_flat = csdl.matmat(M_gather_var, dynamic_panel_centers)
    centers_paths = csdl.reshape(centers_flat, (2, num_stations, num_chord_panels, 3))

    # Pressure cutoff diagnostics: min(Cp) and margin from -5.0
    ibl_min_cp = -csdl.maximum(-cp_node0, axes=(0,), rho=50.0)
    ibl_min_cp.name = 'ibl_min_cp'
    ibl_cp_cutoff_margin = ibl_min_cp - (-5.0)
    ibl_cp_cutoff_margin.name = 'ibl_cp_cutoff_margin'

    # External velocity Ue = V_inf * sqrt(smooth_positive(1 - Cp))
    u_sq = sp_floor(1.0 - cp_paths, EPS_U2, BETA_U2)
    Ue = v_cruise * csdl.sqrt(u_sq)

    # Arclength s_0 from leading edge to first center:
    # Measure physical distance across upper and lower first panel centers at the leading edge nose
    diff_le = centers_paths[0, :, 0, :] - centers_paths[1, :, 0, :]
    le_dist = csdl.sqrt(csdl.sum(diff_le**2, axes=(1,)) + 1e-12)
    s0_station = 0.5 * le_dist
    s0 = csdl.expand(s0_station, (2, num_stations), 'j->ij')

    # Precompute interval arclengths, convective acceleration rates, and chord length
    diff_all = centers_paths[:, :, 1:, :] - centers_paths[:, :, :-1, :]  # (2, num_stations, K-1, 3)
    ds_all = csdl.sqrt(csdl.sum(diff_all ** 2, axes=(3,)) + 1e-12)        # (2, num_stations, K-1)
    dx_centers = centers_paths[0, :, -1, 0] - centers_paths[0, :, 0, 0]
    diff_last = centers_paths[0, :, -1, :] - centers_paths[0, :, -2, :]
    ds_last = csdl.sqrt(csdl.sum(diff_last ** 2, axes=(1,)) + 1e-12)
    c_local = dx_centers + s0_station + 0.5 * ds_last

    # Raymer/Schlichting sand-grain surface roughness Reynolds cutoff:
    # caps effective Reynolds number so large BWB centerbody chords cannot earn
    # unrealistically low smooth wind-tunnel skin friction above Re_cutoff.
    Re_chord = v_cruise * c_local / nu
    if k_s_roughness is not None and k_s_roughness > 0.0:
        Re_cutoff = 38.21 * ((c_local / k_s_roughness) ** 1.053)
        rough_scale = sp_floor(Re_chord / Re_cutoff, 1.0, 20.0)
        nu_eff = nu * csdl.expand(rough_scale, (2, num_stations), 'j->ij')
        Re_eff = Re_chord / rough_scale
    else:
        nu_eff = nu
        Re_eff = Re_chord
    Re_eff.name = 'Re_eff_ibl'

    # Initialize turbulent attached state at first center
    Ue0 = Ue[:, :, 0]
    Re_s0 = (Ue0 * s0 / nu_eff) + 1.0
    theta_0 = 0.037 * s0 * (Re_s0 ** -0.2)
    H_0_val = 1.4
    H1_0_val = 3.0445 + 0.8702 / ((H_0_val - 1.1) ** 1.2721)

    # Keep delta1 strictly proportional to floored theta at LE so H(0) == 1.4 even on very small tip chords
    theta = sp_floor(theta_0, EPS_THETA, BETA_THETA)
    delta1 = theta * H1_0_val

    Ue_left_all = Ue[:, :, :-1]
    Ue_right_all = Ue[:, :, 1:]
    Ue_mid_all = 0.5 * (Ue_left_all + Ue_right_all)
    dlogU_all = (Ue_right_all - Ue_left_all) / (Ue_mid_all * ds_all)
    u_lim_all = dlogU_all * ds_all / STEP_LIMIT_RATIO
    alpha_step_all = (u_lim_all / csdl.sqrt(1.0 + u_lim_all ** 2)) * (STEP_LIMIT_RATIO / ds_all)

    # Collect chordwise upper and lower surface H values across all panel stations
    H_upper_steps = []
    H_lower_steps = []

    # March (num_chord_panels - 1) chordwise intervals with positivity-preserving exponential midpoint RK2
    for k in range(num_chord_panels - 1):
        ds_k = ds_all[:, :, k]
        half_ds = 0.5 * ds_k
        alpha_step = alpha_step_all[:, :, k]
        Ue_k = Ue_left_all[:, :, k]
        Ue_mid = Ue_mid_all[:, :, k]

        # Stage 1: evaluate rates at start of interval k, predict midpoint state over ds_k / 2
        # theta already satisfies theta >= EPS_THETA from initialization / previous step
        H1 = delta1 / theta
        H = evaluate_smooth_H(H1 - 3.0445)
        H_upper_steps.append(H[0, :])
        H_lower_steps.append(H[1, :])

        Re_th = sp_floor(Ue_k * theta / nu_eff, EPS_RE_THETA, BETA_RE_THETA)
        Cf = 0.246 * (10.0 ** (-0.678 * H)) * (Re_th ** -0.268)

        H1_diff3 = sp_floor(H1 - 3.0, EPS_H1_DIFF3, BETA_H1)
        entrainment_1 = 0.0306 * (H1_diff3 ** -0.6169)

        th_mid_fl = sp_floor(_exp_step(theta, (H + 2.0) * alpha_step, 0.5 * Cf, half_ds), EPS_THETA, BETA_THETA)
        d1_mid = _exp_step(delta1, alpha_step, entrainment_1, half_ds)

        # Stage 2: evaluate midpoint rates, advance full step ds_k via integrating factor
        H1_mid = d1_mid / th_mid_fl
        H_mid = evaluate_smooth_H(H1_mid - 3.0445)

        Re_th_mid = sp_floor(Ue_mid * th_mid_fl / nu_eff, EPS_RE_THETA, BETA_RE_THETA)
        Cf_mid = 0.246 * (10.0 ** (-0.678 * H_mid)) * (Re_th_mid ** -0.268)

        H1_mid_diff3 = sp_floor(H1_mid - 3.0, EPS_H1_DIFF3, BETA_H1)
        entrainment_2 = 0.0306 * (H1_mid_diff3 ** -0.6169)

        theta = sp_floor(_exp_step(theta, (H_mid + 2.0) * alpha_step, 0.5 * Cf_mid, ds_k), EPS_THETA, BETA_THETA)
        delta1 = sp_floor(_exp_step(delta1, alpha_step, entrainment_2, ds_k), EPS_THETA, BETA_THETA)

    # Trailing edge states (panel index num_chord_panels - 1)
    th_final_fl = theta
    H1_final = delta1 / th_final_fl
    H_te = evaluate_smooth_H(H1_final - 3.0445)
    H_upper_steps.append(H_te[0, :])
    H_lower_steps.append(H_te[1, :])

    theta_te_upper = th_final_fl[0, :]
    theta_te_lower = th_final_fl[1, :]
    theta_te_upper.name = 'theta_te_upper'
    theta_te_lower.name = 'theta_te_lower'

    H_te_upper = H_te[0, :]
    H_te_lower = H_te[1, :]
    Ue_te_upper = Ue[0, :, -1]
    Ue_te_lower = Ue[1, :, -1]

    # Squire-Young momentum-deficit relation with physical attached-wake exponent
    # and smooth floor on trailing-edge velocity recovery ratio to prevent inverse-gradient exploitation.
    u_ratio_upper = sp_floor(Ue_te_upper / v_cruise, U_TE_RATIO_FLOOR, BETA_U_TE)
    u_ratio_lower = sp_floor(Ue_te_lower / v_cruise, U_TE_RATIO_FLOOR, BETA_U_TE)

    cd_section_sy = (2.0 / c_local) * (
        theta_te_upper * (u_ratio_upper ** EXP_SQUIRE_YOUNG) +
        theta_te_lower * (u_ratio_lower ** EXP_SQUIRE_YOUNG)
    )
    cd_section_sy.name = 'CD_ibl_section_sy'

    # Smooth Torenbeek thickness form-factor floor: prevents positive TE pressure recovery
    # from undercutting flat-plate skin friction + thick-airfoil pressure form drag.
    if station_tc is not None:
        Re_eff_fl = sp_floor(Re_eff, RE_EFFECTIVE_FLOOR, 1.0)
        log10_Re = csdl.log(Re_eff_fl) / np.log(10.0)
        cf_fp = 0.455 / (log10_Re ** 2.58)
        tc_pos = sp_floor(station_tc, 0.0, 50.0)
        ff_torenbeek = 1.0 + 2.0 * tc_pos + 60.0 * (tc_pos ** 4)
        cd_floor = 2.0 * cf_fp * ff_torenbeek
        cd_section_2d = sp_floor(cd_section_sy, cd_floor, BETA_FORM_FACTOR_FLOOR)
    else:
        cd_section_2d = cd_section_sy

    # 3D wetted spanwise slope factor from panel_areas & panel_normals:
    # 1 / sqrt(1 - n_y^2) = sqrt(1 + (dz/dy)^2 / (1 + (dz/dx)^2)) captures 3D blended
    # cabin side walls and dihedral without double-counting 2D chordwise arc length.
    if panel_normals is not None and panel_areas is not None:
        normals_flat = csdl.matmat(M_gather_var, panel_normals)
        normals_paths = csdl.reshape(normals_flat, (2, num_stations, num_chord_panels, 3))
        areas_flat = csdl.matvec(M_gather_var, panel_areas)
        areas_paths = csdl.reshape(areas_flat, (2, num_stations, num_chord_panels))
        n_norm_sq = csdl.sum(normals_paths ** 2, axes=(3,)) + 1e-12
        ny_sq = (normals_paths[:, :, :, 1] ** 2) / n_norm_sq
        slope_den = csdl.sqrt(sp_floor(1.0 - ny_sq, NY2_DENOM_FLOOR, 50.0))
        station_area_sum = csdl.sum(areas_paths, axes=(0, 2)) + 1e-12
        lambda_3d = csdl.sum(areas_paths / slope_den, axes=(0, 2)) / station_area_sum
    else:
        lambda_3d = csdl.Variable(value=np.ones((num_stations,)))
    lambda_3d.name = 'lambda_3d_ibl'

    # Swept crossflow / attachment-line boundary-layer drag growth factor
    if cos_sweep_stations is not None and k_cf_crossflow > 0.0:
        sin2_sweep = sp_floor(1.0 - (cos_sweep_stations ** 2), 0.0, 2000.0)
        phi_crossflow = 1.0 + k_cf_crossflow * sin2_sweep
    else:
        phi_crossflow = csdl.Variable(value=np.ones((num_stations,)))
    phi_crossflow.name = 'phi_crossflow_ibl'

    cd_section = cd_section_2d * lambda_3d * phi_crossflow
    cd_section.name = 'CD_ibl_section'

    # Interpolate drag to the 100 drag strips
    cd_viscous_elem = csdl.matvec(M_interp_var, cd_section)

    # Local chordwise smooth-max per IBL station over upper and lower surfaces
    # Reshaping to (num_chord_panels, num_stations) allows chordwise smooth-max along axis 0
    H_upper_matrix = csdl.reshape(csdl.concatenate(H_upper_steps), (num_chord_panels, num_stations))
    H_upper_matrix.name = 'H_upper_matrix'
    H_lower_matrix = csdl.reshape(csdl.concatenate(H_lower_steps), (num_chord_panels, num_stations))
    H_lower_matrix.name = 'H_lower_matrix'
    H_section_upper = csdl.maximum(H_upper_matrix, axes=(0,), rho=20.0)
    H_section_upper.name = 'H_section_upper'
    H_section_lower = csdl.maximum(H_lower_matrix, axes=(0,), rho=20.0)
    H_section_lower.name = 'H_section_lower'

    # Section maximum across both surfaces (retained for diagnostics)
    H_both_matrix = csdl.reshape(csdl.concatenate([H_section_upper, H_section_lower]), (2, num_stations))
    H_section_both = csdl.maximum(H_both_matrix, axes=(0,), rho=20.0)
    H_section_both.name = 'H_section_both'

    # Interpolate upper surface section maximum H onto the 100 drag strips.
    # On lifting wings, physical boundary layer separation occurs on the upper (suction) surface.
    # Lower surfaces have forward flow from the stagnation point into the nose, which makes a
    # LE-to-TE marching path exhibit an artificial adverse gradient at positive lift.
    H_strip = csdl.matvec(M_interp_var, H_section_upper)
    H_strip.name = 'H_strip'

    # Global diagnostic scalar attachment margin (upper surface where physical separation occurs)
    H_max_upper_vec = csdl.concatenate(H_upper_steps)
    H_max_ibl = csdl.maximum(H_max_upper_vec, axes=(0,), rho=20.0)
    H_max_ibl.name = 'H_max_ibl'
    ibl_attachment_margin = 2.4 - H_max_ibl
    ibl_attachment_margin.name = 'ibl_attachment_margin'

    # Viscous drag force and coefficient
    D_viscous = q_inf * csdl.sum(cd_viscous_elem * strip_area)
    D_viscous.name = 'D_viscous'
    CD_viscous = csdl.sum(cd_viscous_elem * strip_area) / total_strip_area
    CD_viscous.name = 'CD_viscous'

    return {
        'CD_viscous': CD_viscous,
        'D_viscous': D_viscous,
        'cd_viscous_elem': cd_viscous_elem,
        'CD_ibl_section': cd_section,
        'H_max_ibl': H_max_ibl,
        'ibl_attachment_margin': ibl_attachment_margin,
        'ibl_min_cp': ibl_min_cp,
        'ibl_cp_cutoff_margin': ibl_cp_cutoff_margin,
        'theta_te_upper': theta_te_upper,
        'theta_te_lower': theta_te_lower,
        'H_upper_matrix': H_upper_matrix,
        'H_section_upper': H_section_upper,
        'H_section_lower': H_section_lower,
        'H_section_both': H_section_both,
        'H_strip': H_strip,
        'CD_ibl_section_sy': cd_section_sy,
        'lambda_3d': lambda_3d,
        'phi_crossflow': phi_crossflow,
        'Re_eff': Re_eff,
    }
