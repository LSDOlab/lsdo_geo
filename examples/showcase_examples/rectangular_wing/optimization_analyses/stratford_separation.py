"""Differentiable 2D B-spline surface Stratford separation analysis.

Evaluates Stratford's canonical turbulent separation criterion along upper-surface
panel chains and enforces flow attachment (S <= 0.39) via a 2D tensor-product
B-spline surface fit (degree 2 chordwise, degree 3 spanwise) with regional smooth-max
aggregation centered at camber DV influence peaks (and trailing edge) and spanwise stations.
"""

from __future__ import annotations
import os
import numpy as np
import csdl_alpha as csdl
import lsdo_function_spaces as lfs
from typing import Dict, Any, List, Tuple
from .bwb_viscous_ibl import build_ibl_mesh_topology, sp_floor


# Numerical constants
S_CRIT = 0.39            # Canonical Stratford turbulent separation threshold
RHO_SMOOTH_MAX = float(os.environ.get('RHO_SMOOTH_MAX', 40.0))   # Sharpness for smooth maximum aggregations
NU_DENSE = 31           # Chordwise dense evaluation points
NV_DENSE = 41           # Spanwise dense evaluation points


def _build_deboor_knots(colloc_pts: np.ndarray, degree: int, num_cp: int) -> np.ndarray:
    """Build clamped knot vector using Schoenberg-Whitney / de Boor knot averaging."""
    n_int = max(0, num_cp - degree - 1)
    if n_int == 0:
        return np.concatenate([np.zeros(degree + 1), np.ones(degree + 1)])
    if len(colloc_pts) == num_cp:
        int_knots = np.array(
            [float(np.mean(colloc_pts[j:j + degree])) for j in range(1, num_cp - degree)]
        )
    else:
        idx_pos = np.linspace(0.0, len(colloc_pts) - 1, n_int + 2)[1:-1]
        int_knots = np.interp(idx_pos, np.arange(len(colloc_pts)), colloc_pts)
    return np.concatenate([np.zeros(degree + 1), int_knots, np.ones(degree + 1)])


def build_stratford_topology(
    points: np.ndarray,
    cells_dict: Dict[str, np.ndarray],
    num_ffd_stations: int,
    scale_factor: float = 1.0,
    b_tip_ref: float | None = None,
    aggregate_chordwise: bool = True,
    num_drag_strips: int = 100,
    y_drag_centers: np.ndarray | None = None,
) -> Dict[str, Any]:
    """Construct static topology, B-spline spaces, and 2D evaluation/aggregation structures.

    Parameters
    ----------
    points : np.ndarray
        Mesh points.
    cells_dict : dict
        Mesh cells dictionary containing 'quad' connectivity.
    num_ffd_stations : int
        Number of FFD design variable spanwise stations (5 in fast, 8 in full).
    scale_factor : float
        Wing scale factor.
    b_tip_ref : float, optional
        Reference wing tip y-coordinate. If None, computed from station_span_y.
    aggregate_chordwise : bool
        If True, evaluate separation constraints across spanwise stations at TE.
    num_drag_strips : int
        Number of spanwise drag strips (default 100) forwarded to IBL topology.
    y_drag_centers : np.ndarray, optional
        Precomputed spanwise drag strip centers forwarded to IBL topology.

    Returns
    -------
    dict
        Static matrices, slices, and metadata for Stratford evaluation.
    """
    # Base IBL mesh topology provides station indices and gather matrix
    ibl_topo = build_ibl_mesh_topology(
        points=points,
        cells_dict=cells_dict,
        scale_factor=scale_factor,
        num_drag_strips=num_drag_strips,
        y_drag_centers=y_drag_centers,
    )
    num_mesh_stations = ibl_topo['num_stations']
    num_chord_panels = ibl_topo.get('num_chord_panels', 20)
    station_span_y = ibl_topo['station_span_y']

    # Exclude the outermost panel strip immediately abutting the closed tip-cap corner
    # when the mesh has >= 4 spanwise strips: VortexAD's low-order source/doublet
    # wing-to-tip-cap junction causes an artificial TE pressure spike there.
    valid_station_limit = num_mesh_stations - 1 if num_mesh_stations >= 4 else num_mesh_stations
    valid_span_y = station_span_y[:valid_station_limit]
    v_span_max = float(np.max(valid_span_y))

    # Normalized collocation coordinates for interpolating 2D B-spline fit
    u_colloc = np.linspace(0.0, 1.0, num_chord_panels)
    v_colloc = np.clip(valid_span_y / (v_span_max + 1e-12), 0.0, 1.0)
    v_aug_colloc = np.concatenate([[0.0], v_colloc])

    # 1. Chordwise B-Spline Space: Degree 2 (Quadratic), interpolating (n_cp_u = num_chord_panels)
    n_cp_u = num_chord_panels
    deg_u = min(2, max(1, n_cp_u - 1))
    knots_u = _build_deboor_knots(u_colloc, degree=deg_u, num_cp=n_cp_u)
    space_u = lfs.BSplineSpace(
        num_parametric_dimensions=1,
        degree=deg_u,
        coefficients_shape=(n_cp_u,),
        knots=(knots_u,),
    )
    Bu = space_u.compute_basis_matrix(u_colloc.reshape(-1, 1)).toarray()
    Mu_inv = np.linalg.pinv(Bu)  # Shape (n_cp_u, num_chord_panels)

    # 2. Spanwise B-Spline Space: Degree 3 (Cubic), interpolating valid stations + root symmetry
    n_cp_v = valid_station_limit + 1
    deg_v = min(3, max(1, n_cp_v - 1))
    knots_v = _build_deboor_knots(v_aug_colloc, degree=deg_v, num_cp=n_cp_v)
    space_v = lfs.BSplineSpace(
        num_parametric_dimensions=1,
        degree=deg_v,
        coefficients_shape=(n_cp_v,),
        knots=(knots_v,),
    )
    Bv = space_v.compute_basis_matrix(v_colloc.reshape(-1, 1)).toarray()
    # Enforce root symmetry: dS/dv(0) = 0 -> C_{:, 0} = C_{:, 1}
    d_root_v = np.zeros((1, n_cp_v))
    d_root_v[0, 0] = -1.0
    d_root_v[0, 1] = 1.0
    Bv_sys = np.vstack([Bv, d_root_v])
    Mv_inv = np.linalg.pinv(Bv_sys)  # Shape (n_cp_v, valid_station_limit + 1)
    Mv_inv_T = Mv_inv.T              # Shape (valid_station_limit + 1, n_cp_v)

    # 3. 2D Tensor-Product B-Spline Space for dense grid evaluation
    nu_dense = NU_DENSE
    nv_dense = max(NV_DENSE, 4 * num_ffd_stations + 1) if num_ffd_stations > 8 else NV_DENSE
    space_2d = lfs.BSplineSpace(
        num_parametric_dimensions=2,
        degree=(deg_u, deg_v),
        coefficients_shape=(n_cp_u, n_cp_v),
        knots=(knots_u, knots_v),
    )
    u_dense = np.linspace(0.0, 1.0, nu_dense)
    v_dense = np.linspace(0.0, 1.0, nv_dense)
    U_grid, V_grid = np.meshgrid(u_dense, v_dense, indexing='ij')
    dense_pts = np.column_stack([U_grid.flatten(), V_grid.flatten()])
    B_dense = space_2d.compute_basis_matrix(dense_pts).toarray()  # Shape (NU_DENSE * NV_DENSE, n_cp_u * n_cp_v)

    # 4. Regional Aggregation Slices
    # Chordwise centers correspond to camber DV peak influences (Greville abscissae) + TE:
    # [1/6, 1/2, 5/6, 1.0]
    u_centers = [1.0 / 6.0, 0.5, 5.0 / 6.0, 1.0]
    u_mids = [0.0] + [0.5 * (u_centers[i] + u_centers[i + 1]) for i in range(len(u_centers) - 1)] + [1.0]
    u_overlap = 0.02

    u_slices = []
    for i in range(len(u_centers)):
        low = max(0.0, u_mids[i] - (u_overlap if i > 0 else 0.0))
        high = min(1.0, u_mids[i + 1] + (u_overlap if i < len(u_centers) - 1 else 0.0))
        idx = np.where((u_dense >= low - 1e-5) & (u_dense <= high + 1e-5))[0]
        u_slices.append(slice(int(idx[0]), int(idx[-1]) + 1))

    # Spanwise centers correspond to FFD design variable station peaks:
    v_centers = np.linspace(0.0, 1.0, num_ffd_stations)
    v_mids = [0.0] + [0.5 * (v_centers[j] + v_centers[j + 1]) for j in range(num_ffd_stations - 1)] + [1.0]
    v_overlap = 0.02

    v_slices = []
    for j in range(num_ffd_stations):
        low = max(0.0, v_mids[j] - (v_overlap if j > 0 else 0.0))
        high = min(1.0, v_mids[j + 1] + (v_overlap if j < num_ffd_stations - 1 else 0.0))
        idx = np.where((v_dense >= low - 1e-5) & (v_dense <= high + 1e-5))[0]
        v_slices.append(slice(int(idx[0]), int(idx[-1]) + 1))

    num_constraints = len(v_slices) if aggregate_chordwise else len(u_slices) * len(v_slices)

    return {
        'ibl_topology': ibl_topo,
        'num_mesh_stations': num_mesh_stations,
        'valid_station_limit': valid_station_limit,
        'num_ffd_stations': num_ffd_stations,
        'n_cp_u': n_cp_u,
        'n_cp_v': n_cp_v,
        'aggregate_chordwise': aggregate_chordwise,
        'num_constraints': num_constraints,
        'nu_dense': nu_dense,
        'nv_dense': nv_dense,
        'Mu_inv': Mu_inv,
        'Mv_inv_T': Mv_inv_T,
        'B_dense': B_dense,
        'u_dense': u_dense,
        'v_dense': v_dense,
        'u_slices': u_slices,
        'v_slices': v_slices,
        'u_centers': u_centers,
        'v_centers': v_centers,
    }


def compute_surface_stratford(
    cp_surf: csdl.Variable,
    centers_surf: csdl.Variable,
    s0: csdl.Variable,
    v_inf: csdl.Variable,
    rho: csdl.Variable,
    mu_air: csdl.Variable | float,
    rho_smooth_max: float = RHO_SMOOTH_MAX,
    gate_after_peak: bool = True,
    cos_sweep: csdl.Variable | None = None,
    te_cusp_frac: float = 0.977,
) -> Tuple[csdl.Variable, csdl.Variable, csdl.Variable]:
    """Compute cumulative downstream Stratford parameter on one surface chain array.

    Parameters
    ----------
    cp_surf : csdl.Variable
        Surface Cp along LE-to-TE chains, shape (num_mesh_stations, num_chord_panels).
    centers_surf : csdl.Variable
        Surface panel centers, shape (num_mesh_stations, num_chord_panels, 3).
    s0 : csdl.Variable
        Leading-edge nose offset per station, shape (num_mesh_stations,).
    v_inf, rho, mu_air : csdl.Variable or float
        Freestream speed, density, and dynamic viscosity.
    rho_smooth_max : float
        Smooth maximum/minimum sharpness.
    gate_after_peak : bool
        When True, smoothly gates recovery intervals so adverse gradients upstream
        of the suction minimum (e.g., lower-surface nose stagnation) are excluded.
    cos_sweep : csdl.Variable, optional
        Cosine of local wing sweep angle per mesh station, shape (num_mesh_stations,).
        When provided, transforms 3D surface pressure coefficient, freestream speed,
        and surface arclength into the simple-sweep normal plane:
        ``Cp_n = Cp / cos^2(Lambda)``, ``V_n = V_inf * cos(Lambda)``, ``s_n = s * cos(Lambda)``.

    Returns
    -------
    S_cum : csdl.Variable, shape (num_chord_panels, num_mesh_stations)
    ds_stack : csdl.Variable, shape (num_chord_panels, num_mesh_stations)
    s_total : csdl.Variable, shape (num_mesh_stations,)
    """
    num_mesh_stations, num_chord_panels = cp_surf.shape
    num_intervals = num_chord_panels - 1
    inv_rho = 1.0 / rho_smooth_max

    if cos_sweep is not None:
        # Guard against near-90 deg sweep while transforming 3D Cp, speed, and arclength
        # to the normal-to-sweep section (attachment-line Cp_attach = cos^2(Lambda) -> Cp_n = +1).
        cos1 = sp_floor(cos_sweep, 0.25, 50.0)
        cos2_exp = csdl.expand(cos1 * cos1, cp_surf.shape, 'i->ij')
        cp_eval = cp_surf / cos2_exp
        s0_eff = s0 * cos1
        v_eff = csdl.expand(v_inf * cos1, (num_mesh_stations, num_intervals), 'i->ij')
    else:
        cos1 = None
        cp_eval = cp_surf
        s0_eff = s0
        v_eff = v_inf

    # Causal running-prefix suction minimum along LE -> TE so downstream humps
    # cannot retroactively mask upstream adverse pressure recovery.
    cp_T = csdl.transpose(cp_eval)  # (K, M)
    curr_cp_min = cp_T[0]
    cp_prefix_list = [csdl.reshape(curr_cp_min, (1, num_mesh_stations))]
    for k in range(1, num_chord_panels):
        curr_cp_min = curr_cp_min - inv_rho * csdl.softplus(rho_smooth_max * (curr_cp_min - cp_T[k]))
        cp_prefix_list.append(csdl.reshape(curr_cp_min, (1, num_mesh_stations)))
    cp_prefix_min = csdl.transpose(csdl.concatenate(cp_prefix_list, axis=0))  # (M, K)
    cp_min_int = cp_prefix_min[:, :-1]  # (M, K-1)
    denom_int = sp_floor(1.0 - cp_min_int, 0.5, 50.0)
    cp_rec_start = sp_floor(cp_eval[:, :-1] - cp_min_int, 0.0, 50.0) / denom_int
    cp_rec_end = sp_floor(cp_eval[:, 1:] - cp_min_int, 0.0, 50.0) / denom_int

    # Vectorize interval arclengths, cumulative chord positions, and pressure gradients across chord
    diff_all = centers_surf[:, 1:, :] - centers_surf[:, :-1, :]  # (M, K-1, 3)
    ds_stream = csdl.sqrt(csdl.sum(diff_all ** 2, axes=(2,)) + 1e-12)  # (M, K-1)
    if cos1 is not None:
        ds_all = ds_stream * csdl.expand(cos1, ds_stream.shape, 'i->ij')
    else:
        ds_all = ds_stream

    # Static upper-triangular integration matrix: s_mid[:, k] = s0 + sum_{j<k} ds[:, j] + 0.5 * ds[:, k]
    t_mid_np = np.triu(np.ones((num_intervals, num_intervals)), k=1) + 0.5 * np.eye(num_intervals)
    T_mid_var = csdl.Variable(value=t_mid_np)
    s_total = s0_eff + csdl.sum(ds_all, axes=(1,)) + 1e-12
    s_mid_geom = csdl.expand(s0_eff, (num_mesh_stations, num_intervals), 'i->ij') + csdl.matmat(ds_all, T_mid_var)

    grad_all = (cp_rec_end - cp_rec_start) / ds_all
    cp_rec_mid_all = 0.5 * (cp_rec_start + cp_rec_end)

    # Stratford (1959, Eq. 40) causal virtual-origin equivalent flat-plate run length s_eff:
    # favorable/accelerating segments ahead of suction peak accumulate thinner (Ue/Up)^3 * ds,
    # while recovery segments accumulate full 1.0 * ds, eliminating inflated S on aft-loaded /
    # S-cambered centerbody profiles where Head's IBL confirms attached flow.
    u_mid_sq_st = sp_floor(1.0 - 0.5 * (cp_eval[:, :-1] + cp_eval[:, 1:]), 0.1, 20.0)
    u_0_sq_st = sp_floor(1.0 - cp_eval[:, 0], 0.1, 20.0)
    u_p_sq_st = sp_floor(1.0 - cp_min_int, 0.1, 20.0)
    alpha_rec = 1.0 - csdl.exp(-20.0 * cp_rec_mid_all)
    s_fav_mid = (
        csdl.expand(s0_eff * (u_0_sq_st ** 1.5), (num_mesh_stations, num_intervals), 'i->ij')
        + csdl.matmat((1.0 - alpha_rec) * (u_mid_sq_st ** 1.5) * ds_all, T_mid_var)
    ) / (u_p_sq_st ** 1.5)
    s_rec_mid = csdl.matmat(alpha_rec * ds_all, T_mid_var)
    s_eff_all = sp_floor(s_fav_mid + s_rec_mid, 1e-6, 100.0)

    adverse_all = sp_floor(s_eff_all * grad_all, 0.0, 50.0)
    re_all = (rho * v_eff * s_eff_all) / mu_air
    re_factor_all = (1e-6 * sp_floor(re_all, 1000.0, 0.01)) ** (-0.1)
    S_intervals = cp_rec_mid_all * csdl.sqrt(adverse_all + 1e-12) * re_factor_all

    if gate_after_peak:
        # Suppress only positive-Cp nose stagnation before any suction region develops
        gate_suction = 1.0 / (1.0 + csdl.exp(25.0 * (cp_min_int + 0.02)))
        S_intervals = gate_suction * S_intervals

    if num_intervals >= 3:
        # Smooth, mesh-independent trailing-edge cusp cushion (s/s_tot > 0.977):
        # eliminates inviscid VortexAD Kutta stagnation spikes on half-cosine TE panels
        # across 40C/50C/60C meshes without masking genuine aft/mid-chord separation.
        s_frac_all = s_mid_geom / csdl.expand(s_total, (num_mesh_stations, num_intervals), 'i->ij')
        w_te_cusp = 1.0 / (1.0 + csdl.exp(350.0 * (s_frac_all - te_cusp_frac)))
        S_intervals = S_intervals * w_te_cusp

    ds_stack = csdl.concatenate([csdl.reshape(s0_eff, (1, num_mesh_stations)), csdl.transpose(ds_all)], axis=0)

    # Exact associative O(K) Kreisselmeier-Steinhauser log-sum-exp recurrence along chord
    S_int_T = csdl.transpose(S_intervals)
    curr_m = csdl.Variable(value=np.zeros(num_mesh_stations))
    S_cum_list = [csdl.reshape(curr_m, (1, num_mesh_stations))]
    for k in range(num_intervals):
        curr_m = curr_m + inv_rho * csdl.softplus(rho_smooth_max * (S_int_T[k] - curr_m))
        S_cum_list.append(csdl.reshape(curr_m, (1, num_mesh_stations)))

    S_cum = csdl.concatenate(S_cum_list, axis=0)
    return S_cum, ds_stack, s_total


def evaluate_stratford_separation(
    cp_node0: csdl.Variable,
    dynamic_panel_centers: csdl.Variable,
    v_cruise: csdl.Variable,
    rho_cruise: csdl.Variable,
    mu_air: csdl.Variable,
    stratford_topology: Dict[str, Any],
    rho_smooth_max: float = RHO_SMOOTH_MAX,
    cp_unclipped_node0: csdl.Variable | None = None,
    check_lower_surface: bool = True,
    cos_sweep_stations: csdl.Variable | None = None,
    te_cusp_frac: float = 0.977,
) -> Dict[str, csdl.Variable]:
    """Evaluate CSDL-native Stratford separation criterion and direct regional constraints.

    Parameters
    ----------
    cp_node0 : csdl.Variable
        VortexAD pressure coefficient array at cruise node 0, shape (total_quads,).
    dynamic_panel_centers : csdl.Variable
        Deformed panel center coordinates, shape (total_quads, 3).
    v_cruise : csdl.Variable
        Freestream cruise speed [m/s].
    rho_cruise : csdl.Variable
        Cruise air density [kg/m^3].
    mu_air : csdl.Variable
        Dynamic air viscosity [Pa*s].
    stratford_topology : dict
        Static topology dictionary from build_stratford_topology.
    rho_smooth_max : float, optional
        Kreisselmeier-Steinhauser sharpness factor for smooth-max aggregations (default 40.0).
    cp_unclipped_node0 : csdl.Variable, optional
        Unclipped swept-PG pressure coefficient array from V_mag. Used in place of
        clipped cp_node0 when provided so suction peaks are never masked by Cp cutoff.
    check_lower_surface : bool, optional
        If True (default), also evaluates Stratford downstream of any lower-surface
        suction peak and takes the smooth maximum of upper and lower separation index.

    Returns
    -------
    dict
        Dictionary containing:
        - 'dv_stratford_constraints': shape (num_constraints,) <= S_CRIT
        - 'stratford_margin': scalar minimum margin (0.39 - max(S))
        - 'S_grid': panel-level cumulative Stratford matrix, shape (20, num_mesh_stations)
        - 'S_dense_2d': dense evaluated surface (for visualization parity), shape (NU_DENSE, NV_DENSE)
    """
    topo = stratford_topology['ibl_topology']
    num_mesh_stations = stratford_topology['num_mesh_stations']
    valid_station_limit = stratford_topology.get('valid_station_limit', num_mesh_stations)
    num_chord_panels = topo.get('num_chord_panels', 20)
    n_cp_u = stratford_topology['n_cp_u']
    n_cp_v = stratford_topology['n_cp_v']
    u_slices = stratford_topology['u_slices']
    v_slices = stratford_topology['v_slices']

    M_gather_var = csdl.Variable(value=topo['M_gather'])
    Mu_inv_var = csdl.Variable(value=stratford_topology['Mu_inv'])
    Mv_inv_T_var = csdl.Variable(value=stratford_topology['Mv_inv_T'])
    B_dense_var = csdl.Variable(value=stratford_topology['B_dense'])

    # Gather unclipped Cp and panel centers
    cp_source = cp_unclipped_node0 if cp_unclipped_node0 is not None else cp_node0
    cp_flat = csdl.matvec(M_gather_var, cp_source)
    cp_paths = csdl.reshape(cp_flat, (2, num_mesh_stations, num_chord_panels))
    cp_upper = cp_paths[0]
    cp_lower = cp_paths[1]

    centers_flat = csdl.matmat(M_gather_var, dynamic_panel_centers)
    centers_paths = csdl.reshape(centers_flat, (2, num_mesh_stations, num_chord_panels, 3))
    centers_upper = centers_paths[0]
    centers_lower = centers_paths[1]

    # Leading edge nose distance
    diff_le = centers_paths[0, :, 0, :] - centers_paths[1, :, 0, :]
    le_dist = csdl.sqrt(csdl.sum(diff_le ** 2, axes=(1,)) + 1e-12)
    s0 = 0.5 * le_dist

    S_grid_upper, ds_stack_upper, s_total_upper = compute_surface_stratford(
        cp_surf=cp_upper,
        centers_surf=centers_upper,
        s0=s0,
        v_inf=v_cruise,
        rho=rho_cruise,
        mu_air=mu_air,
        rho_smooth_max=rho_smooth_max,
        gate_after_peak=True,
        cos_sweep=cos_sweep_stations,
        te_cusp_frac=te_cusp_frac,
    )
    S_grid_upper.name = 'S_grid_upper'

    if check_lower_surface:
        S_grid_lower, ds_stack_lower, s_total_lower = compute_surface_stratford(
            cp_surf=cp_lower,
            centers_surf=centers_lower,
            s0=s0,
            v_inf=v_cruise,
            rho=rho_cruise,
            mu_air=mu_air,
            rho_smooth_max=rho_smooth_max,
            gate_after_peak=True,
            cos_sweep=cos_sweep_stations,
            te_cusp_frac=te_cusp_frac,
        )
        S_grid_lower.name = 'S_grid_lower'
        S_grid = 0.5 * (
            S_grid_upper
            + S_grid_lower
            + csdl.sqrt((S_grid_upper - S_grid_lower) ** 2 + 1e-8)
        )
    else:
        S_grid_lower = None
        ds_stack_lower = None
        s_total_lower = None
        S_grid = S_grid_upper
    S_grid.name = 'S_grid'

    # Interpolating 2D B-spline surface fit over valid stations (0 .. valid_station_limit - 1)
    # S_aug appends root derivative symmetry zero column: shape (num_chord_panels, valid_station_limit + 1)
    S_valid = S_grid[:, :valid_station_limit]
    zero_col = csdl.Variable(value=np.zeros((num_chord_panels, 1)))
    S_aug = csdl.concatenate([S_valid, zero_col], axis=1)

    # Tensor product solve: C = Mu_inv @ S_aug @ Mv_inv.T
    n_cp_u = stratford_topology['n_cp_u']
    n_cp_v = stratford_topology['n_cp_v']
    nu_dense = stratford_topology.get('nu_dense', NU_DENSE)
    nv_dense = stratford_topology.get('nv_dense', NV_DENSE)
    temp = csdl.matmat(Mu_inv_var, S_aug)
    C_surface = csdl.matmat(temp, Mv_inv_T_var)
    C_flat = csdl.reshape(C_surface, (n_cp_u * n_cp_v,))

    # Evaluate interpolating B-spline on dense grid (NU_DENSE, NV_DENSE)
    S_dense_flat = csdl.matvec(B_dense_var, C_flat)
    S_dense_2d = csdl.reshape(S_dense_flat, (nu_dense, nv_dense))
    S_dense_2d.name = 'S_dense_2d'

    # Regional smooth-max aggregation on the interpolating B-spline surface S_dense_2d
    aggregate_chordwise = stratford_topology.get('aggregate_chordwise', True)
    # Use higher KS sharpness for spanwise aggregation to avoid +ln(N)/rho mesh-refinement bias
    # on fine dense span grids while keeping chordwise softplus / stall_closure at rho_smooth_max.
    rho_span_ks = max(float(rho_smooth_max), 80.0)
    constrs = []
    if aggregate_chordwise:
        # S_grid is cumulative-monotonic along chord; evaluating the B-spline at TE (u = 1.0)
        # captures the exact interpolated peak without summing redundant aft chord rows in KS.
        S_te_dense = S_dense_2d[-1, :]
        for vs in v_slices:
            cell_sub = S_te_dense[vs]
            cell_max = csdl.maximum(cell_sub, axes=(0,), rho=rho_span_ks)
            constrs.append(csdl.reshape(cell_max, (1,)))
    else:
        for us in u_slices:
            for vs in v_slices:
                cell_sub = S_dense_2d[us, vs]
                cell_max = csdl.maximum(cell_sub, axes=(0, 1), rho=rho_span_ks)
                constrs.append(csdl.reshape(cell_max, (1,)))

    dv_stratford_constraints = csdl.concatenate(constrs)
    dv_stratford_constraints.name = 'dv_stratford_constraints'

    # Global maximum Stratford diagnostic and margin
    max_stratford = csdl.maximum(dv_stratford_constraints, axes=(0,), rho=rho_span_ks)
    max_stratford.name = 'max_stratford'
    stratford_margin = S_CRIT - max_stratford
    stratford_margin.name = 'stratford_margin'

    out = {
        'dv_stratford_constraints': dv_stratford_constraints,
        'max_stratford': max_stratford,
        'stratford_margin': stratford_margin,
        'S_grid': S_grid,
        'S_grid_upper': S_grid_upper,
        'ds_stack_upper': ds_stack_upper,
        's_total_upper': s_total_upper,
        'S_dense_2d': S_dense_2d,
    }
    if S_grid_lower is not None:
        out['S_grid_lower'] = S_grid_lower
        out['ds_stack_lower'] = ds_stack_lower
        out['s_total_lower'] = s_total_lower
    return out

