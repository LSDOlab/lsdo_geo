"""
Closed-cell thin-walled structural wingbox cross-section model.

Subclasses ``aframe.CSBox`` to fix two physical defects in the stock beam
cross-section formulation when applied to thin, wide aircraft wingboxes:

1. ``aframe.CSBox._ix`` sets the torsion constant to the polar area moment
   ``iy + iz`` (a solid-shaft approximation whose ``w^3`` flange term
   overestimates closed thin-walled wingbox torsional stiffness by ~4-20x).
   ``BredtCSBox`` replaces ``_ix`` with the closed-cell Bredt-Batho St. Venant
   torsion constant:

       J = 4 * A_m^2 / (w_m / t_top + w_m / t_bot + 2 * h_m / t_web)

2. ``aframe.CSBox.stress`` evaluates torsional shear using solid-shaft
   ``tau = M_x * r / J`` and checks only one web with ``tau_tor + tau_shear``.
   ``BredtCSBox`` computes closed-cell shear flow ``q_T = M_x / (2 * A_m)`` so
   skin shear is ``q_T / t_skin`` and web shear is checked on BOTH the front web
   (``tau_tor_web + tau_shear``) and rear web (``-tau_tor_web + tau_shear``) so
   torsion and vertical shear cannot falsely cancel under opposite load signs.
"""

from __future__ import annotations

import numpy as np
import csdl_alpha as csdl
import aframe


def _smooth_positive(x: csdl.Variable, eps: float = 1e-4, beta: float = 2000.0) -> csdl.Variable:
    """Differentiable positive floor using softplus."""
    return eps + (1.0 / beta) * csdl.softplus(beta * (x - eps))


def _compute_spar_curvature(
    t_hat: csdl.Variable,
    ds_beam: csdl.Variable,
    eps_theta: float = 0.005,
) -> csdl.Variable:
    """Compute mesh-independent smooth spar turning curvature kappa [rad/m] per element."""
    num_elems = t_hat.shape[0]
    t_mirror = csdl.concatenate([
        csdl.reshape(-t_hat[0, 0], (1,)),
        csdl.reshape(t_hat[0, 1], (1,)),
        csdl.reshape(-t_hat[0, 2], (1,)),
    ])
    dt_root = t_hat[0, :] - t_mirror
    theta_root = csdl.reshape(
        csdl.sqrt(csdl.sum(dt_root * dt_root) + eps_theta ** 2) - eps_theta,
        (1,),
    ) * 0.5
    if num_elems == 1:
        return theta_root / ds_beam

    dt_int = t_hat[1:, :] - t_hat[:-1, :]
    theta_int = csdl.sqrt(csdl.sum(dt_int * dt_int, axes=(1,)) + eps_theta ** 2) - eps_theta
    theta_start = csdl.concatenate([theta_root, 0.5 * theta_int])
    theta_end = csdl.concatenate([0.5 * theta_int, csdl.Variable(value=np.array([0.0]))])
    return (theta_start + theta_end) / ds_beam


def compute_swept_spar_kinematics(
    beam_mesh: csdl.Variable,
    le_mesh: csdl.Variable,
    te_mesh: csdl.Variable,
    front_frac: float = 0.15,
    rear_frac: float = 0.60,
) -> dict[str, csdl.Variable]:
    """Compute 3D front/rear spar lengths, oblique cosines, and turning curvatures."""
    fs_mesh = (1.0 - front_frac) * le_mesh + front_frac * te_mesh
    rs_mesh = (1.0 - rear_frac) * le_mesh + rear_frac * te_mesh

    def _edge_kin(mesh: csdl.Variable) -> tuple[csdl.Variable, csdl.Variable]:
        diffs = mesh[1:, :] - mesh[:-1, :]
        ds = csdl.sqrt(csdl.sum(diffs * diffs, axes=(1,)) + 1e-12)
        t_hat = diffs / csdl.expand(ds, diffs.shape, 'i->ij')
        return ds, t_hat

    ds_beam, t_beam = _edge_kin(beam_mesh)
    ds_fs, t_fs = _edge_kin(fs_mesh)
    ds_rs, t_rs = _edge_kin(rs_mesh)

    cos_psi_fs = _smooth_positive(csdl.sum(t_fs * t_beam, axes=(1,)), eps=0.25, beta=50.0)
    cos_psi_rs = _smooth_positive(csdl.sum(t_rs * t_beam, axes=(1,)), eps=0.25, beta=50.0)

    kappa_fs = _compute_spar_curvature(t_fs, ds_beam)
    kappa_rs = _compute_spar_curvature(t_rs, ds_beam)

    return {
        'fs_mesh': fs_mesh,
        'rs_mesh': rs_mesh,
        'ds_beam': ds_beam,
        'ds_fs': ds_fs,
        'ds_rs': ds_rs,
        'cos_psi_fs': cos_psi_fs,
        'cos_psi_rs': cos_psi_rs,
        'kappa_fs': kappa_fs,
        'kappa_rs': kappa_rs,
    }


def compute_swept_web_mass_delta(
    height: csdl.Variable,
    ttop: csdl.Variable,
    tbot: csdl.Variable,
    tweb: csdl.Variable,
    ds_beam: csdl.Variable,
    ds_fs: csdl.Variable,
    ds_rs: csdl.Variable,
    density: float = 2700.0,
) -> csdl.Variable:
    """Full-wing web mass correction for front/rear spar arc lengths exceeding beam centerline."""
    t_cap = 0.5 * (ttop + tbot)
    h_i = _smooth_positive(height - t_cap, eps=1e-4, beta=2000.0)
    return 2.0 * density * csdl.sum(h_i * tweb * (ds_fs + ds_rs - 2.0 * ds_beam))


def compute_swept_box_width(
    local_chord: csdl.Variable,
    beam_mesh: csdl.Variable,
    spar_chord_fraction: float = 0.45,
    eps_geom: float = 1e-12,
) -> csdl.Variable:
    """Compute spar-normal wingbox width projected perpendicular to swept beam elements.

    ``aframe.Beam`` orients local cross-section axes orthogonal to each beam
    element tangent. Spars located at fixed streamwise chord fractions (e.g.,
    15% and 60% chord, ``spar_chord_fraction=0.45``) therefore have true
    cross-sectional width ``w_perp = spar_chord_fraction * c * cos(Lambda_beam)``,
    with ``cos(Lambda_beam) = |dy| / sqrt(dx^2 + dy^2)`` in the planform plane.
    """
    diffs = beam_mesh[1:, :] - beam_mesh[:-1, :]
    dy_abs = csdl.sqrt(diffs[:, 1] ** 2 + eps_geom)
    ds_xy = csdl.sqrt(diffs[:, 0] ** 2 + diffs[:, 1] ** 2 + eps_geom)
    cos_beam = dy_abs / ds_xy
    return spar_chord_fraction * local_chord * cos_beam


def compute_effective_box_height(
    upper_box_pts: csdl.Variable,
    lower_box_pts: csdl.Variable,
    le_mesh: csdl.Variable,
    te_mesh: csdl.Variable,
    w_box_mat: np.ndarray,
    num_box_samples: int,
    num_beam_nodes: int,
    box_height_factor: float,
    scale_factor: float,
) -> tuple[csdl.Variable, csdl.Variable]:
    """Compute physical wingbox height combining Simpson mean and inscribed clear gap.

    Measured in each section's local chord-normal coordinate frame so rigid-body
    pitch rotation and spanwise twist washout do not spuriously alter the clear
    inscribed height between front and rear spars (15% to 60% chord).
    """
    dx_c = te_mesh[:, 0] - le_mesh[:, 0]
    dz_c = te_mesh[:, 2] - le_mesh[:, 2]
    chord_c = csdl.sqrt(dx_c * dx_c + dz_c * dz_c + 1e-12)
    e_nx = -dz_c / chord_c
    e_nz = dx_c / chord_c

    u_grid = csdl.reshape(upper_box_pts, (num_box_samples, num_beam_nodes, 3))
    l_grid = csdl.reshape(lower_box_pts, (num_box_samples, num_beam_nodes, 3))
    le_exp = csdl.expand(le_mesh, (num_box_samples, num_beam_nodes, 3), 'nj->knj')
    en_x_exp = csdl.expand(e_nx, (num_box_samples, num_beam_nodes), 'j->kj')
    en_z_exp = csdl.expand(e_nz, (num_box_samples, num_beam_nodes), 'j->kj')

    z_perp_u = (u_grid[:, :, 0] - le_exp[:, :, 0]) * en_x_exp + (u_grid[:, :, 2] - le_exp[:, :, 2]) * en_z_exp
    z_perp_l = (l_grid[:, :, 0] - le_exp[:, :, 0]) * en_x_exp + (l_grid[:, :, 2] - le_exp[:, :, 2]) * en_z_exp

    box_diff_perp = csdl.reshape(z_perp_u - z_perp_l, (-1,))
    node_heights = csdl.matvec(csdl.Variable(value=w_box_mat), box_diff_perp)

    # Dimensionless (z/c) Kreisselmeier-Steinhauser extrema so thin tips are never distorted
    rho_dim = 1000.0
    ks_offset = float(np.log(num_box_samples) / rho_dim)
    chord_exp = csdl.expand(chord_c, (num_box_samples, num_beam_nodes), 'j->kj')
    u_u = z_perp_u / chord_exp
    u_l = z_perp_l / chord_exp
    node_u_min = -(csdl.maximum(-u_u, axes=(0,), rho=rho_dim) - ks_offset)
    node_l_max = csdl.maximum(u_l, axes=(0,), rho=rho_dim) - ks_offset
    node_inscribed = (node_u_min - node_l_max) * chord_c

    local_mean_h = 0.5 * (node_heights[:-1] + node_heights[1:])
    local_inscr_h = 0.5 * (node_inscribed[:-1] + node_inscribed[1:])

    h_simpson = box_height_factor * local_mean_h
    h_inscr_raw = 0.85 * local_inscr_h
    h_inscr = _smooth_positive(h_inscr_raw, eps=0.005 * scale_factor, beta=200.0)

    smooth_eps = 0.005 * scale_factor
    box_height = 0.5 * (h_simpson + h_inscr - csdl.sqrt((h_simpson - h_inscr) ** 2 + smooth_eps ** 2))
    return box_height, node_heights


class BredtCSBox(aframe.CSBox):
    """Thin-walled single-cell rectangular wingbox with Bredt-Batho torsion."""

    def __init__(
        self,
        ttop: csdl.Variable,
        tbot: csdl.Variable,
        tweb: csdl.Variable,
        height: csdl.Variable,
        width: csdl.Variable,
        include_buckling: bool = False,
        allowable_stress: float = 184.0e6,
        E: float = 69.0e9,
        nu: float = 0.33,
        rib_pitch: float = 0.75,
        stiffener_pitch: float = 0.25,
        cos_psi_fs: csdl.Variable | None = None,
        cos_psi_rs: csdl.Variable | None = None,
        kappa_fs: csdl.Variable | None = None,
        kappa_rs: csdl.Variable | None = None,
    ):
        self.include_buckling = include_buckling
        self.allowable_stress = allowable_stress
        self.E = E
        self.nu = nu
        self.rib_pitch = rib_pitch
        self.stiffener_pitch = stiffener_pitch
        self.cos_psi_fs = cos_psi_fs
        self.cos_psi_rs = cos_psi_rs
        self.kappa_fs = kappa_fs
        self.kappa_rs = kappa_rs
        super().__init__(ttop=ttop, tbot=tbot, tweb=tweb, height=height, width=width)

    def _closed_cell_geometry(self) -> tuple[csdl.Variable, ...]:
        """Compute smooth enclosed median width, height, area, and wall thicknesses."""
        t_top_s = _smooth_positive(self.ttop, eps=1e-5, beta=1e4)
        t_bot_s = _smooth_positive(self.tbot, eps=1e-5, beta=1e4)
        t_web_s = _smooth_positive(self.tweb, eps=1e-5, beta=1e4)
        t_cap_s = 0.5 * (t_top_s + t_bot_s)

        w_m = _smooth_positive(self.width - self.tweb, eps=1e-4, beta=2000.0)
        h_m = _smooth_positive(self.height - t_cap_s, eps=1e-4, beta=2000.0)
        a_m = w_m * h_m
        return w_m, h_m, a_m, t_top_s, t_bot_s, t_web_s

    def _ix(self) -> csdl.Variable:
        """Closed-cell Bredt-Batho St. Venant torsion constant J."""
        w_m, h_m, a_m, t_top_s, t_bot_s, t_web_s = self._closed_cell_geometry()
        line_integral = (w_m / t_top_s) + (w_m / t_bot_s) + (2.0 * h_m / t_web_s)
        return (4.0 * a_m * a_m) / line_integral

    def stress(self, element_loads: csdl.Variable) -> csdl.Variable:
        """Evaluate von Mises stress at 6 closed-cell stations (num_elements, 6).

        Station layout:
            0: top-front corner    (z=-w/2, y=+h/2)
            1: top-rear corner     (z=+w/2, y=+h/2)
            2: bottom-rear corner  (z=+w/2, y=-h/2)
            3: bottom-front corner (z=-w/2, y=-h/2)
            4: front-web midheight (z=-w/2, y=0)  -- tau_tor + tau_shear
            5: rear-web midheight  (z=+w/2, y=0)  -- -tau_tor + tau_shear
        """
        F_x = 0.5 * (element_loads[:, 0] - element_loads[:, 6])
        F_z = 0.5 * (element_loads[:, 2] - element_loads[:, 8])
        M_x = 0.5 * (element_loads[:, 3] - element_loads[:, 9])
        M_y = 0.5 * (element_loads[:, 4] - element_loads[:, 10])
        M_z = 0.5 * (element_loads[:, 5] - element_loads[:, 11])

        axial_stress = F_x / self.area
        _, h_m, a_m, t_top_s, t_bot_s, t_web_s = self._closed_cell_geometry()

        q_torsion = M_x / (2.0 * a_m)
        tau_tor_top = q_torsion / t_top_s
        tau_tor_bot = q_torsion / t_bot_s
        tau_tor_web = q_torsion / t_web_s

        t_cap = 0.5 * (self.ttop + self.tbot)
        first_moment_q = (
            self.width * t_cap * (0.5 * self.height)
            + 2.0 * (0.5 * self.height) * self.tweb * (0.25 * self.height)
        )
        tau_shear_web = F_z * first_moment_q / (self.iy * 2.0 * self.tweb + 1e-8)

        half_w = 0.5 * self.width
        half_h = 0.5 * self.height
        zero_y = csdl.Variable(value=np.zeros(self.width.shape))

        cos_fs_sq = (self.cos_psi_fs ** 2) if self.cos_psi_fs is not None else None
        cos_rs_sq = (self.cos_psi_rs ** 2) if self.cos_psi_rs is not None else None

        p_cap = csdl.sqrt(M_y * M_y + 1.0) / h_m
        sigma_kick_fs = (0.5 * p_cap * self.kappa_fs / t_cap) if self.kappa_fs is not None else None
        sigma_kick_rs = (0.5 * p_cap * self.kappa_rs / t_cap) if self.kappa_rs is not None else None

        tau_shear_front = (tau_shear_web / self.cos_psi_fs) if self.cos_psi_fs is not None else tau_shear_web
        tau_shear_rear = (tau_shear_web / self.cos_psi_rs) if self.cos_psi_rs is not None else tau_shear_web

        recovery_points = [
            (-half_w, half_h, tau_tor_top, cos_fs_sq, sigma_kick_fs, True),                   # 0: top-front
            (half_w, half_h, tau_tor_top, cos_rs_sq, sigma_kick_rs, True),                    # 1: top-rear
            (half_w, -half_h, tau_tor_bot, cos_rs_sq, sigma_kick_rs, True),                   # 2: bot-rear
            (-half_w, -half_h, tau_tor_bot, cos_fs_sq, sigma_kick_fs, True),                  # 3: bot-front
            (-half_w, zero_y, tau_tor_web + tau_shear_front, cos_fs_sq, None, False),         # 4: front web mid
            (half_w, zero_y, -tau_tor_web + tau_shear_rear, cos_rs_sq, None, False),          # 5: rear web mid
        ]

        stresses = []
        for z_pt, y_pt, tau_pt, cos_sq, sig_kick, is_corner in recovery_points:
            sigma_pt = axial_stress + (M_y * y_pt / self.iy) + (M_z * z_pt / self.iz)
            if is_corner and cos_sq is not None:
                sigma_pt = sigma_pt / cos_sq
            if sig_kick is not None:
                abs_sig = csdl.sqrt(sigma_pt * sigma_pt + 1e-8)
                vm_sq = sigma_pt * sigma_pt + abs_sig * sig_kick + sig_kick * sig_kick + 3.0 * tau_pt * tau_pt + 1e-8
            else:
                vm_sq = sigma_pt * sigma_pt + 3.0 * tau_pt * tau_pt + 1e-8
            stresses.append(csdl.reshape(csdl.sqrt(vm_sq), (-1, 1)))

        if self.include_buckling:
            buck_eq = self.buckling_equivalent_stresses(
                element_loads=element_loads,
                allowable_stress=self.allowable_stress,
                E=self.E,
                nu=self.nu,
                rib_pitch=self.rib_pitch,
                stiffener_pitch=self.stiffener_pitch,
            )
            stresses.append(buck_eq)

        return csdl.concatenate(stresses, axis=1)

    def buckling_equivalent_stresses(
        self,
        element_loads: csdl.Variable,
        allowable_stress: float,
        E: float = 69.0e9,
        nu: float = 0.33,
        rib_pitch: float = 0.75,
        stiffener_pitch: float = 0.25,
    ) -> csdl.Variable:
        """Compute equivalent stresses for flange compression and web shear buckling.

        Returns shape ``(num_elements, 2)`` holding:
        - col 0: ``allowable_stress * (sigma_comp_max / sigma_cr_flange)``
        - col 1: ``allowable_stress * (tau_web_max / tau_cr_web)``

        Evaluating against ``<= allowable_stress`` enforces plate/web buckling stability
        without introducing extra optimizer constraints.
        """
        F_x = 0.5 * (element_loads[:, 0] - element_loads[:, 6])
        F_z = 0.5 * (element_loads[:, 2] - element_loads[:, 8])
        M_x = 0.5 * (element_loads[:, 3] - element_loads[:, 9])
        M_y = 0.5 * (element_loads[:, 4] - element_loads[:, 10])
        M_z = 0.5 * (element_loads[:, 5] - element_loads[:, 11])

        w_m, h_m, a_m, t_top_s, t_bot_s, t_web_s = self._closed_cell_geometry()
        t_cap_s = 0.5 * (t_top_s + t_bot_s)

        axial_stress = F_x / self.area
        half_w = 0.5 * self.width
        half_h = 0.5 * self.height
        corner_coords = [
            (-half_w, half_h, self.cos_psi_fs ** 2 if self.cos_psi_fs is not None else None),
            (half_w, half_h, self.cos_psi_rs ** 2 if self.cos_psi_rs is not None else None),
            (half_w, -half_h, self.cos_psi_rs ** 2 if self.cos_psi_rs is not None else None),
            (-half_w, -half_h, self.cos_psi_fs ** 2 if self.cos_psi_fs is not None else None),
        ]
        comp_cols = [csdl.Variable(value=np.zeros(self.width.shape)).reshape((-1, 1))]
        for z_pt, y_pt, cos_sq in corner_coords:
            sigma_pt = axial_stress + (M_y * y_pt / self.iy) + (M_z * z_pt / self.iz)
            if cos_sq is not None:
                sigma_pt = sigma_pt / cos_sq
            comp_cols.append(csdl.reshape(-sigma_pt, (-1, 1)))
        sigma_comp_max = csdl.maximum(csdl.concatenate(comp_cols, axis=1), axes=(1,), rho=1e-4)

        # Effective compression panel width capped at box width (stiffener bay pitch)
        beta_dim = 200.0
        b_eff = 0.5 * (w_m + stiffener_pitch - csdl.sqrt((w_m - stiffener_pitch) ** 2 + (1e-3) ** 2))
        b_eff = _smooth_positive(b_eff, eps=1e-3, beta=beta_dim)
        plate_factor = (np.pi ** 2 * E) / (12.0 * (1.0 - nu ** 2))
        sigma_cr_flange = 4.0 * plate_factor * ((t_cap_s / b_eff) ** 2)
        sigma_eq_flange = allowable_stress * (sigma_comp_max / (sigma_cr_flange + 1.0))

        # Web shear buckling across simply-supported rib bay (h_m x rib_pitch)
        q_torsion = M_x / (2.0 * a_m)
        tau_tor_web = q_torsion / t_web_s
        first_moment_q = (
            self.width * t_cap_s * (0.5 * self.height)
            + 2.0 * (0.5 * self.height) * self.tweb * (0.25 * self.height)
        )
        tau_shear_web = F_z * first_moment_q / (self.iy * 2.0 * t_web_s + 1e-8)
        tau_shear_front = (tau_shear_web / self.cos_psi_fs) if self.cos_psi_fs is not None else tau_shear_web
        tau_shear_rear = (tau_shear_web / self.cos_psi_rs) if self.cos_psi_rs is not None else tau_shear_web
        tau_front = csdl.sqrt((tau_tor_web + tau_shear_front) ** 2 + 1e-4)
        tau_rear = csdl.sqrt((-tau_tor_web + tau_shear_rear) ** 2 + 1e-4)
        tau_web_max = csdl.maximum(
            csdl.concatenate([csdl.reshape(tau_front, (-1, 1)), csdl.reshape(tau_rear, (-1, 1))], axis=1),
            axes=(1,),
            rho=1e-4,
        )

        d_diff = csdl.sqrt((h_m - rib_pitch) ** 2 + (1e-3) ** 2)
        d_min = _smooth_positive(0.5 * (h_m + rib_pitch - d_diff), eps=1e-3, beta=beta_dim)
        d_max = _smooth_positive(0.5 * (h_m + rib_pitch + d_diff), eps=1e-3, beta=beta_dim)
        ks_web = 5.34 + 4.0 * ((d_min / d_max) ** 2)
        tau_cr_web = ks_web * plate_factor * ((t_web_s / d_min) ** 2)
        sigma_eq_web = allowable_stress * (tau_web_max / (tau_cr_web + 1.0))

        return csdl.concatenate(
            [csdl.reshape(sigma_eq_flange, (-1, 1)), csdl.reshape(sigma_eq_web, (-1, 1))],
            axis=1,
        )

    def compute_kick_rib_mass(
        self,
        element_loads: csdl.Variable,
        ds_beam: csdl.Variable,
        density: float = 2700.0,
    ) -> csdl.Variable:
        """Full-wing Maxwell minimum rib mass resisting front/rear spar kick loads."""
        if self.kappa_fs is None and self.kappa_rs is None:
            return csdl.Variable(value=0.0)
        M_y = 0.5 * (element_loads[:, 4] - element_loads[:, 10])
        w_m, h_m, _, _, _, _ = self._closed_cell_geometry()
        p_cap = csdl.sqrt(M_y * M_y + 1.0) / h_m
        kappa_sum = (self.kappa_fs if self.kappa_fs is not None else 0.0) + (
            self.kappa_rs if self.kappa_rs is not None else 0.0
        )
        q_kick_total = 0.5 * p_cap * kappa_sum
        return 2.0 * (density / self.allowable_stress) * csdl.sum(w_m * ds_beam * q_kick_total)
