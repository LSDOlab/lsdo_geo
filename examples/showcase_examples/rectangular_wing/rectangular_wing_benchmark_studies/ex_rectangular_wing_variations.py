"""
Unified Model Builder for Rectangular Wing Benchmark Variations
==============================================================
Supports all 5 benchmark problem variations across all 4 geometric parameterization
formulations ('ar_area'/'mdf', 'chord_span', 'sand', 'direct_manipulation'):

1. 'aerodynamic_rectangular_wing_optimization':
   - Rectangular wing aero shape optimization with an inner implicit
     BracketedSearch solver that trims pitch such that CL == 0.5 for all 4
     formulations. Pitch is not an optimizer DV.
   - Expected optimum: AR hits upper bound (15.0).

2. 'aerostructural_planform_optimization':
   - Same as 'aerodynamic_rectangular_wing_optimization' (implicit CL == 0.5
     pitch trim), plus the aframe structural beam solver with constant spar
     thickness, tip deflection constraint, and spanwise chord/taper profile
     DVs across 5 right half-span stations (9 cubic FFD sections) with
     constant t/c = 0.12.
   - Direct Manipulation uses 1 wing-tip y pilot point + 5 station
     trailing-edge x pilot points (6 pilot DVs total).
   - Expected optimum: chord/taper profile decreases monotonically towards
     the tip and AR reaches an interior optimum (< 15.0).

3. 'aerostructural_planform_and_airfoil_shape_optimization':
   - Same as 'aerostructural_planform_optimization', augmented with 4 camber
     and 5 thickness shape DVs per station, 35x40 panel mesh, viscous integral
     boundary layer drag (bwb_viscous_ibl), and Stratford turbulent separation
     constraints.
   - Expected optimum: realistic, attached, cambered/thickness-shaped airfoils.
"""

from __future__ import annotations
from dataclasses import dataclass
import os
import sys
from typing import Any, Dict, Union
import numpy as np
import numpy.typing as npt
import csdl_alpha as csdl
import lsdo_function_spaces as lfs
import lsdo_geo as lg
from lsdo_geo import (
    Geometry,
    construct_ffd_block_around_entities,
    SectionalParameterization,
    SectionalParameters,
    ParameterizationSolver,
    GeometricVariables,
    import_geometry,
)
import VortexAD
import aframe
import meshio

script_dir = os.path.dirname(os.path.abspath(__file__))
rectangular_wing_dir = os.path.dirname(script_dir)
for _p in (script_dir, rectangular_wing_dir):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from physics_models.ar_area_bspline import BsplineTargetRegularization
from physics_models.wave_drag import compute_strip_sweep
from optimization_analyses.bwb_viscous_ibl import (
    build_ibl_mesh_topology,
    evaluate_bwb_viscous_ibl,
)
from optimization_analyses.stratford_separation import (
    build_stratford_topology,
    evaluate_stratford_separation,
)


VALID_VARIATIONS = (
    'aerodynamic_rectangular_wing_optimization',
    'aerostructural_planform_optimization',
    'aerostructural_planform_and_airfoil_shape_optimization',
)

VALID_FORMULATIONS = (
    'ar_area',
    'mdf',
    'chord_span',
    'sand',
    'direct_manipulation',
)

PITCH_TRIM_TOLERANCE = 1.e-8

CAMBER_THICKNESS_NUM_CAMBER_ROWS = 4
CAMBER_THICKNESS_NUM_THICKNESS_ROWS = 5
CAMBER_THICKNESS_NUM_FFD_CHORDWISE = CAMBER_THICKNESS_NUM_CAMBER_ROWS + 2
CAMBER_THICKNESS_MESH_SPAN_STATIONS = 35
CAMBER_THICKNESS_MESH_CHORD_PANELS = 40
CAMBER_THICKNESS_MESH_FILE = (
    f'rectangular_wing_naca0012_{CAMBER_THICKNESS_MESH_SPAN_STATIONS}sect_'
    f'{CAMBER_THICKNESS_MESH_CHORD_PANELS}chord.msh'
)


@dataclass
class DVInfo:
    variable: csdl.Variable
    lower: Union[float, npt.NDArray[np.float64]]
    upper: Union[float, npt.NDArray[np.float64]]
    scaler: float = 1.0


class _GroupedAeroGeomJaxSimulator(csdl.experimental.JaxSimulator):
    """Differentiate VortexAD-coupled and pure-geometry constraints in separate concatenated passes."""

    def __init__(self, *args, aero_seed_vars=None, **kwargs):
        super().__init__(*args, **kwargs)
        self._aero_seed_vars = aero_seed_vars or []

    def build_objective_constraint_derivatives(self, derivative_kwargs):
        if self.initialized_totals:
            return
        self.initialized_totals = True

        import rustworkx as rx

        dvs = list(self.recorder.design_variables.keys())
        objs = list(self.recorder.objectives.keys())
        cons = list(self.recorder.constraints.keys())
        num_dvs = sum(v.size for v in dvs)

        root_g = self.recorder.get_root_graph()
        aero_desc = set()
        for sv in self._aero_seed_vars:
            if sv in root_g.node_table:
                idx = root_g.node_table[sv]
                aero_desc.add(idx)
                aero_desc.update(rx.descendants(root_g.rxgraph, idx))

        aero_cons = [c for c in cons if c in root_g.node_table and root_g.node_table[c] in aero_desc]
        geom_cons = [c for c in cons if c not in aero_cons]

        if len(geom_cons) == 0 or len(aero_cons) == 0:
            self.initialized_totals = False
            return super().build_objective_constraint_derivatives(derivative_kwargs)

        aero_ofs = objs + aero_cons
        jac_aero = csdl.derivative(aero_ofs, dvs, as_block=True, concatenate_ofs=True)
        jac_geom = csdl.derivative(geom_cons, dvs, as_block=True, concatenate_ofs=True)

        row_slices = {}
        off = 0
        for v in aero_ofs:
            row_slices[v] = (jac_aero, off, off + v.size)
            off += v.size
        off_g = 0
        for v in geom_cons:
            row_slices[v] = (jac_geom, off_g, off_g + v.size)
            off_g += v.size

        if len(objs) > 0:
            _, s0, e0 = row_slices[objs[0]]
            self.objective_gradient = jac_aero[s0:e0, :].reshape((1, num_dvs))
        else:
            self.objective_gradient = None

        if len(cons) > 0:
            con_blocks = []
            for c in cons:
                jac_src, sc, ec = row_slices[c]
                con_blocks.append(jac_src[sc:ec, :])
            self.constraint_jacobian = csdl.concatenate(con_blocks, axis=0)
        else:
            self.constraint_jacobian = None


_ASSET_CACHE: Dict[tuple, Dict[str, Any]] = {}


def _get_geometry_dir() -> str:
    repo_root = os.path.abspath(os.path.join(script_dir, '..', '..', '..', '..'))
    d1 = os.path.join(repo_root, 'examples', 'example_geometries', 'rectangular_wing') + os.sep
    if os.path.exists(d1):
        return d1
    return os.path.join(repo_root, 'examples', 'example_geometries') + os.sep


def _load_base_assets(
    num_chord_stations: int,
    num_ffd_sections: int,
    num_ffd_chordwise: int,
    ffd_degree_spanwise: int,
    ffd_degree_chordwise: int,
    num_spanwise_cp_target: int,
    mesh_file: str,
    with_beam: bool,
    with_ibl: bool,
) -> Dict[str, Any]:
    cache_key = (
        num_chord_stations,
        num_ffd_sections,
        num_ffd_chordwise,
        ffd_degree_spanwise,
        ffd_degree_chordwise,
        num_spanwise_cp_target,
        mesh_file,
        with_beam,
        with_ibl,
    )
    if cache_key in _ASSET_CACHE:
        return _ASSET_CACHE[cache_key]

    rec = csdl.Recorder(inline=True)
    rec.start()

    geom_dir = _get_geometry_dir()
    geometry = import_geometry(geom_dir + 'rectangular_wing_naca0012_10ar.stp', parallelize=False)

    for idx in list(geometry.functions.keys()):
        function = geometry.functions[idx]
        coeffs = function.coefficients.value if hasattr(function.coefficients, 'value') else function.coefficients

        axis0_y_range = np.ptp([coeffs[i, :, 1].mean() for i in range(coeffs.shape[0])])
        axis1_y_range = np.ptp([coeffs[:, j, 1].mean() for j in range(coeffs.shape[1])])
        if max(axis0_y_range, axis1_y_range) < 1.0:
            continue

        spanwise_axis = 0 if axis0_y_range >= axis1_y_range else 1
        orig_degree = function.space.degree

        if spanwise_axis == 0:
            n_chord = coeffs.shape[1]
            new_coeffs = np.zeros((num_spanwise_cp_target, n_chord, 3))
            for j in range(n_chord):
                for k in range(3):
                    new_coeffs[:, j, k] = np.linspace(coeffs[0, j, k], coeffs[-1, j, k], num_spanwise_cp_target)
            new_shape = (num_spanwise_cp_target, n_chord)
            new_degree = (min(3 if num_chord_stations >= 8 else 2, num_spanwise_cp_target - 1), orig_degree[1])
        else:
            n_chord = coeffs.shape[0]
            new_coeffs = np.zeros((n_chord, num_spanwise_cp_target, 3))
            for j in range(n_chord):
                for k in range(3):
                    new_coeffs[j, :, k] = np.linspace(coeffs[j, 0, k], coeffs[j, -1, k], num_spanwise_cp_target)
            new_shape = (n_chord, num_spanwise_cp_target)
            new_degree = (orig_degree[0], min(3 if num_chord_stations >= 8 else 2, num_spanwise_cp_target - 1))

        new_space = lfs.BSplineSpace(
            num_parametric_dimensions=2,
            degree=new_degree,
            coefficients_shape=new_shape,
        )
        geometry.functions[idx] = lfs.Function(space=new_space, coefficients=new_coeffs)
        if hasattr(geometry, 'space') and geometry.space is not None and hasattr(geometry.space, 'spaces'):
            geometry.space.spaces[idx] = new_space

    geometry = Geometry(
        functions=geometry.functions,
        function_names=geometry.function_names,
        name=geometry.name,
        space=geometry.space,
    )
    base_geometry_coefficients = {
        idx: (func.coefficients.value.copy() if hasattr(func.coefficients, 'value') else np.array(func.coefficients).copy())
        for idx, func in geometry.functions.items()
    }

    # Key projections
    leading_edge_left = geometry.project(np.array([0.0, -5.0, 0.0]))
    leading_edge_right = geometry.project(np.array([0.0, 5.0, 0.0]))
    trailing_edge_center = geometry.project(np.array([1.0, 0.0, 0.0]))
    quarter_chord_center = geometry.project(np.array([0.25, 0.0, 0.0]))

    # Station y-coordinates: match cubic FFD collocation stations when num_chord_stations > 1
    if num_chord_stations > 1 and ffd_degree_spanwise >= 3:
        ref_ffd = construct_ffd_block_around_entities(
            entities=geometry,
            num_coefficients=(num_ffd_chordwise, num_ffd_sections, 2),
            degree=(ffd_degree_chordwise, ffd_degree_spanwise, 1),
        )
        v_stations = 0.5 + 0.5 * np.linspace(0.0, 1.0, num_chord_stations)
        station_eval_pts = np.column_stack([
            np.zeros(num_chord_stations),
            v_stations,
            np.full(num_chord_stations, 0.5),
        ])
        station_phys_pts = ref_ffd.evaluate(station_eval_pts, non_csdl=True)
        chord_station_y = np.clip(np.asarray(station_phys_pts)[:, 1], 0.0, 5.0)
        chord_station_y[0] = 0.0
        chord_station_y[-1] = 5.0
        eta_stations = chord_station_y / 5.0
    elif num_chord_stations > 1:
        chord_station_y = np.linspace(0.0, 5.0, num_chord_stations)
        eta_stations = chord_station_y / 5.0
    else:
        chord_station_y = np.array([0.0])
        eta_stations = np.array([0.0])

    chord_le_projections = [geometry.project(np.array([0.0, y_val, 0.0])) for y_val in chord_station_y]
    chord_te_projections = [geometry.project(np.array([1.0, y_val, 0.0])) for y_val in chord_station_y]

    # Dense spanwise LE/TE projections for exact trapezoidal planform area
    nx_area = 5
    ny_area = 101
    x_grid = np.linspace(0.0, 1.0, nx_area)
    y_grid = np.linspace(-5.0, 5.0, ny_area)
    X_mesh, Y_mesh = np.meshgrid(x_grid, y_grid, indexing='ij')
    upper_seed_pts = np.column_stack([X_mesh.ravel(), Y_mesh.ravel(), np.full(X_mesh.size, 0.05)])
    lower_seed_pts = np.column_stack([X_mesh.ravel(), Y_mesh.ravel(), np.full(X_mesh.size, -0.05)])
    projected_upper_skin = geometry.project(upper_seed_pts, force_reprojection=False, direction=np.array([0, 0, -1]), plot=False)
    projected_lower_skin = geometry.project(lower_seed_pts, force_reprojection=False, direction=np.array([0, 0, 1]), plot=False)

    # Panel mesh & VortexAD adjacency
    mesh = meshio.read(geom_dir + mesh_file)
    points_orig = mesh.points
    cells_dict = mesh.cells_dict
    cell_adjacency_data = VortexAD.find_cell_adjacency(points=points_orig, cells=cells_dict)
    points_orig, cells_dict, cell_adjacency, edges2cells, points2cells = cell_adjacency_data[:5]
    TE_properties = VortexAD.TE_detection(
        points=points_orig,
        cells=cells_dict,
        edges2cells=edges2cells,
        points2cells=points2cells,
        threshold_theta=125.0,
    )

    projected_panel_mesh = geometry.project(
        points_orig,
        grid_search_density_parameter=1,
        newton_tolerance=1.e-10,
        grid_search_density_cutoff=30,
        projection_tolerance=1.e-3,
        force_reprojection=False,
        plot=False,
    )
    if len(projected_panel_mesh) != len(points_orig):
        projected_panel_mesh = geometry.project(
            points_orig,
            grid_search_density_parameter=1,
            newton_tolerance=1.e-10,
            grid_search_density_cutoff=30,
            projection_tolerance=1.e-3,
            force_reprojection=True,
            plot=False,
        )

    combined_cells = []
    for cell_type in cells_dict.keys():
        combined_cells += cells_dict[cell_type].tolist()
    panel_centers = np.zeros((len(combined_cells), 3))
    for i, cell in enumerate(combined_cells):
        panel_centers[i] = np.mean(points_orig[cell], axis=0)

    projected_panel_centers = geometry.project(
        panel_centers,
        grid_search_density_parameter=1,
        newton_tolerance=1.e-10,
        grid_search_density_cutoff=30,
        projection_tolerance=1.e-1,
        force_reprojection=False,
        plot=False,
    )
    if len(projected_panel_centers) != len(panel_centers):
        projected_panel_centers = geometry.project(
            panel_centers,
            grid_search_density_parameter=1,
            newton_tolerance=1.e-10,
            grid_search_density_cutoff=30,
            projection_tolerance=1.e-1,
            force_reprojection=True,
            plot=False,
        )

    right_panel_indices = np.where(panel_centers[:, 1] > 0.0)[0]

    assets: Dict[str, Any] = {
        'geometry': geometry,
        'base_geometry_coefficients': base_geometry_coefficients,
        'leading_edge_left': leading_edge_left,
        'leading_edge_right': leading_edge_right,
        'trailing_edge_center': trailing_edge_center,
        'quarter_chord_center': quarter_chord_center,
        'eta_stations': eta_stations,
        'chord_station_y': chord_station_y,
        'chord_le_projections': chord_le_projections,
        'chord_te_projections': chord_te_projections,
        'nx_area': nx_area,
        'ny_area': ny_area,
        'projected_upper_skin': projected_upper_skin,
        'projected_lower_skin': projected_lower_skin,
        'points_orig': points_orig,
        'cells_dict': cells_dict,
        'cell_adjacency_data': cell_adjacency_data,
        'TE_properties': TE_properties,
        'projected_panel_mesh': projected_panel_mesh,
        'panel_centers': panel_centers,
        'projected_panel_centers': projected_panel_centers,
        'right_panel_indices': right_panel_indices,
    }

    if with_beam:
        # Full-span 29-node beam mesh
        num_beam_nodes = 29
        y_beam_span = np.linspace(-4.99, 4.99, num_beam_nodes)
        le_beam_phys = np.column_stack([np.zeros(num_beam_nodes), y_beam_span, np.zeros(num_beam_nodes)])
        te_beam_phys = np.column_stack([np.ones(num_beam_nodes), y_beam_span, np.zeros(num_beam_nodes)])
        num_height_chord_pts = 11
        x_h_beam = np.linspace(0.05, 0.95, num_height_chord_pts)
        Xh_beam, Yh_beam = np.meshgrid(x_h_beam, y_beam_span, indexing='ij')
        upper_beam_seed = np.column_stack([Xh_beam.ravel(), Yh_beam.ravel(), np.full(Xh_beam.size, 0.05)])
        lower_beam_seed = np.column_stack([Xh_beam.ravel(), Yh_beam.ravel(), np.full(Xh_beam.size, -0.05)])

        projected_le_beam = geometry.project(le_beam_phys, plot=False)
        projected_te_beam = geometry.project(te_beam_phys, plot=False)
        projected_upper_beam = geometry.project(upper_beam_seed, direction=np.array([0, 0, -1]), plot=False)
        projected_lower_beam = geometry.project(lower_beam_seed, direction=np.array([0, 0, 1]), plot=False)

        # Spanwise mapping matrix from all panels to full-span beam nodes
        num_panels = len(panel_centers)
        W_matrix = np.zeros((num_beam_nodes, num_panels))
        Y_panels = panel_centers[:, 1]
        for i in range(num_panels):
            yp = Y_panels[i]
            if yp <= y_beam_span[0]:
                W_matrix[0, i] = 1.0
            elif yp >= y_beam_span[-1]:
                W_matrix[-1, i] = 1.0
            else:
                k = np.searchsorted(y_beam_span, yp) - 1
                dy = y_beam_span[k + 1] - y_beam_span[k]
                W_matrix[k, i] = (y_beam_span[k + 1] - yp) / dy
                W_matrix[k + 1, i] = (yp - y_beam_span[k]) / dy

        assets.update({
            'num_beam_nodes': num_beam_nodes,
            'num_height_chord_pts': num_height_chord_pts,
            'projected_le_beam': projected_le_beam,
            'projected_te_beam': projected_te_beam,
            'projected_upper_beam': projected_upper_beam,
            'projected_lower_beam': projected_lower_beam,
            'W_matrix': W_matrix,
        })

    if with_ibl:
        num_drag_strips = 100
        num_drag_nodes = num_drag_strips + 1
        b_tip_ref = 4.99
        eta_drag = np.sin(0.5 * np.pi * np.linspace(0.0, 1.0, num_drag_nodes))
        y_drag_span = eta_drag * b_tip_ref
        y_drag_centers_init = 0.5 * (y_drag_span[:-1] + y_drag_span[1:])

        le_drag_phys = np.column_stack([np.zeros(num_drag_nodes), y_drag_span, np.zeros(num_drag_nodes)])
        te_drag_phys = np.column_stack([np.ones(num_drag_nodes), y_drag_span, np.zeros(num_drag_nodes)])
        projected_le_drag_mesh = geometry.project(le_drag_phys, plot=False)
        projected_te_drag_mesh = geometry.project(te_drag_phys, plot=False)

        ibl_topology = build_ibl_mesh_topology(
            points=points_orig,
            cells_dict=cells_dict,
            scale_factor=1.0,
            num_drag_strips=num_drag_strips,
            y_drag_centers=y_drag_centers_init,
            exclude_tip_junction=True,
        )
        stratford_topology = build_stratford_topology(
            points=points_orig,
            cells_dict=cells_dict,
            num_ffd_stations=num_chord_stations,
            scale_factor=1.0,
            b_tip_ref=b_tip_ref,
            aggregate_chordwise=True,
            num_drag_strips=num_drag_strips,
            y_drag_centers=y_drag_centers_init,
        )
        # Static mapping from the 100 drag strips to IBL and Stratford mesh stations
        def _build_drag_to_stations(station_y_arr: np.ndarray) -> np.ndarray:
            mat = np.zeros((len(station_y_arr), num_drag_strips))
            for i_st, y_st in enumerate(station_y_arr):
                if y_st <= y_drag_centers_init[0]:
                    mat[i_st, 0] = 1.0
                elif y_st >= y_drag_centers_init[-1]:
                    mat[i_st, -1] = 1.0
                else:
                    k_st = int(np.searchsorted(y_drag_centers_init, y_st) - 1)
                    t_st = (y_st - y_drag_centers_init[k_st]) / (y_drag_centers_init[k_st + 1] - y_drag_centers_init[k_st])
                    mat[i_st, k_st] = 1.0 - t_st
                    mat[i_st, k_st + 1] = t_st
            return mat

        M_drag_to_stations_ibl = _build_drag_to_stations(ibl_topology['station_span_y'])
        M_drag_to_stations_stratford = _build_drag_to_stations(stratford_topology['ibl_topology']['station_span_y'])

        assets.update({
            'projected_le_drag_mesh': projected_le_drag_mesh,
            'projected_te_drag_mesh': projected_te_drag_mesh,
            'ibl_topology': ibl_topology,
            'stratford_topology': stratford_topology,
            'M_drag_to_stations_ibl': M_drag_to_stations_ibl,
            'M_drag_to_stations_stratford': M_drag_to_stations_stratford,
        })

    _ASSET_CACHE[cache_key] = assets
    return assets


def _build_symmetric_bspline_params(vec_right: csdl.Variable, num_stations: int) -> csdl.Variable:
    """Builds symmetric full-span control point vector of length (2*num_stations - 1)."""
    if num_stations == 1:
        return csdl.expand(vec_right[0], (2,))
    parts = [vec_right[i] for i in range(num_stations - 1, 0, -1)] + [vec_right[i] for i in range(num_stations)]
    return csdl.concatenate(parts)


def build_variation_model(
    variation: str = 'aerodynamic_rectangular_wing_optimization',
    formulation: str = 'ar_area',
    obj_scaler: float = 1.e3,
    cl_scaler: float = 1.e1,
    area_scaler: float = 1.e-1,
    ar_scaler: float = 1.e-1,
    disp_scaler: float = 50.0,
    spar_thickness: float = 0.003,
    max_tip_disp: float = 0.020,
    cruise_speed_val: float = 20.0,
    velocity_pitch_rotation: bool = True,
):
    """
    Builds and compiles a JaxSimulator for any (variation, formulation) pair.

    Returns
    -------
    tuple
        (jax_sim, design_variables, outputs_dict, geometry, ffd_block)
    """
    if variation not in VALID_VARIATIONS:
        raise ValueError(f"Unknown variation '{variation}'. Choose from {VALID_VARIATIONS}.")
    if formulation not in VALID_FORMULATIONS:
        raise ValueError(f"Unknown formulation '{formulation}'. Choose from {VALID_FORMULATIONS}.")

    # Configure variation-specific discretization and physics toggles
    include_pitch_dv = False
    include_cl_constraint = False
    use_implicit_pitch = True
    with_beam = (variation in (
        'aerostructural_planform_optimization',
        'aerostructural_planform_and_airfoil_shape_optimization',
    ))
    with_chord_profile = (variation in (
        'aerostructural_planform_optimization',
        'aerostructural_planform_and_airfoil_shape_optimization',
    ))
    with_camber_thickness = (variation == 'aerostructural_planform_and_airfoil_shape_optimization')
    with_ibl = (variation == 'aerostructural_planform_and_airfoil_shape_optimization')

    if variation == 'aerodynamic_rectangular_wing_optimization':
        num_chord_stations = 1
        num_ffd_sections = 2
        num_ffd_chordwise = 2
        ffd_degree_spanwise = 1
        ffd_degree_chordwise = 1
        num_spanwise_cp_target = 15
        mesh_file = 'rectangular_wing_naca0012_10ar.msh'
        speed_val = 1.0
    elif variation == 'aerostructural_planform_optimization':
        num_chord_stations = 5
        num_ffd_sections = 9
        num_ffd_chordwise = 2
        ffd_degree_spanwise = 3
        ffd_degree_chordwise = 1
        num_spanwise_cp_target = 15
        mesh_file = 'rectangular_wing_naca0012_10ar.msh'
        speed_val = cruise_speed_val
    else:  # 'aerostructural_planform_and_airfoil_shape_optimization'
        num_chord_stations = 5
        num_ffd_sections = 9
        num_ffd_chordwise = CAMBER_THICKNESS_NUM_FFD_CHORDWISE
        ffd_degree_spanwise = 3
        ffd_degree_chordwise = 2
        num_spanwise_cp_target = 15
        mesh_file = CAMBER_THICKNESS_MESH_FILE
        speed_val = cruise_speed_val

    assets = _load_base_assets(
        num_chord_stations=num_chord_stations,
        num_ffd_sections=num_ffd_sections,
        num_ffd_chordwise=num_ffd_chordwise,
        ffd_degree_spanwise=ffd_degree_spanwise,
        ffd_degree_chordwise=ffd_degree_chordwise,
        num_spanwise_cp_target=num_spanwise_cp_target,
        mesh_file=mesh_file,
        with_beam=with_beam,
        with_ibl=with_ibl,
    )

    geometry: Geometry = assets['geometry']
    base_geometry_coefficients = assets['base_geometry_coefficients']
    leading_edge_left = assets['leading_edge_left']
    leading_edge_right = assets['leading_edge_right']
    trailing_edge_center = assets['trailing_edge_center']
    quarter_chord_center = assets['quarter_chord_center']
    eta_stations = assets['eta_stations']
    chord_le_projections = assets['chord_le_projections']
    chord_te_projections = assets['chord_te_projections']

    recorder = csdl.Recorder(inline=True)
    recorder.start()

    # Reset geometry coefficients cleanly for this recorder
    for idx, coeff_val in base_geometry_coefficients.items():
        geometry.functions[idx].coefficients = csdl.Variable(value=coeff_val.copy())

    ffd_block = construct_ffd_block_around_entities(
        entities=geometry,
        num_coefficients=(num_ffd_chordwise, num_ffd_sections, 2),
        degree=(ffd_degree_chordwise, ffd_degree_spanwise, 1),
    )
    _ffd_c0 = ffd_block.coefficients.value
    _x_extent_0 = float(np.mean(np.ptp(_ffd_c0[:, :, :, 0], axis=(0, 2))))
    _z_extent_0 = float(np.mean(_ffd_c0[0, :, 1, 2] - _ffd_c0[0, :, 0, 2]))
    ffd_sectional_parameterization = SectionalParameterization(
        name='ffd_sectional_parameterization',
        parameterized_points=ffd_block.coefficients,
        principal_parametric_dimension=1,
    )

    pitch = csdl.Variable(shape=(1,), value=np.array([5.0 * np.pi / 180.0]))
    design_variables: dict[str, DVInfo] = {}

    # -------------------------------------------------------------------------
    # 1. PLANFORM / PROFILE DESIGN VARIABLES & PARAMETERIZATION STATES
    # -------------------------------------------------------------------------
    if not with_chord_profile:
        # Uniform chord & span (Variations 1, 2, 3)
        if formulation in ('ar_area', 'mdf'):
            aspect_ratio = csdl.Variable(shape=(1,), value=np.array([10.0]))
            planform_area_dv = csdl.Variable(shape=(1,), value=np.array([10.0]))
            design_variables['aspect_ratio'] = DVInfo(variable=aspect_ratio, lower=2.0, upper=15.0, scaler=1.e-1)
            chord_stretch_state = csdl.Variable(value=0.0)
            span_stretch_state = csdl.Variable(value=0.0)
            chord_coeffs = csdl.expand(chord_stretch_state, (num_ffd_sections,))
            wingspan_coeffs = csdl.concatenate([-span_stretch_state, span_stretch_state])

        elif formulation == 'sand':
            aspect_ratio = csdl.Variable(shape=(1,), value=np.array([10.0]))
            chord_stretch_state = csdl.Variable(shape=(1,), value=np.array([0.0]))
            span_stretch_state = csdl.Variable(shape=(1,), value=np.array([0.0]))
            design_variables['aspect_ratio'] = DVInfo(variable=aspect_ratio, lower=2.0, upper=15.0, scaler=1.e-1)
            design_variables['chord_stretch_state'] = DVInfo(variable=chord_stretch_state, lower=-0.85, upper=4.0, scaler=1.0)
            design_variables['span_stretch_state'] = DVInfo(variable=span_stretch_state, lower=-4.5, upper=20.0, scaler=1.e-1)
            chord_coeffs = csdl.expand(chord_stretch_state, (num_ffd_sections,))
            wingspan_coeffs = csdl.concatenate([-span_stretch_state, span_stretch_state])

        elif formulation == 'direct_manipulation':
            wing_tip_y_dv = csdl.Variable(shape=(1,), value=np.array([5.0]))
            root_te_x_dv = csdl.Variable(shape=(1,), value=np.array([1.0]))
            design_variables['wing_tip_y_dv'] = DVInfo(variable=wing_tip_y_dv, lower=0.5, upper=25.0, scaler=1.e-1)
            design_variables['root_te_x_dv'] = DVInfo(variable=root_te_x_dv, lower=0.575, upper=3.0, scaler=1.0)
            chord_stretch_state = csdl.Variable(value=0.0)
            span_stretch_state = csdl.Variable(value=0.0)
            chord_coeffs = csdl.expand(chord_stretch_state, (num_ffd_sections,))
            wingspan_coeffs = csdl.concatenate([-span_stretch_state, span_stretch_state])

        elif formulation == 'chord_span':
            chord_stretch_dv = csdl.Variable(shape=(1,), value=np.array([0.0]))
            span_stretch_dv = csdl.Variable(shape=(1,), value=np.array([0.0]))
            design_variables['chord_stretch_dv'] = DVInfo(variable=chord_stretch_dv, lower=-0.85, upper=4.0, scaler=1.0)
            design_variables['span_stretch_dv'] = DVInfo(variable=span_stretch_dv, lower=-4.5, upper=20.0, scaler=1.e-1)
            chord_coeffs = csdl.expand(chord_stretch_dv, (num_ffd_sections,))
            wingspan_coeffs = csdl.concatenate([-span_stretch_dv, span_stretch_dv])

        thickness_coeffs = None
    else:
        # Multi-station chord profile (Variations 4 & 5)
        if formulation in ('ar_area', 'mdf'):
            taper_control_points = csdl.Variable(shape=(num_chord_stations - 1,), value=np.ones(num_chord_stations - 1))
            aspect_ratio = csdl.Variable(shape=(1,), value=np.array([10.0]))
            design_variables['taper_control_points'] = DVInfo(
                variable=taper_control_points, lower=0.15, upper=1.0, scaler=1.0
            )
            design_variables['aspect_ratio'] = DVInfo(
                variable=aspect_ratio, lower=2.0, upper=15.0, scaler=1.e-1
            )
            chord_stretch_states = csdl.Variable(shape=(num_chord_stations,), value=np.zeros(num_chord_stations))
            span_stretch_state = csdl.Variable(value=0.0)
            chord_coeffs = _build_symmetric_bspline_params(chord_stretch_states, num_chord_stations)
            wingspan_coeffs = csdl.concatenate([-span_stretch_state, span_stretch_state])

        elif formulation == 'sand':
            taper_control_points = csdl.Variable(shape=(num_chord_stations - 1,), value=np.ones(num_chord_stations - 1))
            aspect_ratio = csdl.Variable(shape=(1,), value=np.array([10.0]))
            chord_stretch_states = csdl.Variable(shape=(num_chord_stations,), value=np.zeros(num_chord_stations))
            span_stretch_state = csdl.Variable(shape=(1,), value=np.array([0.0]))
            design_variables['taper_control_points'] = DVInfo(
                variable=taper_control_points, lower=0.15, upper=1.0, scaler=1.0
            )
            design_variables['aspect_ratio'] = DVInfo(
                variable=aspect_ratio, lower=2.0, upper=15.0, scaler=1.e-1
            )
            design_variables['chord_stretch_states'] = DVInfo(
                variable=chord_stretch_states, lower=-0.85, upper=4.0, scaler=1.0
            )
            design_variables['span_stretch_state'] = DVInfo(
                variable=span_stretch_state, lower=-4.5, upper=20.0, scaler=1.e-1
            )
            chord_coeffs = _build_symmetric_bspline_params(chord_stretch_states, num_chord_stations)
            wingspan_coeffs = csdl.concatenate([-span_stretch_state[0], span_stretch_state[0]])

        elif formulation == 'direct_manipulation':
            wing_tip_y_dv = csdl.Variable(shape=(1,), value=np.array([5.0]))
            station_te_x_dvs = csdl.Variable(shape=(num_chord_stations,), value=np.ones(num_chord_stations))
            design_variables['wing_tip_y_dv'] = DVInfo(
                variable=wing_tip_y_dv, lower=0.5, upper=25.0, scaler=1.e-1
            )
            design_variables['station_te_x_dvs'] = DVInfo(
                variable=station_te_x_dvs, lower=0.575, upper=3.0, scaler=1.0
            )
            chord_stretch_states = csdl.Variable(shape=(num_chord_stations,), value=np.zeros(num_chord_stations))
            span_stretch_state = csdl.Variable(value=0.0)
            chord_coeffs = _build_symmetric_bspline_params(chord_stretch_states, num_chord_stations)
            wingspan_coeffs = csdl.concatenate([-span_stretch_state, span_stretch_state])

        elif formulation == 'chord_span':
            chord_stretch_dvs = csdl.Variable(shape=(num_chord_stations,), value=np.zeros(num_chord_stations))
            span_stretch_dv = csdl.Variable(shape=(1,), value=np.array([0.0]))
            design_variables['chord_stretch_dvs'] = DVInfo(
                variable=chord_stretch_dvs, lower=-0.85, upper=4.0, scaler=1.0
            )
            design_variables['span_stretch_dv'] = DVInfo(
                variable=span_stretch_dv, lower=-4.5, upper=20.0, scaler=1.e-1
            )
            chord_coeffs = _build_symmetric_bspline_params(chord_stretch_dvs, num_chord_stations)
            wingspan_coeffs = csdl.concatenate([-span_stretch_dv[0], span_stretch_dv[0]])

        # Maintain baseline NACA 0012 thickness scaling proportional to local chord (constant base t/c = 0.12).
        # SectionalParameters.add_stretch is an additive delta-length, so z-stretch must scale by z_extent_0 / x_extent_0.
        thickness_coeffs = chord_coeffs * (_z_extent_0 / _x_extent_0)

    if include_pitch_dv:
        design_variables['pitch'] = DVInfo(
            variable=pitch, lower=-10.0 * np.pi / 180.0, upper=15.0 * np.pi / 180.0, scaler=1.e1
        )

    # -------------------------------------------------------------------------
    # 2. CAMBER & THICKNESS SHAPE DESIGN VARIABLES (VARIATION 5 ONLY)
    # -------------------------------------------------------------------------
    if with_camber_thickness:
        num_camber_rows = CAMBER_THICKNESS_NUM_CAMBER_ROWS
        num_thick_rows = CAMBER_THICKNESS_NUM_THICKNESS_ROWS
        if num_camber_rows != num_ffd_chordwise - 2 or num_thick_rows != num_ffd_chordwise - 1:
            raise ValueError('Camber/thickness FFD row counts must leave a fixed trailing-edge row.')
        camber_max_percent = 6.0
        camber_dvs = csdl.Variable(
            shape=(num_camber_rows, num_chord_stations),
            value=np.zeros((num_camber_rows, num_chord_stations)),
            name='camber_dvs',
        )
        design_variables['camber_dvs'] = DVInfo(
            variable=camber_dvs,
            lower=-camber_max_percent,
            upper=camber_max_percent,
            scaler=1.0 / camber_max_percent,
        )

        thick_shape_lower = np.full((num_thick_rows, num_chord_stations), -45.0)
        thick_shape_lower[0, :] = -10.0   # protect leading edge
        thick_shape_upper = np.full((num_thick_rows, num_chord_stations), 50.0)
        # The last FFD chordwise row is fixed, so trailing-edge thickness is not a DV.
        thickness_shape_dvs = csdl.Variable(
            shape=(num_thick_rows, num_chord_stations),
            value=np.zeros((num_thick_rows, num_chord_stations)),
            name='thickness_shape_dvs',
        )
        design_variables['thickness_shape_dvs'] = DVInfo(
            variable=thickness_shape_dvs,
            lower=thick_shape_lower,
            upper=thick_shape_upper,
            scaler=1.0 / 50.0,
        )

    # -------------------------------------------------------------------------
    # 3. FFD EVALUATION & IMPLICIT GEOMETRIC PARAMETERIZATION SOLVER
    # -------------------------------------------------------------------------
    space_chord = lfs.BSplineSpace(
        num_parametric_dimensions=1,
        degree=ffd_degree_spanwise,
        coefficients_shape=(num_ffd_sections,),
    )
    space_span = lfs.BSplineSpace(num_parametric_dimensions=1, degree=1, coefficients_shape=(2,))
    parametric_inputs = np.linspace(0.0, 1.0, num_ffd_sections).reshape((-1, 1))

    chord_b_spline = lfs.Function(space=space_chord, coefficients=chord_coeffs)
    wingspan_b_spline = lfs.Function(space=space_span, coefficients=wingspan_coeffs)

    sectional_parameters = SectionalParameters()
    sectional_parameters.add_stretch(axis=0, stretch=chord_b_spline.evaluate(parametric_inputs))
    sectional_parameters.add_translation(axis=1, translation=wingspan_b_spline.evaluate(parametric_inputs))
    if thickness_coeffs is not None:
        thick_b_spline = lfs.Function(space=space_chord, coefficients=thickness_coeffs)
        sectional_parameters.add_stretch(axis=2, stretch=thick_b_spline.evaluate(parametric_inputs))

    ffd_coefficients = ffd_sectional_parameterization.evaluate(sectional_parameters, plot=False)

    if with_camber_thickness:
        section_chords = ffd_coefficients[-1, :, 0, 0] - ffd_coefficients[0, :, 0, 0]

        camber_rows = []
        for c in range(num_camber_rows):
            row = _build_symmetric_bspline_params(camber_dvs[c, :], num_chord_stations)
            camber_rows.append(csdl.reshape(row, (1, num_ffd_sections)))
        full_span_camber = csdl.concatenate(camber_rows, axis=0)
        camber_displacement = (full_span_camber / 100.0) * csdl.expand(
            section_chords, (num_camber_rows, num_ffd_sections), 'j->ij'
        )
        camber_delta = csdl.expand(camber_displacement, (num_camber_rows, num_ffd_sections, 2), 'ij->ijk')
        camber_end = num_ffd_chordwise - 1
        ffd_coefficients = ffd_coefficients.set(
            csdl.slice[1:camber_end, :, :, 2],
            ffd_coefficients[1:camber_end, :, :, 2] + camber_delta,
        )

        thick_rows = []
        for c in range(num_thick_rows):
            row = _build_symmetric_bspline_params(thickness_shape_dvs[c, :], num_chord_stations)
            thick_rows.append(csdl.reshape(row, (1, num_ffd_sections)))
        full_span_thick = csdl.concatenate(thick_rows, axis=0)
        section_thicknesses = ffd_coefficients[0:num_thick_rows, :, 1, 2] - ffd_coefficients[0:num_thick_rows, :, 0, 2]
        half_dt = 0.5 * (full_span_thick / 100.0) * section_thicknesses
        dt_pair = csdl.concatenate(
            [
                csdl.reshape(-half_dt, (num_thick_rows, num_ffd_sections, 1)),
                csdl.reshape(half_dt, (num_thick_rows, num_ffd_sections, 1)),
            ],
            axis=2,
        )
        ffd_coefficients = ffd_coefficients.set(
            csdl.slice[0:num_thick_rows, :, :, 2],
            ffd_coefficients[0:num_thick_rows, :, :, 2] + dt_pair,
        )

    geometry_coefficients = ffd_block.evaluate_ffd(coefficients=ffd_coefficients, plot=False)
    geometry.set_coefficients(geometry_coefficients)

    wingspan = geometry.evaluate(leading_edge_right)[1] - geometry.evaluate(leading_edge_left)[1]
    local_chords = [
        geometry.evaluate(chord_te_projections[i])[0] - geometry.evaluate(chord_le_projections[i])[0]
        for i in range(num_chord_stations)
    ]
    chord_root = local_chords[0]

    # Exact trapezoidal/quadrature planform area from dense spanwise chord grid (pre-rotation)
    upper_skin_pts = geometry.evaluate(assets['projected_upper_skin'], plot=False)
    lower_skin_pts = geometry.evaluate(assets['projected_lower_skin'], plot=False)
    chord_surface_pts = 0.5 * (upper_skin_pts + lower_skin_pts)
    chord_surface_grid = csdl.reshape(chord_surface_pts, (assets['nx_area'], assets['ny_area'], 3))
    v_x = chord_surface_grid[1:, :-1, :] - chord_surface_grid[:-1, :-1, :]
    v_y = chord_surface_grid[:-1, 1:, :] - chord_surface_grid[:-1, :-1, :]
    area_vectors = csdl.cross(v_x, v_y, axis=2)
    planform_area_geom = csdl.sum(csdl.norm(area_vectors, axes=(2,)))
    aspect_ratio_geom = (wingspan ** 2) / planform_area_geom

    wing_tip_pilot_y = geometry.evaluate(leading_edge_right)[1]
    if num_chord_stations == 1:
        station_te_pilot_x = csdl.reshape(geometry.evaluate(chord_te_projections[0])[0], (1,))
    else:
        station_te_pilot_x = csdl.concatenate([
            csdl.reshape(geometry.evaluate(chord_te_projections[i])[0], (1,))
            for i in range(num_chord_stations)
        ])

    if formulation in ('ar_area', 'mdf'):
        geometry_solver = ParameterizationSolver()
        geometric_variables = GeometricVariables()
        if not with_chord_profile:
            geometry_solver.add_state(chord_stretch_state)
            geometry_solver.add_state(span_stretch_state)
            geometric_variables.add_variable(planform_area_geom, planform_area_dv, penalty_value=None)
            geometric_variables.add_variable(aspect_ratio_geom, aspect_ratio, penalty_value=None)
        else:
            geometry_solver.add_state(chord_stretch_states)
            geometry_solver.add_state(span_stretch_state)
            bspline_reg = BsplineTargetRegularization(
                num_chord_stations=num_chord_stations,
                scale_factor=1.0,
                eta_stations=eta_stations,
            )
            local_chords_vec = csdl.concatenate([csdl.reshape(c, (1,)) for c in local_chords])
            res_taper = bspline_reg.compute_taper_residual(local_chords_vec, taper_control_points, c_ref=1.0)
            geometric_variables.add_variable(res_taper, 0.0, penalty_value=None)
            geometric_variables.add_variable(planform_area_geom / 10.0, 1.0, penalty_value=None)
            geometric_variables.add_variable((wingspan ** 2) / 100.0, aspect_ratio / 10.0, penalty_value=None)
        geometry_solver.evaluate(geometric_variables)

    elif formulation == 'direct_manipulation':
        geometry_solver = ParameterizationSolver()
        geometric_variables = GeometricVariables()
        if not with_chord_profile:
            geometry_solver.add_state(chord_stretch_state)
            geometry_solver.add_state(span_stretch_state)
            geometric_variables.add_variable(wing_tip_pilot_y, wing_tip_y_dv, penalty_value=None)
            geometric_variables.add_variable(station_te_pilot_x[0], root_te_x_dv, penalty_value=None)
        else:
            geometry_solver.add_state(chord_stretch_states)
            geometry_solver.add_state(span_stretch_state)
            geometric_variables.add_variable(wing_tip_pilot_y, wing_tip_y_dv, penalty_value=None)
            geometric_variables.add_variable(station_te_pilot_x, station_te_x_dvs, penalty_value=None)
        geometry_solver.evaluate(geometric_variables)

    elif formulation == 'sand' and with_chord_profile:
        bspline_reg = BsplineTargetRegularization(
            num_chord_stations=num_chord_stations,
            scale_factor=1.0,
            eta_stations=eta_stations,
        )
        local_chords_vec = csdl.concatenate([csdl.reshape(c, (1,)) for c in local_chords])
        res_taper_sand = bspline_reg.compute_taper_residual(local_chords_vec, taper_control_points, c_ref=1.0)

    # Recompute post-solver body-frame metrics & pilot diagnostics only if ParameterizationSolver ran
    if formulation in ('ar_area', 'mdf', 'direct_manipulation'):
        wingspan = geometry.evaluate(leading_edge_right)[1] - geometry.evaluate(leading_edge_left)[1]
        local_chords_post = [
            geometry.evaluate(chord_te_projections[i])[0] - geometry.evaluate(chord_le_projections[i])[0]
            for i in range(num_chord_stations)
        ]
        if num_chord_stations == 1:
            local_chords_post_vec = csdl.reshape(local_chords_post[0], (1,))
            station_te_pilot_x_solved = csdl.reshape(geometry.evaluate(chord_te_projections[0])[0], (1,))
        else:
            local_chords_post_vec = csdl.concatenate([csdl.reshape(c, (1,)) for c in local_chords_post])
            station_te_pilot_x_solved = csdl.concatenate([
                csdl.reshape(geometry.evaluate(chord_te_projections[i])[0], (1,))
                for i in range(num_chord_stations)
            ])
        wing_tip_pilot_y_solved = geometry.evaluate(leading_edge_right)[1]

        upper_skin_pts_post = geometry.evaluate(assets['projected_upper_skin'], plot=False)
        lower_skin_pts_post = geometry.evaluate(assets['projected_lower_skin'], plot=False)
        chord_surface_grid_post = csdl.reshape(
            0.5 * (upper_skin_pts_post + lower_skin_pts_post),
            (assets['nx_area'], assets['ny_area'], 3),
        )
        v_x_p = chord_surface_grid_post[1:, :-1, :] - chord_surface_grid_post[:-1, :-1, :]
        v_y_p = chord_surface_grid_post[:-1, 1:, :] - chord_surface_grid_post[:-1, :-1, :]
        planform_area = csdl.sum(csdl.norm(csdl.cross(v_x_p, v_y_p, axis=2), axes=(2,)))
        aspect_ratio_calc = (wingspan ** 2) / planform_area
    else:
        if num_chord_stations == 1:
            local_chords_post_vec = csdl.reshape(local_chords[0], (1,))
        else:
            local_chords_post_vec = csdl.concatenate([csdl.reshape(c, (1,)) for c in local_chords])
        station_te_pilot_x_solved = station_te_pilot_x
        wing_tip_pilot_y_solved = wing_tip_pilot_y
        planform_area = planform_area_geom
        aspect_ratio_calc = aspect_ratio_geom

    # Save unrotated geometry coefficients before pitch rotation
    unrotated_coeffs = {idx: func.coefficients for idx, func in geometry.functions.items()}
    rot_origin = geometry.evaluate(quarter_chord_center)

    # -------------------------------------------------------------------------
    # 4. PITCH ROTATION & VORTEXAD PANEL METHOD (+ IMPLICIT PITCH TRIM)
    # -------------------------------------------------------------------------
    cruise_speed = csdl.Variable(value=speed_val)
    if velocity_pitch_rotation and use_implicit_pitch:
        velocity = csdl.concatenate([
            cruise_speed * csdl.cos(pitch[0]),
            csdl.Variable(value=0.),
            cruise_speed * csdl.sin(pitch[0]),
        ])
    else:
        geometry.rotate(
            rotation_origin=rot_origin,
            axis_vector=np.array([0., 1., 0.]),
            angles=pitch[0],
            units='radians',
        )
        velocity = csdl.concatenate([cruise_speed, csdl.Variable(value=0.), csdl.Variable(value=0.)])
    num_nodes = 1
    panel_mesh = geometry.evaluate(assets['projected_panel_mesh'], plot=False)
    panel_mesh = panel_mesh.expand((1,) + panel_mesh.shape, 'ij->aij')

    point_velocities = csdl.expand(velocity, (num_nodes,) + panel_mesh.shape[1:], 'j->iaj')
    rho_val = 1.225
    sos_val = 343.0
    rho_array = csdl.Variable(shape=(num_nodes,), value=np.array([rho_val]))
    sos_array = csdl.Variable(shape=(num_nodes,), value=np.array([sos_val]))

    pm_solver_inputs = {
        'V_inf': -point_velocities,
        'rho': rho_array,
        'sos': sos_array,
        'compressibility': True,
        'Cp cutoff': -5.0,
        'partition_size': 1,
        'reuse_AIC': True,
        'ref_area': planform_area,
    }
    panel_method = VortexAD.PanelMethod(solver_input_dict=pm_solver_inputs, skip_geometry=True)
    panel_method.insert_grid_data(
        mesh=panel_mesh[0, :],
        cell_adjacency_data=assets['cell_adjacency_data'],
        TE_properties=assets['TE_properties'],
    )
    panel_method.declare_outputs([
        'Cp', 'L', 'Di', 'M', 'panel_forces', 'CL', 'CDi', 'CDi_Trefftz', 'CM', 'V_mag',
        'panel_area', 'panel_normal',
    ])

    recorder.inline = False
    outputs = panel_method.evaluate()

    CL = outputs['CL']
    CDi = outputs['CDi_Trefftz']
    L = outputs['L']
    Di = outputs['Di']
    Cp = outputs['Cp']

    if use_implicit_pitch:
        pitch_solver = csdl.nonlinear_solvers.Newton(
            name='pitch_trim_solver',
            tolerance=PITCH_TRIM_TOLERANCE,
            max_iter=25,
            print_status=False,
        )
        pitch_solver.add_state(
            pitch,
            CL - 0.5,
        )
        pitch_solver.run()

        if not velocity_pitch_rotation:
            # Re-apply solved pitch rotation to geometry coefficients for downstream
            # structural beam, panel centers, and viscous IBL evaluations
            for idx, coeff_var in unrotated_coeffs.items():
                geometry.functions[idx].coefficients = coeff_var
            geometry.rotate(
                rotation_origin=rot_origin,
                axis_vector=np.array([0., 1., 0.]),
                angles=pitch[0],
                units='radians',
            )

    dynamic_panel_centers = geometry.evaluate(assets['projected_panel_centers'], plot=False)
    num_right_panels = len(assets['right_panel_indices'])
    dynamic_panel_centers_right = dynamic_panel_centers[:num_right_panels, :]
    panel_forces_var = outputs['panel_forces'][0]
    panel_forces_right = panel_forces_var[:num_right_panels, :]

    # -------------------------------------------------------------------------
    # 5. STRUCTURAL BEAM SOLVER (VARIATIONS 3, 4, 5)
    # -------------------------------------------------------------------------
    tip_deflection = None
    if with_beam:
        num_beam_nodes = assets['num_beam_nodes']
        le_beam = geometry.evaluate(assets['projected_le_beam'], plot=False)
        te_beam = geometry.evaluate(assets['projected_te_beam'], plot=False)
        upper_beam = geometry.evaluate(assets['projected_upper_beam'], plot=False)
        lower_beam = geometry.evaluate(assets['projected_lower_beam'], plot=False)

        beam_mesh = le_beam + 0.50 * (te_beam - le_beam)
        node_chords = csdl.norm(te_beam - le_beam, axes=(1,))
        local_chord_beam = 0.5 * (node_chords[:-1] + node_chords[1:])

        if with_camber_thickness:
            num_h_pts = assets['num_height_chord_pts']
            upper_beam_grid = csdl.reshape(upper_beam, (num_h_pts, num_beam_nodes, 3))
            lower_beam_grid = csdl.reshape(lower_beam, (num_h_pts, num_beam_nodes, 3))
            raw_heights = csdl.sum(
                csdl.sqrt(csdl.sum((upper_beam_grid - lower_beam_grid) ** 2, axes=(2,)) + 1e-12),
                axes=(0,),
            ) / float(num_h_pts)
            node_heights = 0.01 + (1.0 / 50.0) * csdl.softplus(50.0 * (raw_heights - 0.01))
            local_height_beam = 0.7 * 0.5 * (node_heights[:-1] + node_heights[1:])
        else:
            local_height_beam = 0.10 * local_chord_beam

        ttop = csdl.Variable(value=np.ones(num_beam_nodes - 1) * spar_thickness)
        tweb = csdl.Variable(value=np.ones(num_beam_nodes - 1) * spar_thickness)

        beam_cs = aframe.CSBox(
            height=local_height_beam,
            width=0.60 * local_chord_beam,
            ttop=ttop,
            tbot=ttop,
            tweb=tweb,
        )
        beam = aframe.Beam(name='wing_spar', mesh=beam_mesh, E=69e9, G=26e9, density=2700, cs=beam_cs)
        beam.fix(node=num_beam_nodes // 2)

        W_var = csdl.Variable(value=assets['W_matrix'])
        F_node = csdl.matmat(W_var, panel_forces_var)
        B_expand = csdl.expand(beam_mesh, (num_beam_nodes, panel_forces_var.shape[0], 3), 'nj->nij')
        C_expand = csdl.expand(dynamic_panel_centers, (num_beam_nodes, panel_forces_var.shape[0], 3), 'ij->nij')
        F_expand = csdl.expand(panel_forces_var, (num_beam_nodes, panel_forces_var.shape[0], 3), 'ij->nij')
        W_expand = csdl.expand(W_var, (num_beam_nodes, panel_forces_var.shape[0], 3), 'ni->nij')
        M_node = csdl.sum(W_expand * csdl.cross(C_expand - B_expand, F_expand, axis=2), axes=(1,))
        beam_loads = csdl.concatenate([F_node, M_node], axis=1)
        beam.add_load(beam_loads)

        frame = aframe.Frame(beams=[beam])
        frame.solve()
        disp = frame.displacement['wing_spar']
        # tip_deflection = csdl.norm(disp[0, 0:3])
        tip_deflection = disp[0, 2]
        tip_deflection.set_as_constraint(upper=max_tip_disp, scaler=disp_scaler)

    # -------------------------------------------------------------------------
    # 6. VISCOUS BOUNDARY LAYER & STRATFORD SEPARATION (VARIATION 5)
    # -------------------------------------------------------------------------
    CD_viscous = None
    max_stratford = None
    CD_total = CDi
    if with_ibl:
        le_drag_mesh = geometry.evaluate(assets['projected_le_drag_mesh'], plot=False)
        te_drag_mesh = geometry.evaluate(assets['projected_te_drag_mesh'], plot=False)
        dx_strip = te_drag_mesh[:, 0] - le_drag_mesh[:, 0]
        dz_strip = te_drag_mesh[:, 2] - le_drag_mesh[:, 2]
        local_chord_drag = csdl.sqrt(dx_strip ** 2 + dz_strip ** 2 + 1e-12)
        c_mid_drag = 0.5 * (local_chord_drag[:-1] + local_chord_drag[1:])
        dy_drag = le_drag_mesh[1:, 1] - le_drag_mesh[:-1, 1]
        strip_area = 2.0 * c_mid_drag * dy_drag
        total_strip_area = csdl.sum(strip_area)

        q_inf = 0.5 * rho_array[0] * (cruise_speed ** 2)
        mu_air = csdl.Variable(value=1.81e-5)
        mach_inf = cruise_speed / sos_array[0]
        beta_inf = csdl.sqrt(1.0 - mach_inf ** 2)
        cp_incomp_node0 = 1.0 - (outputs['V_mag'][0] / cruise_speed) ** 2
        cp_uncut_node0 = cp_incomp_node0 / beta_inf

        le_strip_center = 0.5 * (le_drag_mesh[:-1, :] + le_drag_mesh[1:, :])
        strip_sweep_le = compute_strip_sweep(le_strip_center)
        cos_sweep_strips = csdl.cos(strip_sweep_le)
        cos_sweep_stations_ibl = csdl.matvec(
            csdl.Variable(value=assets['M_drag_to_stations_ibl']),
            cos_sweep_strips,
        )
        cos_sweep_stations_stratford = csdl.matvec(
            csdl.Variable(value=assets['M_drag_to_stations_stratford']),
            cos_sweep_strips,
        )

        ibl_results = evaluate_bwb_viscous_ibl(
            cp_node0=Cp[0],
            dynamic_panel_centers=dynamic_panel_centers,
            topology=assets['ibl_topology'],
            v_cruise=cruise_speed,
            rho_cruise=rho_array[0],
            mu_air=mu_air,
            q_inf=q_inf,
            strip_area=strip_area,
            total_strip_area=total_strip_area,
            cp_incomp_node0=cp_incomp_node0,
            cos_sweep_stations=cos_sweep_stations_ibl,
            panel_normals=outputs['panel_normal'][0],
            panel_areas=outputs['panel_area'][0],
        )
        CD_viscous = ibl_results['CD_viscous']

        stratford_results = evaluate_stratford_separation(
            cp_node0=Cp[0],
            dynamic_panel_centers=dynamic_panel_centers,
            v_cruise=cruise_speed,
            rho_cruise=rho_array[0],
            mu_air=mu_air,
            stratford_topology=assets['stratford_topology'],
            rho_smooth_max=40.0,
            cp_unclipped_node0=cp_uncut_node0,
            check_lower_surface=False,
            cos_sweep_stations=cos_sweep_stations_stratford,
            te_cusp_frac=0.92,
        )
        dv_stratford_constraints = stratford_results['dv_stratford_constraints']
        max_stratford = stratford_results['max_stratford']
        dv_stratford_constraints.set_as_constraint(upper=0.39, scaler=0.5)

        CD_total = CDi + CD_viscous

    # -------------------------------------------------------------------------
    # 7. OBJECTIVE, OUTER CONSTRAINTS & DESIGN VARIABLES
    # -------------------------------------------------------------------------
    objective = CD_total
    objective.set_as_objective(scaler=obj_scaler)

    if include_cl_constraint:
        CL.set_as_constraint(equals=0.5, scaler=cl_scaler)

    if formulation in ('chord_span', 'direct_manipulation'):
        planform_area.set_as_constraint(equals=10.0, scaler=area_scaler)
        aspect_ratio_calc.set_as_constraint(upper=15.0, scaler=ar_scaler)
    elif formulation == 'sand':
        planform_area_geom.set_as_constraint(equals=10.0, scaler=area_scaler)
        (aspect_ratio_geom - aspect_ratio).set_as_constraint(equals=0.0, scaler=ar_scaler)
        if with_chord_profile:
            res_taper_sand.set_as_constraint(equals=0.0, scaler=1.0)

    for dv_info in design_variables.values():
        dv_info.variable.set_as_design_variable(
            lower=dv_info.lower,
            upper=dv_info.upper,
            scaler=dv_info.scaler,
        )

    geom_coeffs = [func.coefficients for func in geometry.functions.values()]
    additional_outputs_list = [
        Di, L, CL, CDi, CD_total, Cp, panel_mesh, planform_area, aspect_ratio_calc,
        dynamic_panel_centers_right, panel_forces_right, planform_area_geom, aspect_ratio_geom,
        pitch, local_chords_post_vec, wing_tip_pilot_y_solved, station_te_pilot_x_solved,
    ]
    if tip_deflection is not None:
        additional_outputs_list.append(tip_deflection)
    if CD_viscous is not None:
        additional_outputs_list.extend([CD_viscous, max_stratford])
    additional_outputs_list += geom_coeffs

    jax_sim = _GroupedAeroGeomJaxSimulator(
        recorder=recorder,
        additional_inputs=[dv_info.variable for dv_info in design_variables.values()],
        additional_outputs=additional_outputs_list,
        derivatives_kwargs={'concatenate_ofs': True},
        aero_seed_vars=[outputs['Cp'], outputs['panel_forces'], outputs['L'], outputs['CDi_Trefftz'], outputs['V_mag'], outputs['CL']],
        gpu=False,
    )

    outputs_dict = {
        'CL': CL,
        'CDi': CDi,
        'CD_total': CD_total,
        'L': L,
        'Di': Di,
        'Cp': Cp,
        'panel_mesh': panel_mesh,
        'planform_area': planform_area,
        'planform_area_geom': planform_area_geom,
        'aspect_ratio_geom': aspect_ratio_geom,
        'aspect_ratio_calc': aspect_ratio_calc,
        'wingspan': wingspan,
        'chord_root': local_chords_post_vec[0],
        'local_chords': local_chords_post_vec,
        'pitch': pitch,
        'wing_tip_pilot_y': wing_tip_pilot_y_solved,
        'station_te_pilot_x': station_te_pilot_x_solved,
        'dynamic_panel_centers_right': dynamic_panel_centers_right,
        'panel_forces_right': panel_forces_right,
    }
    if tip_deflection is not None:
        outputs_dict['tip_deflection'] = tip_deflection
    if CD_viscous is not None:
        outputs_dict['CD_viscous'] = CD_viscous
        outputs_dict['max_stratford'] = max_stratford

    return jax_sim, design_variables, outputs_dict, geometry, ffd_block
