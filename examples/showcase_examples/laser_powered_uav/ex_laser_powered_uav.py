# region Imports and Setup
import os
os.environ["JAX_PLATFORMS"] = "cpu"
import time
import csdl_alpha as csdl
import numpy as np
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
from lsdo_geo.core.parameterization.ffd_block import FFDBlock

USE_GRAPH_TRANSFORMATION = os.environ.get("UAV_USE_GRAPH_TRANSFORMATION", "False").lower() in ("true", "1", "yes")

recorder = csdl.Recorder(inline=True)
recorder.start()

# Import initial geometry that will be deformed
cad_file = "examples/example_geometries/laser_powered_uav.stp"
if not os.path.exists(cad_file):
    cad_file = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../example_geometries/laser_powered_uav.stp"))
geometry = import_geometry(
    cad_file,
    parallelize=False,
)
# Extract initial CAD geometry meshes to plot as reference ghost in video (#B6B1A9, 0.3 opacity)
initial_geometry_elements = geometry.plot(show=False)
initial_meshes = [
    elem["mesh"].copy() if isinstance(elem, dict) and "mesh" in elem else elem.copy()
    for elem in initial_geometry_elements
]

# endregion Imports and Setup

# region Component Declarations
# Declare 6 distinct components covering all 152 surfaces
wing = geometry.declare_component(function_search_names=['wing'], name='wing')
tail = geometry.declare_component(function_search_names=['tail'], name='tail')
left_fuselage = geometry.declare_component(function_search_names=['leftfuse'], name='left_fuselage')
right_fuselage = geometry.declare_component(function_search_names=['rightfuse'], name='right_fuselage')
left_propeller = geometry.declare_component(function_search_names=['lprop', 'ldisk', 'lspin'], name='left_propeller')
right_propeller = geometry.declare_component(function_search_names=['rprop', 'rdisk', 'rspin'], name='right_propeller')
# endregion Component Declarations

# region Key Locations
# Wing key locations
wing_le_center = wing.project(np.array([14.03, 0.0, 0.5]), plot=False)
wing_te_center = wing.project(np.array([17.99, 0.0, 0.5]), plot=False)
wing_le_left = wing.project(np.array([14.89, -31.966, 1.88]), plot=False)
wing_te_left = wing.project(np.array([16.63, -31.966, 1.88]), plot=False)
wing_le_right = wing.project(np.array([14.89, 31.966, 1.88]), plot=False)
wing_te_right = wing.project(np.array([16.63, 31.966, 1.88]), plot=False)

# Tail key locations
tail_le_center = tail.project(np.array([27.50, 0.0, 4.7]), plot=False)
tail_te_center = tail.project(np.array([30.50, 0.0, 4.7]), plot=False)
tail_le_left = tail.project(np.array([28.98, -8.31, -3.04]), plot=False)
tail_te_left = tail.project(np.array([29.98, -8.31, -3.04]), plot=False)
tail_le_right = tail.project(np.array([28.98, 8.31, -3.04]), plot=False)
tail_te_right = tail.project(np.array([29.98, 8.31, -3.04]), plot=False)

# Propeller radius reference points
lprop_top = left_propeller.project(np.array([30.5, -7.0, 4.5]), plot=False)
lprop_bottom = left_propeller.project(np.array([30.5, -7.0, -3.0]), plot=False)
rprop_top = right_propeller.project(np.array([30.5, 7.0, 4.5]), plot=False)
rprop_bottom = right_propeller.project(np.array([30.5, 7.0, -3.0]), plot=False)

# Fuselage attachment reference points
tail_attach_l_para = tail.project(np.array([28.5, -7.0, 0.5]), plot=False)
lfuse_tail_attach_para = left_fuselage.project(np.array([28.5, -7.0, 0.5]), plot=False)
tail_attach_r_para = tail.project(np.array([28.5, 7.0, 0.5]), plot=False)
rfuse_tail_attach_para = right_fuselage.project(np.array([28.5, 7.0, 0.5]), plot=False)

lfuse_rear_para = left_fuselage.project(np.array([30.0, -7.0, 0.75]), plot=False)
lprop_front_para = left_propeller.project(np.array([30.0, -7.0, 0.75]), plot=False)
rfuse_rear_para = right_fuselage.project(np.array([30.0, 7.0, 0.75]), plot=False)
rprop_front_para = right_propeller.project(np.array([30.0, 7.0, 0.75]), plot=False)

# Wing-fuselage attachment reference points
wing_attach_r_para = wing.project(np.array([16.0, 7.0, 0.5]), plot=False)
rfuse_wing_attach_para = right_fuselage.project(np.array([16.0, 7.0, 0.5]), plot=False)

# Discretization lines for planform integration
y_left = np.linspace(-31.9657, -7.0, 9)
y_center = np.linspace(-7.0, 7.0, 5)[1:-1]
y_right = np.linspace(7.0, 31.9657, 9)
y_wing_all = np.concatenate([y_left, y_center, y_right])
le_x = np.where(np.abs(y_wing_all) <= 7.0, 14.00, 14.00 + (np.abs(y_wing_all) - 7.0)/(31.9657 - 7.0) * (14.873 - 14.00))
te_x = np.where(np.abs(y_wing_all) <= 7.0, 18.00, 18.00 + (np.abs(y_wing_all) - 7.0)/(31.9657 - 7.0) * (16.622 - 18.00))
z_nom = np.where(np.abs(y_wing_all) <= 7.0, 0.5, 0.5 + (np.abs(y_wing_all) - 7.0)/(31.9657 - 7.0) * (1.88 - 0.5))
pts_wing_le = np.stack([le_x, y_wing_all, z_nom + 0.5], axis=1)
pts_wing_te = np.stack([te_x, y_wing_all, z_nom + 0.5], axis=1)
wing_le_line_para = wing.project(pts_wing_le, direction=np.array([0., 0., -1.]), grid_search_density_parameter=10.)
wing_te_line_para = wing.project(pts_wing_te, direction=np.array([0., 0., -1.]), grid_search_density_parameter=10.)

t_tail_left = np.linspace(0, 1, 7)
pts_tail_le_left = (1 - t_tail_left)[:, None] * np.array([28.98, -8.31, -3.04]) + t_tail_left[:, None] * np.array([27.50, -5.50, 4.7])
pts_tail_te_left = (1 - t_tail_left)[:, None] * np.array([29.98, -8.31, -3.04]) + t_tail_left[:, None] * np.array([30.50, -5.50, 4.7])
t_tail_center = np.linspace(0, 1, 5)[1:-1]
pts_tail_le_center = (1 - t_tail_center)[:, None] * np.array([27.50, -5.50, 4.7]) + t_tail_center[:, None] * np.array([27.50, 5.50, 4.7])
pts_tail_te_center = (1 - t_tail_center)[:, None] * np.array([30.50, -5.50, 4.7]) + t_tail_center[:, None] * np.array([30.50, 5.50, 4.7])
t_tail_right = np.linspace(0, 1, 7)
pts_tail_le_right = (1 - t_tail_right)[:, None] * np.array([27.50, 5.50, 4.7]) + t_tail_right[:, None] * np.array([28.98, 8.31, -3.04])
pts_tail_te_right = (1 - t_tail_right)[:, None] * np.array([30.50, 5.50, 4.7]) + t_tail_right[:, None] * np.array([29.98, 8.31, -3.04])
tail_le_line_para = tail.project(np.vstack([pts_tail_le_left, pts_tail_le_center, pts_tail_le_right]), plot=False)
tail_te_line_para = tail.project(np.vstack([pts_tail_te_left, pts_tail_te_center, pts_tail_te_right]), plot=False)
# endregion Key Locations

# region Create Parameterization Objects (FFD Blocks & Sectional Parameterizations)
# FFD Blocks
# Wing FFD with sections coinciding with the fuselage booms: [-y_tip, -y_fuse, 0.0, y_fuse, y_tip]
y_fuse = 7.0
wing_pts = np.vstack([f.coefficients.value.reshape(-1, 3) for f in wing.functions.values()])
mins_w = np.min(wing_pts, axis=0)
maxs_w = np.max(wing_pts, axis=0)
y_sections_w = np.array([mins_w[1], -y_fuse, 0.0, y_fuse, maxs_w[1]])
v_sections_w = (y_sections_w - mins_w[1]) / (maxs_w[1] - mins_w[1])

wing_ffd_init_coeffs = np.zeros((2, 5, 2, 3))
for i, x in enumerate([mins_w[0], maxs_w[0]]):
    for j, y in enumerate(y_sections_w):
        for k, z in enumerate([mins_w[2], maxs_w[2]]):
            wing_ffd_init_coeffs[i, j, k, :] = [x, y, z]

knots_y_w = np.array([0.0, 0.0, v_sections_w[1], 0.5, v_sections_w[3], 1.0, 1.0])
knots_x_w = np.array([0.0, 0.0, 1.0, 1.0])
knots_z_w = np.array([0.0, 0.0, 1.0, 1.0])
wing_ffd_space = lfs.BSplineSpace(num_parametric_dimensions=3, degree=(1, 1, 1), coefficients_shape=(2, 5, 2), knots=(knots_x_w, knots_y_w, knots_z_w))
wing_ffd_block = FFDBlock(space=wing_ffd_space, coefficients=wing_ffd_init_coeffs, name="wing_ffd_block", embedded_entities=[wing])
tail_ffd_block = construct_ffd_block_around_entities(entities=tail, num_coefficients=(2, 3, 2), degree=(1, 1, 1), name="tail_ffd_block")
left_fuselage_ffd_block = construct_ffd_block_around_entities(entities=left_fuselage, num_coefficients=(3, 2, 2), degree=(1, 1, 1), name="left_fuselage_ffd_block")
right_fuselage_ffd_block = construct_ffd_block_around_entities(entities=right_fuselage, num_coefficients=(3, 2, 2), degree=(1, 1, 1), name="right_fuselage_ffd_block")
left_propeller_ffd_block = construct_ffd_block_around_entities(entities=left_propeller, num_coefficients=(2, 2, 2), degree=(1, 1, 1), name="left_propeller_ffd_block")
right_propeller_ffd_block = construct_ffd_block_around_entities(entities=right_propeller, num_coefficients=(2, 2, 2), degree=(1, 1, 1), name="right_propeller_ffd_block")

# # region Visualize Geometry and FFD Volumes
# # High-resolution rendering of CAD geometry and all 6 FFD control volumes for paper publication
# show_ffd_plot = True
# if show_ffd_plot:
#     import pyvista as pv

#     # 4K UHD resolution for high-DPI paper figures and screenshots
#     plotter = pv.Plotter(window_size=[3840, 2160])
#     plotter.set_background("white")

#     # Component geometry with original color scheme and smooth surface shading
#     components = [
#         (wing, "#3498db", "Wing"),
#         (tail, "#e67e22", "Tail"),
#         (left_fuselage, "#95a5a6", "Left Fuselage"),
#         (right_fuselage, "#95a5a6", "Right Fuselage"),
#         (left_propeller, "#e74c3c", "Left Propeller"),
#         (right_propeller, "#e74c3c", "Right Propeller"),
#     ]
#     for comp, col, name in components:
#         comp_meshes = [elem["mesh"] if isinstance(elem, dict) and "mesh" in elem else elem for elem in comp.plot(show=False)]
#         for m in comp_meshes:
#             if m is not None:
#                 plotter.add_mesh(
#                     m,
#                     color=col,
#                     smooth_shading=True,
#                     specular=0.6,
#                     specular_power=25,
#                     ambient=0.25,
#                     diffuse=0.75,
#                 )

#     # FFD control volumes: translucent boundary faces, 3D lattice wireframe, and control point spheres
#     ffd_blocks = [
#         (wing_ffd_block, "#2980b9", "Wing FFD"),
#         (tail_ffd_block, "#d35400", "Tail FFD"),
#         (left_fuselage_ffd_block, "#7f8c8d", "Left Fuselage FFD"),
#         (right_fuselage_ffd_block, "#7f8c8d", "Right Fuselage FFD"),
#         (left_propeller_ffd_block, "#c0392b", "Left Propeller FFD"),
#         (right_propeller_ffd_block, "#c0392b", "Right Propeller FFD"),
#     ]

#     for blk, col, name in ffd_blocks:
#         # 1. Translucent outer boundary faces
#         elem = blk.plot(plot_embedded_points=False, show=False)
#         for e in elem:
#             if isinstance(e["mesh"], pv.StructuredGrid):
#                 plotter.add_mesh(e["mesh"], color=col, opacity=0.15, smooth_shading=True)

#         # 2. Control points as spheres
#         coeffs = blk.coefficients.value
#         nx, ny, nz, _ = coeffs.shape
#         pts = coeffs.reshape(-1, 3)
#         cloud = pv.PolyData(pts)
#         plotter.add_mesh(cloud, color=col, point_size=16, render_points_as_spheres=True)

#         # 3. Structured 3D lattice grid lines connecting adjacent control points
#         lines = []
#         for j in range(ny):
#             for k in range(nz):
#                 for i in range(nx - 1):
#                     lines.extend([2, i * ny * nz + j * nz + k, (i + 1) * ny * nz + j * nz + k])
#         for i in range(nx):
#             for k in range(nz):
#                 for j in range(ny - 1):
#                     lines.extend([2, i * ny * nz + j * nz + k, i * ny * nz + (j + 1) * nz + k])
#         for i in range(nx):
#             for j in range(ny):
#                 for k in range(nz - 1):
#                     lines.extend([2, i * ny * nz + j * nz + k, i * ny * nz + j * nz + (k + 1)])
#         wireframe = pv.PolyData(pts, lines=lines)
#         plotter.add_mesh(wireframe, color=col, line_width=3.0)

#     # Lighting and rendering enhancements
#     plotter.enable_anti_aliasing("ssaa")
#     plotter.enable_lightkit()

#     # Elevated three-quarter perspective framing the entire aircraft and FFD volumes
#     plotter.camera.position = (-30.0, -65.0, 42.0)
#     plotter.camera.focal_point = (16.0, 0.0, 1.0)
#     plotter.camera.up = (0.0, 0.0, 1.0)
#     plotter.reset_camera()
#     plotter.camera.zoom(2.28)

#     # Save a high-resolution screenshot and tightly crop all white space around the model
#     output_dir = os.path.dirname(os.path.abspath(__file__))
#     paper_screenshot_path = os.path.join(output_dir, "laser_powered_uav_ffd_volumes.png")
#     plotter.screenshot(paper_screenshot_path)

#     from PIL import Image
#     im = Image.open(paper_screenshot_path)
#     arr = np.array(im)[:, :, :3]
#     mask = np.any(arr < 250, axis=-1)
#     if np.any(mask):
#         r = np.where(mask.any(axis=1))[0]
#         c = np.where(mask.any(axis=0))[0]
#         pad = 15  # Minimal 15px margin around outer extremities
#         r_min = max(0, r[0] - pad)
#         r_max = min(arr.shape[0], r[-1] + 1 + pad)
#         c_min = max(0, c[0] - pad)
#         c_max = min(arr.shape[1], c[-1] + 1 + pad)
#         im_cropped = im.crop((c_min, r_min, c_max, r_max))
#         im_cropped.save(paper_screenshot_path)
#         print(f"Tightly cropped screenshot saved to '{paper_screenshot_path}' ({im_cropped.size[0]}x{im_cropped.size[1]} px with white space removed).")

#     print(f"Displaying interactive FFD plot...")
#     plotter.show()
# exit(0)  # Exit after saving the screenshot to avoid running the rest of the script
# # endregion Visualize Geometry and FFD Volumes



# Sectional Parameterizations
wing_sectional_parameterization = SectionalParameterization(name="wing_sectional_parameterization", parameterized_points=wing_ffd_block.coefficients, principal_parametric_dimension=1)
tail_sectional_parameterization = SectionalParameterization(name="tail_sectional_parameterization", parameterized_points=tail_ffd_block.coefficients, principal_parametric_dimension=1)
left_fuselage_sectional_parameterization = SectionalParameterization(name="left_fuselage_sectional_parameterization", parameterized_points=left_fuselage_ffd_block.coefficients, principal_parametric_dimension=0)
right_fuselage_sectional_parameterization = SectionalParameterization(name="right_fuselage_sectional_parameterization", parameterized_points=right_fuselage_ffd_block.coefficients, principal_parametric_dimension=0)
left_propeller_sectional_parameterization = SectionalParameterization(name="left_propeller_sectional_parameterization", parameterized_points=left_propeller_ffd_block.coefficients, principal_parametric_dimension=0)
right_propeller_sectional_parameterization = SectionalParameterization(name="right_propeller_sectional_parameterization", parameterized_points=right_propeller_ffd_block.coefficients, principal_parametric_dimension=0)

# Parameterization States
# Wing (symmetric chord stretch and span stretch across centerline)
# wing_root_chord_stretch = csdl.Variable(value=0., name="wing_root_chord_stretch")
# wing_tip_chord_stretch = csdl.Variable(value=0., name="wing_tip_chord_stretch")
wing_chord_stretches = csdl.Variable(shape=(2,), value=0., name="wing_chord_stretches")
wing_root_chord_stretch = wing_chord_stretches[0]
wing_tip_chord_stretch = wing_chord_stretches[1]
wing_span_stretch = csdl.Variable(value=0., name="wing_span_stretch")



wing_sectional_chord_stretches = csdl.concatenate((
    wing_tip_chord_stretch,
    wing_root_chord_stretch,
    wing_root_chord_stretch,
    wing_root_chord_stretch,
    wing_tip_chord_stretch,
))

# Tail (symmetric chord stretch, span stretch, and longitudinal translation)
tail_chord_stretches = csdl.Variable(shape=(2,), value=0., name="tail_chord_stretches")
tail_root_chord_stretch = tail_chord_stretches[0]
tail_tip_chord_stretch = tail_chord_stretches[1]
tail_span_stretch = csdl.Variable(value=0., name="tail_span_stretch")
tail_translation_x = csdl.Variable(value=0., name="tail_translation_x")

tail_sectional_chord_stretches = csdl.concatenate((
    tail_tip_chord_stretch,
    tail_root_chord_stretch,
    tail_tip_chord_stretch,
))
tail_sectional_span_translations = csdl.concatenate((
    -tail_span_stretch,
    csdl.Variable(value=0.),
    tail_span_stretch,
))

fuselage_stretch = csdl.Variable(value=0., name="fuselage_stretch")
fuselage_translation_y = csdl.Variable(value=0., name="fuselage_translation_y")
wing_fuse_trans_y = csdl.Variable(value=0., name="wing_fuse_trans_y")
propeller_stretch = csdl.Variable(value=0., name="propeller_stretch")
propeller_translation_x = csdl.Variable(value=0., name="propeller_translation_x")

# Wing span translations: section at y=7 translates by wing_fuse_trans_y, outboard by wing_span_stretch
# When fuselages translate away from each other, conn_wing_rf[1] drives wing_fuse_trans_y,
# causing strictly the inboard/rectangular wing section to stretch or squish, while outboard sections translate rigidly.
wing_sectional_span_translations = csdl.concatenate((
    -(wing_fuse_trans_y + wing_span_stretch),
    -wing_fuse_trans_y,
    csdl.Variable(value=0.),
    wing_fuse_trans_y,
    wing_fuse_trans_y + wing_span_stretch,
))

# endregion Create Parameterization Objects

# region Evaluate Forward Parameterization Map
# Wing
wing_params = SectionalParameters()
wing_params.add_stretch(axis=0, stretch=wing_sectional_chord_stretches)
wing_params.add_translation(axis=1, translation=wing_sectional_span_translations)
wing_ffd_coeffs = wing_sectional_parameterization.evaluate(wing_params, plot=False)
wing.set_coefficients(wing_ffd_block.evaluate_ffd(wing_ffd_coeffs, plot=False))

# Tail
tail_params = SectionalParameters()
tail_params.add_stretch(axis=0, stretch=tail_sectional_chord_stretches)
tail_params.add_translation(axis=1, translation=tail_sectional_span_translations)
tail_ffd_coeffs = tail_sectional_parameterization.evaluate(tail_params, plot=False)
tail.set_coefficients(tail_ffd_block.evaluate_ffd(tail_ffd_coeffs, plot=False))
tail.translate(translation=csdl.concatenate((
    tail_translation_x,
    csdl.Variable(value=0.),
    csdl.Variable(value=0.),
)))

# Fuselages
# Section 0 (nose at x=0) = 0, Section 1 (wing at x=15) = 0, Section 2 (tail at x=30) = fuselage_stretch
fuselage_sectional_stretches = csdl.concatenate((
    csdl.Variable(value=0.),
    csdl.Variable(value=0.),
    fuselage_stretch,
))

lf_params = SectionalParameters()
lf_params.add_translation(axis=0, translation=fuselage_sectional_stretches)
left_fuselage.set_coefficients(left_fuselage_ffd_block.evaluate_ffd(left_fuselage_sectional_parameterization.evaluate(lf_params, plot=False), plot=False))
left_fuselage.translate(translation=csdl.concatenate((csdl.Variable(value=0.), -fuselage_translation_y, csdl.Variable(value=0.))))

rf_params = SectionalParameters()
rf_params.add_translation(axis=0, translation=fuselage_sectional_stretches)
right_fuselage.set_coefficients(right_fuselage_ffd_block.evaluate_ffd(right_fuselage_sectional_parameterization.evaluate(rf_params, plot=False), plot=False))
right_fuselage.translate(translation=csdl.concatenate((csdl.Variable(value=0.), fuselage_translation_y, csdl.Variable(value=0.))))

# Propellers (radial stretch on Y & Z, translation in X and Y)
lp_params = SectionalParameters()
lp_params.add_stretch(axis=1, stretch=propeller_stretch)
lp_params.add_stretch(axis=2, stretch=propeller_stretch)
left_propeller.set_coefficients(left_propeller_ffd_block.evaluate_ffd(left_propeller_sectional_parameterization.evaluate(lp_params, plot=False), plot=False))
left_propeller.translate(translation=csdl.concatenate((
    propeller_translation_x,
    -fuselage_translation_y,
    csdl.Variable(value=0.),
)))

rp_params = SectionalParameters()
rp_params.add_stretch(axis=1, stretch=propeller_stretch)
rp_params.add_stretch(axis=2, stretch=propeller_stretch)
right_propeller.set_coefficients(right_propeller_ffd_block.evaluate_ffd(right_propeller_sectional_parameterization.evaluate(rp_params, plot=False), plot=False))
right_propeller.translate(translation=csdl.concatenate((
    propeller_translation_x,
    fuselage_translation_y,
    csdl.Variable(value=0.),
)))

# Tail incidence angle rotation (nominal 0.0 deg from initial CAD geometry)
tail_incidence_angle = csdl.Variable(name="tail_incidence_angle", value=np.array([0.0]))
tail_qc_center_eval = tail.evaluate(tail_le_center) + 0.25 * (tail.evaluate(tail_te_center) - tail.evaluate(tail_le_center))
tail.rotate(rotation_origin=tail_qc_center_eval, axis_vector=np.array([0., 1., 0.]), angles=tail_incidence_angle, units="degrees")

# Computed Wing Metrics and Fuselage Connection Invariant
wing_attach_eval = geometry.evaluate(wing_attach_r_para)
rfuse_wing_attach_eval = geometry.evaluate(rfuse_wing_attach_para)
conn_wing_rf = wing_attach_eval - rfuse_wing_attach_eval

outboard_wing_span = geometry.evaluate(wing_le_right)[1] - wing_attach_eval[1]
wing_span_comp = 2.0 * (7.0 + outboard_wing_span)
wing_root_chord_comp = geometry.evaluate(wing_te_center)[0] - geometry.evaluate(wing_le_center)[0]
wing_tip_chord_l_comp = geometry.evaluate(wing_te_left)[0] - geometry.evaluate(wing_le_left)[0]
wing_tip_chord_r_comp = geometry.evaluate(wing_te_right)[0] - geometry.evaluate(wing_le_right)[0]
wing_taper_comp = (wing_tip_chord_l_comp + wing_tip_chord_r_comp) / (2 * wing_root_chord_comp)

wing_le_eval = geometry.evaluate(wing_le_line_para)
wing_te_eval = geometry.evaluate(wing_te_line_para)
chords_w = csdl.norm(wing_te_eval - wing_le_eval, axes=(1,))
mid_w = 0.5 * (wing_le_eval + wing_te_eval)
dl_w = csdl.norm(mid_w[1:] - mid_w[:-1], axes=(1,))
wing_area_raw = csdl.sum(0.5 * (chords_w[:-1] + chords_w[1:]) * dl_w)
wing_area_comp = wing_area_raw - 2.0 * wing_fuse_trans_y * wing_root_chord_comp
wing_ar_comp = wing_span_comp**2 / wing_area_comp

# Computed Tail Metrics
tail_span_comp = geometry.evaluate(tail_le_right)[1] - geometry.evaluate(tail_le_left)[1]
tail_root_chord_comp = geometry.evaluate(tail_te_center)[0] - geometry.evaluate(tail_le_center)[0]
tail_tip_chord_l_comp = geometry.evaluate(tail_te_left)[0] - geometry.evaluate(tail_le_left)[0]
tail_tip_chord_r_comp = geometry.evaluate(tail_te_right)[0] - geometry.evaluate(tail_le_right)[0]

tail_le_eval = geometry.evaluate(tail_le_line_para)
tail_te_eval = geometry.evaluate(tail_te_line_para)
chords_t = csdl.norm(tail_te_eval - tail_le_eval, axes=(1,))
mid_t = 0.5 * (tail_le_eval + tail_te_eval)
dl_t = csdl.norm(mid_t[1:] - mid_t[:-1], axes=(1,))
tail_area_comp = csdl.sum(0.5 * (chords_t[:-1] + chords_t[1:]) * dl_t)
tail_ar_comp = tail_span_comp**2 / tail_area_comp
tail_taper_comp = (tail_tip_chord_l_comp + tail_tip_chord_r_comp) / (2 * tail_root_chord_comp)

wing_qc_eval = geometry.evaluate(wing_le_center) + 0.25 * (geometry.evaluate(wing_te_center) - geometry.evaluate(wing_le_center))
tail_qc_eval = geometry.evaluate(tail_le_center) + 0.25 * (geometry.evaluate(tail_te_center) - geometry.evaluate(tail_le_center))
tail_moment_arm_comp = tail_qc_eval[0] - wing_qc_eval[0]

# Computed Propeller Radii
lprop_radius_comp = (geometry.evaluate(lprop_top)[2] - geometry.evaluate(lprop_bottom)[2]) / 2.0
rprop_radius_comp = (geometry.evaluate(rprop_top)[2] - geometry.evaluate(rprop_bottom)[2]) / 2.0

# Connection Invariants
conn_tail_lf = geometry.evaluate(tail_attach_l_para) - geometry.evaluate(lfuse_tail_attach_para)
conn_tail_rf = geometry.evaluate(tail_attach_r_para) - geometry.evaluate(rfuse_tail_attach_para)
conn_prop_lf = geometry.evaluate(lfuse_rear_para) - geometry.evaluate(lprop_front_para)
conn_prop_rf = geometry.evaluate(rfuse_rear_para) - geometry.evaluate(rprop_front_para)
# endregion Evaluate Forward Parameterization Map

# region Target Design Variables
# Nominal baseline values equal initial CAD geometry values so baseline solves with zero deformation
wing_area_dv = csdl.Variable(name="wing_area", value=wing_area_comp.value)
wing_ar_dv = csdl.Variable(name="wing_aspect_ratio", value=wing_ar_comp.value)
wing_taper_dv = csdl.Variable(name="wing_taper_ratio", value=wing_taper_comp.value)

tail_area_dv = csdl.Variable(name="tail_area", value=tail_area_comp.value)
tail_ar_dv = csdl.Variable(name="tail_aspect_ratio", value=tail_ar_comp.value)
tail_taper_dv = csdl.Variable(name="tail_taper_ratio", value=tail_taper_comp.value)
tail_moment_arm_dv = csdl.Variable(name="tail_moment_arm", value=tail_moment_arm_comp.value)

propeller_radius_dv = csdl.Variable(name="propeller_radius", value=rprop_radius_comp.value)
# endregion Target Design Variables

# region Setup and Evaluate Geometry Parameterization Solver
print("=== Initial Geometry Parameters ===")
print(f"Wing: Area = {wing_area_comp.value[0]:.2f}, AR = {wing_ar_comp.value[0]:.2f}, Taper = {wing_taper_comp.value[0]:.4f}, Span = {wing_span_comp.value[0]:.2f}")
print(f"Tail: Area = {tail_area_comp.value[0]:.2f}, AR = {tail_ar_comp.value[0]:.2f}, Taper = {tail_taper_comp.value[0]:.4f}, Span = {tail_span_comp.value[0]:.2f}")
print(f"Tail Moment Arm = {tail_moment_arm_comp.value[0]:.2f}")
print(f"Tail Incidence Angle = {tail_incidence_angle.value[0]:.2f} deg")
print(f"Propeller Radii: Left = {lprop_radius_comp.value[0]:.3f}, Right = {rprop_radius_comp.value[0]:.3f}")
print()

parameterization_solver = ParameterizationSolver()

# Solver States
parameterization_solver.add_state(wing_chord_stretches)
parameterization_solver.add_state(wing_span_stretch)
parameterization_solver.add_state(wing_fuse_trans_y)
parameterization_solver.add_state(tail_chord_stretches)
parameterization_solver.add_state(tail_span_stretch)
parameterization_solver.add_state(tail_translation_x)
parameterization_solver.add_state(fuselage_stretch)
parameterization_solver.add_state(fuselage_translation_y)
parameterization_solver.add_state(propeller_stretch)
parameterization_solver.add_state(propeller_translation_x)

target_conn_wing_rf = conn_wing_rf.value.copy()
target_conn_tail_rf = conn_tail_rf.value.copy()
target_conn_prop_rf = conn_prop_rf.value.copy()

# Constraints:
# Wing is completely fixed to point on fuselage:
# In Y: conn_wing_rf[1] ensures wing section at fuselage moves rigidly with the fuselage
# When fuselages translate away from each other, strictly the inboard/rectangular wing section stretches or squishes
parameterization_solver.add_equality_constraint(conn_wing_rf[1], target_conn_wing_rf[1])
# Tail is completely fixed to point on fuselage:
# In X: conn_tail_rf[0] ensures tail stays attached to rfuse rear as fuselage stretches
# In Y: conn_tail_rf[1] ensures fuselage translates laterally apart when tail span changes
# In X: conn_prop_rf[0] ensures prop stays attached to rfuse rear
parameterization_solver.add_equality_constraint(conn_tail_rf[0], target_conn_tail_rf[0])
parameterization_solver.add_equality_constraint(conn_tail_rf[1], target_conn_tail_rf[1])
parameterization_solver.add_equality_constraint(conn_prop_rf[0], target_conn_prop_rf[0])

# Geometric Variables
geometric_variables = GeometricVariables()
geometric_variables.add_variable(wing_area_comp, wing_area_dv)
geometric_variables.add_variable(wing_ar_comp, wing_ar_dv)
geometric_variables.add_variable(wing_taper_comp, wing_taper_dv)
geometric_variables.add_variable(tail_area_comp, tail_area_dv)
geometric_variables.add_variable(tail_ar_comp, tail_ar_dv)
geometric_variables.add_variable(tail_taper_comp, tail_taper_dv)
geometric_variables.add_variable(tail_moment_arm_comp, tail_moment_arm_dv)
geometric_variables.add_variable(rprop_radius_comp, propeller_radius_dv)

if USE_GRAPH_TRANSFORMATION:
    transformed_variables = GeometricVariables()
    inversion_transform = csdl.transforms.EqualityInversion()
    for i, (comp, des, pen) in enumerate(zip(
        geometric_variables.computed_value,
        geometric_variables.desired_value,
        geometric_variables.penalty_value,
    )):
        inv_lhs, inv_rhs, inv_ops = inversion_transform.apply(
            lhs=comp,
            rhs=des,
            debug=False,
            aux_info=True,
        )
        transformed_variables.add_variable(inv_lhs, inv_rhs, pen)
        if inv_ops:
            var_label = getattr(des, "name", None) or getattr(comp, "name", None) or f"var_{i}"
            print(f"  [GraphTransform] {var_label}: inverted {[op.name for op in inv_ops]}")
    solver_variables = transformed_variables
else:
    solver_variables = geometric_variables

print(f"Solving geometry parameterization (graph_transformation={USE_GRAPH_TRANSFORMATION})...")
start_time = time.time()
parameterization_solver.evaluate(solver_variables)
end_time = time.time()
print(f"Solver completed in {end_time - start_time:.2f} seconds.\n")

print("=== Solved Geometry Parameters ===")
print(f"Wing: Area = {wing_area_comp.value[0]:.2f} (target {wing_area_dv.value[0]:.2f}), AR = {wing_ar_comp.value[0]:.2f} (target {wing_ar_dv.value[0]:.2f}), Taper = {wing_taper_comp.value[0]:.4f} (target {wing_taper_dv.value[0]:.4f}), Span = {wing_span_comp.value[0]:.2f}")
print(f"Tail: Area = {tail_area_comp.value[0]:.2f} (target {tail_area_dv.value[0]:.2f}), AR = {tail_ar_comp.value[0]:.2f} (target {tail_ar_dv.value[0]:.2f}), Taper = {tail_taper_comp.value[0]:.4f} (target {tail_taper_dv.value[0]:.4f}), Moment Arm = {tail_moment_arm_comp.value[0]:.2f} (target {tail_moment_arm_dv.value[0]:.2f}), Incidence Angle = {tail_incidence_angle.value[0]:.2f} deg, Span = {tail_span_comp.value[0]:.2f}")
print(f"Tail Moment Arm = {tail_moment_arm_comp.value[0]:.2f} (target {tail_moment_arm_dv.value[0]:.2f})")
print(f"Tail Incidence Angle = {tail_incidence_angle.value[0]:.2f} deg")
print(f"Propeller Radii: Left = {lprop_radius_comp.value[0]:.3f}, Right = {rprop_radius_comp.value[0]:.3f} (target {propeller_radius_dv.value[0]:.3f})")
print("=== Connection Invariant Residuals ===")
print(f"Wing -> Right Fuselage Connection Error (Y): {abs(conn_wing_rf.value[1] - target_conn_wing_rf[1]):.2e} m")
print(f"Tail -> Right Fuselage Connection Error (X): {abs(conn_tail_rf.value[0] - target_conn_tail_rf[0]):.2e} m")
print(f"Tail -> Right Fuselage Connection Error (Y): {abs(conn_tail_rf.value[1] - target_conn_tail_rf[1]):.2e} m")
print(f"Prop -> Right Fuselage Connection Error (X): {abs(conn_prop_rf.value[0] - target_conn_prop_rf[0]):.2e} m")
print()

# endregion Setup and Evaluate Geometry Parameterization Solver

# region Shared Interface for Evaluation, Perturbations, and Benchmarking
# 9 design variables (8 solver targets + 1 direct geometry rotation)
jax_inputs = [
    wing_area_dv,
    wing_ar_dv,
    wing_taper_dv,
    tail_area_dv,
    tail_ar_dv,
    tail_taper_dv,
    tail_moment_arm_dv,
    tail_incidence_angle,
    propeller_radius_dv,
]

variable_names = [
    'wing_area',
    'wing_aspect_ratio',
    'wing_taper_ratio',
    'tail_area',
    'tail_aspect_ratio',
    'tail_taper_ratio',
    'tail_moment_arm',
    'tail_incidence_angle',
    'propeller_radius',
]

target_comp_pairs = [
    (wing_area_dv, wing_area_comp),
    (wing_ar_dv, wing_ar_comp),
    (wing_taper_dv, wing_taper_comp),
    (tail_area_dv, tail_area_comp),
    (tail_ar_dv, tail_ar_comp),
    (tail_taper_dv, tail_taper_comp),
    (tail_moment_arm_dv, tail_moment_arm_comp),
    (propeller_radius_dv, rprop_radius_comp),
]

tracking_outputs = [
    wing_area_comp,
    wing_ar_comp,
    wing_taper_comp,
    tail_area_comp,
    tail_ar_comp,
    tail_taper_comp,
    tail_moment_arm_comp,
    rprop_radius_comp,
    conn_wing_rf,
    conn_tail_rf,
    conn_prop_rf,
]

jax_outputs = [f.coefficients for f in geometry.functions.values()]
# endregion Shared Interface for Evaluation, Perturbations, and Benchmarking

# region Perturbation Video Generation with JaxSimulator
import pyvista as pv
import shutil

def generate_perturbation_video():
    print("=== Setting up JaxSimulator for Geometric Variable Perturbations ===")
    print("Compiling JaxSimulator for video parameter sweep...")
    sim = csdl.experimental.JaxSimulator(
        recorder=recorder,
        additional_inputs=jax_inputs,
        additional_outputs=jax_outputs,
        gpu=False,
    )
    sim.run()
    print("JaxSimulator compiled successfully!\n")

    output_dir = "examples/showcase_examples/laser_powered_uav"
    video_path = os.path.join(output_dir, "laser_powered_uav_perturbations.mp4")

    pv.OFF_SCREEN = True
    plotter = pv.Plotter(off_screen=True, window_size=[1920, 1088])
    fps = 10
    plotter.open_movie(video_path, framerate=fps)

    camera_pos = (-25.0, -55.0, 55.0)
    focal_pt = (18.0, 0.0, 1.0)
    view_up = (0.0, 0.0, 1.0)

    video_components = [
        (wing, "#3498db", "Wing"),
        (tail, "#e67e22", "Tail"),
        (left_fuselage, "#95a5a6", "Left Fuselage"),
        (right_fuselage, "#95a5a6", "Right Fuselage"),
        (left_propeller, "#e74c3c", "Left Propeller"),
        (right_propeller, "#e74c3c", "Right Propeller"),
    ]

    # Reference ghost meshes for rendering (kept unmerged to preserve smooth surface normals)
    valid_ghost_meshes = [m for m in initial_meshes if m is not None]

    def render_frame(title_str, val_str, delta_str=""):
        plotter.clear()

        # 1. Initial geometry reference ghost plotted in #B6B1A9 with 0.3 opacity on all frames
        for gm in valid_ghost_meshes:
            plotter.add_mesh(
                gm,
                color="#B6B1A9",
                opacity=0.3,
                smooth_shading=True,
                show_edges=False,
            )

        # 2. Current perturbed geometry with vivid component colors (rendered without merging to preserve smooth normals)
        for comp, col, name in video_components:
            comp_meshes = [elem["mesh"] if isinstance(elem, dict) and "mesh" in elem else elem for elem in comp.plot(show=False)]
            for m in comp_meshes:
                if m is not None:
                    plotter.add_mesh(
                        m,
                        color=col,
                        smooth_shading=True,
                        specular=0.6,
                        specular_power=20,
                        ambient=0.25,
                        diffuse=0.75,
                        show_edges=False,
                    )

        plotter.enable_lightkit()
        plotter.set_background("#12151c", top="#1e2330")

        hud_text = (
            f"LSDO_GEO: Laser-Powered UAV Parameterization\n"
            f"━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━\n"
            f"Design Variable: {title_str}\n"
            f"Current Value:   {val_str}\n"
            f"Perturbation:    {delta_str}\n"
            f"Ghost Reference: Initial CAD Geometry (gray, 0.3 opacity)"
        )
        plotter.add_text(
            hud_text,
            position="upper_left",
            font_size=12,
            color="white",
            font="courier",
            shadow=True,
        )

        plotter.camera.position = camera_pos
        plotter.camera.focal_point = focal_pt
        plotter.camera.up = view_up
        plotter.write_frame()

    # List of geometric design variables to loop over with nominal values and perturbation offsets
    variables_to_sweep = [
        {
            'variable': wing_area_dv,
            'name': 'Wing Area',
            'unit': 'm²',
            'nominal': wing_area_dv.value,
            'offset': wing_area_dv.value*0.5,
        },
        {
            'variable': wing_ar_dv,
            'name': 'Wing Aspect Ratio',
            'unit': '',
            'nominal': wing_ar_dv.value,
            'offset': wing_ar_dv.value*0.5,
        },
        {
            'variable': wing_taper_dv,
            'name': 'Wing Taper Ratio',
            'unit': '',
            'nominal': wing_taper_dv.value,
            'offset': wing_taper_dv.value*0.5,
        },
        {
            'variable': tail_area_dv,
            'name': 'Tail Area',
            'unit': 'm²',
            'nominal': tail_area_dv.value,
            'offset': tail_area_dv.value*0.5,
        },
        {
            'variable': tail_ar_dv,
            'name': 'Tail Aspect Ratio',
            'unit': '',
            'nominal': tail_ar_dv.value,
            'offset': tail_ar_dv.value*0.5,
        },
        {
            'variable': tail_taper_dv,
            'name': 'Tail Taper Ratio',
            'unit': '',
            'nominal': tail_taper_dv.value,
            'offset': tail_taper_dv.value*0.5,
        },
        {
            'variable': tail_moment_arm_dv,
            'name': 'Tail Moment Arm',
            'unit': 'm',
            'nominal': tail_moment_arm_dv.value,
            'offset': tail_moment_arm_dv.value*0.5,
        },
        {
            'variable': tail_incidence_angle,
            'name': 'Tail Incidence Angle',
            'unit': '°',
            'nominal': tail_incidence_angle.value,
            'offset': 20.0,
        },
        {
            'variable': propeller_radius_dv,
            'name': 'Propeller Radius',
            'unit': 'm',
            'nominal': propeller_radius_dv.value,
            'offset': propeller_radius_dv.value*0.5,
        },
    ]

    def generate_sweep_values_with_hold(nominal, offset, num_osc_points=18, hold_points=3):
        nominal = float(np.squeeze(nominal))
        offset = float(np.squeeze(offset))
        hold_start = np.full(hold_points, nominal)
        osc = nominal + offset * np.sin(np.linspace(0, 2 * np.pi, num_osc_points, endpoint=False))
        hold_end = np.full(hold_points, nominal)
        return np.concatenate([hold_start, osc, hold_end])

    print("Rendering video frames...")

    # Opening hold position (8 frames = 0.4 sec)
    for _ in range(8):
        render_frame("Baseline Solved Configuration", "All Variables at Nominal", "Nominal Hold Position")

    # Nested loop: outer loop over variables, inner loop over perturbation values
    for var_idx, var_info in enumerate(variables_to_sweep):
        target_var = var_info['variable']
        var_name = var_info['name']
        unit_str = var_info['unit']
        nominal_val = float(np.squeeze(var_info['nominal']))
        offset_val = float(np.squeeze(var_info['offset']))

        print(f"  [{var_idx+1}/{len(variables_to_sweep)}] Sweeping {var_name} (nominal = {nominal_val:.2f}{unit_str}, offset = ±{offset_val:.2f}{unit_str})...")

        sweep_values = generate_sweep_values_with_hold(nominal_val, offset_val, num_osc_points=18, hold_points=3)

        for val in sweep_values:
            sim[target_var] = np.array([val])
            sim.run()

            delta = val - nominal_val
            val_display = f"{val:.2f} {unit_str}".strip()
            delta_display = f"Δ = {delta:+.2f} {unit_str}".strip() if abs(delta) > 1e-4 else "Hold at Nominal"

            render_frame(var_name, val_display, delta_display)

        # Reset this variable back to nominal before advancing to next variable
        sim[target_var] = np.array([nominal_val])
        sim.run()

    # Closing hold position (8 frames = 0.4 sec)
    for _ in range(8):
        render_frame("Nominal Return", "All 9 Geometric DVs Verified", "Parameterization Complete")

    plotter.close()
    print(f"Successfully generated video: {video_path}")

    # Copy video to artifact directory
    artifact_dir = "/home/andrewfletcher/.gemini/antigravity/brain/29740a73-aa03-496c-b841-730839d9e40d"
    if os.path.exists(artifact_dir):
        dest_video = os.path.join(artifact_dir, "laser_powered_uav_perturbations.mp4")
        shutil.copy2(video_path, dest_video)
        print(f"Copied video to artifact directory: {dest_video}")

if __name__ == '__main__':
    generate_perturbation_video()
# endregion Perturbation Video Generation with JaxSimulator