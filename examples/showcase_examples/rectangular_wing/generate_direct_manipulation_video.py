"""
Generates a short animation smoothly perturbing the two Direct Manipulation
design variables (`wing_tip_y_dv` and `root_te_x_dv`) and visualizing the
two attached pilot points on the deformed wing geometry.

Output:
  direct_manipulation_pilot_points.mp4
"""

import os
os.environ["JAX_PLATFORMS"] = "cpu"
import sys
import numpy as np
import csdl_alpha as csdl
import lsdo_function_spaces as lfs
import lsdo_geo as lg
import pyvista as pv


def _build_direct_manipulation_geometry_sim():
    """Builds a lightweight CSDL/JAX simulator for the Direct Manipulation geometry."""
    recorder = csdl.Recorder(inline=True)
    recorder.start()

    script_dir = os.path.dirname(os.path.abspath(__file__))
    repo_root = os.path.abspath(os.path.join(script_dir, "..", "..", ".."))
    geom_path = os.path.join(
        repo_root, "examples", "example_geometries", "rectangular_wing", "rectangular_wing_naca0012_10ar.stp"
    )
    if not os.path.exists(geom_path):
        geom_path = os.path.join(
            repo_root, "examples", "example_geometries", "rectangular_wing_naca0012_10ar.stp"
        )

    geometry = lg.import_geometry(geom_path, parallelize=False)

    # Match spanwise control-point refinement used in ex_rectangular_wing_aero_shape_optimization.py
    num_spanwise_cp_target = 15
    for idx in list(geometry.functions.keys()):
        function = geometry.functions[idx]
        coeffs = function.coefficients.value if hasattr(function.coefficients, "value") else function.coefficients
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
            new_degree = (min(2, num_spanwise_cp_target - 1), orig_degree[1])
        else:
            n_chord = coeffs.shape[0]
            new_coeffs = np.zeros((n_chord, num_spanwise_cp_target, 3))
            for j in range(n_chord):
                for k in range(3):
                    new_coeffs[j, :, k] = np.linspace(coeffs[j, 0, k], coeffs[j, -1, k], num_spanwise_cp_target)
            new_shape = (n_chord, num_spanwise_cp_target)
            new_degree = (orig_degree[0], min(2, num_spanwise_cp_target - 1))

        new_space = lfs.BSplineSpace(
            num_parametric_dimensions=2,
            degree=new_degree,
            coefficients_shape=new_shape,
        )
        geometry.functions[idx] = lfs.Function(space=new_space, coefficients=new_coeffs)

    geometry = lg.Geometry(
        functions=geometry.functions,
        function_names=geometry.function_names,
        name=geometry.name,
        space=geometry.space,
    )

    # Project pilot points and span/chord reference points
    wing_tip_pilot = geometry.project(np.array([0.0, 5.0, 0.0]))
    root_te_pilot = geometry.project(np.array([1.0, 0.0, 0.0]))
    leading_edge_left = geometry.project(np.array([0.0, -5.0, 0.0]))
    leading_edge_center = geometry.project(np.array([0.0, 0.0, 0.0]))

    # FFD block + sectional parameterization
    num_ffd_sections = 2
    ffd_block = lg.construct_ffd_block_around_entities(
        entities=geometry,
        num_coefficients=(2, num_ffd_sections, 2),
        degree=(1, 1, 1),
    )
    ffd_sectional_parameterization = lg.SectionalParameterization(
        name="ffd_sectional_parameterization",
        parameterized_points=ffd_block.coefficients,
        principal_parametric_dimension=1,
    )

    wing_tip_y_dv = csdl.Variable(shape=(1,), value=np.array([5.0]))
    root_te_x_dv = csdl.Variable(shape=(1,), value=np.array([1.0]))

    chord_stretch_state = csdl.Variable(value=0.0)
    span_stretch_state = csdl.Variable(value=0.0)

    space_linear_2 = lfs.BSplineSpace(num_parametric_dimensions=1, degree=1, coefficients_shape=(2,))
    chord_b_spline = lfs.Function(
        space=space_linear_2,
        coefficients=csdl.expand(chord_stretch_state, (num_ffd_sections,)),
    )
    wingspan_b_spline = lfs.Function(
        space=space_linear_2,
        coefficients=csdl.concatenate([-span_stretch_state, span_stretch_state]),
    )

    param_inputs = np.linspace(0.0, 1.0, num_ffd_sections).reshape((-1, 1))
    sectional_parameters = lg.SectionalParameters()
    sectional_parameters.add_stretch(axis=0, stretch=chord_b_spline.evaluate(param_inputs))
    sectional_parameters.add_translation(axis=1, translation=wingspan_b_spline.evaluate(param_inputs))

    ffd_coeffs = ffd_sectional_parameterization.evaluate(sectional_parameters, plot=False)
    geometry.set_coefficients(ffd_block.evaluate_ffd(coefficients=ffd_coeffs, plot=False))

    # Implicit parameterization solver enforcing the two pilot point locations
    wing_tip_pilot_y = geometry.evaluate(wing_tip_pilot)[1]
    root_te_pilot_x = geometry.evaluate(root_te_pilot)[0]

    geometry_solver = lg.ParameterizationSolver()
    geometry_solver.add_state(chord_stretch_state)
    geometry_solver.add_state(span_stretch_state)

    geometric_variables = lg.GeometricVariables()
    geometric_variables.add_variable(wing_tip_pilot_y, wing_tip_y_dv, penalty_value=None)
    geometric_variables.add_variable(root_te_pilot_x, root_te_x_dv, penalty_value=None)
    geometry_solver.evaluate(geometric_variables)

    wing_tip_pilot_xyz = geometry.evaluate(wing_tip_pilot, plot=False)
    root_te_pilot_xyz = geometry.evaluate(root_te_pilot, plot=False)
    le_left_xyz = geometry.evaluate(leading_edge_left, plot=False)
    le_center_xyz = geometry.evaluate(leading_edge_center, plot=False)

    wingspan = wing_tip_pilot_xyz[1] - le_left_xyz[1]
    chord_root = root_te_pilot_xyz[0] - le_center_xyz[0]
    planform_area = wingspan * chord_root
    aspect_ratio = wingspan / chord_root

    geom_coeffs = [func.coefficients for func in geometry.functions.values()]
    jax_sim = csdl.experimental.JaxSimulator(
        recorder=recorder,
        additional_inputs=[wing_tip_y_dv, root_te_x_dv],
        additional_outputs=[
            wing_tip_pilot_xyz,
            root_te_pilot_xyz,
            planform_area,
            aspect_ratio,
        ] + geom_coeffs,
        gpu=False,
    )

    return jax_sim, geometry, wing_tip_y_dv, root_te_x_dv, wing_tip_pilot_xyz, root_te_pilot_xyz, planform_area, aspect_ratio


def _smooth_keyframe_trajectory():
    """
    Returns (tip_y_seq, root_te_x_seq, phase_labels) for a ~6-second smooth perturbation
    sequence at 24 fps (144 frames).
    """
    def ease_segment(v0, v1, n):
        t = np.linspace(0.0, 1.0, n, endpoint=False)
        s = 0.5 * (1.0 - np.cos(np.pi * t))
        return v0 + (v1 - v0) * s

    # Phase 1: Perturb wing tip y-coordinate (root TE x fixed at 1.0)
    y_p1 = np.concatenate([
        ease_segment(5.0, 6.5, 12),
        ease_segment(6.5, 3.6, 14),
        ease_segment(3.6, 5.0, 10),
    ])
    x_p1 = np.full_like(y_p1, 1.0)
    lbl_p1 = ["Phase 1: Perturbing Wing Tip Pilot (y DV)"] * len(y_p1)

    # Phase 2: Perturb root TE x-coordinate (wing tip y fixed at 5.0)
    x_p2 = np.concatenate([
        ease_segment(1.0, 1.45, 12),
        ease_segment(1.45, 0.72, 14),
        ease_segment(0.72, 1.0, 10),
    ])
    y_p2 = np.full_like(x_p2, 5.0)
    lbl_p2 = ["Phase 2: Perturbing Root TE Pilot (x DV)"] * len(x_p2)

    # Phase 3: Simultaneous perturbation through optimal AR=15, S=10 point (6.124, 0.908)
    y_p3 = np.concatenate([
        ease_segment(5.0, 6.1237, 12),
        ease_segment(6.1237, 4.0, 12),
        ease_segment(4.0, 5.0, 10),
    ])
    x_p3 = np.concatenate([
        ease_segment(1.0, 0.9082, 12),
        ease_segment(0.9082, 1.25, 12),
        ease_segment(1.25, 1.0, 10),
    ])
    lbl_p3 = ["Phase 3: Coupled Pilot Point Manipulation"] * len(y_p3)

    tip_y_seq = np.concatenate([y_p1, y_p2, y_p3, np.array([5.0])])
    root_x_seq = np.concatenate([x_p1, x_p2, x_p3, np.array([1.0])])
    labels = lbl_p1 + lbl_p2 + lbl_p3 + ["Baseline Geometry"]
    return tip_y_seq, root_x_seq, labels


def generate_video(output_filename="direct_manipulation_pilot_points.mp4", fps=20, preview_only=False):
    script_dir = os.path.dirname(os.path.abspath(__file__))
    video_path = os.path.join(script_dir, output_filename)
    preview_path = os.path.join(script_dir, "direct_manipulation_pilot_points_preview.png")

    (
        jax_sim,
        geometry,
        wing_tip_y_dv,
        root_te_x_dv,
        wing_tip_pilot_xyz,
        root_te_pilot_xyz,
        planform_area,
        aspect_ratio,
    ) = _build_direct_manipulation_geometry_sim()

    tip_y_seq, root_x_seq, phase_labels = _smooth_keyframe_trajectory()
    num_frames = len(tip_y_seq)

    pv.OFF_SCREEN = True
    plotter = pv.Plotter(off_screen=True, window_size=[1600, 896])
    plotter.set_background("#f5f7fa")
    if not preview_only:
        plotter.open_movie(video_path, framerate=fps)

    # Pull back and center at (0.5, 0.0, 0.0) so both wingtips and labels fit with margin
    camera_pos = (9.5, 9.5, 11.5)
    camera_focal = (0.5, 0.0, 0.0)
    camera_up = (0.0, 0.0, 1.0)

    c_tip = "#e63946"   # Bright Red for wing tip pilot
    c_root = "#ffb703"  # Bright Amber/Gold for root TE pilot (high contrast vs blue wing)

    frame_indices = [12] if preview_only else range(num_frames)
    print(f"Rendering {len(frame_indices)} frames ({num_frames/fps:.1f}s @ {fps} fps) to {video_path}...")
    for frame_idx in frame_indices:
        ty = float(tip_y_seq[frame_idx])
        rx = float(root_x_seq[frame_idx])

        jax_sim[wing_tip_y_dv] = np.array([ty])
        jax_sim[root_te_x_dv] = np.array([rx])
        jax_sim.run()

        tip_xyz = np.asarray(jax_sim[wing_tip_pilot_xyz], dtype=float).reshape(3)
        root_xyz = np.asarray(jax_sim[root_te_pilot_xyz], dtype=float).reshape(3)
        s_val = float(jax_sim[planform_area][0])
        ar_val = float(jax_sim[aspect_ratio][0])

        plotter.clear()

        # Render deformed wing surface
        plotting_elements = geometry.plot(show=False)
        for element in plotting_elements:
            if isinstance(element, dict) and "mesh" in element:
                kwargs = dict(element.get("kwargs", {}))
                kwargs.setdefault("color", "#4a7c9b")
                kwargs.setdefault("opacity", 0.92)
                plotter.add_mesh(element["mesh"], **kwargs)
            elif isinstance(element, tuple) and len(element) == 2:
                mesh, kwargs = element
                kw = dict(kwargs)
                kw["color"] = "#4a7c9b"
                kw["opacity"] = 0.92
                plotter.add_mesh(mesh, **kw)
            elif isinstance(element, pv.Actor):
                plotter.add_actor(element)
            elif isinstance(element, pv.DataSet):
                plotter.add_mesh(element, color="#4a7c9b", opacity=0.92)

        # Render coordinate reference guide lines for the pilot DVs
        tip_guide = pv.Line((tip_xyz[0] - 0.8, tip_xyz[1], 0.0), (tip_xyz[0] + 1.8, tip_xyz[1], 0.0))
        plotter.add_mesh(tip_guide, color=c_tip, line_width=3.0, opacity=0.8)

        root_guide = pv.Line((root_xyz[0], -7.0, 0.0), (root_xyz[0], 7.0, 0.0))
        plotter.add_mesh(root_guide, color=c_root, line_width=3.0, opacity=0.8)

        # Render the two pilot point spheres
        tip_sphere = pv.Sphere(radius=0.22, center=tip_xyz)
        root_sphere = pv.Sphere(radius=0.22, center=root_xyz)
        plotter.add_mesh(tip_sphere, color=c_tip, smooth_shading=True)
        plotter.add_mesh(root_sphere, color=c_root, smooth_shading=True)

        # Point labels positioned inward/upward so they never clip off edges
        label_pts = np.vstack([
            tip_xyz + np.array([0.0, -0.8, 0.45]),
            root_xyz + np.array([0.4, 0.0, 0.45]),
        ])
        plotter.add_point_labels(
            label_pts,
            [
                f"Wing Tip Pilot (y = {tip_xyz[1]:.2f} m)",
                f"Root TE Pilot (x = {root_xyz[0]:.2f} m)",
            ],
            font_size=13,
            text_color="#111111",
            shape_color="white",
            shape_opacity=0.88,
            show_points=False,
            always_visible=True,
        )

        # HUD overlay
        plotter.add_text(
            f"Direct Manipulation (Implicit Pilot Points)\n"
            f"{phase_labels[frame_idx]}\n"
            f"wing_tip_y_dv = {ty:.2f} m,  root_te_x_dv = {rx:.2f} m\n"
            f"AR = {ar_val:.2f},  S_ref = {s_val:.2f} m^2",
            position="upper_left",
            font_size=11,
            color="#111111",
        )

        plotter.add_axes(color="#222222")
        plotter.camera.position = camera_pos
        plotter.camera.focal_point = camera_focal
        plotter.camera.up = camera_up

        if not preview_only:
            plotter.write_frame()
        if frame_idx == 12:
            plotter.screenshot(preview_path)

    plotter.close()
    if not preview_only:
        print(f"Video saved to:   {video_path}")
    print(f"Preview saved to: {preview_path}")
    return video_path, preview_path


if __name__ == "__main__":
    preview = "--preview" in sys.argv
    generate_video(preview_only=preview)
