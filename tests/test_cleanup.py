"""Tests for 3D geometry diagnostics, cleanup, CFD characterization, and CLI."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import trimesh

from geometry_cleanup import (
    AirfoilSimConfig,
    CleanupConfig,
    GeometryCleanupTUI,
    LBMConfig,
    SupersonicConfig,
    build_compatibility_report,
    characterize_cfd,
    cleanup_mesh,
    compute_frontal_area,
    detect_unit,
    export_airfoil_csv,
    export_ansys_designmodeler,
    export_ansys_spaceclaim,
    generate_pdf_report,
    inspect_mesh,
    load_airfoil,
    mesh_to_upright_mask,
    run_airfoil_simulation,
    save_airfoil_flow_image,
    save_lbm_preview,
    save_supersonic_preview,
)
from geometry_cleanup.cli import main


def test_clean_box_reports_cfd_fea_ready() -> None:
    box = trimesh.creation.box(extents=(2.0, 2.0, 2.0))
    report = inspect_mesh(box)

    assert report.is_watertight
    assert report.is_winding_consistent
    assert report.boundary_edge_count == 0
    assert report.non_manifold_edge_count == 0
    assert report.degenerate_face_count == 0
    assert report.is_cfd_fea_ready
    assert np.isclose(report.volume or 0.0, 8.0)


def test_cleanup_repairs_hole_flipped_normals_and_degenerate_face() -> None:
    box = trimesh.creation.box(extents=(1.0, 1.0, 1.0))
    vertices = box.vertices.copy()
    faces = box.faces.copy()

    # Flip winding on two faces and drop one face to create an open hole
    faces[0] = faces[0][::-1]
    faces[1] = faces[1][::-1]
    faces_with_hole = faces[:-1]

    # Inject a zero-area degenerate triangle
    degenerate = np.array([[0, 0, 1]])
    corrupted_faces = np.vstack([faces_with_hole, degenerate])
    corrupted = trimesh.Trimesh(vertices=vertices, faces=corrupted_faces, process=False)

    result = cleanup_mesh(corrupted)

    assert not result.before.is_cfd_fea_ready
    assert result.after.is_watertight
    assert result.after.is_winding_consistent
    assert result.after.degenerate_face_count == 0
    assert result.after.is_cfd_fea_ready
    assert np.isclose(result.after.volume or 0.0, 1.0)


def test_cleanup_keep_largest_component_unit_and_ground_alignment() -> None:
    main_box = trimesh.creation.box(extents=(1000.0, 1000.0, 1000.0))
    main_box.apply_translation((500.0, -300.0, 200.0))
    stray_shard = trimesh.creation.icosphere(subdivisions=0, radius=5.0)
    stray_shard.apply_translation((2500.0, 0.0, 0.0))
    combined = trimesh.util.concatenate([main_box, stray_shard])

    assert detect_unit(combined.extents) == "mm"

    config = CleanupConfig(
        unit="mm",
        keep_largest_component=True,
        center_xy_ground_z=True,
    )
    result = cleanup_mesh(combined, config=config)

    assert result.before.component_count == 2
    assert result.after.component_count == 1
    assert result.after.is_cfd_fea_ready
    assert np.isclose(result.after.volume or 0.0, 1.0)
    assert np.allclose(result.after.bounds_min, (-0.5, -0.5, 0.0), atol=1e-5)
    assert np.allclose(result.after.bounds_max, (0.5, 0.5, 1.0), atol=1e-5)


def test_cleanup_decimation_and_cfd_characterization() -> None:
    sphere = trimesh.creation.icosphere(subdivisions=3, radius=1.0)
    assert len(sphere.faces) > 200

    result = cleanup_mesh(sphere, CleanupConfig(target_faces=120, center_xy_ground_z=True))
    assert result.after.face_count <= 130
    assert result.after.is_watertight

    box = trimesh.creation.box(extents=(2.0, 1.0, 1.0))
    frontal = compute_frontal_area(box, flow_axis="x", grid_resolution=100)
    assert np.isclose(frontal, 1.0, rtol=0.05)

    metrics = characterize_cfd(box, flow_axis="x", grid_resolution=100)
    assert metrics["characteristic_length_m"] == 1.0
    assert metrics["recommended_domain_box_m"]["x_max"] == 12.0
    assert metrics["recommended_domain_box_m"]["z_min"] == 0.0


def test_cli_inspect_and_repair_with_metrics_roundtrip(tmp_path: Path, capsys) -> None:
    input_stl = tmp_path / "broken.stl"
    output_stl = tmp_path / "repaired.stl"
    metrics_json = tmp_path / "metrics.json"

    box = trimesh.creation.box(extents=(1000.0, 1000.0, 1000.0))
    open_box = trimesh.Trimesh(vertices=box.vertices, faces=box.faces[:-1], process=False)
    open_box.export(input_stl)

    assert main(["inspect", str(input_stl), "--json"]) == 0
    inspect_out = json.loads(capsys.readouterr().out)
    assert inspect_out["is_watertight"] is False

    assert (
        main(
            [
                "repair",
                str(input_stl),
                str(output_stl),
                "--unit",
                "mm",
                "--center-ground",
                "--flow-axis",
                "x",
                "--metrics-out",
                str(metrics_json),
                "--json",
            ]
        )
        == 0
    )
    repair_out = json.loads(capsys.readouterr().out)
    assert output_stl.exists()
    assert metrics_json.exists()
    assert repair_out["after"]["is_cfd_fea_ready"] is True
    assert np.isclose(repair_out["cfd_metrics"]["volume_m3"], 1.0, atol=1e-3)


def test_tui_import_inspect_repair_and_reports(tmp_path: Path) -> None:
    from rich.console import Console

    models_dir = tmp_path / "models"
    models_dir.mkdir()
    sample_stl = models_dir / "part.stl"

    box = trimesh.creation.box(extents=(1000.0, 500.0, 500.0))
    open_box = trimesh.Trimesh(vertices=box.vertices, faces=box.faces[:-1], process=False)
    open_box.export(sample_stl)

    # Scripted TUI session:
    # 1 -> import #1 -> 2 -> inspect (x)
    # -> 3 -> repair (mm, x, skip decimation, no keep_largest, center)
    # -> 4 -> view report #1 -> 0 exit
    responses = iter(["1", "1", "2", "x", "3", "mm", "x", "", "n", "y", "4", "1", "0"])
    console = Console(record=True, width=120)
    tui = GeometryCleanupTUI(
        base_dir=tmp_path,
        console=console,
        input_fn=lambda _prompt: next(responses),
    )

    assert tui.run() == 0
    assert (models_dir / "part_cfd_ready.stl").exists()
    assert (models_dir / "part_cfd_metrics.json").exists()
    assert tui.active_report is not None
    assert tui.active_report.is_cfd_fea_ready is True


def test_lbm_front_upright_flow_preview(tmp_path: Path, capsys) -> None:
    box = trimesh.creation.box(extents=(0.5, 0.8, 1.2))
    mask = mesh_to_upright_mask(box, nx=120, ny=60, view="front")
    assert mask.shape == (60, 120)
    assert mask.any()

    out_png = tmp_path / "lbm_preview.png"
    res = save_lbm_preview(
        box,
        out_png,
        config=LBMConfig(
            nx=120,
            ny=60,
            timesteps=60,
            view="front",
            live_plot=False,
            gif_frame_interval=15,
        ),
    )
    assert out_png.exists() and out_png.stat().st_size > 0
    assert res.output_gif is not None and res.output_gif.exists()
    from PIL import Image

    with Image.open(res.output_gif) as gif_img:
        assert getattr(gif_img, "n_frames", 1) > 1
    assert np.isfinite(res.speed).all()

    input_stl = tmp_path / "model.stl"
    cli_png = tmp_path / "cli_lbm.png"
    box.export(input_stl)
    assert (
        main(
            [
                "flow-preview",
                str(input_stl),
                str(cli_png),
                "--nx",
                "100",
                "--ny",
                "50",
                "--timesteps",
                "40",
                "--gif-interval",
                "10",
                "--json",
            ]
        )
        == 0
    )
    payload = json.loads(capsys.readouterr().out)
    assert cli_png.exists()
    assert payload["output_gif"] is not None and Path(payload["output_gif"]).exists()
    assert payload["view"] == "front"
    assert payload["obstacle_cells"] > 0


def test_lbm_side_view_facing_orientation() -> None:
    cone = trimesh.creation.cone(radius=0.4, height=1.2, sections=24)
    # Rotate cone so its axis lies along X (asymmetric left vs right in side view)
    rot = trimesh.transformations.rotation_matrix(np.pi / 2.0, [0.0, 1.0, 0.0])
    cone.apply_transform(rot)

    mask_left = mesh_to_upright_mask(cone, nx=140, ny=70, view="side", side_facing="left")
    mask_right = mesh_to_upright_mask(cone, nx=140, ny=70, view="side", side_facing="right")
    assert mask_left.any() and mask_right.any()
    assert not np.array_equal(mask_left, mask_right)

    # In left-facing mode, the left side of the obstacle should be narrower than the right side
    cols_left = np.where(mask_left.any(axis=0))[0]
    mid_l = (cols_left[0] + cols_left[-1]) // 2
    assert mask_left[:, cols_left[0] : mid_l].sum() < mask_left[:, mid_l : cols_left[-1] + 1].sum()

    # In right-facing mode, the right side of the obstacle should be narrower than the left side
    cols_right = np.where(mask_right.any(axis=0))[0]
    mid_r = (cols_right[0] + cols_right[-1]) // 2
    assert (
        mask_right[:, mid_r : cols_right[-1] + 1].sum()
        < mask_right[:, cols_right[0] : mid_r].sum()
    )


def test_supersonic_shock_preview(tmp_path: Path, capsys) -> None:
    cone = trimesh.creation.cone(radius=0.35, height=1.0, sections=24)
    rot = trimesh.transformations.rotation_matrix(np.pi / 2.0, [0.0, 1.0, 0.0])
    cone.apply_transform(rot)

    out_png = tmp_path / "shock_preview.png"
    res = save_supersonic_preview(
        cone,
        out_png,
        config=SupersonicConfig(
            nx=120,
            ny=60,
            mach=2.0,
            timesteps=60,
            view="side",
            side_facing="left",
            live_plot=False,
            gif_frame_interval=20,
        ),
    )
    assert out_png.exists() and out_png.stat().st_size > 0
    assert res.output_gif is not None and res.output_gif.exists()
    assert np.isfinite(res.schlieren[~res.obstacle_mask]).all()
    assert float(np.nanmax(res.mach_field)) >= 1.5

    input_stl = tmp_path / "cone.stl"
    cli_png = tmp_path / "cli_shock.png"
    cone.export(input_stl)
    assert (
        main(
            [
                "shock-preview",
                str(input_stl),
                str(cli_png),
                "--nx",
                "100",
                "--ny",
                "50",
                "--mach",
                "2.2",
                "--timesteps",
                "40",
                "--gif-interval",
                "15",
                "--json",
            ]
        )
        == 0
    )
    payload = json.loads(capsys.readouterr().out)
    assert cli_png.exists()
    assert payload["output_gif"] is not None and Path(payload["output_gif"]).exists()
    assert payload["mach_inlet"] == 2.2
    assert payload["obstacle_cells"] > 0


def test_bento_gui_window_smoke(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication

    from geometry_cleanup.gui import GeometryCleanupWindow

    app = QApplication.instance() or QApplication([])
    win = GeometryCleanupWindow(base_dir=tmp_path)
    box = trimesh.creation.box(extents=(10.0, 20.0, 30.0))
    stl_path = tmp_path / "box.stl"
    box.export(stl_path)

    report = inspect_mesh(box)
    metrics = characterize_cfd(box, source_file=stl_path, flow_axis="x")
    compat = build_compatibility_report(box, report)
    assert any(s["status"] == "COMPATIBLE" for s in compat["solvers"])

    pdf_out = tmp_path / "box_cfd_report.pdf"
    generate_pdf_report(pdf_out, "box.stl", report, metrics, compat)
    assert pdf_out.exists() and pdf_out.stat().st_size > 0

    win._on_model_loaded((stl_path, box, report, metrics, compat))

    assert "box.stl" in win.model_badge.text()
    assert win.kpi_faces.text() == str(report.face_count)
    assert win.lbl_orient_preview.pixmap() is not None
    win._switch_viz_tab(2)
    assert win.viz_stack.currentIndex() == 2
    assert "ANSYS Fluent" in win.txt_compat.toPlainText()
    win._switch_viz_tab(3)
    assert win.viz_stack.currentIndex() == 3
    win.close()
    app.processEvents()


def test_top_view_and_rotation_mask() -> None:
    cone = trimesh.creation.cone(radius=0.35, height=1.2, sections=24)
    rot = trimesh.transformations.rotation_matrix(np.pi / 2.0, [0.0, 1.0, 0.0])
    cone.apply_transform(rot)

    mask_top = mesh_to_upright_mask(cone, nx=160, ny=80, view="top", rotation_deg=0.0)
    mask_rot = mesh_to_upright_mask(cone, nx=160, ny=80, view="top", rotation_deg=35.0)
    assert mask_top.shape == (80, 160)
    assert mask_top.any() and mask_rot.any()
    assert not np.array_equal(mask_top, mask_rot)


def test_naca_airfoil_db_export_sim_and_gui(tmp_path: Path, monkeypatch) -> None:
    foil = load_airfoil("2412", cache_dir=tmp_path, fetch_web=False)
    assert foil.name == "NACA 2412"
    assert 11.0 <= foil.max_thickness_pct <= 13.0
    assert np.allclose(foil.coords[0], foil.coords[-1])

    dm_txt = export_ansys_designmodeler(foil.coords, tmp_path / "naca2412_dm.txt", chord=1.5)
    sc_txt = export_ansys_spaceclaim(foil.coords, tmp_path / "naca2412_sc.txt", chord=1.5)
    csv_f = export_airfoil_csv(foil.coords, tmp_path / "naca2412.csv", chord=1.5)
    dm_lines = dm_txt.read_text(encoding="ascii").strip().splitlines()
    assert dm_lines[-1].startswith("1\t0\t")
    assert sc_txt.read_text(encoding="ascii").startswith("3d=true\npolyline=false\nfit=false")
    assert csv_f.read_text(encoding="utf-8").startswith("x,y,z")

    seen_steps: list[int] = []
    sim_res = run_airfoil_simulation(
        foil,
        config=AirfoilSimConfig(
            regime="supersonic",
            nx=180,
            ny=80,
            chord_cells=60,
            aoa_deg=4.0,
            mach=2.0,
            timesteps=60,
            monitor_interval=20,
            save_gif=True,
            gif_frame_interval=20,
        ),
        on_progress=lambda step, _cl, _cd, _r: seen_steps.append(step),
    )
    assert len(seen_steps) >= 3
    assert len(sim_res.cl_history) == len(seen_steps)
    assert sim_res.cl_ref is not None and sim_res.cl_ref > 0.0

    out_png = tmp_path / "airfoil_test.png"
    save_airfoil_flow_image(foil, sim_res, out_png)
    assert out_png.exists()
    assert sim_res.output_gif is not None and sim_res.output_gif.exists()

    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication

    from geometry_cleanup.gui import GeometryCleanupWindow

    app = QApplication.instance() or QApplication([])
    main_win = GeometryCleanupWindow(base_dir=tmp_path)
    main_win._on_open_airfoil_lab()
    assert main_win._main_stack.currentIndex() == 1
    assert main_win._airfoil_lab is not None
    main_win._airfoil_lab._on_airfoil_loaded(foil)
    assert "NACA 2412" in main_win._airfoil_lab.badge_airfoil.text()
    main_win._airfoil_lab.back_requested.emit()
    assert main_win._main_stack.currentIndex() == 0
    main_win.close()
    app.processEvents()





