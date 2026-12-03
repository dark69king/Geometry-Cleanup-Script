"""Tests for 3D geometry diagnostics, cleanup, CFD characterization, and CLI."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import trimesh

from geometry_cleanup import (
    CleanupConfig,
    GeometryCleanupTUI,
    LBMConfig,
    characterize_cfd,
    cleanup_mesh,
    compute_frontal_area,
    detect_unit,
    inspect_mesh,
    mesh_to_upright_mask,
    save_lbm_preview,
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
        config=LBMConfig(nx=120, ny=60, timesteps=60, view="front", live_plot=False),
    )
    assert out_png.exists() and out_png.stat().st_size > 0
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
                "--json",
            ]
        )
        == 0
    )
    payload = json.loads(capsys.readouterr().out)
    assert cli_png.exists()
    assert payload["view"] == "front"
    assert payload["obstacle_cells"] > 0

