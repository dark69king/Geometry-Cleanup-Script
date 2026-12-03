"""Tests for 3D geometry diagnostics, cleanup, and CLI."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import trimesh

from geometry_cleanup import CleanupConfig, cleanup_mesh, inspect_mesh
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


def test_cleanup_keep_largest_component_and_scale() -> None:
    main_box = trimesh.creation.box(extents=(1000.0, 1000.0, 1000.0))
    stray_shard = trimesh.creation.icosphere(subdivisions=0, radius=5.0)
    stray_shard.apply_translation((2500.0, 0.0, 0.0))
    combined = trimesh.util.concatenate([main_box, stray_shard])

    config = CleanupConfig(keep_largest_component=True, scale_factor=0.001)
    result = cleanup_mesh(combined, config=config)

    assert result.before.component_count == 2
    assert result.after.component_count == 1
    assert result.after.is_cfd_fea_ready
    assert np.isclose(result.after.volume or 0.0, 1.0)


def test_cli_inspect_and_repair_roundtrip(tmp_path: Path, capsys) -> None:
    input_stl = tmp_path / "broken.stl"
    output_stl = tmp_path / "repaired.stl"

    box = trimesh.creation.box(extents=(1.0, 1.0, 1.0))
    open_box = trimesh.Trimesh(vertices=box.vertices, faces=box.faces[:-1], process=False)
    open_box.export(input_stl)

    assert main(["inspect", str(input_stl), "--json"]) == 0
    inspect_out = json.loads(capsys.readouterr().out)
    assert inspect_out["is_watertight"] is False

    assert main(["repair", str(input_stl), str(output_stl), "--json"]) == 0
    repair_out = json.loads(capsys.readouterr().out)
    assert output_stl.exists()
    assert repair_out["after"]["is_cfd_fea_ready"] is True
