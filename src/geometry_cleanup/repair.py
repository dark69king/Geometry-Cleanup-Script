"""Automated surface mesh correction pipeline for CFD and FEA models."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import trimesh

from geometry_cleanup.diagnostics import MeshReport, inspect_mesh


@dataclass(frozen=True)
class CleanupConfig:
    """Configuration options controlling the 3D model correction pipeline."""

    weld_digits: int | None = 6
    min_face_area: float = 1e-12
    keep_largest_component: bool = False
    fill_holes: bool = True
    fix_normals: bool = True
    scale_factor: float = 1.0


@dataclass
class CleanupResult:
    """Result bundle containing the repaired mesh and before/after reports."""

    mesh: trimesh.Trimesh
    before: MeshReport
    after: MeshReport
    steps_applied: list[str] = field(default_factory=list)


def _remove_bad_faces(mesh: trimesh.Trimesh, min_face_area: float) -> bool:
    """Drop duplicate and near-zero-area degenerate triangles."""
    if len(mesh.faces) == 0:
        return False

    initial_faces = len(mesh.faces)
    valid_unique = mesh.unique_faces()
    valid_nondeg = np.asarray(mesh.area_faces, dtype=np.float64) > min_face_area
    mask = valid_unique & valid_nondeg

    if not np.all(mask):
        mesh.update_faces(mask)
        mesh.remove_unreferenced_vertices()

    return len(mesh.faces) != initial_faces


def cleanup_mesh(
    mesh: trimesh.Trimesh,
    config: CleanupConfig | None = None,
) -> CleanupResult:
    """Run deterministic geometry cleanup steps on a copy of the input mesh."""
    cfg = config or CleanupConfig()
    before = inspect_mesh(mesh, min_face_area=cfg.min_face_area)
    repaired = mesh.copy()
    steps: list[str] = []

    if cfg.scale_factor != 1.0:
        repaired.apply_scale(cfg.scale_factor)
        steps.append(f"apply_scale({cfg.scale_factor})")

    if cfg.weld_digits is not None:
        repaired.merge_vertices(merge_tex=True, merge_norm=True, digits_vertex=cfg.weld_digits)
        steps.append(f"merge_vertices(digits={cfg.weld_digits})")

    if _remove_bad_faces(repaired, cfg.min_face_area):
        steps.append("remove_degenerate_and_duplicate_faces")

    if cfg.keep_largest_component and len(repaired.faces) > 0:
        components = repaired.split(only_watertight=False)
        if len(components) > 1:
            repaired = max(components, key=lambda c: (float(c.area), len(c.faces)))
            steps.append(f"keep_largest_component(from={len(components)})")

    if cfg.fill_holes and not repaired.is_watertight and len(repaired.faces) > 0:
        repaired.fill_holes()
        steps.append("fill_holes")

    if cfg.fix_normals and len(repaired.faces) > 0:
        trimesh.repair.fix_winding(repaired)
        trimesh.repair.fix_inversion(repaired)
        trimesh.repair.fix_normals(repaired)
        steps.append("fix_winding_and_normals")

    if _remove_bad_faces(repaired, cfg.min_face_area):
        steps.append("post_cleanup_face_prune")

    repaired.remove_unreferenced_vertices()
    after = inspect_mesh(repaired, min_face_area=cfg.min_face_area)

    return CleanupResult(
        mesh=repaired,
        before=before,
        after=after,
        steps_applied=steps,
    )
