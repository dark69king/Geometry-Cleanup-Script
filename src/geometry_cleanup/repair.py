"""Automated surface mesh correction pipeline for CFD and FEA models."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import trimesh

from geometry_cleanup.cfd import UNIT_SCALES, align_to_cfd_ground
from geometry_cleanup.diagnostics import MeshReport, inspect_mesh


@dataclass(frozen=True)
class CleanupConfig:
    """Configuration options controlling the 3D model correction pipeline."""

    scale_factor: float = 1.0
    unit: str | None = None
    weld_digits: int | None = 6
    min_face_area: float = 1e-12
    keep_largest_component: bool = False
    use_pymeshfix: bool = True
    voxel_wrap_fallback: bool = True
    voxel_resolution: int = 200
    target_faces: int | None = None
    center_xy_ground_z: bool = False
    fill_holes: bool = True
    fix_normals: bool = True


@dataclass
class CleanupResult:
    """Result bundle containing the repaired mesh and before/after reports."""

    mesh: trimesh.Trimesh
    before: MeshReport
    after: MeshReport
    steps_applied: list[str] = field(default_factory=list)


def _resolve_scale_factor(cfg: CleanupConfig) -> float:
    """Resolve effective uniform scale factor from unit name or explicit factor."""
    if cfg.unit is not None:
        unit_key = cfg.unit.lower()
        if unit_key not in UNIT_SCALES:
            raise ValueError(f"Unsupported unit '{cfg.unit}'. Choose from {list(UNIT_SCALES)}.")
        return UNIT_SCALES[unit_key]
    return cfg.scale_factor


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


def _repair_with_pymeshfix(
    mesh: trimesh.Trimesh, keep_largest_component: bool
) -> tuple[trimesh.Trimesh, bool]:
    """Repair surface topology via PyMeshFix if installed."""
    import inspect

    try:
        import pymeshfix
    except ImportError:
        return mesh, False

    fixer = pymeshfix.MeshFix(mesh.vertices, mesh.faces)
    repair_kwargs: dict[str, bool] = {
        "joincomp": not keep_largest_component,
        "remove_smallest_components": keep_largest_component,
    }
    if "verbose" in inspect.signature(fixer.repair).parameters:
        repair_kwargs["verbose"] = False

    fixer.repair(**repair_kwargs)
    vertices = getattr(fixer, "points", None)
    if vertices is None:
        vertices = fixer.v
    faces = getattr(fixer, "faces", None)
    if faces is None:
        faces = fixer.f
    repaired = trimesh.Trimesh(vertices=vertices, faces=faces, process=True)
    return repaired, True


def _voxel_surface_wrap(mesh: trimesh.Trimesh, voxel_resolution: int) -> trimesh.Trimesh:
    """Fallback watertight reconstruction via voxelization and marching cubes."""
    max_extent = float(np.max(mesh.extents))
    if max_extent <= 0.0:
        raise ValueError("Degenerate geometry with zero extent.")
    pitch = max_extent / voxel_resolution
    return mesh.voxelized(pitch=pitch).fill().marching_cubes


def cleanup_mesh(
    mesh: trimesh.Trimesh,
    config: CleanupConfig | None = None,
) -> CleanupResult:
    """Run deterministic geometry cleanup steps on a copy of the input mesh."""
    cfg = config or CleanupConfig()
    before = inspect_mesh(mesh, min_face_area=cfg.min_face_area)
    repaired = mesh.copy()
    steps: list[str] = []

    effective_scale = _resolve_scale_factor(cfg)
    if effective_scale != 1.0:
        repaired.apply_scale(effective_scale)
        steps.append(f"apply_scale({effective_scale})")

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

    if not repaired.is_watertight and len(repaired.faces) > 0:
        used_pymeshfix = False
        if cfg.use_pymeshfix:
            repaired, used_pymeshfix = _repair_with_pymeshfix(
                repaired, keep_largest_component=cfg.keep_largest_component
            )
            if used_pymeshfix:
                steps.append("pymeshfix_repair")

        if not used_pymeshfix and cfg.fill_holes:
            repaired.fill_holes()
            steps.append("fill_holes")

        if cfg.voxel_wrap_fallback and not repaired.is_watertight:
            repaired = _voxel_surface_wrap(repaired, cfg.voxel_resolution)
            steps.append(f"voxel_surface_wrap(res={cfg.voxel_resolution})")

    if cfg.target_faces and 0 < cfg.target_faces < len(repaired.faces):
        repaired = repaired.simplify_quadric_decimation(face_count=cfg.target_faces)
        steps.append(f"simplify_quadric_decimation(target={cfg.target_faces})")
        if _remove_bad_faces(repaired, cfg.min_face_area):
            steps.append("post_decimation_face_prune")
        if not repaired.is_watertight and len(repaired.faces) > 0:
            used_post_fix = False
            if cfg.use_pymeshfix:
                repaired, used_post_fix = _repair_with_pymeshfix(
                    repaired, keep_largest_component=cfg.keep_largest_component
                )
                if used_post_fix:
                    steps.append("post_decimation_pymeshfix")
            if not repaired.is_watertight and cfg.fill_holes:
                repaired.fill_holes()
                steps.append("post_decimation_fill_holes")

    if cfg.fix_normals and len(repaired.faces) > 0:
        trimesh.repair.fix_winding(repaired)
        trimesh.repair.fix_inversion(repaired)
        trimesh.repair.fix_normals(repaired)
        steps.append("fix_winding_and_normals")

    if _remove_bad_faces(repaired, cfg.min_face_area):
        steps.append("post_cleanup_face_prune")

    if cfg.center_xy_ground_z and len(repaired.vertices) > 0:
        align_to_cfd_ground(repaired)
        steps.append("align_to_cfd_ground")

    repaired.remove_unreferenced_vertices()
    after = inspect_mesh(repaired, min_face_area=cfg.min_face_area)

    return CleanupResult(
        mesh=repaired,
        before=before,
        after=after,
        steps_applied=steps,
    )
