"""Mesh diagnostics for CFD and FEA pre-processing readiness."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
import trimesh


@dataclass(frozen=True)
class MeshReport:
    """Summary of surface mesh topology and geometric quality metrics."""

    vertex_count: int
    face_count: int
    component_count: int
    is_watertight: bool
    is_winding_consistent: bool
    euler_number: int
    boundary_edge_count: int
    non_manifold_edge_count: int
    degenerate_face_count: int
    min_face_area: float
    mean_aspect_ratio: float
    max_aspect_ratio: float
    surface_area: float
    volume: float | None
    bounds_min: tuple[float, float, float]
    bounds_max: tuple[float, float, float]

    @property
    def is_cfd_fea_ready(self) -> bool:
        """Return True if the surface mesh is closed, manifold, and non-degenerate."""
        return (
            self.face_count > 0
            and self.is_watertight
            and self.is_winding_consistent
            and self.boundary_edge_count == 0
            and self.non_manifold_edge_count == 0
            and self.degenerate_face_count == 0
        )

    def to_dict(self) -> dict[str, Any]:
        """Serialize report metrics to a JSON-friendly dictionary."""
        data = asdict(self)
        data["is_cfd_fea_ready"] = self.is_cfd_fea_ready
        return data


def _edge_manifold_counts(mesh: trimesh.Trimesh) -> tuple[int, int]:
    """Count boundary edges (degree 1) and non-manifold edges (degree > 2)."""
    if len(mesh.faces) == 0:
        return 0, 0
    edges_sorted = np.sort(mesh.edges, axis=1)
    _, counts = np.unique(edges_sorted, axis=0, return_counts=True)
    boundary = int(np.sum(counts == 1))
    non_manifold = int(np.sum(counts > 2))
    return boundary, non_manifold


def _triangle_aspect_ratios(mesh: trimesh.Trimesh) -> np.ndarray:
    """Compute aspect ratio (longest edge / shortest altitude) for each triangle."""
    if len(mesh.faces) == 0:
        return np.empty(0, dtype=np.float64)

    tris = mesh.triangles
    e0 = np.linalg.norm(tris[:, 1] - tris[:, 0], axis=1)
    e1 = np.linalg.norm(tris[:, 2] - tris[:, 1], axis=1)
    e2 = np.linalg.norm(tris[:, 0] - tris[:, 2], axis=1)
    max_edge = np.maximum(np.maximum(e0, e1), e2)

    areas = np.asarray(mesh.area_faces, dtype=np.float64)
    with np.errstate(divide="ignore", invalid="ignore"):
        # Shortest altitude h_min = 2 * Area / max_edge; aspect = max_edge / h_min
        aspect = np.where(areas > 0.0, (max_edge**2) / (2.0 * areas), np.inf)
    return aspect


def inspect_mesh(mesh: trimesh.Trimesh, min_face_area: float = 1e-12) -> MeshReport:
    """Analyze a surface mesh and report CFD/FEA pre-processing diagnostics."""
    boundary_edges, non_manifold_edges = _edge_manifold_counts(mesh)
    areas = np.asarray(mesh.area_faces, dtype=np.float64) if len(mesh.faces) else np.empty(0)
    degenerate_count = int(np.sum(areas <= min_face_area)) if areas.size else 0
    min_area = float(np.min(areas)) if areas.size else 0.0

    aspect_ratios = _triangle_aspect_ratios(mesh)
    finite_aspects = aspect_ratios[np.isfinite(aspect_ratios)]
    mean_aspect = float(np.mean(finite_aspects)) if finite_aspects.size else float("inf")
    max_aspect = float(np.max(aspect_ratios)) if aspect_ratios.size else 0.0

    components = mesh.split(only_watertight=False) if len(mesh.faces) else []
    bounds = mesh.bounds if len(mesh.vertices) else np.zeros((2, 3), dtype=np.float64)
    volume = float(mesh.volume) if mesh.is_watertight and len(mesh.faces) else None

    return MeshReport(
        vertex_count=int(len(mesh.vertices)),
        face_count=int(len(mesh.faces)),
        component_count=int(len(components)),
        is_watertight=bool(mesh.is_watertight),
        is_winding_consistent=bool(mesh.is_winding_consistent),
        euler_number=int(mesh.euler_number) if len(mesh.faces) else 0,
        boundary_edge_count=boundary_edges,
        non_manifold_edge_count=non_manifold_edges,
        degenerate_face_count=degenerate_count,
        min_face_area=min_area,
        mean_aspect_ratio=mean_aspect,
        max_aspect_ratio=max_aspect,
        surface_area=float(mesh.area) if len(mesh.faces) else 0.0,
        volume=volume,
        bounds_min=(float(bounds[0, 0]), float(bounds[0, 1]), float(bounds[0, 2])),
        bounds_max=(float(bounds[1, 0]), float(bounds[1, 1]), float(bounds[1, 2])),
    )
