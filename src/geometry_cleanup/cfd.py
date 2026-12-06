"""CFD pre-processing helpers: units, alignment, frontal area, and domain sizing."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import trimesh

if TYPE_CHECKING:
    from geometry_cleanup.diagnostics import MeshReport

UNIT_SCALES: dict[str, float] = {
    "m": 1.0,
    "cm": 0.01,
    "mm": 0.001,
    "in": 0.0254,
}

FLOW_AXIS_INDEX: dict[str, int] = {"x": 0, "y": 1, "z": 2}


def detect_unit(extents: np.ndarray) -> str:
    """Heuristically guess whether raw coordinates are in millimeters or meters."""
    max_dim = float(np.max(extents))
    return "mm" if max_dim > 50.0 else "m"


def align_to_cfd_ground(mesh: trimesh.Trimesh) -> trimesh.Trimesh:
    """Center X/Y at the origin and rest the lowest Z bound on Z = 0."""
    bounds = mesh.bounds
    mesh.apply_translation(
        [
            -(bounds[0][0] + bounds[1][0]) / 2.0,
            -(bounds[0][1] + bounds[1][1]) / 2.0,
            -bounds[0][2],
        ]
    )
    return mesh


def compute_frontal_area(
    mesh: trimesh.Trimesh,
    flow_axis: str = "x",
    grid_resolution: int = 250,
) -> float:
    """Compute non-convex frontal projected area via voxel silhouette projection."""
    axis_key = flow_axis.lower()
    if axis_key not in FLOW_AXIS_INDEX:
        raise ValueError(f"Unsupported flow_axis '{flow_axis}'. Choose from 'x', 'y', or 'z'.")
    max_extent = float(np.max(mesh.extents))
    if max_extent <= 0.0:
        raise ValueError("Degenerate geometry with zero extent.")

    pitch = max_extent / grid_resolution
    silhouette = mesh.voxelized(pitch=pitch).matrix.any(axis=FLOW_AXIS_INDEX[axis_key])
    return float(silhouette.sum() * (pitch**2))


def recommended_domain_box(char_length: float) -> dict[str, float]:
    """Compute a standard external aerodynamics wind-tunnel domain box in meters."""
    return {
        "x_min": round(-5.0 * char_length, 2),
        "x_max": round(12.0 * char_length, 2),
        "y_min": round(-4.0 * char_length, 2),
        "y_max": round(4.0 * char_length, 2),
        "z_min": 0.0,
        "z_max": round(5.0 * char_length, 2),
    }


def characterize_cfd(
    mesh: trimesh.Trimesh,
    source_file: str | Path | None = None,
    flow_axis: str = "x",
    grid_resolution: int = 250,
) -> dict[str, Any]:
    """Generate CFD geometric characterization metrics and domain recommendations."""
    extents = mesh.extents
    char_length = float(extents[2])
    frontal_area = compute_frontal_area(mesh, flow_axis=flow_axis, grid_resolution=grid_resolution)
    volume = float(mesh.volume) if mesh.is_watertight else None

    return {
        "source_file": str(source_file) if source_file is not None else None,
        "flow_axis": flow_axis.lower(),
        "is_watertight": bool(mesh.is_watertight),
        "face_count": int(len(mesh.faces)),
        "extents_m": {
            "x": round(float(extents[0]), 4),
            "y": round(float(extents[1]), 4),
            "z": round(float(extents[2]), 4),
        },
        "characteristic_length_m": round(char_length, 4),
        "surface_area_m2": round(float(mesh.area), 4),
        "volume_m3": round(volume, 4) if volume is not None else None,
        "frontal_area_m2": round(frontal_area, 4),
        "recommended_domain_box_m": recommended_domain_box(char_length),
    }


def _eval_solver(
    name: str,
    report: MeshReport,
    min_edge: float,
    max_faces_warn: int,
    max_faces_fail: int,
    max_ar_warn: float,
    max_ar_fail: float,
    require_watertight: bool = True,
) -> dict[str, Any]:
    """Evaluate mesh compatibility against a commercial CFD solver's thresholds."""
    issues: list[str] = []
    warnings: list[str] = []

    if require_watertight and not report.is_watertight:
        issues.append("Mesh is not watertight (open boundary edges)")
    if not report.is_winding_consistent:
        issues.append("Inconsistent face winding / inverted normals")
    if report.non_manifold_edge_count > 0:
        issues.append(f"{report.non_manifold_edge_count} non-manifold edge(s)")
    if report.degenerate_face_count > 0:
        issues.append(f"{report.degenerate_face_count} degenerate zero-area face(s)")
    if report.face_count > max_faces_fail:
        issues.append(
            f"Face count {report.face_count:,} exceeds limit ({max_faces_fail:,}); decimate"
        )
    elif report.face_count > max_faces_warn:
        warnings.append(
            f"High face count ({report.face_count:,} > {max_faces_warn:,}); may slow meshing"
        )

    if report.max_aspect_ratio > max_ar_fail:
        issues.append(
            f"Max aspect ratio {report.max_aspect_ratio:,.1f} > {max_ar_fail:.0f} (slivers)"
        )
    elif report.max_aspect_ratio > max_ar_warn:
        warnings.append(
            f"Elevated aspect ratio {report.max_aspect_ratio:,.1f} > {max_ar_warn:.0f}"
        )

    if min_edge > 0.0 and min_edge < 1e-5:
        warnings.append(f"Micro-edges detected (min edge {min_edge:.2e}); check units/tolerance")

    if issues:
        status = "INCOMPATIBLE"
        notes = "; ".join(issues + warnings)
    elif warnings:
        status = "WARNING"
        notes = "; ".join(warnings)
    else:
        status = "COMPATIBLE"
        notes = "Passes watertightness, manifoldness, facet count, and aspect-ratio checks"

    return {"solver": name, "status": status, "notes": notes}


def build_compatibility_report(
    mesh: trimesh.Trimesh,
    report: MeshReport,
) -> dict[str, Any]:
    """Assess mesh readiness across major commercial CFD and FEA solvers."""
    min_edge = (
        float(np.min(mesh.edges_unique_length))
        if len(mesh.edges_unique_length) > 0
        else 0.0
    )

    solvers = [
        _eval_solver(
            "ANSYS Fluent / CFX (Meshing 2019+)",
            report,
            min_edge=min_edge,
            max_faces_warn=100_000,
            max_faces_fail=250_000,
            max_ar_warn=25.0,
            max_ar_fail=100.0,
        ),
        _eval_solver(
            "ANSYS Discovery / SpaceClaim",
            report,
            min_edge=min_edge,
            max_faces_warn=200_000,
            max_faces_fail=500_000,
            max_ar_warn=50.0,
            max_ar_fail=250.0,
        ),
        _eval_solver(
            "SOLIDWORKS Flow Simulation",
            report,
            min_edge=min_edge,
            max_faces_warn=150_000,
            max_faces_fail=400_000,
            max_ar_warn=40.0,
            max_ar_fail=200.0,
        ),
        _eval_solver(
            "Siemens STAR-CCM+",
            report,
            min_edge=min_edge,
            max_faces_warn=250_000,
            max_faces_fail=600_000,
            max_ar_warn=50.0,
            max_ar_fail=250.0,
        ),
        _eval_solver(
            "OpenFOAM (snappyHexMesh / cfMesh)",
            report,
            min_edge=min_edge,
            max_faces_warn=300_000,
            max_faces_fail=1_000_000,
            max_ar_warn=100.0,
            max_ar_fail=500.0,
        ),
    ]

    return {
        "min_edge_length": min_edge,
        "solvers": solvers,
    }
