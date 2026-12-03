"""CFD pre-processing helpers: units, alignment, frontal area, and domain sizing."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import trimesh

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
