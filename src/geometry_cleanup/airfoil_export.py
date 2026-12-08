"""Airfoil coordinate exporters formatted for ANSYS DesignModeler, SpaceClaim, and CSV."""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np


def _scaled_xyz(
    coords: np.ndarray,
    chord: float = 1.0,
    z_offset: float = 0.0,
) -> np.ndarray:
    """Scale 2D (N, 2) airfoil coordinates by chord and append spanwise Z column."""
    if chord <= 0.0:
        raise ValueError(f"Chord length must be positive, got {chord}.")
    xy = np.asarray(coords, dtype=np.float64) * float(chord)
    z = np.full((len(xy), 1), float(z_offset), dtype=np.float64)
    return np.hstack([xy, z])


def export_ansys_designmodeler(
    coords: np.ndarray,
    output_path: str | Path,
    chord: float = 1.0,
    z_offset: float = 0.0,
    group_id: int = 1,
) -> Path:
    """Export airfoil coordinates as ANSYS DesignModeler 5-column 3D Curve ASCII .txt.

    Format: ``<Group>  <PointID>  <X>  <Y>  <Z>`` ending with ``PointID = 0`` to close
    the trailing-edge loop cleanly inside DesignModeler (Concept -> 3D Curve).
    """
    pts = _scaled_xyz(coords, chord=chord, z_offset=z_offset)
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    lines = [
        f"{group_id}\t{idx}\t{x:.6f}\t{y:.6f}\t{z:.6f}"
        for idx, (x, y, z) in enumerate(pts, start=1)
    ]
    # Point ID 0 signals DesignModeler to close the curve loop
    lines.append(f"{group_id}\t0\t0.000000\t0.000000\t{z_offset:.6f}")
    out.write_text("\n".join(lines) + "\n", encoding="ascii")
    return out


def export_ansys_spaceclaim(
    coords: np.ndarray,
    output_path: str | Path,
    chord: float = 1.0,
    z_offset: float = 0.0,
    polyline: bool = False,
    fit: bool = False,
) -> Path:
    """Export airfoil coordinates as an ANSYS SpaceClaim curve/point .txt file.

    Includes ``3d=true``, ``polyline=...``, and ``fit=...`` directives at the top.
    """
    pts = _scaled_xyz(coords, chord=chord, z_offset=z_offset)
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    lines = [
        "3d=true",
        f"polyline={'true' if polyline else 'false'}",
        f"fit={'true' if fit else 'false'}",
    ]
    lines.extend(f"{x:.6f}\t{y:.6f}\t{z:.6f}" for x, y, z in pts)
    out.write_text("\n".join(lines) + "\n", encoding="ascii")
    return out


def export_airfoil_csv(
    coords: np.ndarray,
    output_path: str | Path,
    chord: float = 1.0,
    z_offset: float = 0.0,
) -> Path:
    """Export airfoil coordinates as a standard ``x,y,z`` CSV file."""
    pts = _scaled_xyz(coords, chord=chord, z_offset=z_offset)
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    with out.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(["x", "y", "z"])
        for x, y, z in pts:
            writer.writerow([f"{x:.6f}", f"{y:.6f}", f"{z:.6f}"])
    return out
