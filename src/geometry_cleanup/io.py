"""Mesh I/O helpers for 3D geometry formats."""

from __future__ import annotations

from pathlib import Path

import trimesh


def load_mesh(path: str | Path) -> trimesh.Trimesh:
    """Load a 3D surface mesh from disk, flattening scenes if needed."""
    source = Path(path)
    if not source.exists():
        raise FileNotFoundError(f"Input mesh not found: {source}")

    loaded = trimesh.load(source, force="mesh")
    if isinstance(loaded, trimesh.Scene):
        geometries = [
            geom
            for geom in loaded.geometry.values()
            if isinstance(geom, trimesh.Trimesh) and len(geom.faces) > 0
        ]
        if not geometries:
            raise ValueError(f"Scene contains no valid triangle meshes: {source}")
        loaded = trimesh.util.concatenate(geometries)

    if not isinstance(loaded, trimesh.Trimesh) or len(loaded.faces) == 0:
        raise ValueError(f"Loaded object is not a non-empty triangle mesh: {source}")

    return loaded


def save_mesh(mesh: trimesh.Trimesh, path: str | Path) -> Path:
    """Export a repaired surface mesh to disk, creating parent directories."""
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    mesh.export(destination)
    return destination
