"""Geometry Cleanup Script: 3D model correction for CFD and FEA workflows."""

from geometry_cleanup.diagnostics import MeshReport, inspect_mesh
from geometry_cleanup.io import load_mesh, save_mesh
from geometry_cleanup.repair import CleanupConfig, CleanupResult, cleanup_mesh

__all__ = [
    "CleanupConfig",
    "CleanupResult",
    "MeshReport",
    "cleanup_mesh",
    "inspect_mesh",
    "load_mesh",
    "save_mesh",
]

__version__ = "0.1.0"
