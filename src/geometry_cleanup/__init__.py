"""Geometry Cleanup Script: 3D model correction for CFD and FEA workflows."""

from geometry_cleanup.cfd import (
    UNIT_SCALES,
    align_to_cfd_ground,
    characterize_cfd,
    compute_frontal_area,
    detect_unit,
    recommended_domain_box,
)
from geometry_cleanup.diagnostics import MeshReport, inspect_mesh
from geometry_cleanup.io import load_mesh, save_mesh
from geometry_cleanup.lbm_preview import (
    LBMConfig,
    LBMResult,
    mesh_to_upright_mask,
    run_lbm_2d,
    save_lbm_preview,
)
from geometry_cleanup.repair import CleanupConfig, CleanupResult, cleanup_mesh
from geometry_cleanup.tui import GeometryCleanupTUI, run_tui

__all__ = [
    "UNIT_SCALES",
    "CleanupConfig",
    "CleanupResult",
    "GeometryCleanupTUI",
    "LBMConfig",
    "LBMResult",
    "MeshReport",
    "align_to_cfd_ground",
    "characterize_cfd",
    "cleanup_mesh",
    "compute_frontal_area",
    "detect_unit",
    "inspect_mesh",
    "load_mesh",
    "mesh_to_upright_mask",
    "recommended_domain_box",
    "run_lbm_2d",
    "run_tui",
    "save_lbm_preview",
    "save_mesh",
]

__version__ = "0.1.0"
