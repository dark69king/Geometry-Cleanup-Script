"""Geometry Cleanup Script: 3D model correction for CFD and FEA workflows."""

from geometry_cleanup.airfoil_db import AirfoilData, generate_naca_coords, load_airfoil
from geometry_cleanup.airfoil_export import (
    export_airfoil_csv,
    export_ansys_designmodeler,
    export_ansys_spaceclaim,
)
from geometry_cleanup.airfoil_sim import (
    AirfoilSimConfig,
    AirfoilSimResult,
    run_airfoil_simulation,
    save_airfoil_flow_image,
)
from geometry_cleanup.cfd import (
    UNIT_SCALES,
    align_to_cfd_ground,
    build_compatibility_report,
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
from geometry_cleanup.report_pdf import generate_pdf_report
from geometry_cleanup.supersonic_preview import (
    SupersonicConfig,
    SupersonicResult,
    run_supersonic_euler_2d,
    save_supersonic_preview,
)
from geometry_cleanup.tui import GeometryCleanupTUI, run_tui

__all__ = [
    "UNIT_SCALES",
    "AirfoilData",
    "AirfoilSimConfig",
    "AirfoilSimResult",
    "CleanupConfig",
    "CleanupResult",
    "GeometryCleanupTUI",
    "LBMConfig",
    "LBMResult",
    "MeshReport",
    "SupersonicConfig",
    "SupersonicResult",
    "align_to_cfd_ground",
    "build_compatibility_report",
    "characterize_cfd",
    "cleanup_mesh",
    "compute_frontal_area",
    "detect_unit",
    "export_airfoil_csv",
    "export_ansys_designmodeler",
    "export_ansys_spaceclaim",
    "generate_naca_coords",
    "generate_pdf_report",
    "inspect_mesh",
    "load_airfoil",
    "load_mesh",
    "mesh_to_upright_mask",
    "recommended_domain_box",
    "run_airfoil_simulation",
    "run_lbm_2d",
    "run_supersonic_euler_2d",
    "run_tui",
    "save_airfoil_flow_image",
    "save_lbm_preview",
    "save_mesh",
    "save_supersonic_preview",
]

__version__ = "0.1.0"
