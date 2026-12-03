"""Command-line interface for inspecting and repairing 3D surface meshes."""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence

from geometry_cleanup.diagnostics import MeshReport, inspect_mesh
from geometry_cleanup.io import load_mesh, save_mesh
from geometry_cleanup.repair import CleanupConfig, cleanup_mesh


def _format_report(label: str, report: MeshReport) -> str:
    """Format a MeshReport as a concise human-readable summary."""
    lines = [
        f"=== {label} ===",
        f"Vertices / Faces   : {report.vertex_count} / {report.face_count}",
        f"Components         : {report.component_count}",
        f"Watertight         : {report.is_watertight}",
        f"Consistent Winding : {report.is_winding_consistent}",
        f"Boundary Edges     : {report.boundary_edge_count}",
        f"Non-manifold Edges : {report.non_manifold_edge_count}",
        f"Degenerate Faces   : {report.degenerate_face_count}",
        f"Max Aspect Ratio   : {report.max_aspect_ratio:.3f}",
        f"Surface Area       : {report.surface_area:.6g}",
        (
            f"Volume             : {report.volume:.6g}"
            if report.volume is not None
            else "Volume             : N/A (open)"
        ),
        f"CFD/FEA Ready      : {report.is_cfd_fea_ready}",
    ]
    return "\n".join(lines)


def build_parser() -> argparse.ArgumentParser:
    """Create the CLI argument parser."""
    parser = argparse.ArgumentParser(
        prog="geometry-cleanup",
        description="Inspect and repair 3D surface meshes for CFD and FEA workflows.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    inspect_cmd = subparsers.add_parser("inspect", help="Inspect mesh quality and watertightness.")
    inspect_cmd.add_argument("input", help="Path to input 3D mesh (STL, OBJ, PLY, OFF, ...).")
    inspect_cmd.add_argument("--json", action="store_true", help="Print diagnostics as JSON.")

    repair_cmd = subparsers.add_parser("repair", help="Repair mesh defects and export result.")
    repair_cmd.add_argument("input", help="Path to input 3D mesh.")
    repair_cmd.add_argument("output", help="Path to write repaired 3D mesh.")
    repair_cmd.add_argument(
        "--scale",
        type=float,
        default=1.0,
        help="Uniform scale multiplier (e.g., 0.001 to convert mm to meters).",
    )
    repair_cmd.add_argument(
        "--weld-digits",
        type=int,
        default=6,
        help="Decimal rounding precision for vertex welding (use -1 to disable).",
    )
    repair_cmd.add_argument(
        "--keep-largest",
        action="store_true",
        help="Drop smaller disconnected shells and keep only the largest component.",
    )
    repair_cmd.add_argument(
        "--no-fill-holes",
        action="store_true",
        help="Skip hole-filling step.",
    )
    repair_cmd.add_argument("--json", action="store_true", help="Print summary as JSON.")

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint."""
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "inspect":
        mesh = load_mesh(args.input)
        report = inspect_mesh(mesh)
        if args.json:
            print(json.dumps(report.to_dict(), indent=2))
        else:
            print(_format_report("Mesh Diagnostics", report))
        return 0

    if args.command == "repair":
        mesh = load_mesh(args.input)
        weld_digits = None if args.weld_digits < 0 else args.weld_digits
        config = CleanupConfig(
            weld_digits=weld_digits,
            keep_largest_component=args.keep_largest,
            fill_holes=not args.no_fill_holes,
            scale_factor=args.scale,
        )
        result = cleanup_mesh(mesh, config=config)
        saved_path = save_mesh(result.mesh, args.output)

        if args.json:
            payload = {
                "output": str(saved_path),
                "steps_applied": result.steps_applied,
                "before": result.before.to_dict(),
                "after": result.after.to_dict(),
            }
            print(json.dumps(payload, indent=2))
        else:
            print(_format_report("Before Cleanup", result.before))
            print()
            print(_format_report("After Cleanup", result.after))
            print(f"\nSaved repaired mesh to: {saved_path}")
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
