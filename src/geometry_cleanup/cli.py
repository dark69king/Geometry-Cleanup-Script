"""Command-line interface for inspecting and repairing 3D surface meshes."""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from pathlib import Path

from geometry_cleanup.cfd import UNIT_SCALES, characterize_cfd, detect_unit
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


def _prompt_file_path() -> Path:
    """Prompt user for a 3D model path, handling drag-and-drop quotes cleanly."""
    supported = {".stl", ".obj", ".ply", ".off"}
    while True:
        raw = (
            input("\nEnter path to 3D file (.stl, .obj, .ply, .off): ")
            .strip()
            .strip('"')
            .strip("'")
        )
        path = Path(raw).expanduser().resolve()
        if not path.is_file():
            print(f"  [Error] File not found: {path}")
            continue
        if path.suffix.lower() not in supported:
            print(f"  [Error] Unsupported format '{path.suffix}'. Use {sorted(supported)}.")
            continue
        return path


def _prompt_unit(raw_extents) -> str:
    """Display raw dimensions and ask the user for the source unit."""
    guess = detect_unit(raw_extents)
    max_dim = float(max(raw_extents))
    print(f"\nRaw bounding box extents: {[round(float(x), 3) for x in raw_extents]}")
    print(f"Detected likely unit: '{guess}' (max dimension = {max_dim:.2f})")

    while True:
        unit = input(f"Select source units [m / cm / mm / in] (default: {guess}): ").strip().lower()
        unit = unit or guess
        if unit in UNIT_SCALES:
            return unit
        print("  [Error] Choose one of: m, cm, mm, in.")


def _prompt_flow_axis() -> str:
    """Prompt for the primary freestream flow direction."""
    while True:
        axis = input("Primary flow axis [x / y / z] (default: x): ").strip().lower() or "x"
        if axis in {"x", "y", "z"}:
            return axis
        print("  [Error] Choose 'x', 'y', or 'z'.")


def _prompt_target_faces(current_faces: int) -> int | None:
    """Optionally decimate dense scans to speed up CFD meshing."""
    print(f"\nCurrent triangle count: {current_faces:,}")
    raw = input("Target max face count for decimation (Enter to skip, e.g. 50000): ").strip()
    if not raw:
        return None
    try:
        target = int(raw)
        return target if 0 < target < current_faces else None
    except ValueError:
        print("  [Warning] Invalid number; skipping decimation.")
        return None


def _run_interactive() -> int:
    """Run interactive end-to-end CFD geometry preparation and characterization."""
    input_path = _prompt_file_path()
    print(f"Loading '{input_path.name}'...")
    raw_mesh = load_mesh(input_path)

    unit = _prompt_unit(raw_mesh.extents)
    flow_axis = _prompt_flow_axis()
    target_faces = _prompt_target_faces(len(raw_mesh.faces))

    print("\nProcessing geometry...")
    config = CleanupConfig(
        unit=unit,
        target_faces=target_faces,
        center_xy_ground_z=True,
    )
    result = cleanup_mesh(raw_mesh, config=config)
    metrics = characterize_cfd(result.mesh, source_file=input_path, flow_axis=flow_axis)

    output_stl = input_path.with_name(f"{input_path.stem}_cfd_ready.stl")
    output_json = input_path.with_name(f"{input_path.stem}_cfd_metrics.json")

    save_mesh(result.mesh, output_stl)
    output_json.write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    print("\n--- Processing Complete ---")
    print(f"Cleaned STL : {output_stl}")
    print(f"Metrics JSON: {output_json}")
    print(json.dumps(metrics, indent=2))
    return 0


def build_parser() -> argparse.ArgumentParser:
    """Create the CLI argument parser."""
    parser = argparse.ArgumentParser(
        prog="geometry-cleanup",
        description="Inspect and repair 3D surface meshes for CFD and FEA workflows.",
    )
    subparsers = parser.add_subparsers(dest="command")

    inspect_cmd = subparsers.add_parser("inspect", help="Inspect mesh quality and watertightness.")
    inspect_cmd.add_argument("input", help="Path to input 3D mesh (STL, OBJ, PLY, OFF, ...).")
    inspect_cmd.add_argument(
        "--flow-axis",
        choices=["x", "y", "z"],
        default=None,
        help="Include CFD frontal area and domain metrics along this flow axis.",
    )
    inspect_cmd.add_argument("--json", action="store_true", help="Print diagnostics as JSON.")

    repair_cmd = subparsers.add_parser("repair", help="Repair mesh defects and export result.")
    repair_cmd.add_argument("input", help="Path to input 3D mesh.")
    repair_cmd.add_argument(
        "output",
        nargs="?",
        default=None,
        help="Output mesh path (default: <input_stem>_cfd_ready.stl).",
    )
    repair_cmd.add_argument(
        "--unit",
        choices=sorted(UNIT_SCALES),
        default=None,
        help="Source coordinate unit to convert to meters (overrides --scale).",
    )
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
        "--target-faces",
        type=int,
        default=None,
        help="Optional target triangle count for quadric decimation.",
    )
    repair_cmd.add_argument(
        "--voxel-res",
        type=int,
        default=200,
        help="Voxel grid resolution for fallback surface wrapping (default: 200).",
    )
    repair_cmd.add_argument(
        "--center-ground",
        action="store_true",
        help="Center X/Y at origin and rest lowest Z bound on Z = 0.",
    )
    repair_cmd.add_argument(
        "--keep-largest",
        action="store_true",
        help="Drop smaller disconnected shells and keep only the largest component.",
    )
    repair_cmd.add_argument(
        "--no-pymeshfix",
        action="store_true",
        help="Disable PyMeshFix repair pass and use trimesh hole filling instead.",
    )
    repair_cmd.add_argument(
        "--no-voxel-wrap",
        action="store_true",
        help="Disable voxel marching-cubes fallback if direct repair leaves open edges.",
    )
    repair_cmd.add_argument(
        "--no-fill-holes",
        action="store_true",
        help="Skip hole-filling step.",
    )
    repair_cmd.add_argument(
        "--flow-axis",
        choices=["x", "y", "z"],
        default="x",
        help="Primary freestream flow axis for CFD metrics (default: x).",
    )
    repair_cmd.add_argument(
        "--metrics-out",
        default=None,
        help="Optional path to write CFD characterization metrics JSON.",
    )
    repair_cmd.add_argument("--json", action="store_true", help="Print summary as JSON.")

    subparsers.add_parser(
        "interactive",
        help="Run guided interactive CFD geometry cleanup and characterization.",
    )

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint."""
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command in (None, "interactive"):
        return _run_interactive()

    if args.command == "inspect":
        mesh = load_mesh(args.input)
        report = inspect_mesh(mesh)
        cfd_metrics = (
            characterize_cfd(mesh, source_file=args.input, flow_axis=args.flow_axis)
            if args.flow_axis
            else None
        )
        if args.json:
            payload = report.to_dict()
            if cfd_metrics is not None:
                payload["cfd_metrics"] = cfd_metrics
            print(json.dumps(payload, indent=2))
        else:
            print(_format_report("Mesh Diagnostics", report))
            if cfd_metrics is not None:
                print("\n=== CFD Characterization ===")
                print(json.dumps(cfd_metrics, indent=2))
        return 0

    if args.command == "repair":
        input_path = Path(args.input)
        output_path = (
            Path(args.output)
            if args.output
            else input_path.with_name(f"{input_path.stem}_cfd_ready.stl")
        )
        mesh = load_mesh(input_path)
        weld_digits = None if args.weld_digits < 0 else args.weld_digits
        config = CleanupConfig(
            scale_factor=args.scale,
            unit=args.unit,
            weld_digits=weld_digits,
            keep_largest_component=args.keep_largest,
            use_pymeshfix=not args.no_pymeshfix,
            voxel_wrap_fallback=not args.no_voxel_wrap,
            voxel_resolution=args.voxel_res,
            target_faces=args.target_faces,
            center_xy_ground_z=args.center_ground,
            fill_holes=not args.no_fill_holes,
        )
        result = cleanup_mesh(mesh, config=config)
        saved_path = save_mesh(result.mesh, output_path)

        cfd_metrics = characterize_cfd(
            result.mesh, source_file=input_path, flow_axis=args.flow_axis
        )
        if args.metrics_out:
            metrics_path = Path(args.metrics_out)
            metrics_path.parent.mkdir(parents=True, exist_ok=True)
            metrics_path.write_text(json.dumps(cfd_metrics, indent=2), encoding="utf-8")

        if args.json:
            payload = {
                "output": str(saved_path),
                "steps_applied": result.steps_applied,
                "before": result.before.to_dict(),
                "after": result.after.to_dict(),
                "cfd_metrics": cfd_metrics,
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
