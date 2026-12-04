"""Command-line interface for inspecting and repairing 3D surface meshes."""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from pathlib import Path

from geometry_cleanup.cfd import UNIT_SCALES, characterize_cfd
from geometry_cleanup.diagnostics import MeshReport, inspect_mesh
from geometry_cleanup.io import load_mesh, save_mesh
from geometry_cleanup.lbm_preview import LBMConfig, save_lbm_preview
from geometry_cleanup.repair import CleanupConfig, cleanup_mesh
from geometry_cleanup.tui import run_tui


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

    tui_cmd = subparsers.add_parser(
        "tui",
        aliases=["interactive"],
        help="Launch the interactive terminal window for geometry import, inspection, and cleanup.",
    )
    tui_cmd.add_argument(
        "--dir",
        default=None,
        help="Workspace directory to scan for models/ and data/ (default: current directory).",
    )

    flow_cmd = subparsers.add_parser(
        "flow-preview",
        help="Generate a 2D Lattice Boltzmann flow-field preview from the upright view.",
    )
    flow_cmd.add_argument("input", help="Path to input 3D mesh (STL, OBJ, PLY, OFF).")
    flow_cmd.add_argument(
        "output",
        nargs="?",
        default=None,
        help="Output PNG path (default: post_processing/<input_stem>_<view>_lbm_preview.png).",
    )
    flow_cmd.add_argument(
        "--view",
        choices=["front", "side"],
        default="front",
        help="Upright projection plane: 'front' (Y-Z) or 'side' (X-Z) (default: front).",
    )
    flow_cmd.add_argument(
        "--facing",
        choices=["default", "left", "right", "flip"],
        default="default",
        help=(
            "For side view, orient model relative to flow: "
            "'default', 'left' (into flow), 'right' (with flow), or 'flip'."
        ),
    )
    flow_cmd.add_argument(
        "--timesteps",
        type=int,
        default=1500,
        help="Number of LBM timesteps (default: 1500).",
    )
    flow_cmd.add_argument("--nx", type=int, default=400, help="Lattice width (default: 400).")
    flow_cmd.add_argument("--ny", type=int, default=120, help="Lattice height (default: 120).")
    flow_cmd.add_argument(
        "--gif-interval",
        type=int,
        default=25,
        help="Timestep interval between timelapse GIF frames (default: 25; 1 = every step).",
    )
    flow_cmd.add_argument(
        "--no-gif",
        action="store_true",
        help="Skip saving the timelapse GIF.",
    )
    flow_cmd.add_argument("--live", action="store_true", help="Display matplotlib window.")
    flow_cmd.add_argument("--json", action="store_true", help="Print preview metadata as JSON.")

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint."""
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command is None:
        return run_tui()
    if args.command in ("tui", "interactive"):
        base_dir = Path(args.dir) if getattr(args, "dir", None) else None
        return run_tui(base_dir=base_dir)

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

    if args.command == "flow-preview":
        input_path = Path(args.input)
        post_dir = Path("post_processing")
        output_png = (
            Path(args.output)
            if args.output
            else post_dir / f"{input_path.stem}_{args.view}_lbm_preview.png"
        )
        output_gif = output_png.with_name(f"{output_png.stem}_timelapse.gif")
        mesh = load_mesh(input_path)
        cfg = LBMConfig(
            nx=args.nx,
            ny=args.ny,
            timesteps=args.timesteps,
            view=args.view,
            side_facing=args.facing,
            live_plot=args.live,
            save_gif=not args.no_gif,
            gif_frame_interval=max(1, args.gif_interval),
        )
        lbm_res = save_lbm_preview(
            mesh,
            output_png,
            config=cfg,
            title=f"{input_path.name} — {args.view.title()} Upright LBM ({args.timesteps} steps)",
            output_gif=output_gif,
        )
        if args.json:
            print(
                json.dumps(
                    {
                        "output_image": str(lbm_res.output_image),
                        "output_gif": str(lbm_res.output_gif) if lbm_res.output_gif else None,
                        "view": lbm_res.view,
                        "side_facing": args.facing,
                        "grid": [lbm_res.nx, lbm_res.ny],
                        "timesteps": lbm_res.timesteps,
                        "obstacle_cells": int(lbm_res.obstacle_mask.sum()),
                        "max_speed": float(lbm_res.speed.max()),
                    },
                    indent=2,
                )
            )
        else:
            print(f"Saved 2D LBM flow preview to: {lbm_res.output_image}")
            if lbm_res.output_gif:
                print(f"Saved 2D LBM timelapse GIF to: {lbm_res.output_gif}")
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
