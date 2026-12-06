"""Interactive Rich terminal window (TUI) for 3D geometry inspection and cleanup."""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import trimesh
from rich import box
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from geometry_cleanup.cfd import UNIT_SCALES, characterize_cfd, detect_unit
from geometry_cleanup.diagnostics import MeshReport, inspect_mesh
from geometry_cleanup.io import load_mesh, save_mesh
from geometry_cleanup.lbm_preview import LBMConfig, save_lbm_preview
from geometry_cleanup.repair import CleanupConfig, CleanupResult, cleanup_mesh
from geometry_cleanup.supersonic_preview import SupersonicConfig, save_supersonic_preview

SUPPORTED_EXTENSIONS = {".stl", ".obj", ".ply", ".off"}


def _format_size(num_bytes: int) -> str:
    """Format byte counts into a compact human-readable string."""
    if num_bytes >= 1024 * 1024:
        return f"{num_bytes / (1024 * 1024):.2f} MB"
    if num_bytes >= 1024:
        return f"{num_bytes / 1024:.1f} KB"
    return f"{num_bytes} B"


def _discover_files(base_dir: Path, extensions: set[str]) -> list[Path]:
    """Find matching files in models/ and data/ subdirectories."""
    found: list[Path] = []
    for folder_name in ("models", "data"):
        folder = base_dir / folder_name
        if folder.is_dir():
            for path in sorted(folder.rglob("*")):
                if path.is_file() and path.suffix.lower() in extensions:
                    found.append(path)
    return found


class GeometryCleanupTUI:
    """Interactive terminal dashboard for loading, inspecting, and repairing 3D models."""

    def __init__(
        self,
        base_dir: Path | None = None,
        console: Console | None = None,
        input_fn: Callable[[str], str] = input,
    ) -> None:
        self.base_dir = (base_dir or Path.cwd()).resolve()
        self.console = console or Console()
        self.input_fn = input_fn
        self.active_path: Path | None = None
        self.active_mesh: trimesh.Trimesh | None = None
        self.active_report: MeshReport | None = None
        self.last_result: CleanupResult | None = None
        self.last_metrics: dict[str, Any] | None = None

    def _ask(self, prompt: str, default: str = "") -> str:
        raw = self.input_fn(prompt).strip()
        return raw if raw else default

    def _ask_yes_no(self, prompt: str, default: bool = True) -> bool:
        suffix = "[Y/n]" if default else "[y/N]"
        raw = self._ask(f"{prompt} {suffix}: ").lower()
        if not raw:
            return default
        return raw in {"y", "yes", "1", "true"}

    def _render_header(self) -> None:
        models = _discover_files(self.base_dir, SUPPORTED_EXTENSIONS)
        reports = [
            p for p in _discover_files(self.base_dir, {".json"}) if p.name.endswith("_metrics.json")
        ]
        if self.active_path and self.active_report:
            ready = (
                "[green]READY[/green]"
                if self.active_report.is_cfd_fea_ready
                else "[red]NEEDS REPAIR[/red]"
            )
            active_line = (
                f"[bold cyan]{self.active_path.name}[/bold cyan] "
                f"({self.active_report.vertex_count:,} verts / "
                f"{self.active_report.face_count:,} faces) "
                f"• Watertight: {self.active_report.is_watertight} • {ready}"
            )
        else:
            active_line = "[dim]None loaded — select [1] Import Geometry[/dim]"

        body = (
            f"[bold]Workspace:[/bold] {self.base_dir}\n"
            f"[bold]Active Model:[/bold] {active_line}\n"
            f"[bold]Discovered:[/bold] {len(models)} mesh file(s), "
            f"{len(reports)} saved CFD report(s)"
        )
        self.console.print(
            Panel(
                body,
                title="[bold blue]Geometry Cleanup Studio (CFD / FEA)[/bold blue]",
                box=box.ROUNDED,
            )
        )

    def _render_menu(self) -> None:
        table = Table(show_header=False, box=box.SIMPLE, padding=(0, 2))
        table.add_column("Key", style="bold cyan", width=5)
        table.add_column("Action", style="white")
        table.add_row("[1]", "Import / Switch 3D Geometry (browse models/ or enter path)")
        table.add_row("[2]", "Inspect Mesh Diagnostics & CFD Characterization")
        table.add_row("[3]", "Configure & Run Cleanup Pipeline (repair, scale, align, export)")
        table.add_row("[4]", "View Saved CFD Metrics Reports (*_cfd_metrics.json)")
        table.add_row("[5]", "Batch Clean All Raw Models in models/")
        table.add_row("[6]", "3D Viewport Preview (PyVista)")
        table.add_row("[7]", "2D Flow Field Preview & Timelapse GIF (LBM Upright View)")
        table.add_row("[8]", "2D Supersonic Shock Preview & GIF (Compressible Euler, Mach > 1)")
        table.add_row("[0]", "Exit")
        self.console.print(table)

    def _load_model(self, path: Path) -> None:
        with self.console.status(f"Loading [cyan]{path.name}[/cyan]..."):
            mesh = load_mesh(path)
            report = inspect_mesh(mesh)
        self.active_path = path
        self.active_mesh = mesh
        self.active_report = report
        self.last_result = None
        self.last_metrics = None
        self.console.print(
            f"[green]Loaded[/green] {path.name} "
            f"({report.vertex_count:,} vertices, {report.face_count:,} faces)."
        )

    def import_geometry(self) -> None:
        """Browse discovered meshes in models/data or load a custom path."""
        models = _discover_files(self.base_dir, SUPPORTED_EXTENSIONS)
        if models:
            table = Table(title="Available 3D Models", box=box.ROUNDED)
            table.add_column("#", style="cyan", justify="right")
            table.add_column("File", style="white")
            table.add_column("Size", justify="right")
            for idx, path in enumerate(models, start=1):
                rel = (
                    path.relative_to(self.base_dir) if path.is_relative_to(self.base_dir) else path
                )
                table.add_row(str(idx), str(rel), _format_size(path.stat().st_size))
            self.console.print(table)

        raw = (
            self._ask("Enter model # from list or paste full path (Enter to cancel): ")
            .strip('"')
            .strip("'")
        )
        if not raw:
            return

        if raw.isdigit() and 1 <= int(raw) <= len(models):
            target = models[int(raw) - 1]
        else:
            target = Path(raw).expanduser().resolve()

        if not target.is_file():
            self.console.print(f"[red]File not found:[/red] {target}")
            return
        if target.suffix.lower() not in SUPPORTED_EXTENSIONS:
            self.console.print(
                f"[red]Unsupported format '{target.suffix}'.[/red] "
                f"Supported: {sorted(SUPPORTED_EXTENSIONS)}"
            )
            return

        self._load_model(target)

    def _render_report_table(self, title: str, report: MeshReport) -> None:
        table = Table(title=title, box=box.ROUNDED)
        table.add_column("Metric", style="bold")
        table.add_column("Value", justify="right")

        rows = [
            ("Vertices / Faces", f"{report.vertex_count:,} / {report.face_count:,}"),
            ("Connected Components", str(report.component_count)),
            ("Watertight", str(report.is_watertight)),
            ("Consistent Winding", str(report.is_winding_consistent)),
            ("Euler Number", str(report.euler_number)),
            ("Boundary Edges", str(report.boundary_edge_count)),
            ("Non-manifold Edges", str(report.non_manifold_edge_count)),
            ("Degenerate Faces", str(report.degenerate_face_count)),
            (
                "Mean / Max Aspect Ratio",
                f"{report.mean_aspect_ratio:.2f} / {report.max_aspect_ratio:.2f}",
            ),
            ("Surface Area", f"{report.surface_area:.6g}"),
            ("Volume", f"{report.volume:.6g}" if report.volume is not None else "N/A (open)"),
            (
                "Bounds Min",
                f"({report.bounds_min[0]:.4g}, {report.bounds_min[1]:.4g}, "
                f"{report.bounds_min[2]:.4g})",
            ),
            (
                "Bounds Max",
                f"({report.bounds_max[0]:.4g}, {report.bounds_max[1]:.4g}, "
                f"{report.bounds_max[2]:.4g})",
            ),
            (
                "CFD / FEA Ready",
                "[green]True[/green]" if report.is_cfd_fea_ready else "[red]False[/red]",
            ),
        ]
        for k, v in rows:
            table.add_row(k, v)
        self.console.print(table)

    def inspect_active(self) -> None:
        """Display full diagnostics and CFD characterization for the active mesh."""
        if self.active_mesh is None or self.active_report is None:
            self.console.print("[yellow]No model loaded. Import a model first.[/yellow]")
            return

        self._render_report_table(f"Diagnostics: {self.active_path.name}", self.active_report)
        axis = self._ask(
            "Compute CFD frontal area & domain for flow axis [x/y/z] (default x): ", "x"
        ).lower()
        if axis not in {"x", "y", "z"}:
            axis = "x"
        with self.console.status("Computing CFD characterization..."):
            metrics = characterize_cfd(
                self.active_mesh, source_file=self.active_path, flow_axis=axis
            )
        self.last_metrics = metrics
        self._render_cfd_metrics(metrics)

    def _render_cfd_metrics(self, metrics: dict[str, Any]) -> None:
        table = Table(title="CFD Characterization", box=box.ROUNDED)
        table.add_column("Property", style="bold")
        table.add_column("Value", justify="right")
        ext = metrics["extents_m"]
        dom = metrics["recommended_domain_box_m"]
        table.add_row("Flow Axis", str(metrics["flow_axis"]))
        table.add_row("Extents (m)", f"{ext['x']} × {ext['y']} × {ext['z']}")
        table.add_row("Characteristic Length (m)", str(metrics["characteristic_length_m"]))
        table.add_row("Surface Area (m²)", str(metrics["surface_area_m2"]))
        table.add_row("Volume (m³)", str(metrics["volume_m3"]))
        table.add_row("Frontal Projected Area (m²)", str(metrics["frontal_area_m2"]))
        table.add_row(
            "Recommended Domain (m)",
            f"x:[{dom['x_min']}, {dom['x_max']}], "
            f"y:[{dom['y_min']}, {dom['y_max']}], "
            f"z:[{dom['z_min']}, {dom['z_max']}]",
        )
        self.console.print(table)

    def run_cleanup(self) -> None:
        """Configure and run the cleanup pipeline on the active model."""
        if self.active_mesh is None or self.active_path is None:
            self.console.print("[yellow]No model loaded. Import a model first.[/yellow]")
            return

        guessed_unit = detect_unit(self.active_mesh.extents)
        unit = self._ask(
            f"Source unit [m/cm/mm/in] (default {guessed_unit}): ", guessed_unit
        ).lower()
        if unit not in UNIT_SCALES:
            self.console.print(f"[yellow]Invalid unit '{unit}', using '{guessed_unit}'.[/yellow]")
            unit = guessed_unit

        axis = self._ask("Primary flow axis [x/y/z] (default x): ", "x").lower()
        if axis not in {"x", "y", "z"}:
            axis = "x"

        raw_faces = self._ask(
            f"Target max faces for decimation "
            f"(current {len(self.active_mesh.faces):,}, Enter to skip): "
        )
        target_faces = int(raw_faces) if raw_faces.isdigit() and int(raw_faces) > 0 else None

        keep_largest = self._ask_yes_no("Keep only largest connected component?", default=False)
        center_ground = self._ask_yes_no("Center X/Y at origin & ground Z=0?", default=True)

        config = CleanupConfig(
            unit=unit,
            target_faces=target_faces,
            keep_largest_component=keep_largest,
            center_xy_ground_z=center_ground,
        )

        with self.console.status("Running cleanup pipeline..."):
            result = cleanup_mesh(self.active_mesh, config=config)
            metrics = characterize_cfd(result.mesh, source_file=self.active_path, flow_axis=axis)

        comp_table = Table(title="Cleanup Comparison (Before vs After)", box=box.ROUNDED)
        comp_table.add_column("Metric", style="bold")
        comp_table.add_column("Before", justify="right")
        comp_table.add_column("After", justify="right")
        comp_table.add_row(
            "Vertices", f"{result.before.vertex_count:,}", f"{result.after.vertex_count:,}"
        )
        comp_table.add_row("Faces", f"{result.before.face_count:,}", f"{result.after.face_count:,}")
        comp_table.add_row(
            "Watertight", str(result.before.is_watertight), str(result.after.is_watertight)
        )
        comp_table.add_row(
            "Boundary Edges",
            str(result.before.boundary_edge_count),
            str(result.after.boundary_edge_count),
        )
        comp_table.add_row(
            "CFD / FEA Ready",
            str(result.before.is_cfd_fea_ready),
            str(result.after.is_cfd_fea_ready),
        )
        self.console.print(comp_table)
        self._render_cfd_metrics(metrics)

        out_stl = self.active_path.with_name(f"{self.active_path.stem}_cfd_ready.stl")
        out_json = self.active_path.with_name(f"{self.active_path.stem}_cfd_metrics.json")
        save_mesh(result.mesh, out_stl)
        out_json.write_text(json.dumps(metrics, indent=2), encoding="utf-8")

        self.active_mesh = result.mesh
        self.active_report = result.after
        self.last_result = result
        self.last_metrics = metrics

        self.console.print(f"[green]Saved repaired mesh:[/green] {out_stl}")
        self.console.print(f"[green]Saved CFD metrics :[/green] {out_json}")

    def view_saved_reports(self) -> None:
        """Browse and display saved *_cfd_metrics.json files."""
        reports = [
            p for p in _discover_files(self.base_dir, {".json"}) if p.name.endswith("_metrics.json")
        ]
        if not reports:
            self.console.print(
                "[yellow]No *_metrics.json reports found in models/ or data/.[/yellow]"
            )
            return

        table = Table(title="Saved CFD Metrics Reports", box=box.ROUNDED)
        table.add_column("#", style="cyan", justify="right")
        table.add_column("Report File")
        for idx, path in enumerate(reports, start=1):
            rel = path.relative_to(self.base_dir) if path.is_relative_to(self.base_dir) else path
            table.add_row(str(idx), str(rel))
        self.console.print(table)

        raw = self._ask("Select report # to view (Enter to cancel): ")
        if not raw.isdigit() or not (1 <= int(raw) <= len(reports)):
            return
        selected = reports[int(raw) - 1]
        data = json.loads(selected.read_text(encoding="utf-8"))
        self._render_cfd_metrics(data)

    def batch_clean_models(self) -> None:
        """Batch-process all raw models in models/ (skipping *_cfd_ready.*)."""
        models_dir = self.base_dir / "models"
        if not models_dir.is_dir():
            self.console.print("[yellow]No models/ directory found in workspace.[/yellow]")
            return

        candidates = [
            p
            for p in sorted(models_dir.iterdir())
            if p.is_file()
            and p.suffix.lower() in SUPPORTED_EXTENSIONS
            and not p.stem.endswith("_cfd_ready")
        ]
        if not candidates:
            self.console.print("[yellow]No raw model files found in models/.[/yellow]")
            return

        axis = self._ask("Flow axis for batch [x/y/z] (default x): ", "x").lower()
        if axis not in {"x", "y", "z"}:
            axis = "x"

        summary = Table(title="Batch Cleanup Summary", box=box.ROUNDED)
        summary.add_column("Model")
        summary.add_column("Unit")
        summary.add_column("Faces", justify="right")
        summary.add_column("Watertight")
        summary.add_column("Output")

        for path in candidates:
            mesh = load_mesh(path)
            unit = detect_unit(mesh.extents)
            result = cleanup_mesh(mesh, CleanupConfig(unit=unit, center_xy_ground_z=True))
            metrics = characterize_cfd(result.mesh, source_file=path, flow_axis=axis)
            out_stl = path.with_name(f"{path.stem}_cfd_ready.stl")
            out_json = path.with_name(f"{path.stem}_cfd_metrics.json")
            save_mesh(result.mesh, out_stl)
            out_json.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
            summary.add_row(
                path.name,
                unit,
                f"{result.after.face_count:,}",
                str(result.after.is_watertight),
                out_stl.name,
            )

        self.console.print(summary)

    def preview_3d(self) -> None:
        """Open an interactive 3D PyVista viewport for the active mesh."""
        if self.active_mesh is None or self.active_path is None:
            self.console.print("[yellow]No model loaded. Import a model first.[/yellow]")
            return
        try:
            import pyvista as pv
        except ImportError:
            self.console.print(
                "[yellow]PyVista is not installed. "
                "Install with `pip install -e .[fea-cfd]`.[/yellow]"
            )
            return

        pv_mesh = pv.wrap(self.active_mesh)
        plotter = pv.Plotter(title=f"Geometry Cleanup Preview - {self.active_path.name}")
        plotter.add_mesh(pv_mesh, show_edges=True, color="lightblue")
        plotter.add_axes()
        plotter.show()

    def flow_preview_2d(self) -> None:
        """Run a 2D D2Q9 Lattice Boltzmann flow preview and save PNG + timelapse GIF."""
        if self.active_mesh is None or self.active_path is None:
            self.console.print("[yellow]No model loaded. Import a model first.[/yellow]")
            return

        view = self._ask("Projection view [front / side / top] (default front): ", "front").lower()
        if view not in {"front", "side", "top"}:
            view = "front"

        side_facing = "default"
        if view == "side":
            raw_facing = self._ask(
                "Side facing [default / left (into flow) / right (with flow) / flip] "
                "(default default): ",
                "default",
            ).lower()
            if raw_facing in {"default", "left", "right", "flip"}:
                side_facing = raw_facing

        raw_rot = self._ask("In-plane rotation / AoA in degrees (default 0): ", "0")
        try:
            rotation_deg = float(raw_rot)
        except ValueError:
            rotation_deg = 0.0

        raw_steps = self._ask("LBM timesteps (default 1500): ", "1500")
        timesteps = int(raw_steps) if raw_steps.isdigit() and int(raw_steps) > 0 else 1500
        raw_interval = self._ask(
            "Timelapse GIF frame interval (default 25, 1=every step): ", "25"
        )
        gif_interval = (
            int(raw_interval) if raw_interval.isdigit() and int(raw_interval) > 0 else 25
        )

        post_dir = self.base_dir / "post_processing"
        post_dir.mkdir(parents=True, exist_ok=True)
        out_png = post_dir / f"{self.active_path.stem}_{view}_lbm_preview.png"
        out_gif = post_dir / f"{self.active_path.stem}_{view}_lbm_timelapse.gif"

        cfg = LBMConfig(
            view=view,
            side_facing=side_facing,
            rotation_deg=rotation_deg,
            timesteps=timesteps,
            live_plot=False,
            save_gif=True,
            gif_frame_interval=gif_interval,
        )
        with self.console.status(f"Running 2D LBM ({timesteps} steps, {view} view)..."):
            res = save_lbm_preview(
                self.active_mesh,
                out_png,
                config=cfg,
                title=f"{self.active_path.name} — {view.title()} Upright LBM",
                output_gif=out_gif,
            )
        self.console.print(
            f"[green]Saved 2D LBM preview:[/green] {res.output_image}\n"
            f"[green]Saved timelapse GIF:[/green] {res.output_gif} "
            f"(obstacle cells: {int(res.obstacle_mask.sum()):,}, "
            f"max speed: {float(res.speed.max()):.4f})"
        )

    def shock_preview_2d(self) -> None:
        """Run a 2D Compressible Euler supersonic shock preview and save PNG + GIF."""
        if self.active_mesh is None or self.active_path is None:
            self.console.print("[yellow]No model loaded. Import a model first.[/yellow]")
            return

        view = self._ask("Projection view [front / side / top] (default side): ", "side").lower()
        if view not in {"front", "side", "top"}:
            view = "side"

        side_facing = "left"
        if view == "side":
            raw_facing = self._ask(
                "Side facing [default / left (into flow) / right (with flow) / flip] "
                "(default left): ",
                "left",
            ).lower()
            if raw_facing in {"default", "left", "right", "flip"}:
                side_facing = raw_facing

        raw_rot = self._ask("In-plane rotation / AoA in degrees (default 0): ", "0")
        try:
            rotation_deg = float(raw_rot)
        except ValueError:
            rotation_deg = 0.0

        raw_mach = self._ask("Freestream Mach number (default 2.0): ", "2.0")
        try:
            mach = max(0.5, float(raw_mach))
        except ValueError:
            mach = 2.0

        field = self._ask("Field [schlieren / mach] (default schlieren): ", "schlieren").lower()
        if field not in {"schlieren", "mach"}:
            field = "schlieren"

        raw_steps = self._ask("Euler timesteps (default 600): ", "600")
        timesteps = int(raw_steps) if raw_steps.isdigit() and int(raw_steps) > 0 else 600
        raw_interval = self._ask(
            "Timelapse GIF frame interval (default 15, 1=every step): ", "15"
        )
        gif_interval = (
            int(raw_interval) if raw_interval.isdigit() and int(raw_interval) > 0 else 15
        )

        post_dir = self.base_dir / "post_processing"
        post_dir.mkdir(parents=True, exist_ok=True)
        out_png = post_dir / f"{self.active_path.stem}_{view}_mach{mach:.1f}_shock.png"
        out_gif = post_dir / f"{self.active_path.stem}_{view}_mach{mach:.1f}_shock_timelapse.gif"

        cfg = SupersonicConfig(
            view=view,
            side_facing=side_facing,
            rotation_deg=rotation_deg,
            mach=mach,
            field=field,
            timesteps=timesteps,
            live_plot=False,
            save_gif=True,
            gif_frame_interval=gif_interval,
        )
        with self.console.status(
            f"Running 2D Supersonic Euler (Mach {mach:.2f}, {timesteps} steps, {view} view)..."
        ):
            res = save_supersonic_preview(
                self.active_mesh,
                out_png,
                config=cfg,
                title=f"{self.active_path.name} — {view.title()} Mach {mach:.2f} ({field.title()})",
                output_gif=out_gif,
            )
        self.console.print(
            f"[green]Saved 2D shock preview:[/green] {res.output_image}\n"
            f"[green]Saved shock timelapse GIF:[/green] {res.output_gif} "
            f"(obstacle cells: {int(res.obstacle_mask.sum()):,})"
        )

    def run(self) -> int:
        """Run the interactive terminal loop."""
        while True:
            self._render_header()
            self._render_menu()
            choice = self._ask("Select action [0-8]: ", "0")

            if choice == "0":
                self.console.print("[dim]Exiting Geometry Cleanup Studio.[/dim]")
                return 0
            if choice == "1":
                self.import_geometry()
            elif choice == "2":
                self.inspect_active()
            elif choice == "3":
                self.run_cleanup()
            elif choice == "4":
                self.view_saved_reports()
            elif choice == "5":
                self.batch_clean_models()
            elif choice == "6":
                self.preview_3d()
            elif choice == "7":
                self.flow_preview_2d()
            elif choice == "8":
                self.shock_preview_2d()
            else:
                self.console.print(f"[red]Unknown option '{choice}'.[/red]")


def run_tui(base_dir: Path | None = None) -> int:
    """Launch the interactive terminal window."""
    return GeometryCleanupTUI(base_dir=base_dir).run()
