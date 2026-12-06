"""PDF engineering report generator for geometry diagnostics, CFD compatibility, and plots."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np

from geometry_cleanup.diagnostics import MeshReport


def generate_pdf_report(
    output_pdf: str | Path,
    model_name: str,
    report: MeshReport,
    cfd_metrics: dict[str, Any],
    compatibility: dict[str, Any],
    image_paths: list[Path] | None = None,
) -> Path:
    """Create a multi-page PDF report in ``post_processing/`` with metrics and screenshots."""
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages
    from PIL import Image

    out_path = Path(output_pdf)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    with PdfPages(out_path) as pdf:
        # --- Page 1: Diagnostics, CFD Metrics, & Software Compatibility ---
        fig = plt.figure(figsize=(8.5, 11.0), dpi=150)
        fig.patch.set_facecolor("#ffffff")
        ax = fig.add_axes((0.06, 0.05, 0.88, 0.90))
        ax.axis("off")

        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M")
        ax.text(
            0.0,
            0.97,
            "Geometry Cleanup & CFD Readiness Report",
            fontsize=16,
            fontweight="bold",
            color="#0f172a",
            va="top",
        )
        ax.text(
            0.0,
            0.935,
            f"Model: {model_name}   |   Generated: {timestamp}",
            fontsize=9.5,
            color="#475569",
            va="top",
        )

        # Mesh Diagnostics & CFD Metrics block
        ext = cfd_metrics.get("extents_m", {})
        dom = cfd_metrics.get("recommended_domain_box_m", {})
        vol_str = f"{report.volume:.6g}" if report.volume is not None else "Open (None)"
        diag_lines = [
            f"Vertices / Faces       : {report.vertex_count:,} / {report.face_count:,}",
            f"Watertight / Winding   : {report.is_watertight} / {report.is_winding_consistent}",
            f"Boundary / Non-Manifold: "
            f"{report.boundary_edge_count} / {report.non_manifold_edge_count}",
            f"Degenerate Faces       : {report.degenerate_face_count}",
            f"Aspect Ratio (Mean/Max): "
            f"{report.mean_aspect_ratio:.2f} / {report.max_aspect_ratio:,.1f}",
            f"Min Edge Length        : {compatibility.get('min_edge_length', 0.0):.3e}",
            f"Surface Area / Volume  : {report.surface_area:.5g} / {vol_str}",
            f"Extents (m)            : {ext.get('x', 0)} x {ext.get('y', 0)} x {ext.get('z', 0)}",
            f"Frontal Area ({cfd_metrics.get('flow_axis', 'x').upper()}-axis)   : "
            f"{cfd_metrics.get('frontal_area_m2', 0)} m^2",
            f"Recommended Domain (m) : x[{dom.get('x_min')}, {dom.get('x_max')}], "
            f"y[{dom.get('y_min')}, {dom.get('y_max')}], "
            f"z[{dom.get('z_min')}, {dom.get('z_max')}]",
        ]
        ax.text(
            0.0,
            0.89,
            "1. Mesh Diagnostics & CFD Characterization",
            fontsize=11.5,
            fontweight="bold",
            color="#0f172a",
            va="top",
        )
        ax.text(
            0.01,
            0.855,
            "\n".join(diag_lines),
            fontsize=8.8,
            family="monospace",
            color="#1e293b",
            va="top",
            linespacing=1.45,
            bbox={"boxstyle": "round,pad=0.6", "facecolor": "#f8fafc", "edgecolor": "#cbd5e1"},
        )

        # Commercial CFD Compatibility Table
        ax.text(
            0.0,
            0.54,
            "2. Commercial CFD Software Compatibility",
            fontsize=11.5,
            fontweight="bold",
            color="#0f172a",
            va="top",
        )
        y_cursor = 0.50
        status_colors = {
            "COMPATIBLE": ("#065f46", "#d1fae5"),
            "WARNING": ("#92400e", "#fef3c7"),
            "INCOMPATIBLE": ("#991b1b", "#fee2e2"),
        }
        for entry in compatibility.get("solvers", []):
            fg, bg = status_colors.get(entry["status"], ("#334155", "#f1f5f9"))
            ax.text(
                0.01,
                y_cursor,
                entry["solver"],
                fontsize=9.2,
                fontweight="bold",
                color="#0f172a",
                va="top",
            )
            ax.text(
                0.46,
                y_cursor,
                entry["status"],
                fontsize=8.5,
                fontweight="bold",
                color=fg,
                va="top",
                bbox={"boxstyle": "round,pad=0.25", "facecolor": bg, "edgecolor": fg},
            )
            ax.text(
                0.02,
                y_cursor - 0.026,
                entry["notes"],
                fontsize=8.0,
                color="#475569",
                va="top",
                wrap=True,
            )
            y_cursor -= 0.085

        pdf.savefig(fig)
        plt.close(fig)

        # --- Page 2+: Embedded Simulation Screenshots ---
        valid_imgs = [Path(p) for p in (image_paths or []) if Path(p).exists()]
        for idx in range(0, len(valid_imgs), 2):
            batch = valid_imgs[idx : idx + 2]
            fig_img = plt.figure(figsize=(8.5, 11.0), dpi=150)
            fig_img.patch.set_facecolor("#ffffff")
            fig_img.suptitle(
                f"Flow & Shock Simulation Visuals — {model_name}",
                fontsize=13,
                fontweight="bold",
                color="#0f172a",
                y=0.96,
            )
            for slot, img_path in enumerate(batch):
                top = 0.52 if slot == 0 else 0.08
                sub_ax = fig_img.add_axes((0.06, top, 0.88, 0.38))
                with Image.open(img_path) as pil_im:
                    arr = np.asarray(pil_im.convert("RGB"))
                sub_ax.imshow(arr)
                sub_ax.set_title(img_path.name, fontsize=10, color="#334155", pad=6)
                sub_ax.axis("off")

            pdf.savefig(fig_img)
            plt.close(fig_img)

    return out_path
