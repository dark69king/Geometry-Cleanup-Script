"""Bento-Box desktop GUI for Geometry Cleanup Studio (PySide6 + PyVistaQt)."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import traceback
from collections.abc import Callable
from pathlib import Path
from typing import Any

# Ensure Matplotlib never tries to spin up a secondary GUI backend from worker threads.
os.environ.setdefault("MPLBACKEND", "Agg")

import numpy as np
import trimesh
from PySide6.QtCore import QObject, QRunnable, QSize, Qt, QThreadPool, Signal
from PySide6.QtGui import QColor, QImage, QMovie, QPainter, QPen, QPixmap
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QSpinBox,
    QStackedWidget,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

from geometry_cleanup.cfd import build_compatibility_report, characterize_cfd, detect_unit
from geometry_cleanup.diagnostics import MeshReport, inspect_mesh
from geometry_cleanup.io import load_mesh, save_mesh
from geometry_cleanup.lbm_preview import LBMConfig, mesh_to_upright_mask, save_lbm_preview
from geometry_cleanup.repair import CleanupConfig, cleanup_mesh
from geometry_cleanup.report_pdf import generate_pdf_report
from geometry_cleanup.supersonic_preview import SupersonicConfig, save_supersonic_preview

_BENTO_QSS = """
QMainWindow, QWidget#rootCanvas {
    background-color: #0b0f17;
    color: #f8fafc;
    font-family: "Segoe UI", "Inter", sans-serif;
    font-size: 10pt;
}
QLabel, QCheckBox {
    color: #f8fafc;
}
QCheckBox::indicator {
    width: 15px;
    height: 15px;
    border-radius: 4px;
    border: 1px solid #475569;
    background-color: #0d131d;
}
QCheckBox::indicator:checked {
    background-color: #0284c7;
    border-color: #38bdf8;
}
QFrame#bentoCard {
    background-color: #131a26;
    border: 1px solid #243044;
    border-radius: 14px;
}
QFrame#kpiTile {
    background-color: #0e141e;
    border: 1px solid #1e293b;
    border-radius: 10px;
}
QLabel#heroTitle {
    font-size: 15pt;
    font-weight: 700;
    color: #f8fafc;
}
QLabel#heroSubtitle {
    font-size: 9pt;
    color: #94a3b8;
}
QLabel#cardTitle {
    font-size: 11pt;
    font-weight: 600;
    color: #f1f5f9;
}
QLabel#kpiLabel {
    font-size: 8.5pt;
    color: #64748b;
}
QLabel#kpiValue {
    font-size: 11pt;
    font-weight: 600;
    color: #e2e8f0;
}
QLabel#badgeNeutral {
    background-color: #1e293b;
    color: #cbd5e1;
    border-radius: 10px;
    padding: 4px 10px;
    font-size: 9pt;
    font-weight: 600;
}
QLabel#badgeReady {
    background-color: #064e3b;
    color: #6ee7b7;
    border: 1px solid #10b981;
    border-radius: 10px;
    padding: 4px 10px;
    font-size: 9pt;
    font-weight: 600;
}
QLabel#badgeWarn {
    background-color: #451a1a;
    color: #fca5a5;
    border: 1px solid #ef4444;
    border-radius: 10px;
    padding: 4px 10px;
    font-size: 9pt;
    font-weight: 600;
}
QPushButton {
    background-color: #1e293b;
    color: #e2e8f0;
    border: 1px solid #334155;
    border-radius: 9px;
    padding: 7px 14px;
    font-weight: 600;
}
QPushButton:hover {
    background-color: #273549;
    border-color: #475569;
}
QPushButton:disabled {
    background-color: #111827;
    color: #475569;
    border-color: #1f2937;
}
QPushButton#primaryBtn {
    background-color: #0284c7;
    color: #ffffff;
    border: 1px solid #38bdf8;
}
QPushButton#primaryBtn:hover {
    background-color: #0369a1;
}
QPushButton#accentBtn {
    background-color: #0891b2;
    color: #ffffff;
    border: 1px solid #22d3ee;
}
QPushButton#accentBtn:hover {
    background-color: #0e7490;
}
QPushButton#tabBtn {
    background-color: #0f1622;
    color: #94a3b8;
    border: 1px solid #1e293b;
    padding: 5px 12px;
}
QPushButton#tabBtn:checked {
    background-color: #1e293b;
    color: #38bdf8;
    border-color: #0284c7;
}
QComboBox, QSpinBox, QDoubleSpinBox {
    background-color: #0d131d;
    color: #f8fafc;
    border: 1px solid #293548;
    border-radius: 7px;
    padding: 4px 8px;
}
QComboBox QAbstractItemView {
    background-color: #131a26;
    color: #f8fafc;
    selection-background-color: #0284c7;
    selection-color: #ffffff;
    border: 1px solid #334155;
}
QTextEdit#logBox {
    background-color: #0c111a;
    color: #cbd5e1;
    border: 1px solid #1e293b;
    border-radius: 9px;
    font-family: "Consolas", "Cascadia Mono", monospace;
    font-size: 9pt;
}
QProgressBar {
    background-color: #0e141e;
    border: 1px solid #1e293b;
    border-radius: 5px;
    height: 8px;
    text-align: center;
}
QProgressBar::chunk {
    background-color: #22d3ee;
    border-radius: 4px;
}
QScrollArea {
    border: none;
    background-color: transparent;
}
"""


class _WorkerSignals(QObject):
    """Signals emitted by background QRunnable tasks."""

    finished = Signal(object)
    failed = Signal(str)


class _TaskWorker(QRunnable):
    """Run a callable off the Qt UI thread and emit its result or traceback."""

    def __init__(self, fn: Callable[[], Any]) -> None:
        super().__init__()
        self.fn = fn
        self.signals = _WorkerSignals()

    def run(self) -> None:
        try:
            result = self.fn()
        except Exception:
            self.signals.failed.emit(traceback.format_exc())
        else:
            self.signals.finished.emit(result)


def _make_card(title: str | None = None) -> tuple[QFrame, QVBoxLayout]:
    """Create a rounded Bento card container with consistent margins."""
    card = QFrame()
    card.setObjectName("bentoCard")
    layout = QVBoxLayout(card)
    layout.setContentsMargins(14, 12, 14, 12)
    layout.setSpacing(10)
    if title:
        lbl = QLabel(title)
        lbl.setObjectName("cardTitle")
        layout.addWidget(lbl)
    return card, layout


def _make_kpi_tile(label_text: str, initial: str = "—") -> tuple[QFrame, QLabel]:
    """Create a compact KPI metric tile inside a Bento card."""
    tile = QFrame()
    tile.setObjectName("kpiTile")
    lay = QVBoxLayout(tile)
    lay.setContentsMargins(10, 7, 10, 7)
    lay.setSpacing(2)
    lbl = QLabel(label_text)
    lbl.setObjectName("kpiLabel")
    val = QLabel(initial)
    val.setObjectName("kpiValue")
    lay.addWidget(lbl)
    lay.addWidget(val)
    return tile, val


class GeometryCleanupWindow(QMainWindow):
    """Main Bento-Box desktop window for Geometry Cleanup Studio."""

    def __init__(self, base_dir: Path | None = None) -> None:
        super().__init__()
        self.base_dir = (base_dir or Path.cwd()).resolve()
        self.thread_pool = QThreadPool.globalInstance()
        self._active_workers: list[_TaskWorker] = []
        self._busy = False

        self.active_path: Path | None = None
        self.active_mesh: trimesh.Trimesh | None = None
        self.active_report: MeshReport | None = None
        self.last_metrics: dict[str, Any] | None = None
        self.last_compatibility: dict[str, Any] | None = None
        self.last_png_path: Path | None = None
        self.last_gif_path: Path | None = None
        self._generated_images: list[Path] = []
        self._gif_movie: QMovie | None = None
        self._plotter: Any = None

        self.setWindowTitle("Geometry Cleanup Studio — CFD / FEA & Supersonic Preview")
        self.resize(1380, 860)
        self.setMinimumSize(1080, 720)
        self.setStyleSheet(_BENTO_QSS)

        self._build_ui()
        self._update_controls_state()

    def _build_ui(self) -> None:
        root = QWidget()
        root.setObjectName("rootCanvas")
        self.setCentralWidget(root)
        outer = QVBoxLayout(root)
        outer.setContentsMargins(14, 14, 14, 14)
        outer.setSpacing(12)

        # --- Top Header Bento Card ---
        header_card, header_lay = _make_card()
        header_row = QHBoxLayout()
        header_row.setSpacing(12)

        title_col = QVBoxLayout()
        title_col.setSpacing(2)
        hero = QLabel("Geometry Cleanup Studio")
        hero.setObjectName("heroTitle")
        sub = QLabel(
            f"CFD/FEA Mesh Repair • Subsonic LBM & Supersonic Shock Preview | {self.base_dir}"
        )
        sub.setObjectName("heroSubtitle")
        title_col.addWidget(hero)
        title_col.addWidget(sub)
        header_row.addLayout(title_col, 1)

        self.model_badge = QLabel("No model loaded")
        self.model_badge.setObjectName("badgeNeutral")
        header_row.addWidget(self.model_badge)

        self.ready_badge = QLabel("IDLE")
        self.ready_badge.setObjectName("badgeNeutral")
        header_row.addWidget(self.ready_badge)

        self.btn_import = QPushButton("Import 3D Model...")
        self.btn_import.setObjectName("primaryBtn")
        self.btn_import.clicked.connect(self._on_import_clicked)
        header_row.addWidget(self.btn_import)

        self.btn_open_post = QPushButton("Open post_processing/")
        self.btn_open_post.clicked.connect(self._on_open_post_processing)
        header_row.addWidget(self.btn_open_post)

        self.btn_export_pdf = QPushButton("Export PDF Report")
        self.btn_export_pdf.setObjectName("accentBtn")
        self.btn_export_pdf.clicked.connect(self._on_export_pdf_clicked)
        header_row.addWidget(self.btn_export_pdf)

        header_lay.addLayout(header_row)
        outer.addWidget(header_card)

        # --- Middle 2-Column Bento Body ---
        body_row = QHBoxLayout()
        body_row.setSpacing(12)

        # Left column wrapped in scroll area for smaller screens
        left_scroll = QScrollArea()
        left_scroll.setWidgetResizable(True)
        left_scroll.setFixedWidth(390)
        left_container = QWidget()
        left_col = QVBoxLayout(left_container)
        left_col.setContentsMargins(0, 0, 4, 0)
        left_col.setSpacing(12)

        # Card 1: Mesh Diagnostics
        diag_card, diag_lay = _make_card("Mesh Diagnostics")
        kpi_grid = QGridLayout()
        kpi_grid.setSpacing(8)
        t_v, self.kpi_verts = _make_kpi_tile("Vertices")
        t_f, self.kpi_faces = _make_kpi_tile("Faces")
        t_w, self.kpi_water = _make_kpi_tile("Watertight")
        t_a, self.kpi_aspect = _make_kpi_tile("Max Aspect Ratio")
        t_c, self.kpi_comps = _make_kpi_tile("Components")
        t_vol, self.kpi_vol = _make_kpi_tile("Volume")
        kpi_grid.addWidget(t_v, 0, 0)
        kpi_grid.addWidget(t_f, 0, 1)
        kpi_grid.addWidget(t_w, 1, 0)
        kpi_grid.addWidget(t_a, 1, 1)
        kpi_grid.addWidget(t_c, 2, 0)
        kpi_grid.addWidget(t_vol, 2, 1)
        diag_lay.addLayout(kpi_grid)

        self.btn_inspect = QPushButton("Refresh Diagnostics & CFD Metrics")
        self.btn_inspect.clicked.connect(self._on_inspect_clicked)
        diag_lay.addWidget(self.btn_inspect)
        left_col.addWidget(diag_card)

        # Card 2: Repair & ANSYS Cleanup
        rep_card, rep_lay = _make_card("Cleanup & ANSYS Prep")
        rep_grid = QGridLayout()
        rep_grid.setSpacing(8)
        rep_grid.addWidget(QLabel("Source Unit"), 0, 0)
        self.cmb_unit = QComboBox()
        self.cmb_unit.addItems(["auto", "m", "cm", "mm", "in"])
        rep_grid.addWidget(self.cmb_unit, 0, 1)

        rep_grid.addWidget(QLabel("Flow Axis"), 1, 0)
        self.cmb_axis = QComboBox()
        self.cmb_axis.addItems(["x", "y", "z"])
        rep_grid.addWidget(self.cmb_axis, 1, 1)

        rep_grid.addWidget(QLabel("Target Faces (0=keep)"), 2, 0)
        self.spn_target_faces = QSpinBox()
        self.spn_target_faces.setRange(0, 2_000_000)
        self.spn_target_faces.setSingleStep(10_000)
        self.spn_target_faces.setValue(0)
        rep_grid.addWidget(self.spn_target_faces, 2, 1)
        rep_lay.addLayout(rep_grid)

        self.chk_keep_largest = QCheckBox("Keep largest connected component")
        self.chk_center_ground = QCheckBox("Center X/Y at origin & ground Z=0")
        self.chk_center_ground.setChecked(True)
        rep_lay.addWidget(self.chk_keep_largest)
        rep_lay.addWidget(self.chk_center_ground)

        self.btn_repair = QPushButton("Run Cleanup & Export STL + Metrics")
        self.btn_repair.setObjectName("primaryBtn")
        self.btn_repair.clicked.connect(self._on_repair_clicked)
        rep_lay.addWidget(self.btn_repair)
        left_col.addWidget(rep_card)

        # Card 3: 2D Flow & Supersonic Solver
        sim_card, sim_lay = _make_card("2D Flow & Supersonic Shock Solver")
        sim_grid = QGridLayout()
        sim_grid.setSpacing(8)

        sim_grid.addWidget(QLabel("Regime"), 0, 0)
        self.cmb_regime = QComboBox()
        self.cmb_regime.addItems(["Supersonic Euler (Mach > 1)", "Subsonic LBM (D2Q9)"])
        self.cmb_regime.currentIndexChanged.connect(self._on_regime_changed)
        sim_grid.addWidget(self.cmb_regime, 0, 1)

        sim_grid.addWidget(QLabel("Upright View"), 1, 0)
        self.cmb_view = QComboBox()
        self.cmb_view.addItems(["side", "front"])
        self.cmb_view.currentIndexChanged.connect(self._refresh_orientation_preview)
        sim_grid.addWidget(self.cmb_view, 1, 1)

        sim_grid.addWidget(QLabel("Side Facing"), 2, 0)
        self.cmb_facing = QComboBox()
        self.cmb_facing.addItems(["left", "right", "default", "flip"])
        self.cmb_facing.currentIndexChanged.connect(self._refresh_orientation_preview)
        sim_grid.addWidget(self.cmb_facing, 2, 1)

        sim_grid.addWidget(QLabel("Mach Number"), 3, 0)
        self.spn_mach = QDoubleSpinBox()
        self.spn_mach.setRange(0.5, 6.0)
        self.spn_mach.setSingleStep(0.25)
        self.spn_mach.setValue(2.0)
        sim_grid.addWidget(self.spn_mach, 3, 1)

        sim_grid.addWidget(QLabel("Field"), 4, 0)
        self.cmb_field = QComboBox()
        self.cmb_field.addItems(["schlieren", "mach"])
        sim_grid.addWidget(self.cmb_field, 4, 1)

        sim_grid.addWidget(QLabel("Timesteps"), 5, 0)
        self.spn_steps = QSpinBox()
        self.spn_steps.setRange(20, 10000)
        self.spn_steps.setSingleStep(100)
        self.spn_steps.setValue(600)
        sim_grid.addWidget(self.spn_steps, 5, 1)

        sim_grid.addWidget(QLabel("GIF Interval"), 6, 0)
        self.spn_gif_interval = QSpinBox()
        self.spn_gif_interval.setRange(1, 500)
        self.spn_gif_interval.setValue(15)
        sim_grid.addWidget(self.spn_gif_interval, 6, 1)

        sim_lay.addLayout(sim_grid)

        self.chk_save_gif = QCheckBox("Generate timelapse GIF in post_processing/")
        self.chk_save_gif.setChecked(True)
        sim_lay.addWidget(self.chk_save_gif)

        self.btn_run_sim = QPushButton("Run 2D Flow / Shock Simulation")
        self.btn_run_sim.setObjectName("accentBtn")
        self.btn_run_sim.clicked.connect(self._on_run_sim_clicked)
        sim_lay.addWidget(self.btn_run_sim)

        left_col.addWidget(sim_card)
        left_col.addStretch(1)
        left_scroll.setWidget(left_container)
        body_row.addWidget(left_scroll)

        # Right Column: 3D Viewport + 2D Orientation Card, then 2D Visualization Card
        right_col = QVBoxLayout()
        right_col.setSpacing(12)

        top_visual_row = QHBoxLayout()
        top_visual_row.setSpacing(12)

        # Card 4a: 3D Interactive Viewport
        view3d_card, view3d_lay = _make_card()
        view3d_hdr = QHBoxLayout()
        lbl_3d = QLabel("3D Model Viewport")
        lbl_3d.setObjectName("cardTitle")
        view3d_hdr.addWidget(lbl_3d)
        view3d_hdr.addStretch(1)
        self.chk_edges = QCheckBox("Show Edges")
        self.chk_edges.toggled.connect(self._refresh_3d_viewport)
        view3d_hdr.addWidget(self.chk_edges)
        self.btn_reset_cam = QPushButton("Reset Camera")
        self.btn_reset_cam.clicked.connect(self._reset_3d_camera)
        view3d_hdr.addWidget(self.btn_reset_cam)
        view3d_lay.addLayout(view3d_hdr)

        self.viewport_container = QWidget()
        self.viewport_container.setMinimumHeight(250)
        vp_lay = QVBoxLayout(self.viewport_container)
        vp_lay.setContentsMargins(0, 0, 0, 0)
        self._init_3d_viewport(vp_lay)
        view3d_lay.addWidget(self.viewport_container, 1)
        top_visual_row.addWidget(view3d_card, 3)

        # Card 4b: 2D Side-Facing Orientation Preview Panel
        orient_card, orient_lay = _make_card("2D Flow Orientation Preview")
        self.lbl_orient_info = QLabel("Flow moves Left → Right")
        self.lbl_orient_info.setStyleSheet("color: #38bdf8; font-size: 9pt;")
        orient_lay.addWidget(self.lbl_orient_info)
        self.lbl_orient_preview = QLabel("Load a model to preview 2D facing.")
        self.lbl_orient_preview.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.lbl_orient_preview.setMinimumSize(240, 210)
        self.lbl_orient_preview.setStyleSheet(
            "color: #94a3b8; background-color: #0d131d; border-radius: 9px;"
        )
        orient_lay.addWidget(self.lbl_orient_preview, 1)
        top_visual_row.addWidget(orient_card, 2)

        right_col.addLayout(top_visual_row, 1)

        # Card 5: 2D Preview / Timelapse / Metrics
        viz2d_card, viz2d_lay = _make_card()
        viz2d_hdr = QHBoxLayout()
        lbl_2d = QLabel("Post-Processing Visualization")
        lbl_2d.setObjectName("cardTitle")
        viz2d_hdr.addWidget(lbl_2d)
        viz2d_hdr.addStretch(1)

        self.btn_tab_png = QPushButton("Snapshot (PNG)")
        self.btn_tab_png.setObjectName("tabBtn")
        self.btn_tab_png.setCheckable(True)
        self.btn_tab_png.setChecked(True)
        self.btn_tab_gif = QPushButton("Timelapse (GIF)")
        self.btn_tab_gif.setObjectName("tabBtn")
        self.btn_tab_gif.setCheckable(True)
        self.btn_tab_compat = QPushButton("CFD Compatibility")
        self.btn_tab_compat.setObjectName("tabBtn")
        self.btn_tab_compat.setCheckable(True)
        self.btn_tab_metrics = QPushButton("CFD Metrics")
        self.btn_tab_metrics.setObjectName("tabBtn")
        self.btn_tab_metrics.setCheckable(True)

        self.btn_tab_png.clicked.connect(lambda: self._switch_viz_tab(0))
        self.btn_tab_gif.clicked.connect(lambda: self._switch_viz_tab(1))
        self.btn_tab_compat.clicked.connect(lambda: self._switch_viz_tab(2))
        self.btn_tab_metrics.clicked.connect(lambda: self._switch_viz_tab(3))

        viz2d_hdr.addWidget(self.btn_tab_png)
        viz2d_hdr.addWidget(self.btn_tab_gif)
        viz2d_hdr.addWidget(self.btn_tab_compat)
        viz2d_hdr.addWidget(self.btn_tab_metrics)
        viz2d_lay.addLayout(viz2d_hdr)

        self.viz_stack = QStackedWidget()
        self.viz_stack.setMinimumHeight(240)

        placeholder_qss = "color: #64748b; background-color: #0d131d; border-radius: 9px;"
        self.lbl_png_view = QLabel("Run a 2D LBM or Supersonic Euler simulation to view output.")
        self.lbl_png_view.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.lbl_png_view.setStyleSheet(placeholder_qss)
        self.viz_stack.addWidget(self.lbl_png_view)

        self.lbl_gif_view = QLabel("No timelapse GIF generated yet.")
        self.lbl_gif_view.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.lbl_gif_view.setStyleSheet(placeholder_qss)
        self.viz_stack.addWidget(self.lbl_gif_view)

        self.txt_compat = QTextEdit()
        self.txt_compat.setObjectName("logBox")
        self.txt_compat.setReadOnly(True)
        self.txt_compat.setPlaceholderText(
            "Commercial CFD solver compatibility report will appear here."
        )
        self.viz_stack.addWidget(self.txt_compat)

        self.txt_metrics = QTextEdit()
        self.txt_metrics.setObjectName("logBox")
        self.txt_metrics.setReadOnly(True)
        self.txt_metrics.setPlaceholderText(
            "CFD metrics JSON will appear here after inspection/cleanup."
        )
        self.viz_stack.addWidget(self.txt_metrics)

        viz2d_lay.addWidget(self.viz_stack, 1)
        right_col.addWidget(viz2d_card, 1)

        body_row.addLayout(right_col, 1)
        outer.addLayout(body_row, 1)

        # --- Bottom Status & Log Bento Card ---
        footer_card, footer_lay = _make_card()
        footer_lay.setContentsMargins(14, 8, 14, 8)
        status_row = QHBoxLayout()
        self.lbl_status = QLabel("Ready. Import a 3D mesh (.stl, .obj, .ply, .off) to begin.")
        status_row.addWidget(self.lbl_status, 1)
        self.progress_bar = QProgressBar()
        self.progress_bar.setFixedWidth(220)
        self.progress_bar.setRange(0, 1)
        self.progress_bar.setValue(0)
        status_row.addWidget(self.progress_bar)
        footer_lay.addLayout(status_row)
        outer.addWidget(footer_card)

    def _init_3d_viewport(self, parent_layout: QVBoxLayout) -> None:
        try:
            from pyvistaqt import QtInteractor

            self._plotter = QtInteractor(self.viewport_container)
            self._plotter.set_background("#0d131d")
            self._plotter.add_axes()
            parent_layout.addWidget(self._plotter.interactor)
        except Exception as exc:
            self._plotter = None
            fallback = QLabel(f"3D Viewport unavailable ({exc}).")
            fallback.setAlignment(Qt.AlignmentFlag.AlignCenter)
            fallback.setStyleSheet("color: #64748b; background-color: #0d131d; border-radius: 9px;")
            parent_layout.addWidget(fallback)

    def _on_regime_changed(self, idx: int) -> None:
        is_supersonic = idx == 0
        self.spn_mach.setEnabled(is_supersonic and not self._busy)
        self.cmb_field.setEnabled(is_supersonic and not self._busy)
        self.spn_steps.setValue(600 if is_supersonic else 1500)
        self.spn_gif_interval.setValue(15 if is_supersonic else 25)

    def _set_busy(self, busy: bool, message: str = "") -> None:
        self._busy = busy
        if message:
            self.lbl_status.setText(message)
        if busy:
            self.progress_bar.setRange(0, 0)
        else:
            self.progress_bar.setRange(0, 1)
            self.progress_bar.setValue(0)
        self._update_controls_state()

    def _update_controls_state(self) -> None:
        has_mesh = self.active_mesh is not None
        enabled = not self._busy
        self.btn_import.setEnabled(enabled)
        self.btn_inspect.setEnabled(enabled and has_mesh)
        self.btn_repair.setEnabled(enabled and has_mesh)
        self.btn_run_sim.setEnabled(enabled and has_mesh)
        self.btn_export_pdf.setEnabled(enabled and has_mesh)
        is_supersonic = self.cmb_regime.currentIndex() == 0
        self.spn_mach.setEnabled(enabled and is_supersonic)
        self.cmb_field.setEnabled(enabled and is_supersonic)

    def _run_background(
        self,
        status_msg: str,
        fn: Callable[[], Any],
        on_success: Callable[[Any], None],
    ) -> None:
        if self._busy:
            return
        self._set_busy(True, status_msg)
        worker = _TaskWorker(fn)
        self._active_workers.append(worker)

        def _cleanup_ref() -> None:
            if worker in self._active_workers:
                self._active_workers.remove(worker)

        def _ok(res: Any) -> None:
            _cleanup_ref()
            self._set_busy(False)
            on_success(res)

        def _err(tb: str) -> None:
            _cleanup_ref()
            self._set_busy(False, "Operation failed — see error dialog.")
            QMessageBox.critical(self, "Operation Error", tb)

        worker.signals.finished.connect(_ok)
        worker.signals.failed.connect(_err)
        self.thread_pool.start(worker)

    def _on_import_clicked(self) -> None:
        models_dir = self.base_dir / "models"
        start_dir = str(models_dir if models_dir.is_dir() else self.base_dir)
        file_path, _ = QFileDialog.getOpenFileName(
            self,
            "Select 3D Geometry",
            start_dir,
            "3D Meshes (*.stl *.obj *.ply *.off);;All Files (*.*)",
        )
        if not file_path:
            return
        path = Path(file_path)

        def _load() -> tuple[
            Path, trimesh.Trimesh, MeshReport, dict[str, Any], dict[str, Any]
        ]:
            mesh = load_mesh(path)
            report = inspect_mesh(mesh)
            metrics = characterize_cfd(
                mesh, source_file=path, flow_axis=self.cmb_axis.currentText()
            )
            compat = build_compatibility_report(mesh, report)
            return path, mesh, report, metrics, compat

        self._run_background(f"Loading {path.name}...", _load, self._on_model_loaded)

    def _on_model_loaded(
        self,
        payload: tuple[Path, trimesh.Trimesh, MeshReport, dict[str, Any], dict[str, Any]],
    ) -> None:
        path, mesh, report, metrics, compat = payload
        self.active_path = path
        self.active_mesh = mesh
        self.active_report = report
        self.last_metrics = metrics
        self.last_compatibility = compat
        self._generated_images.clear()
        self._update_diagnostics_ui()
        self._refresh_3d_viewport()
        self._refresh_orientation_preview()
        self._render_compatibility_html()
        self.txt_metrics.setPlainText(json.dumps(metrics, indent=2))
        self.lbl_status.setText(f"Loaded {path.name} ({report.face_count:,} faces).")
        self._update_controls_state()

    def _update_diagnostics_ui(self) -> None:
        r = self.active_report
        if r is None or self.active_path is None:
            return
        self.model_badge.setText(f"{self.active_path.name}  ({r.face_count:,} faces)")
        if r.is_cfd_fea_ready and r.max_aspect_ratio <= 100.0:
            self.ready_badge.setText("CFD / FEA READY")
            self.ready_badge.setObjectName("badgeReady")
        elif r.is_cfd_fea_ready:
            self.ready_badge.setText(f"SLIVER WARNING (AR {r.max_aspect_ratio:.0f})")
            self.ready_badge.setObjectName("badgeWarn")
        else:
            self.ready_badge.setText("NEEDS REPAIR")
            self.ready_badge.setObjectName("badgeWarn")
        self.ready_badge.style().unpolish(self.ready_badge)
        self.ready_badge.style().polish(self.ready_badge)

        self.kpi_verts.setText(f"{r.vertex_count:,}")
        self.kpi_faces.setText(f"{r.face_count:,}")
        self.kpi_water.setText("Yes" if r.is_watertight else "No")
        self.kpi_aspect.setText(f"{r.max_aspect_ratio:,.1f}")
        self.kpi_comps.setText(str(r.component_count))
        self.kpi_vol.setText(f"{r.volume:.4g}" if r.volume is not None else "Open")

    def _refresh_3d_viewport(self) -> None:
        if self._plotter is None or self.active_mesh is None:
            return
        import pyvista as pv

        self._plotter.clear()
        pv_mesh = pv.wrap(self.active_mesh)
        self._plotter.add_mesh(
            pv_mesh,
            color="#38bdf8",
            show_edges=self.chk_edges.isChecked(),
            edge_color="#1e293b",
            smooth_shading=True,
        )
        self._plotter.add_axes()
        self._plotter.reset_camera()

    def _reset_3d_camera(self) -> None:
        if self._plotter is not None:
            self._plotter.reset_camera()

    def _on_inspect_clicked(self) -> None:
        if self.active_mesh is None or self.active_path is None:
            return
        mesh = self.active_mesh
        path = self.active_path
        axis = self.cmb_axis.currentText()

        def _work() -> tuple[MeshReport, dict[str, Any], dict[str, Any]]:
            rep = inspect_mesh(mesh)
            met = characterize_cfd(mesh, source_file=path, flow_axis=axis)
            comp = build_compatibility_report(mesh, rep)
            return rep, met, comp

        def _done(res: tuple[MeshReport, dict[str, Any], dict[str, Any]]) -> None:
            self.active_report, self.last_metrics, self.last_compatibility = res
            self._update_diagnostics_ui()
            self._render_compatibility_html()
            self.txt_metrics.setPlainText(json.dumps(self.last_metrics, indent=2))
            self.lbl_status.setText("Diagnostics, compatibility, and CFD metrics refreshed.")

        self._run_background("Inspecting mesh & computing CFD metrics...", _work, _done)

    def _on_repair_clicked(self) -> None:
        if self.active_mesh is None or self.active_path is None:
            return
        mesh = self.active_mesh
        src_path = self.active_path
        unit_choice = self.cmb_unit.currentText()
        unit = detect_unit(mesh.extents) if unit_choice == "auto" else unit_choice
        axis = self.cmb_axis.currentText()
        target_faces = self.spn_target_faces.value() or None
        keep_largest = self.chk_keep_largest.isChecked()
        center_ground = self.chk_center_ground.isChecked()

        def _work() -> tuple[Path, trimesh.Trimesh, MeshReport, dict[str, Any], dict[str, Any]]:
            cfg = CleanupConfig(
                unit=unit,
                target_faces=target_faces,
                keep_largest_component=keep_largest,
                center_xy_ground_z=center_ground,
            )
            res = cleanup_mesh(mesh, config=cfg)
            out_stl = src_path.with_name(f"{src_path.stem}_cfd_ready.stl")
            saved_stl = save_mesh(res.mesh, out_stl)
            metrics = characterize_cfd(res.mesh, source_file=src_path, flow_axis=axis)
            metrics_path = src_path.with_name(f"{src_path.stem}_cfd_metrics.json")
            metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
            compat = build_compatibility_report(res.mesh, res.after)
            return saved_stl, res.mesh, res.after, metrics, compat

        def _done(
            res: tuple[Path, trimesh.Trimesh, MeshReport, dict[str, Any], dict[str, Any]],
        ) -> None:
            saved_stl, clean_mesh, after_rep, metrics, compat = res
            self.active_path = saved_stl
            self.active_mesh = clean_mesh
            self.active_report = after_rep
            self.last_metrics = metrics
            self.last_compatibility = compat
            self._update_diagnostics_ui()
            self._refresh_3d_viewport()
            self._refresh_orientation_preview()
            self._render_compatibility_html()
            self.txt_metrics.setPlainText(json.dumps(metrics, indent=2))
            self._switch_viz_tab(2)
            self.lbl_status.setText(f"Saved repaired mesh: {saved_stl.name}")

        self._run_background("Running cleanup pipeline & exporting CFD-ready STL...", _work, _done)

    def _on_run_sim_clicked(self) -> None:
        if self.active_mesh is None or self.active_path is None:
            return
        mesh = self.active_mesh
        src_path = self.active_path
        is_supersonic = self.cmb_regime.currentIndex() == 0
        view = self.cmb_view.currentText()
        facing = self.cmb_facing.currentText()
        mach = float(self.spn_mach.value())
        field = self.cmb_field.currentText()
        steps = int(self.spn_steps.value())
        gif_interval = int(self.spn_gif_interval.value())
        save_gif = self.chk_save_gif.isChecked()

        post_dir = self.base_dir / "post_processing"
        post_dir.mkdir(parents=True, exist_ok=True)

        def _work() -> tuple[Path, Path | None, str]:
            if is_supersonic:
                out_png = post_dir / f"{src_path.stem}_{view}_mach{mach:.1f}_shock.png"
                out_gif = post_dir / f"{src_path.stem}_{view}_mach{mach:.1f}_shock_timelapse.gif"
                cfg = SupersonicConfig(
                    view=view,
                    side_facing=facing,
                    mach=mach,
                    field=field,
                    timesteps=steps,
                    live_plot=False,
                    save_gif=save_gif,
                    gif_frame_interval=gif_interval,
                )
                res = save_supersonic_preview(
                    mesh,
                    out_png,
                    config=cfg,
                    title=f"{src_path.name} — {view.title()} Mach {mach:.2f} ({field.title()})",
                    output_gif=out_gif,
                )
                max_m = float(np.nanmax(res.mach_field))
                msg = f"Supersonic Mach {mach:.2f} complete — max Mach {max_m:.2f}"
                return out_png, res.output_gif, msg

            out_png = post_dir / f"{src_path.stem}_{view}_lbm_preview.png"
            out_gif = post_dir / f"{src_path.stem}_{view}_lbm_timelapse.gif"
            cfg_lbm = LBMConfig(
                view=view,
                side_facing=facing,
                timesteps=steps,
                live_plot=False,
                save_gif=save_gif,
                gif_frame_interval=gif_interval,
            )
            res_lbm = save_lbm_preview(
                mesh,
                out_png,
                config=cfg_lbm,
                title=f"{src_path.name} — {view.title()} Upright LBM",
                output_gif=out_gif,
            )
            msg = f"Subsonic LBM complete — max speed {float(res_lbm.speed.max()):.4f}"
            return out_png, res_lbm.output_gif, msg

        def _done(res: tuple[Path, Path | None, str]) -> None:
            png_path, gif_path, msg = res
            self.last_png_path = png_path
            self.last_gif_path = gif_path
            if png_path not in self._generated_images:
                self._generated_images.append(png_path)
            self._load_png_preview(png_path)
            if gif_path is not None and gif_path.exists():
                self._load_gif_preview(gif_path)
                self._switch_viz_tab(1)
            else:
                self._switch_viz_tab(0)
            self.lbl_status.setText(msg)

        label = (
            f"Running Supersonic Euler (Mach {mach:.2f})..."
            if is_supersonic
            else "Running 2D LBM..."
        )
        self._run_background(label, _work, _done)

    def _load_png_preview(self, png_path: Path) -> None:
        pix = QPixmap(str(png_path))
        if not pix.isNull():
            scaled = pix.scaled(
                self.lbl_png_view.size().expandedTo(QSize(640, 220)),
                Qt.AspectRatioMode.KeepAspectRatio,
                Qt.TransformationMode.SmoothTransformation,
            )
            self.lbl_png_view.setPixmap(scaled)

    def _load_gif_preview(self, gif_path: Path) -> None:
        if self._gif_movie is not None:
            self._gif_movie.stop()
            self._gif_movie.deleteLater()
        movie = QMovie(str(gif_path))
        movie.setScaledSize(QSize(720, 270))
        self.lbl_gif_view.setMovie(movie)
        movie.start()
        self._gif_movie = movie

    def _switch_viz_tab(self, idx: int) -> None:
        self.viz_stack.setCurrentIndex(idx)
        self.btn_tab_png.setChecked(idx == 0)
        self.btn_tab_gif.setChecked(idx == 1)
        self.btn_tab_compat.setChecked(idx == 2)
        self.btn_tab_metrics.setChecked(idx == 3)

    def _refresh_orientation_preview(self) -> None:
        if self.active_mesh is None:
            return
        view = self.cmb_view.currentText()
        facing = self.cmb_facing.currentText()
        self.lbl_orient_info.setText(
            f"View: {view.upper()}  |  Facing: {facing.upper()}  |  Flow: Left → Right"
        )
        try:
            mask = mesh_to_upright_mask(
                self.active_mesh,
                nx=220,
                ny=90,
                view=view,
                height_fraction=0.45,
                side_facing=facing,
            )
        except Exception as exc:
            self.lbl_orient_preview.setText(f"Orientation preview failed: {exc}")
            return

        ny, nx = mask.shape
        rgb = np.full((ny, nx, 3), (13, 19, 29), dtype=np.uint8)
        rgb[mask] = (56, 189, 248)  # bright cyan silhouette
        # Flip vertically so Z=0 is at the bottom
        rgb_disp = np.ascontiguousarray(rgb[::-1])
        qimg = QImage(rgb_disp.data, nx, ny, 3 * nx, QImage.Format.Format_RGB888)
        pix = QPixmap.fromImage(qimg).scaled(
            self.lbl_orient_preview.size().expandedTo(QSize(240, 170)),
            Qt.AspectRatioMode.KeepAspectRatio,
            Qt.TransformationMode.FastTransformation,
        )
        # Draw flow direction arrows on the left inlet side
        painter = QPainter(pix)
        painter.setPen(QPen(QColor("#22d3ee"), 2))
        for frac in (0.25, 0.5, 0.75):
            y = int(pix.height() * frac)
            painter.drawLine(8, y, 36, y)
            painter.drawLine(30, y - 4, 36, y)
            painter.drawLine(30, y + 4, 36, y)
        painter.end()
        self.lbl_orient_preview.setPixmap(pix)

    def _render_compatibility_html(self) -> None:
        comp = self.last_compatibility
        if not comp:
            return
        badge_colors = {
            "COMPATIBLE": "#10b981",
            "WARNING": "#f59e0b",
            "INCOMPATIBLE": "#ef4444",
        }
        rows = []
        for s in comp.get("solvers", []):
            color = badge_colors.get(s["status"], "#94a3b8")
            rows.append(
                f"<tr>"
                f"<td style='padding:6px 10px; color:#f8fafc;'><b>{s['solver']}</b></td>"
                f"<td style='padding:6px 10px; color:{color};'><b>{s['status']}</b></td>"
                f"<td style='padding:6px 10px; color:#cbd5e1;'>{s['notes']}</td>"
                f"</tr>"
            )
        html = (
            "<div style='font-family: Segoe UI, sans-serif; font-size: 9.5pt;'>"
            f"<p style='color:#94a3b8;'>Min Edge Length: "
            f"<b style='color:#f8fafc;'>{comp.get('min_edge_length', 0.0):.3e}</b></p>"
            "<table cellspacing='0' cellpadding='2' style='width:100%; border-collapse:collapse;'>"
            "<tr style='border-bottom:1px solid #334155; color:#38bdf8;'>"
            "<th align='left' style='padding:6px 10px;'>Software</th>"
            "<th align='left' style='padding:6px 10px;'>Status</th>"
            "<th align='left' style='padding:6px 10px;'>Assessment / Action</th>"
            "</tr>"
            + "".join(rows)
            + "</table></div>"
        )
        self.txt_compat.setHtml(html)

    def _on_export_pdf_clicked(self) -> None:
        if (
            self.active_mesh is None
            or self.active_path is None
            or self.active_report is None
            or self.last_metrics is None
        ):
            return
        post_dir = self.base_dir / "post_processing"
        post_dir.mkdir(parents=True, exist_ok=True)
        stem = self.active_path.stem.removesuffix("_cfd_ready")
        pdf_path = post_dir / f"{stem}_cfd_report.pdf"
        compat = self.last_compatibility or build_compatibility_report(
            self.active_mesh, self.active_report
        )
        # Include any matching PNGs already in post_processing/ plus tracked run images
        discovered_pngs = sorted(post_dir.glob(f"{stem}_*.png"))
        all_imgs = list(dict.fromkeys([*self._generated_images, *discovered_pngs]))
        report = self.active_report
        metrics = self.last_metrics
        model_name = self.active_path.name

        def _work() -> Path:
            return generate_pdf_report(
                pdf_path,
                model_name=model_name,
                report=report,
                cfd_metrics=metrics,
                compatibility=compat,
                image_paths=all_imgs,
            )

        def _done(out_pdf: Path) -> None:
            self.lbl_status.setText(f"Saved PDF report: {out_pdf}")
            QMessageBox.information(
                self,
                "PDF Report Generated",
                f"Saved comprehensive CFD & flow report to:\n{out_pdf}",
            )

        self._run_background(f"Generating PDF report {pdf_path.name}...", _work, _done)

    def _on_open_post_processing(self) -> None:
        post_dir = self.base_dir / "post_processing"
        post_dir.mkdir(parents=True, exist_ok=True)
        if sys.platform.startswith("win"):
            os.startfile(post_dir)  # noqa: S606
        elif sys.platform == "darwin":
            subprocess.Popen(["open", str(post_dir)])
        else:
            subprocess.Popen(["xdg-open", str(post_dir)])

    def closeEvent(self, event: Any) -> None:  # noqa: N802
        if self._gif_movie is not None:
            self._gif_movie.stop()
        if self._plotter is not None:
            self._plotter.close()
        super().closeEvent(event)


def run_gui(base_dir: Path | None = None) -> int:
    """Launch the Bento-Box PySide6 desktop GUI."""
    app = QApplication.instance() or QApplication(sys.argv)
    window = GeometryCleanupWindow(base_dir=base_dir)
    window.show()
    return int(app.exec())
