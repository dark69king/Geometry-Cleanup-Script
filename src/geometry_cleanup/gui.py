"""Liquid-Glass Bento Grid desktop GUI for Geometry Cleanup Studio (PySide6 + PyVistaQt)."""

from __future__ import annotations

import json
import os
import random
import subprocess
import sys
import time
import traceback
from collections.abc import Callable
from pathlib import Path
from typing import Any

# Ensure Matplotlib never tries to spin up a secondary GUI backend from worker threads.
os.environ.setdefault("MPLBACKEND", "Agg")

import numpy as np
import trimesh
from PySide6.QtCore import (
    Property,
    QEasingCurve,
    QObject,
    QPointF,
    QPropertyAnimation,
    QRunnable,
    QSize,
    Qt,
    QThreadPool,
    QTimer,
    Signal,
)
from PySide6.QtGui import (
    QColor,
    QFont,
    QFontMetrics,
    QImage,
    QMouseEvent,
    QMovie,
    QPainter,
    QPainterPath,
    QPaintEvent,
    QPen,
    QPixmap,
    QRadialGradient,
)
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QFrame,
    QGraphicsOpacityEffect,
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

_LIQUID_GLASS_QSS = """
QMainWindow {
    background-color: #101214;
    color: #f8fafc;
    font-family: "Segoe UI", "Inter", sans-serif;
    font-size: 10pt;
}
QWidget {
    color: #f8fafc;
}
QFrame#bentoCard {
    background-color: rgba(26, 36, 40, 178);
    border: 1px solid rgba(255, 255, 255, 34);
    border-radius: 18px;
}
QFrame#kpiTile {
    background-color: rgba(14, 20, 24, 165);
    border: 1px solid rgba(255, 255, 255, 20);
    border-radius: 12px;
}
QFrame#alertWarn {
    background-color: rgba(120, 53, 15, 130);
    border: 1px solid rgba(251, 191, 36, 130);
    border-radius: 12px;
}
QFrame#alertOk {
    background-color: rgba(6, 78, 59, 120);
    border: 1px solid rgba(52, 211, 153, 120);
    border-radius: 12px;
}
QLabel, QCheckBox {
    color: #f8fafc;
    background-color: transparent;
}
QLabel#heroTitle {
    font-size: 18pt;
    font-weight: 700;
    color: #ffffff;
}
QLabel#heroSubtitle {
    font-size: 9.5pt;
    color: rgba(226, 232, 240, 190);
}
QLabel#cardTitle {
    font-size: 9.5pt;
    font-weight: 700;
    letter-spacing: 1.2px;
    color: rgba(203, 213, 225, 220);
}
QLabel#kpiLabel {
    font-size: 8.5pt;
    color: rgba(148, 163, 184, 220);
}
QLabel#kpiValue {
    font-size: 11.5pt;
    font-weight: 700;
    color: #ffffff;
}
QLabel#badgeNeutral {
    background-color: rgba(255, 255, 255, 20);
    color: #e2e8f0;
    border: 1px solid rgba(255, 255, 255, 36);
    border-radius: 13px;
    padding: 5px 12px;
    font-size: 9pt;
    font-weight: 600;
}
QLabel#badgeReady {
    background-color: rgba(16, 185, 129, 45);
    color: #6ee7b7;
    border: 1px solid rgba(52, 211, 153, 160);
    border-radius: 13px;
    padding: 5px 12px;
    font-size: 9pt;
    font-weight: 600;
}
QLabel#badgeWarn {
    background-color: rgba(239, 68, 68, 45);
    color: #fca5a5;
    border: 1px solid rgba(248, 113, 113, 160);
    border-radius: 13px;
    padding: 5px 12px;
    font-size: 9pt;
    font-weight: 600;
}
QCheckBox::indicator {
    width: 16px;
    height: 16px;
    border-radius: 5px;
    border: 1px solid rgba(255, 255, 255, 65);
    background-color: rgba(15, 23, 30, 180);
}
QCheckBox::indicator:checked {
    background-color: #22d3ee;
    border-color: #67e8f9;
}
QPushButton {
    background-color: rgba(255, 255, 255, 18);
    color: #f8fafc;
    border: 1px solid rgba(255, 255, 255, 48);
    border-radius: 14px;
    padding: 7px 14px;
    font-weight: 600;
}
QPushButton:hover {
    background-color: rgba(255, 255, 255, 34);
    border-color: rgba(255, 255, 255, 95);
}
QPushButton:disabled {
    background-color: rgba(255, 255, 255, 8);
    color: rgba(148, 163, 184, 110);
    border-color: rgba(255, 255, 255, 18);
}
QPushButton#primaryBtn {
    background-color: rgba(14, 165, 233, 155);
    color: #ffffff;
    border: 1px solid rgba(125, 211, 252, 190);
}
QPushButton#primaryBtn:hover {
    background-color: rgba(2, 132, 199, 210);
}
QPushButton#accentBtn {
    background-color: rgba(217, 119, 6, 150);
    color: #ffffff;
    border: 1px solid rgba(251, 191, 36, 180);
}
QPushButton#accentBtn:hover {
    background-color: rgba(180, 83, 9, 210);
}
QPushButton#miniAlertBtn {
    background-color: rgba(251, 191, 36, 35);
    color: #fde68a;
    border: 1px solid rgba(251, 191, 36, 130);
    border-radius: 9px;
    padding: 4px 10px;
    font-size: 8.5pt;
}
QPushButton#miniAlertBtn:hover {
    background-color: rgba(251, 191, 36, 65);
}
QPushButton#tabBtn {
    background-color: rgba(255, 255, 255, 12);
    color: #cbd5e1;
    border: 1px solid rgba(255, 255, 255, 28);
    border-radius: 11px;
    padding: 5px 12px;
}
QPushButton#tabBtn:checked {
    background-color: rgba(34, 211, 238, 55);
    color: #ffffff;
    border-color: rgba(103, 232, 249, 175);
}
QComboBox, QSpinBox, QDoubleSpinBox {
    background-color: rgba(12, 18, 22, 190);
    color: #f8fafc;
    border: 1px solid rgba(255, 255, 255, 38);
    border-radius: 9px;
    padding: 4px 8px;
}
QComboBox QAbstractItemView {
    background-color: #162026;
    color: #f8fafc;
    selection-background-color: #0284c7;
    selection-color: #ffffff;
    border: 1px solid rgba(255, 255, 255, 50);
}
QTextEdit#logBox {
    background-color: rgba(12, 17, 21, 185);
    color: #f1f5f9;
    border: 1px solid rgba(255, 255, 255, 24);
    border-radius: 12px;
    font-family: "Consolas", "Cascadia Mono", monospace;
    font-size: 9pt;
}
QProgressBar {
    background-color: rgba(12, 18, 22, 180);
    border: 1px solid rgba(255, 255, 255, 30);
    border-radius: 6px;
    height: 8px;
    text-align: center;
}
QProgressBar::chunk {
    background: qlineargradient(x1:0, y1:0, x2:1, y2:0, stop:0 #22d3ee, stop:1 #f59e0b);
    border-radius: 5px;
}
QScrollArea {
    border: none;
    background-color: transparent;
}
QScrollBar:vertical {
    background: transparent;
    width: 6px;
    margin: 4px 1px 4px 1px;
}
QScrollBar::handle:vertical {
    background: rgba(255, 255, 255, 42);
    border-radius: 3px;
    min-height: 28px;
}
QScrollBar::handle:vertical:hover {
    background: rgba(34, 211, 238, 140);
}
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical,
QScrollBar::add-page:vertical, QScrollBar::sub-page:vertical {
    background: transparent;
    height: 0px;
}
QScrollBar:horizontal {
    height: 0px;
}
"""


_WELCOME_MESSAGES = (
    "welcome",
    "welcome back",
    "ready to simulate",
    "aerodynamics lab",
    "cfd & fea studio",
)


class _StartupOverlay(QWidget):
    """Editorial startup overlay: typing-in Arial Black title + fading Arial welcome."""

    completed = Signal()

    def __init__(self, parent: QWidget) -> None:
        super().__init__(parent)
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, False)
        self._edge_phase = 0.0
        self._welcome_alpha = 0.0
        self._overlay_alpha = 1.0
        self._running = False

        self._full_title = "geometry\ncleanup studio."
        self._typed_chars = 0
        self._welcome_text = random.choice(_WELCOME_MESSAGES)  # noqa: S311

        # Left heavy title: Arial Black, tight tracking (-50)
        self._title_font = QFont("Arial Black", 48)
        self._title_font.setWeight(QFont.Weight.Black)
        self._title_font.setLetterSpacing(QFont.SpacingType.PercentageSpacing, 93.0)

        # Right welcome text: Gotham Light (Spotify font), tight tracking
        self._welcome_font = QFont("Gotham Light", 19)
        self._welcome_font.setStyleHint(QFont.StyleHint.SansSerif)
        self._welcome_font.setWeight(QFont.Weight.Light)
        self._welcome_font.setLetterSpacing(QFont.SpacingType.PercentageSpacing, 95.0)

        self._edge_timer = QTimer(self)
        self._edge_timer.setInterval(30)
        self._edge_timer.timeout.connect(self._tick_edge)

        self._type_timer = QTimer(self)
        self._type_timer.setInterval(62)
        self._type_timer.timeout.connect(self._tick_type)

        self._fade_in_anim: QPropertyAnimation | None = None
        self._fade_out_anim: QPropertyAnimation | None = None

    def _get_welcome_alpha(self) -> float:
        return self._welcome_alpha

    def _set_welcome_alpha(self, val: float) -> None:
        self._welcome_alpha = float(val)
        self.update()

    welcomeAlpha = Property(float, _get_welcome_alpha, _set_welcome_alpha)  # noqa: N815

    def _get_overlay_alpha(self) -> float:
        return self._overlay_alpha

    def _set_overlay_alpha(self, val: float) -> None:
        self._overlay_alpha = float(val)
        self.update()

    overlayAlpha = Property(float, _get_overlay_alpha, _set_overlay_alpha)  # noqa: N815

    def _tick_edge(self) -> None:
        self._edge_phase += 0.045
        self.update()

    def _tick_type(self) -> None:
        if self._typed_chars < len(self._full_title):
            self._typed_chars += 1
            self.update()
            return
        self._type_timer.stop()
        # Fade in right-hand welcome text once typing finishes
        anim_in = QPropertyAnimation(self, b"welcomeAlpha", self)
        anim_in.setDuration(850)
        anim_in.setStartValue(0.0)
        anim_in.setEndValue(1.0)
        anim_in.setEasingCurve(QEasingCurve.Type.OutCubic)
        anim_in.finished.connect(lambda: QTimer.singleShot(750, self._fade_out))
        self._fade_in_anim = anim_in
        anim_in.start()

    def paintEvent(self, event: QPaintEvent) -> None:  # noqa: N802
        if self._overlay_alpha <= 0.005:
            return
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setOpacity(self._overlay_alpha)

        w, h = float(self.width()), float(self.height())
        painter.fillRect(self.rect(), QColor("#050607"))

        # Seamless, subtle curved vignette glow around the edges & corners
        breath = 0.5 + 0.5 * float(np.sin(self._edge_phase))
        center = QPointF(w * 0.5, h * 0.5)
        radius = float(np.hypot(w * 0.5, h * 0.5))

        vignette = QRadialGradient(center, radius)
        vignette.setColorAt(0.0, QColor(5, 6, 7, 0))
        vignette.setColorAt(0.70, QColor(5, 6, 7, 0))
        vignette.setColorAt(0.89, QColor(24, 96, 112, int(18 + 12 * breath)))
        vignette.setColorAt(1.0, QColor(160, 100, 48, int(22 + 14 * (1.0 - breath))))
        painter.fillRect(self.rect(), vignette)

        for inset, width_px, a in ((10.0, 18.0, 12), (4.0, 8.0, 18)):
            path = QPainterPath()
            path.addRoundedRect(
                inset, inset, max(1.0, w - 2 * inset), max(1.0, h - 2 * inset), 28.0, 28.0
            )
            pen = QPen(QColor(56, 189, 248, int(a * (0.7 + 0.3 * breath))), width_px)
            pen.setJoinStyle(Qt.PenJoinStyle.RoundJoin)
            painter.strokePath(path, pen)

        margin_x = int(w * 0.065)
        # Left typed title ("geometry" / "cleanup studio.") with tight editorial leading
        typed_str = self._full_title[: self._typed_chars]
        if typed_str:
            painter.setFont(self._title_font)
            painter.setPen(QColor(255, 255, 255))
            fm = QFontMetrics(self._title_font)
            line_step = int(fm.ascent() * 0.90)
            parts = typed_str.split("\n", 1)
            center_y = int(h * 0.5)
            y1 = center_y - (line_step // 2) + (fm.ascent() // 3)
            painter.drawText(margin_x, y1, parts[0])
            if len(parts) > 1 and parts[1]:
                painter.drawText(margin_x, y1 + line_step, parts[1])

        # Right fading welcome text ("welcome")
        if self._welcome_alpha > 0.005:
            painter.setFont(self._welcome_font)
            painter.setPen(QColor(255, 255, 255, int(255 * self._welcome_alpha)))
            right_rect = self.rect().adjusted(int(w * 0.5), 0, -margin_x, 0)
            painter.drawText(
                right_rect,
                Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter,
                self._welcome_text,
            )

        painter.end()

    def start(self) -> None:
        if self._running:
            return
        self._running = True
        self._edge_timer.start()
        self._type_timer.start()

    def _fade_out(self) -> None:
        anim_out = QPropertyAnimation(self, b"overlayAlpha", self)
        anim_out.setDuration(700)
        anim_out.setStartValue(1.0)
        anim_out.setEndValue(0.0)
        anim_out.setEasingCurve(QEasingCurve.Type.InOutQuad)
        anim_out.finished.connect(self._finish)
        self._fade_out_anim = anim_out
        anim_out.start()

    def _finish(self) -> None:
        self._type_timer.stop()
        self._edge_timer.stop()
        self.hide()
        self.completed.emit()
        self.deleteLater()


class _LiquidGlassCanvas(QWidget):
    """Root canvas that paints a flowing teal/amber atmospheric gradient."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setMouseTracking(True)
        self._target = QPointF(0.65, 0.35)
        self._current = QPointF(0.65, 0.35)
        self._phase = 0.0
        self._simulating = False

        self._anim_timer = QTimer(self)
        self._anim_timer.setInterval(33)
        self._anim_timer.timeout.connect(self._tick)
        self._anim_timer.start()

    def set_simulating(self, active: bool) -> None:
        self._simulating = active

    def mouseMoveEvent(self, event: QMouseEvent) -> None:  # noqa: N802
        w = max(1, self.width())
        h = max(1, self.height())
        pos = event.position()
        self._target = QPointF(
            min(1.0, max(0.0, pos.x() / w)),
            min(1.0, max(0.0, pos.y() / h)),
        )
        super().mouseMoveEvent(event)

    def _tick(self) -> None:
        self._phase += 0.05 if self._simulating else 0.015
        if self._simulating:
            tx = 0.5 + 0.25 * float(np.cos(self._phase))
            ty = 0.45 + 0.2 * float(np.sin(self._phase * 1.3))
            self._target = QPointF(tx, ty)

        dx = self._target.x() - self._current.x()
        dy = self._target.y() - self._current.y()
        if abs(dx) > 0.001 or abs(dy) > 0.001 or self._simulating:
            self._current = QPointF(
                self._current.x() + dx * 0.08,
                self._current.y() + dy * 0.08,
            )
            self.update()

    def paintEvent(self, event: QPaintEvent) -> None:  # noqa: N802
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        w = float(self.width())
        h = float(self.height())
        painter.fillRect(self.rect(), QColor("#101214"))

        # Cool teal atmospheric glow following cursor / flow
        cx1 = self._current.x() * w
        cy1 = self._current.y() * h
        grad1 = QRadialGradient(cx1, cy1, max(w, h) * 0.55)
        grad1.setColorAt(0.0, QColor(28, 86, 98, 125 if self._simulating else 95))
        grad1.setColorAt(0.55, QColor(18, 52, 62, 48))
        grad1.setColorAt(1.0, QColor(16, 18, 20, 0))
        painter.fillRect(self.rect(), grad1)

        # Warm amber/copper counter-glow (like the Bento reference light flare)
        cx2 = (1.0 - self._current.x() * 0.6) * w
        cy2 = (0.25 + 0.35 * self._current.y()) * h
        grad2 = QRadialGradient(cx2, cy2, max(w, h) * 0.45)
        grad2.setColorAt(0.0, QColor(168, 96, 48, 85 if self._simulating else 65))
        grad2.setColorAt(0.55, QColor(92, 54, 34, 30))
        grad2.setColorAt(1.0, QColor(16, 18, 20, 0))
        painter.fillRect(self.rect(), grad2)
        painter.end()
        super().paintEvent(event)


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
    """Create a liquid-glass Bento card container with consistent margins."""
    card = QFrame()
    card.setObjectName("bentoCard")
    layout = QVBoxLayout(card)
    layout.setContentsMargins(14, 12, 14, 12)
    layout.setSpacing(10)
    if title:
        lbl = QLabel(f"•  {title.upper()}  •")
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
    """Liquid-Glass Bento Grid desktop window for Geometry Cleanup Studio."""

    def __init__(self, base_dir: Path | None = None) -> None:
        super().__init__()
        self.base_dir = (base_dir or Path.cwd()).resolve()
        self.thread_pool = QThreadPool.globalInstance()
        self._active_workers: list[_TaskWorker] = []
        self._busy = False
        self._task_started_at = 0.0
        self._task_label = ""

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
        self._airfoil_lab: Any = None
        self._bento_cards: list[QWidget] = []
        self._card_anims: list[QPropertyAnimation] = []
        self._startup_done = False
        self._startup_overlay: _StartupOverlay | None = None

        self._elapsed_timer = QTimer(self)
        self._elapsed_timer.setInterval(250)
        self._elapsed_timer.timeout.connect(self._update_elapsed_status)

        self.setWindowTitle("Geometry Cleanup Studio — Liquid-Glass CFD / FEA")
        self.resize(1400, 880)
        self.setMinimumSize(1100, 740)
        self.setStyleSheet(_LIQUID_GLASS_QSS)

        self._build_ui()
        self._update_controls_state()

    def _build_ui(self) -> None:
        self._canvas = _LiquidGlassCanvas()
        self.setCentralWidget(self._canvas)
        root_lay = QVBoxLayout(self._canvas)
        root_lay.setContentsMargins(18, 16, 18, 16)

        self._main_stack = QStackedWidget()
        root_lay.addWidget(self._main_stack)

        cleanup_page = QWidget()
        cleanup_page.setStyleSheet("background-color: transparent;")
        self._main_stack.addWidget(cleanup_page)
        outer = QVBoxLayout(cleanup_page)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(14)

        # --- Minimalist Reference-Style Hero Header ---
        header_row = QHBoxLayout()
        header_row.setSpacing(12)

        title_col = QVBoxLayout()
        title_col.setSpacing(3)
        hero = QLabel("Geometry Cleanup Studio")
        hero.setObjectName("heroTitle")
        sub = QLabel(
            f"Watertight CAD/STL repair, commercial CFD readiness, & 2D LBM / Supersonic shocks  "
            f"|  {self.base_dir}"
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

        self.btn_open_post = QPushButton("post_processing/ ↗")
        self.btn_open_post.clicked.connect(self._on_open_post_processing)
        header_row.addWidget(self.btn_open_post)

        self.btn_export_pdf = QPushButton("Export PDF Report")
        self.btn_export_pdf.setObjectName("accentBtn")
        self.btn_export_pdf.clicked.connect(self._on_export_pdf_clicked)
        header_row.addWidget(self.btn_export_pdf)

        self.btn_airfoil_lab = QPushButton("NACA Airfoil Lab ↗")
        self.btn_airfoil_lab.clicked.connect(self._on_open_airfoil_lab)
        header_row.addWidget(self.btn_airfoil_lab)

        outer.addLayout(header_row)

        # --- Middle 2-Column Bento Grid ---
        body_row = QHBoxLayout()
        body_row.setSpacing(14)

        left_scroll = QScrollArea()
        left_scroll.setWidgetResizable(True)
        left_scroll.setFixedWidth(400)
        left_container = QWidget()
        left_container.setStyleSheet("background-color: transparent;")
        left_col = QVBoxLayout(left_container)
        left_col.setContentsMargins(0, 0, 4, 0)
        left_col.setSpacing(14)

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

        # Card 2: Cleanup & ANSYS Prep + Mini Incompatibility Alerts
        rep_card, rep_lay = _make_card("Cleanup & ANSYS Prep")

        self.alert_frame = QFrame()
        self.alert_frame.setObjectName("alertWarn")
        self.alert_frame.setVisible(False)
        alert_lay = QVBoxLayout(self.alert_frame)
        alert_lay.setContentsMargins(10, 8, 10, 8)
        alert_lay.setSpacing(6)
        self.lbl_alert_text = QLabel("")
        self.lbl_alert_text.setWordWrap(True)
        self.lbl_alert_text.setStyleSheet("font-size: 8.8pt; color: #fef3c7;")
        alert_lay.addWidget(self.lbl_alert_text)
        self.btn_apply_preset = QPushButton("Apply ANSYS Safe Target (100k faces)")
        self.btn_apply_preset.setObjectName("miniAlertBtn")
        self.btn_apply_preset.clicked.connect(self._on_apply_ansys_preset)
        alert_lay.addWidget(self.btn_apply_preset)
        rep_lay.addWidget(self.alert_frame)

        rep_grid = QGridLayout()
        rep_grid.setSpacing(8)
        rep_grid.addWidget(QLabel("Source Unit"), 0, 0)
        self.cmb_unit = QComboBox()
        self.cmb_unit.addItems(["auto", "m", "cm", "mm", "in"])
        rep_grid.addWidget(self.cmb_unit, 0, 1)

        rep_grid.addWidget(QLabel("Flow Axis (Metrics)"), 1, 0)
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

        # Card 3: 2D Flow & Supersonic Shock Solver
        sim_card, sim_lay = _make_card("2D Flow & Supersonic Shock")
        sim_grid = QGridLayout()
        sim_grid.setSpacing(8)

        sim_grid.addWidget(QLabel("Regime"), 0, 0)
        self.cmb_regime = QComboBox()
        self.cmb_regime.addItems(["Supersonic Euler (Mach > 1)", "Subsonic LBM (D2Q9)"])
        self.cmb_regime.currentIndexChanged.connect(self._on_regime_changed)
        sim_grid.addWidget(self.cmb_regime, 0, 1)

        sim_grid.addWidget(QLabel("Projection View"), 1, 0)
        self.cmb_view = QComboBox()
        self.cmb_view.addItems(["side", "front", "top"])
        self.cmb_view.currentIndexChanged.connect(self._refresh_orientation_preview)
        sim_grid.addWidget(self.cmb_view, 1, 1)

        sim_grid.addWidget(QLabel("Side Facing"), 2, 0)
        self.cmb_facing = QComboBox()
        self.cmb_facing.addItems(["left", "right", "default", "flip"])
        self.cmb_facing.currentIndexChanged.connect(self._refresh_orientation_preview)
        sim_grid.addWidget(self.cmb_facing, 2, 1)

        sim_grid.addWidget(QLabel("Rotation / AoA (°)"), 3, 0)
        self.spn_rotation = QDoubleSpinBox()
        self.spn_rotation.setRange(-180.0, 180.0)
        self.spn_rotation.setSingleStep(5.0)
        self.spn_rotation.setValue(0.0)
        self.spn_rotation.valueChanged.connect(self._refresh_orientation_preview)
        sim_grid.addWidget(self.spn_rotation, 3, 1)

        sim_grid.addWidget(QLabel("Mach Number"), 4, 0)
        self.spn_mach = QDoubleSpinBox()
        self.spn_mach.setRange(0.5, 6.0)
        self.spn_mach.setSingleStep(0.25)
        self.spn_mach.setValue(2.0)
        sim_grid.addWidget(self.spn_mach, 4, 1)

        sim_grid.addWidget(QLabel("Field"), 5, 0)
        self.cmb_field = QComboBox()
        self.cmb_field.addItems(["schlieren", "mach"])
        sim_grid.addWidget(self.cmb_field, 5, 1)

        sim_grid.addWidget(QLabel("Timesteps"), 6, 0)
        self.spn_steps = QSpinBox()
        self.spn_steps.setRange(20, 10000)
        self.spn_steps.setSingleStep(100)
        self.spn_steps.setValue(600)
        sim_grid.addWidget(self.spn_steps, 6, 1)

        sim_grid.addWidget(QLabel("GIF Interval"), 7, 0)
        self.spn_gif_interval = QSpinBox()
        self.spn_gif_interval.setRange(1, 500)
        self.spn_gif_interval.setValue(15)
        sim_grid.addWidget(self.spn_gif_interval, 7, 1)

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
        self._bento_cards.extend([diag_card, rep_card, sim_card])

        # Right Column: 3D Viewport + 2D Orientation Card, then Post-Processing Card
        right_col = QVBoxLayout()
        right_col.setSpacing(14)

        top_visual_row = QHBoxLayout()
        top_visual_row.setSpacing(14)

        # Card 4a: 3D Interactive Viewport
        view3d_card, view3d_lay = _make_card()
        view3d_hdr = QHBoxLayout()
        lbl_3d = QLabel("•  3D MODEL VIEWPORT  •")
        lbl_3d.setObjectName("cardTitle")
        view3d_hdr.addWidget(lbl_3d)
        view3d_hdr.addStretch(1)
        self.chk_edges = QCheckBox("Edges")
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
        orient_card, orient_lay = _make_card("2D Flow Orientation")
        self.lbl_orient_info = QLabel("Flow moves Left → Right")
        self.lbl_orient_info.setStyleSheet("color: #38bdf8; font-size: 9pt; font-weight: 600;")
        orient_lay.addWidget(self.lbl_orient_info)
        self.lbl_orient_preview = QLabel("Load a model to preview 2D facing.")
        self.lbl_orient_preview.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.lbl_orient_preview.setMinimumSize(240, 210)
        self.lbl_orient_preview.setStyleSheet(
            "color: #94a3b8; background-color: rgba(12, 18, 22, 180); border-radius: 12px;"
        )
        orient_lay.addWidget(self.lbl_orient_preview, 1)
        top_visual_row.addWidget(orient_card, 2)

        right_col.addLayout(top_visual_row, 1)
        self._bento_cards.extend([view3d_card, orient_card])

        # Card 5: Post-Processing Visualization & Seamless Sim Overlay
        viz2d_card, viz2d_lay = _make_card()
        viz2d_hdr = QHBoxLayout()
        lbl_2d = QLabel("•  POST-PROCESSING VISUALIZATION  •")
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

        # Seamless live simulation status banner inside the visualization card
        self.sim_banner = QFrame()
        self.sim_banner.setObjectName("kpiTile")
        self.sim_banner.setVisible(False)
        sim_b_lay = QHBoxLayout(self.sim_banner)
        sim_b_lay.setContentsMargins(12, 6, 12, 6)
        self.lbl_sim_banner = QLabel("Simulating...")
        self.lbl_sim_banner.setStyleSheet("color: #67e8f9; font-weight: 600;")
        sim_b_lay.addWidget(self.lbl_sim_banner, 1)
        self.sim_banner_bar = QProgressBar()
        self.sim_banner_bar.setFixedWidth(180)
        self.sim_banner_bar.setRange(0, 0)
        sim_b_lay.addWidget(self.sim_banner_bar)
        viz2d_lay.addWidget(self.sim_banner)

        self.viz_stack = QStackedWidget()
        self.viz_stack.setMinimumHeight(240)

        placeholder_qss = (
            "color: #94a3b8; background-color: rgba(12, 17, 21, 185); border-radius: 12px;"
        )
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

        # --- Bottom Status & Progress Bento Card ---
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
        self._bento_cards.extend([viz2d_card, footer_card])

    def _init_3d_viewport(self, parent_layout: QVBoxLayout) -> None:
        try:
            from pyvistaqt import QtInteractor

            self._plotter = QtInteractor(self.viewport_container)
            self._plotter.set_background("#0c1115")
            self._plotter.add_axes()
            parent_layout.addWidget(self._plotter.interactor)
        except Exception as exc:
            self._plotter = None
            fallback = QLabel(f"3D Viewport unavailable ({exc}).")
            fallback.setAlignment(Qt.AlignmentFlag.AlignCenter)
            fallback.setStyleSheet(
                "color: #94a3b8; background-color: rgba(12, 17, 21, 185); border-radius: 12px;"
            )
            parent_layout.addWidget(fallback)

    def _on_regime_changed(self, idx: int) -> None:
        is_supersonic = idx == 0
        self.spn_mach.setEnabled(is_supersonic and not self._busy)
        self.cmb_field.setEnabled(is_supersonic and not self._busy)
        self.spn_steps.setValue(600 if is_supersonic else 1500)
        self.spn_gif_interval.setValue(15 if is_supersonic else 25)

    def _update_elapsed_status(self) -> None:
        if not self._busy:
            return
        elapsed = time.monotonic() - self._task_started_at
        self.lbl_sim_banner.setText(f"{self._task_label}  ({elapsed:.1f}s)")

    def _set_busy(self, busy: bool, message: str = "", show_sim_banner: bool = False) -> None:
        self._busy = busy
        self._canvas.set_simulating(busy)
        if message:
            self.lbl_status.setText(message)
        if busy:
            self._task_started_at = time.monotonic()
            self._task_label = message
            self.progress_bar.setRange(0, 0)
            if show_sim_banner:
                self.lbl_sim_banner.setText(message)
                self.sim_banner.setVisible(True)
            self._elapsed_timer.start()
        else:
            self._elapsed_timer.stop()
            self.sim_banner.setVisible(False)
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
        show_sim_banner: bool = False,
    ) -> None:
        if self._busy:
            return
        self._set_busy(True, status_msg, show_sim_banner=show_sim_banner)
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

        self._run_background(
            f"Loading {path.name}...", _load, self._on_model_loaded, show_sim_banner=True
        )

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
        self._update_cleanup_alerts()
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
            self.ready_badge.setText(f"SLIVER WARNING (AR {r.max_aspect_ratio:,.0f})")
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

    def _update_cleanup_alerts(self) -> None:
        r = self.active_report
        comp = self.last_compatibility
        if r is None or comp is None:
            self.alert_frame.setVisible(False)
            return

        bad_solvers = [
            s for s in comp.get("solvers", []) if s["status"] in {"INCOMPATIBLE", "WARNING"}
        ]
        if not bad_solvers:
            self.alert_frame.setObjectName("alertOk")
            self.lbl_alert_text.setStyleSheet("font-size: 8.8pt; color: #a7f3d0;")
            self.lbl_alert_text.setText(
                "✓ Model passes all commercial CFD solver checks (ANSYS, SOLIDWORKS, OpenFOAM)."
            )
            self.btn_apply_preset.setVisible(False)
        else:
            self.alert_frame.setObjectName("alertWarn")
            self.lbl_alert_text.setStyleSheet("font-size: 8.8pt; color: #fef3c7;")
            lines = [f"⚠ {s['solver']}: {s['notes']}" for s in bad_solvers[:2]]
            if len(bad_solvers) > 2:
                lines.append(f"+ {len(bad_solvers) - 2} more solver alert(s) in Compatibility tab.")
            self.lbl_alert_text.setText("\n".join(lines))
            self.btn_apply_preset.setVisible(r.face_count > 100_000)

        self.alert_frame.style().unpolish(self.alert_frame)
        self.alert_frame.style().polish(self.alert_frame)
        self.alert_frame.setVisible(True)

    def _on_apply_ansys_preset(self) -> None:
        self.spn_target_faces.setValue(100_000)
        self.chk_keep_largest.setChecked(True)
        self.chk_center_ground.setChecked(True)
        self.lbl_status.setText("Applied ANSYS-safe preset (100,000 target faces).")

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
            self._update_cleanup_alerts()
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
            self._update_cleanup_alerts()
            self._refresh_3d_viewport()
            self._refresh_orientation_preview()
            self._render_compatibility_html()
            self.txt_metrics.setPlainText(json.dumps(metrics, indent=2))
            self._switch_viz_tab(2)
            self.lbl_status.setText(f"Saved repaired mesh: {saved_stl.name}")

        self._run_background(
            "Running cleanup pipeline & exporting CFD-ready STL...",
            _work,
            _done,
            show_sim_banner=True,
        )

    def _on_run_sim_clicked(self) -> None:
        if self.active_mesh is None or self.active_path is None:
            return
        mesh = self.active_mesh
        src_path = self.active_path
        is_supersonic = self.cmb_regime.currentIndex() == 0
        view = self.cmb_view.currentText()
        facing = self.cmb_facing.currentText()
        rot_deg = float(self.spn_rotation.value())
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
                    rotation_deg=rot_deg,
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
                rotation_deg=rot_deg,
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
            f"Running Supersonic Euler (Mach {mach:.2f}, {steps} steps)..."
            if is_supersonic
            else f"Running 2D LBM ({steps} steps)..."
        )
        self._run_background(label, _work, _done, show_sim_banner=True)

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
        rot_deg = float(self.spn_rotation.value())
        self.lbl_orient_info.setText(
            f"View: {view.upper()}  |  Facing: {facing.upper()}  |  "
            f"Rot: {rot_deg:+.0f}°  |  Flow: L → R"
        )
        try:
            mask = mesh_to_upright_mask(
                self.active_mesh,
                nx=260,
                ny=110,
                view=view,
                height_fraction=0.45,
                side_facing=facing,
                rotation_deg=rot_deg,
            )
        except Exception as exc:
            self.lbl_orient_preview.setText(f"Orientation preview failed: {exc}")
            return

        ny, nx = mask.shape
        rgb = np.full((ny, nx, 3), (12, 18, 22), dtype=np.uint8)
        rgb[mask] = (56, 189, 248)
        rgb_disp = np.ascontiguousarray(rgb[::-1])
        qimg = QImage(rgb_disp.data, nx, ny, 3 * nx, QImage.Format.Format_RGB888)
        pix = QPixmap.fromImage(qimg).scaled(
            self.lbl_orient_preview.size().expandedTo(QSize(240, 170)),
            Qt.AspectRatioMode.KeepAspectRatio,
            Qt.TransformationMode.FastTransformation,
        )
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
            "COMPATIBLE": "#34d399",
            "WARNING": "#fbbf24",
            "INCOMPATIBLE": "#f87171",
        }
        rows = []
        for s in comp.get("solvers", []):
            color = badge_colors.get(s["status"], "#94a3b8")
            rows.append(
                f"<tr>"
                f"<td style='padding:6px 10px; color:#f8fafc;'><b>{s['solver']}</b></td>"
                f"<td style='padding:6px 10px; color:{color};'><b>{s['status']}</b></td>"
                f"<td style='padding:6px 10px; color:#e2e8f0;'>{s['notes']}</td>"
                f"</tr>"
            )
        html = (
            "<div style='font-family: Segoe UI, sans-serif; font-size: 9.5pt;'>"
            f"<p style='color:#cbd5e1;'>Min Edge Length: "
            f"<b style='color:#ffffff;'>{comp.get('min_edge_length', 0.0):.3e}</b></p>"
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
        # Only include simulation PNGs generated during the current model session
        all_imgs = [p for p in self._generated_images if p.exists()]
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

    def _on_open_airfoil_lab(self) -> None:
        from geometry_cleanup.airfoil_gui import NacaAirfoilLabWidget

        if self._airfoil_lab is None:
            self._airfoil_lab = NacaAirfoilLabWidget(base_dir=self.base_dir, show_back_button=True)
            self._airfoil_lab.back_requested.connect(
                lambda: self._main_stack.setCurrentIndex(0)
            )
            self._main_stack.addWidget(self._airfoil_lab)
        self._main_stack.setCurrentWidget(self._airfoil_lab)

    def showEvent(self, event: Any) -> None:  # noqa: N802
        super().showEvent(event)
        if self._startup_done:
            return
        self._startup_done = True
        if os.environ.get("QT_QPA_PLATFORM") == "offscreen":
            return

        # Prepare Bento cards at opacity 0 for staggered reveal
        effects: list[tuple[QWidget, QGraphicsOpacityEffect]] = []
        for card in self._bento_cards:
            fx = QGraphicsOpacityEffect(card)
            fx.setOpacity(0.0)
            card.setGraphicsEffect(fx)
            effects.append((card, fx))

        overlay = _StartupOverlay(self._canvas)
        overlay.setGeometry(self._canvas.rect())
        overlay.raise_()
        overlay.show()
        self._startup_overlay = overlay

        def _reveal_cards() -> None:
            self._startup_overlay = None
            for idx, (card, fx) in enumerate(effects):
                def _start_one(c: QWidget = card, f: QGraphicsOpacityEffect = fx) -> None:
                    anim = QPropertyAnimation(f, b"opacity", c)
                    anim.setDuration(320)
                    anim.setStartValue(0.0)
                    anim.setEndValue(1.0)
                    anim.setEasingCurve(QEasingCurve.Type.OutCubic)
                    anim.finished.connect(lambda w=c: w.setGraphicsEffect(None))
                    self._card_anims.append(anim)
                    anim.start()

                QTimer.singleShot(idx * 85, _start_one)

        overlay.completed.connect(_reveal_cards)
        overlay.start()

    def resizeEvent(self, event: Any) -> None:  # noqa: N802
        super().resizeEvent(event)
        if self._startup_overlay is not None:
            self._startup_overlay.setGeometry(self._canvas.rect())

    def closeEvent(self, event: Any) -> None:  # noqa: N802
        self._elapsed_timer.stop()
        if self._gif_movie is not None:
            self._gif_movie.stop()
        if self._airfoil_lab is not None:
            self._airfoil_lab.stop_media()
        if self._plotter is not None:
            self._plotter.close()
        super().closeEvent(event)


def run_gui(base_dir: Path | None = None) -> int:
    """Launch the Liquid-Glass Bento Grid PySide6 desktop GUI."""
    app = QApplication.instance() or QApplication(sys.argv)
    window = GeometryCleanupWindow(base_dir=base_dir)
    window.show()
    return int(app.exec())
