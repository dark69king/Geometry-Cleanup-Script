"""Separate Liquid-Glass Bento window for NACA/UIUC Airfoil Analysis & ANSYS Export."""

from __future__ import annotations

import traceback
from pathlib import Path
from typing import Any

from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from matplotlib.figure import Figure
from PySide6.QtCore import QObject, QRunnable, QSize, Qt, QThreadPool, Signal
from PySide6.QtGui import QMovie, QPixmap
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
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

from geometry_cleanup.airfoil_db import AirfoilData, load_airfoil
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
from geometry_cleanup.gui import (
    _LIQUID_GLASS_QSS,
    _LiquidGlassCanvas,
    _make_card,
    _make_kpi_tile,
)


class _AirfoilWorkerSignals(QObject):
    progress = Signal(int, float, float, float)
    finished = Signal(object)
    failed = Signal(str)


class _AirfoilWorker(QRunnable):
    def __init__(self, fn: Any) -> None:
        super().__init__()
        self.fn = fn
        self.signals = _AirfoilWorkerSignals()

    def run(self) -> None:
        try:
            res = self.fn(self.signals.progress.emit)
        except Exception:
            self.signals.failed.emit(traceback.format_exc())
        else:
            self.signals.finished.emit(res)


class NacaAirfoilLabWidget(QWidget):
    """Embeddable Liquid-Glass Bento view for NACA/UIUC airfoil simulation & export."""

    back_requested = Signal()

    def __init__(
        self,
        base_dir: Path | None = None,
        show_back_button: bool = True,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.base_dir = (base_dir or Path.cwd()).resolve()
        self.thread_pool = QThreadPool.globalInstance()
        self._active_workers: list[_AirfoilWorker] = []
        self._busy = False
        self._show_back_button = show_back_button

        self.airfoil: AirfoilData | None = None
        self.last_result: AirfoilSimResult | None = None
        self._gif_movie: QMovie | None = None
        self._mon_steps: list[int] = []
        self._mon_cl: list[float] = []
        self._mon_cd: list[float] = []
        self._mon_res: list[float] = []

        self._build_ui()
        self._update_controls()

    def _build_ui(self) -> None:
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(14)

        # --- Header ---
        hdr_row = QHBoxLayout()
        hdr_row.setSpacing(10)

        if self._show_back_button:
            self.btn_back = QPushButton("← Geometry Cleanup")
            self.btn_back.setObjectName("primaryBtn")
            self.btn_back.clicked.connect(self.back_requested.emit)
            hdr_row.addWidget(self.btn_back)

        t_col = QVBoxLayout()
        t_col.setSpacing(2)
        hero = QLabel("NACA Airfoil Lab")
        hero.setObjectName("heroTitle")
        sub = QLabel(
            "UIUC & AirfoilTools Database • Live Cl/Cd Monitors • ANSYS DM / SpaceClaim Export"
        )
        sub.setObjectName("heroSubtitle")
        t_col.addWidget(hero)
        t_col.addWidget(sub)
        hdr_row.addLayout(t_col, 1)

        self.badge_airfoil = QLabel("No airfoil loaded")
        self.badge_airfoil.setObjectName("badgeNeutral")
        hdr_row.addWidget(self.badge_airfoil)

        self.btn_export_dm = QPushButton("Export DesignModeler .txt")
        self.btn_export_dm.clicked.connect(lambda: self._export_coords("dm"))
        hdr_row.addWidget(self.btn_export_dm)

        self.btn_export_sc = QPushButton("Export SpaceClaim .txt")
        self.btn_export_sc.clicked.connect(lambda: self._export_coords("sc"))
        hdr_row.addWidget(self.btn_export_sc)

        self.btn_export_csv = QPushButton("Export .csv")
        self.btn_export_csv.clicked.connect(lambda: self._export_coords("csv"))
        hdr_row.addWidget(self.btn_export_csv)

        outer.addLayout(hdr_row)

        # --- Main Bento Grid ---
        body_row = QHBoxLayout()
        body_row.setSpacing(14)

        left_scroll = QScrollArea()
        left_scroll.setWidgetResizable(True)
        left_scroll.setFixedWidth(385)
        left_container = QWidget()
        left_container.setStyleSheet("background-color: transparent;")
        left_col = QVBoxLayout(left_container)
        left_col.setContentsMargins(0, 0, 4, 0)
        left_col.setSpacing(14)

        # Card 1: Airfoil Selector & Database
        db_card, db_lay = _make_card("Airfoil Database (NACA / UIUC)")
        db_grid = QGridLayout()
        db_grid.setSpacing(8)
        db_grid.addWidget(QLabel("Preset"), 0, 0)
        self.cmb_preset = QComboBox()
        self.cmb_preset.addItems(
            ["2412", "0012", "4412", "23012", "23015", "0009", "clarky"]
        )
        self.cmb_preset.currentTextChanged.connect(self._on_preset_changed)
        db_grid.addWidget(self.cmb_preset, 0, 1)

        db_grid.addWidget(QLabel("Custom Code / Slug"), 1, 0)
        self.txt_code = QLineEdit("2412")
        self.txt_code.setStyleSheet(
            "background-color: rgba(12,18,22,190); color: #f8fafc; "
            "border: 1px solid rgba(255,255,255,38); border-radius: 9px; padding: 5px 8px;"
        )
        db_grid.addWidget(self.txt_code, 1, 1)

        db_grid.addWidget(QLabel("Export Chord (m)"), 2, 0)
        self.spn_chord = QDoubleSpinBox()
        self.spn_chord.setRange(0.01, 100.0)
        self.spn_chord.setSingleStep(0.1)
        self.spn_chord.setValue(1.0)
        db_grid.addWidget(self.spn_chord, 2, 1)
        db_lay.addLayout(db_grid)

        self.btn_load_foil = QPushButton("Fetch / Generate Airfoil & Polars")
        self.btn_load_foil.setObjectName("primaryBtn")
        self.btn_load_foil.clicked.connect(self._on_load_airfoil)
        db_lay.addWidget(self.btn_load_foil)

        kpi_row = QHBoxLayout()
        kpi_row.setSpacing(8)
        t_th, self.kpi_thick = _make_kpi_tile("Thickness")
        t_ca, self.kpi_camber = _make_kpi_tile("Camber")
        t_pt, self.kpi_pts = _make_kpi_tile("Points")
        kpi_row.addWidget(t_th)
        kpi_row.addWidget(t_ca)
        kpi_row.addWidget(t_pt)
        db_lay.addLayout(kpi_row)
        left_col.addWidget(db_card)

        # Card 2: Simulation Parameters
        sim_card, sim_lay = _make_card("Flow Solver & Monitors")
        sim_grid = QGridLayout()
        sim_grid.setSpacing(8)
        sim_grid.addWidget(QLabel("Regime"), 0, 0)
        self.cmb_regime = QComboBox()
        self.cmb_regime.addItems(["Subsonic (LBM)", "Supersonic (Euler)"])
        self.cmb_regime.currentIndexChanged.connect(self._on_regime_changed)
        sim_grid.addWidget(self.cmb_regime, 0, 1)

        sim_grid.addWidget(QLabel("Angle of Attack (°)"), 1, 0)
        self.spn_aoa = QDoubleSpinBox()
        self.spn_aoa.setRange(-15.0, 20.0)
        self.spn_aoa.setSingleStep(1.0)
        self.spn_aoa.setValue(4.0)
        sim_grid.addWidget(self.spn_aoa, 1, 1)

        sim_grid.addWidget(QLabel("Mach Number"), 2, 0)
        self.spn_mach = QDoubleSpinBox()
        self.spn_mach.setRange(0.1, 4.5)
        self.spn_mach.setSingleStep(0.2)
        self.spn_mach.setValue(0.25)
        sim_grid.addWidget(self.spn_mach, 2, 1)

        sim_grid.addWidget(QLabel("Reynolds Number"), 3, 0)
        self.spn_re = QSpinBox()
        self.spn_re.setRange(50_000, 10_000_000)
        self.spn_re.setSingleStep(100_000)
        self.spn_re.setValue(1_000_000)
        sim_grid.addWidget(self.spn_re, 3, 1)

        sim_grid.addWidget(QLabel("Iterations"), 4, 0)
        self.spn_iters = QSpinBox()
        self.spn_iters.setRange(100, 5000)
        self.spn_iters.setSingleStep(100)
        self.spn_iters.setValue(800)
        sim_grid.addWidget(self.spn_iters, 4, 1)

        sim_grid.addWidget(QLabel("GIF Interval"), 5, 0)
        self.spn_gif_interval = QSpinBox()
        self.spn_gif_interval.setRange(1, 500)
        self.spn_gif_interval.setValue(25)
        sim_grid.addWidget(self.spn_gif_interval, 5, 1)
        sim_lay.addLayout(sim_grid)

        self.chk_save_gif = QCheckBox("Generate timelapse GIF in post_processing/")
        self.chk_save_gif.setChecked(True)
        sim_lay.addWidget(self.chk_save_gif)

        self.btn_run = QPushButton("Run Simulation & Live Monitors")
        self.btn_run.setObjectName("accentBtn")
        self.btn_run.clicked.connect(self._on_run_sim)
        sim_lay.addWidget(self.btn_run)

        # Simulated vs Reference KPIs
        res_grid = QGridLayout()
        res_grid.setSpacing(8)
        t_cl, self.kpi_cl = _make_kpi_tile("Sim Cl")
        t_cd, self.kpi_cd = _make_kpi_tile("Sim Cd")
        t_rcl, self.kpi_ref_cl = _make_kpi_tile("Ref Cl")
        t_rcd, self.kpi_ref_cd = _make_kpi_tile("Ref Cd")
        res_grid.addWidget(t_cl, 0, 0)
        res_grid.addWidget(t_cd, 0, 1)
        res_grid.addWidget(t_rcl, 1, 0)
        res_grid.addWidget(t_rcd, 1, 1)
        sim_lay.addLayout(res_grid)
        left_col.addWidget(sim_card)
        left_col.addStretch(1)
        left_scroll.setWidget(left_container)
        body_row.addWidget(left_scroll)

        # Right Column: Live Convergence Charts + Profile + Tabbed Flow/Report
        right_col = QVBoxLayout()
        right_col.setSpacing(14)

        top_charts = QHBoxLayout()
        top_charts.setSpacing(14)

        # Card 3: Airfoil Shape & Reference Polar
        prof_card, prof_lay = _make_card("Airfoil Profile & Polar")
        self.prof_fig = Figure(figsize=(4.4, 3.0), dpi=100, facecolor="#0d1318")
        self.prof_canvas = FigureCanvasQTAgg(self.prof_fig)
        prof_lay.addWidget(self.prof_canvas, 1)
        top_charts.addWidget(prof_card, 2)

        # Card 4: Live Fluent-Style Residual & Cl/Cd Monitors
        mon_card, mon_lay = _make_card("Live Convergence Monitors (Residuals & Cl / Cd)")
        self.mon_fig = Figure(figsize=(5.4, 3.0), dpi=100, facecolor="#0d1318")
        self.mon_canvas = FigureCanvasQTAgg(self.mon_fig)
        self._init_monitor_axes()
        mon_lay.addWidget(self.mon_canvas, 1)
        top_charts.addWidget(mon_card, 3)

        right_col.addLayout(top_charts, 1)

        # Card 5: Flow Field & Application Report Tabs
        bot_card, bot_lay = _make_card()
        bot_hdr = QHBoxLayout()
        lbl_bot = QLabel("•  FLOW VISUALIZATION & APPLICATION REPORT  •")
        lbl_bot.setObjectName("cardTitle")
        bot_hdr.addWidget(lbl_bot)
        bot_hdr.addStretch(1)

        self.btn_tab_gif = QPushButton("Timelapse (GIF)")
        self.btn_tab_gif.setObjectName("tabBtn")
        self.btn_tab_gif.setCheckable(True)
        self.btn_tab_gif.setChecked(True)
        self.btn_tab_flow = QPushButton("Snapshot (PNG)")
        self.btn_tab_flow.setObjectName("tabBtn")
        self.btn_tab_flow.setCheckable(True)
        self.btn_tab_app = QPushButton("Applications & Uses Report")
        self.btn_tab_app.setObjectName("tabBtn")
        self.btn_tab_app.setCheckable(True)

        self.btn_tab_gif.clicked.connect(lambda: self._switch_tab(0))
        self.btn_tab_flow.clicked.connect(lambda: self._switch_tab(1))
        self.btn_tab_app.clicked.connect(lambda: self._switch_tab(2))
        bot_hdr.addWidget(self.btn_tab_gif)
        bot_hdr.addWidget(self.btn_tab_flow)
        bot_hdr.addWidget(self.btn_tab_app)
        bot_lay.addLayout(bot_hdr)

        self.bot_stack = QStackedWidget()
        placeholder_css = (
            "color: #94a3b8; background-color: rgba(12,17,21,185); border-radius: 12px;"
        )
        self.lbl_flow_gif = QLabel("Run simulation to view animated flow/shock timelapse GIF.")
        self.lbl_flow_gif.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.lbl_flow_gif.setStyleSheet(placeholder_css)
        self.bot_stack.addWidget(self.lbl_flow_gif)

        self.lbl_flow_img = QLabel("Load an airfoil and run simulation to view flow/shock field.")
        self.lbl_flow_img.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.lbl_flow_img.setStyleSheet(placeholder_css)
        self.bot_stack.addWidget(self.lbl_flow_img)

        self.txt_app_report = QTextEdit()
        self.txt_app_report.setObjectName("logBox")
        self.txt_app_report.setReadOnly(True)
        self.bot_stack.addWidget(self.txt_app_report)

        bot_lay.addWidget(self.bot_stack, 1)
        right_col.addWidget(bot_card, 1)

        body_row.addLayout(right_col, 1)
        outer.addLayout(body_row, 1)

        # Footer Status
        ftr_card, ftr_lay = _make_card()
        ftr_lay.setContentsMargins(14, 8, 14, 8)
        f_row = QHBoxLayout()
        self.lbl_status = QLabel("Ready. Select or enter a NACA/UIUC airfoil code to begin.")
        f_row.addWidget(self.lbl_status, 1)
        self.progress = QProgressBar()
        self.progress.setFixedWidth(220)
        self.progress.setRange(0, 1)
        f_row.addWidget(self.progress)
        ftr_lay.addLayout(f_row)
        outer.addWidget(ftr_card)

    def _init_monitor_axes(self) -> None:
        self.mon_fig.clear()
        self.ax_res = self.mon_fig.add_subplot(2, 1, 1, facecolor="#0d1318")
        self.ax_clcd = self.mon_fig.add_subplot(2, 1, 2, facecolor="#0d1318", sharex=self.ax_res)
        for ax in (self.ax_res, self.ax_clcd):
            ax.tick_params(colors="#cbd5e1", labelsize=8)
            for spine in ax.spines.values():
                spine.set_color("#334155")
            ax.grid(True, color="#1e293b", linestyle="--", linewidth=0.6)
        self.ax_res.set_ylabel("Residual", color="#cbd5e1", fontsize=8)
        self.ax_res.set_yscale("log")
        self.ax_clcd.set_ylabel("Cl / Cd", color="#cbd5e1", fontsize=8)
        self.ax_clcd.set_xlabel("Iteration", color="#cbd5e1", fontsize=8)
        (self._line_res,) = self.ax_res.plot(
            [], [], color="#22d3ee", linewidth=1.6, label="Residual"
        )
        (self._line_cl,) = self.ax_clcd.plot([], [], color="#34d399", linewidth=1.6, label="Cl")
        (self._line_cd,) = self.ax_clcd.plot([], [], color="#f59e0b", linewidth=1.6, label="Cd")
        self.ax_clcd.legend(
            loc="upper right", fontsize=7.5, facecolor="#131a26", labelcolor="#f8fafc"
        )
        self.mon_fig.tight_layout()

    def _on_preset_changed(self, text: str) -> None:
        self.txt_code.setText(text)

    def _on_regime_changed(self, idx: int) -> None:
        if idx == 1:
            if self.spn_mach.value() < 1.1:
                self.spn_mach.setValue(2.0)
            self.spn_iters.setValue(600)
            self.spn_gif_interval.setValue(15)
        else:
            if self.spn_mach.value() >= 1.0:
                self.spn_mach.setValue(0.25)
            self.spn_iters.setValue(800)
            self.spn_gif_interval.setValue(25)

    def _switch_tab(self, idx: int) -> None:
        self.bot_stack.setCurrentIndex(idx)
        self.btn_tab_gif.setChecked(idx == 0)
        self.btn_tab_flow.setChecked(idx == 1)
        self.btn_tab_app.setChecked(idx == 2)

    def _update_controls(self) -> None:
        has_foil = self.airfoil is not None
        en = not self._busy
        self.btn_load_foil.setEnabled(en)
        self.btn_run.setEnabled(en and has_foil)
        self.btn_export_dm.setEnabled(en and has_foil)
        self.btn_export_sc.setEnabled(en and has_foil)
        self.btn_export_csv.setEnabled(en and has_foil)

    def _set_busy(self, busy: bool, msg: str) -> None:
        self._busy = busy
        p = self.window()
        if hasattr(p, "_canvas") and hasattr(p._canvas, "set_simulating"):
            p._canvas.set_simulating(busy)
        self.lbl_status.setText(msg)
        self.progress.setRange(0, 0 if busy else 1)
        if not busy:
            self.progress.setValue(0)
        self._update_controls()

    def _on_load_airfoil(self) -> None:
        code = self.txt_code.text().strip() or "2412"
        cache_dir = self.base_dir / "data" / "airfoils"

        def _work(_emit: Any) -> AirfoilData:
            return load_airfoil(code, cache_dir=cache_dir, fetch_web=True)

        self._run_worker(f"Loading airfoil '{code}'...", _work, self._on_airfoil_loaded)

    def _on_airfoil_loaded(self, foil: AirfoilData) -> None:
        self.airfoil = foil
        self.badge_airfoil.setText(f"{foil.name} ({foil.source})")
        self.kpi_thick.setText(f"{foil.max_thickness_pct:.1f}%")
        self.kpi_camber.setText(f"{foil.max_camber_pct:.1f}%")
        self.kpi_pts.setText(str(len(foil.coords)))
        self._plot_airfoil_profile(foil)
        self._render_application_report(foil, None)
        self._switch_tab(2)
        self._set_busy(False, f"Loaded {foil.name} from {foil.source}.")

    def _plot_airfoil_profile(self, foil: AirfoilData) -> None:
        self.prof_fig.clear()
        ax1 = self.prof_fig.add_subplot(2, 1, 1, facecolor="#0d1318")
        ax1.fill(foil.coords[:, 0], foil.coords[:, 1], color="#38bdf8", alpha=0.28)
        ax1.plot(foil.coords[:, 0], foil.coords[:, 1], color="#38bdf8", linewidth=1.6)
        ax1.set_aspect("equal")
        ax1.set_title(f"{foil.name} Profile", color="#f8fafc", fontsize=9)
        ax1.tick_params(colors="#cbd5e1", labelsize=7.5)
        ax1.grid(True, color="#1e293b", linestyle="--", linewidth=0.5)

        ax2 = self.prof_fig.add_subplot(2, 1, 2, facecolor="#0d1318")
        if foil.polar_rows:
            al = [r["alpha"] for r in foil.polar_rows]
            cl = [r["cl"] for r in foil.polar_rows]
            ax2.plot(al, cl, color="#34d399", linewidth=1.5, marker="o", markersize=2.5)
        ax2.set_title("Reference Cl vs Alpha (°)", color="#f8fafc", fontsize=8.5)
        ax2.tick_params(colors="#cbd5e1", labelsize=7.5)
        ax2.grid(True, color="#1e293b", linestyle="--", linewidth=0.5)
        self.prof_fig.tight_layout()
        self.prof_canvas.draw_idle()

    def _on_run_sim(self) -> None:
        if self.airfoil is None:
            return
        foil = self.airfoil
        regime = "supersonic" if self.cmb_regime.currentIndex() == 1 else "subsonic"
        cfg = AirfoilSimConfig(
            regime=regime,
            aoa_deg=float(self.spn_aoa.value()),
            mach=float(self.spn_mach.value()),
            reynolds=float(self.spn_re.value()),
            timesteps=int(self.spn_iters.value()),
            save_gif=self.chk_save_gif.isChecked(),
            gif_frame_interval=int(self.spn_gif_interval.value()),
        )

        self._mon_steps.clear()
        self._mon_cl.clear()
        self._mon_cd.clear()
        self._mon_res.clear()
        self._init_monitor_axes()
        self.mon_canvas.draw_idle()

        post_dir = self.base_dir / "post_processing"
        post_dir.mkdir(parents=True, exist_ok=True)
        out_png = post_dir / f"airfoil_{foil.code}_{regime}_aoa{cfg.aoa_deg:.1f}.png"
        out_gif = post_dir / f"airfoil_{foil.code}_{regime}_aoa{cfg.aoa_deg:.1f}_timelapse.gif"

        def _work(emit_progress: Any) -> AirfoilSimResult:
            sim_res = run_airfoil_simulation(foil, config=cfg, on_progress=emit_progress)
            save_airfoil_flow_image(foil, sim_res, out_png, output_gif=out_gif)
            return sim_res

        self._run_worker(
            f"Simulating {foil.name} ({regime}, α={cfg.aoa_deg:.1f}°)...",
            _work,
            self._on_sim_finished,
            on_progress=self._on_sim_progress,
        )

    def _on_sim_progress(self, step: int, cl: float, cd: float, residual: float) -> None:
        self._mon_steps.append(step)
        self._mon_cl.append(cl)
        self._mon_cd.append(cd)
        self._mon_res.append(residual)

        self._line_res.set_data(self._mon_steps, self._mon_res)
        self._line_cl.set_data(self._mon_steps, self._mon_cl)
        self._line_cd.set_data(self._mon_steps, self._mon_cd)

        self.ax_res.relim()
        self.ax_res.autoscale_view()
        self.ax_clcd.relim()
        self.ax_clcd.autoscale_view()
        self.mon_canvas.draw_idle()

        self.kpi_cl.setText(f"{cl:.3f}")
        self.kpi_cd.setText(f"{cd:.4f}")

    def _on_sim_finished(self, sim_res: AirfoilSimResult) -> None:
        self.last_result = sim_res
        self.kpi_cl.setText(f"{sim_res.cl_final:.3f}")
        self.kpi_cd.setText(f"{sim_res.cd_final:.4f}")
        self.kpi_ref_cl.setText(f"{sim_res.cl_ref:.3f}" if sim_res.cl_ref is not None else "N/A")
        self.kpi_ref_cd.setText(f"{sim_res.cd_ref:.4f}" if sim_res.cd_ref is not None else "N/A")

        if sim_res.cl_ref is not None:
            self.ax_clcd.axhline(sim_res.cl_ref, color="#34d399", linestyle=":", linewidth=1.1)
        if sim_res.cd_ref is not None:
            self.ax_clcd.axhline(sim_res.cd_ref, color="#f59e0b", linestyle=":", linewidth=1.1)
        self.mon_canvas.draw_idle()

        if sim_res.output_image and sim_res.output_image.exists():
            pix = QPixmap(str(sim_res.output_image))
            if not pix.isNull():
                self.lbl_flow_img.setPixmap(
                    pix.scaled(
                        self.lbl_flow_img.size().expandedTo(QSize(720, 260)),
                        Qt.AspectRatioMode.KeepAspectRatio,
                        Qt.TransformationMode.SmoothTransformation,
                    )
                )
        if sim_res.output_gif and sim_res.output_gif.exists():
            if self._gif_movie is not None:
                self._gif_movie.stop()
                self._gif_movie.deleteLater()
            movie = QMovie(str(sim_res.output_gif))
            movie.setScaledSize(QSize(740, 280))
            self.lbl_flow_gif.setMovie(movie)
            movie.start()
            self._gif_movie = movie
            self._switch_tab(0)
        else:
            self._switch_tab(1)

        if self.airfoil is not None:
            self._render_application_report(self.airfoil, sim_res)
        self._set_busy(
            False,
            f"Converged: Cl={sim_res.cl_final:.3f}, Cd={sim_res.cd_final:.4f} "
            f"({sim_res.ref_label})",
        )

    def stop_media(self) -> None:
        """Stop any running GIF animation cleanly."""
        if self._gif_movie is not None:
            self._gif_movie.stop()

    def _render_application_report(
        self, foil: AirfoilData, sim_res: AirfoilSimResult | None
    ) -> None:
        sim_block = ""
        if sim_res is not None:
            ref_cl_s = f"{sim_res.cl_ref:.4f}" if sim_res.cl_ref is not None else "N/A"
            ref_cd_s = f"{sim_res.cd_ref:.5f}" if sim_res.cd_ref is not None else "N/A"
            sim_block = (
                f"<h4 style='color:#38bdf8;'>Simulation vs Public Benchmark</h4>"
                f"<p><b>Regime:</b> {sim_res.regime.title()} | "
                f"<b>AoA:</b> {sim_res.aoa_deg:.1f}° | <b>Mach:</b> {sim_res.mach:.2f}<br>"
                f"<b>Simulated:</b> Cl = {sim_res.cl_final:.4f}, Cd = {sim_res.cd_final:.5f}<br>"
                f"<b>Reference ({sim_res.ref_label}):</b> Cl = {ref_cl_s}, Cd = {ref_cd_s}</p>"
            )
        html = (
            f"<div style='font-family: Segoe UI, sans-serif; color:#f8fafc;'>"
            f"<h3 style='color:#38bdf8;'>{foil.name} — Engineering Report</h3>"
            f"<p><b>Coordinate Source:</b> {foil.source}<br>"
            f"<b>Polar Source:</b> {foil.polar_source}<br>"
            f"<b>Geometry:</b> Max Thickness {foil.max_thickness_pct:.1f}% | "
            f"Max Camber {foil.max_camber_pct:.1f}% | {len(foil.coords)} points</p>"
            f"<h4 style='color:#fbbf24;'>Real-World Applications & Uses</h4>"
            f"<p>{foil.applications}</p>"
            f"<h4 style='color:#34d399;'>Aerodynamic Characteristics</h4>"
            f"<p>{foil.characteristics}</p>"
            f"{sim_block}</div>"
        )
        self.txt_app_report.setHtml(html)

    def _export_coords(self, fmt: str) -> None:
        if self.airfoil is None:
            return
        chord = float(self.spn_chord.value())
        post_dir = self.base_dir / "post_processing"
        post_dir.mkdir(parents=True, exist_ok=True)
        ext = "csv" if fmt == "csv" else "txt"
        default_name = str(post_dir / f"{self.airfoil.code}_{fmt}.{ext}")
        path_str, _ = QFileDialog.getSaveFileName(
            self,
            "Save Airfoil Coordinates",
            default_name,
            f"Coordinate File (*.{ext});;All Files (*.*)",
        )
        if not path_str:
            return

        if fmt == "dm":
            saved = export_ansys_designmodeler(self.airfoil.coords, path_str, chord=chord)
        elif fmt == "sc":
            saved = export_ansys_spaceclaim(self.airfoil.coords, path_str, chord=chord)
        else:
            saved = export_airfoil_csv(self.airfoil.coords, path_str, chord=chord)
        self.lbl_status.setText(f"Exported ANSYS/CSV coordinates to: {saved}")

    def _run_worker(
        self,
        msg: str,
        fn: Any,
        on_done: Any,
        on_progress: Any = None,
    ) -> None:
        if self._busy:
            return
        self._set_busy(True, msg)
        worker = _AirfoilWorker(fn)
        self._active_workers.append(worker)

        def _cleanup() -> None:
            if worker in self._active_workers:
                self._active_workers.remove(worker)

        def _ok(res: Any) -> None:
            _cleanup()
            on_done(res)

        def _err(tb: str) -> None:
            _cleanup()
            self._set_busy(False, "Airfoil operation failed.")
            QMessageBox.critical(self, "Airfoil Lab Error", tb)

        if on_progress is not None:
            worker.signals.progress.connect(on_progress)
        worker.signals.finished.connect(_ok)
        worker.signals.failed.connect(_err)
        self.thread_pool.start(worker)


class NacaAirfoilWindow(QMainWindow):
    """Standalone window wrapper around ``NacaAirfoilLabWidget``."""

    def __init__(self, base_dir: Path | None = None, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setWindowTitle("NACA Airfoil Lab — Subsonic/Supersonic Verification & ANSYS Export")
        self.resize(1380, 860)
        self.setMinimumSize(1080, 720)
        self.setStyleSheet(_LIQUID_GLASS_QSS)

        self._canvas = _LiquidGlassCanvas()
        self.setCentralWidget(self._canvas)
        lay = QVBoxLayout(self._canvas)
        lay.setContentsMargins(18, 16, 18, 16)
        self.lab = NacaAirfoilLabWidget(base_dir=base_dir, show_back_button=False)
        lay.addWidget(self.lab)

    def closeEvent(self, event: Any) -> None:  # noqa: N802
        self.lab.stop_media()
        super().closeEvent(event)

