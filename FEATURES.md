# Features & Changelog — Geometry Cleanup Studio

A comprehensive reference of all capabilities, solver updates, and UI enhancements in `geometry-cleanup-script`.

---

## Core Geometry & CFD Pre-Processing

- **Mesh Diagnostics (`inspect_mesh`)**:
  - Watertightness, winding consistency, Euler characteristic, boundary edges (`degree == 1`), non-manifold edges (`degree > 2`), and degenerate zero-area face counts.
  - Triangle aspect ratio (`mean_aspect_ratio`, `max_aspect_ratio`) and minimum edge length inspection.
- **Automated Mesh Repair (`cleanup_mesh`)**:
  - Unit conversion (`m`, `cm`, `mm`, `in`) and custom scaling.
  - Vertex welding, duplicate/degenerate face pruning, and largest-component filtering.
  - Watertight surface repair via **PyMeshFix** (`pymeshfix`), `fill_holes`, and **voxel surface wrapping** (`scikit-image` marching cubes fallback).
  - Quadric decimation (`fast-simplification`) with **post-decimation watertightness recovery** (re-pruning bad faces and running PyMeshFix if decimation opens boundary edges).
  - Ground alignment (`--center-ground`: centers X/Y at origin and rests min Z on `Z = 0`).
- **CFD Characterization & Commercial Solver Compatibility (`cfd.py`)**:
  - Exact voxel-silhouette frontal projected area along `x`, `y`, or `z`, characteristic length, and recommended external aerodynamics domain box (`*_cfd_metrics.json`).
  - Automated readiness checks against **ANSYS Fluent / CFX (Meshing 2019+)**, **ANSYS Discovery / SpaceClaim**, **SOLIDWORKS Flow Simulation**, **Siemens STAR-CCM+**, and **OpenFOAM**.

---

## 2D Flow & Supersonic Shock Solvers

- **High-Resolution 2D Projection & Custom Orientation (`mesh_to_upright_mask`)**:
  - **3 Orthogonal Projection Views**: `front` (Y–Z), `side` (X–Z), and `top` (X–Y).
  - **Side-View Flow Facing (`--facing`)**: `left` (leading edge into flow), `right` (downstream), `default`, or `flip`.
  - **In-Plane Rotation / Angle of Attack (`--rotate` / `rotation_deg`)**: Rotate the 2D silhouette from `-180°` to `+180°` for custom pitch/AoA positioning.
  - **Balanced High-Resolution Grid**: Upgraded default voxelization pitch (`max_extent / 360.0`) and simulation grids (`480×160` for LBM, `480×192` for Supersonic Euler) for sharp body contours without overloading CPU/RAM.
- **Subsonic D2Q9 LBM (`flow-preview`)**:
  - Tuned parameters (`tau = 0.545`, `inlet_velocity = 0.08`) to capture **High/Low Pressure $\Delta p$** zones and **wake recirculation eddies** with velocity streamlines.
  - **Twitch-Free Timelapse GIFs**: All frames are quantized against a shared 256-color master palette (`dither=NONE`) so colorbars and legends remain rock-steady across iterations.
- **Supersonic Compressible Euler (`shock-preview`)**:
  - 2D Compressible Euler finite-volume solver (Rusanov flux + 2nd-order MUSCL TVD minmod limiter, $\gamma = 1.4$) for $Ma > 1$.
  - Visualizes **Numerical Schlieren (`|∇ρ|`)** or **Mach number** fields with body-specific bow shocks, expansion fans, and tail shocks.

---

## Desktop GUI, TUI & Engineering Reports

- **Liquid-Glass Bento Grid GUI (`geometry-cleanup gui`)**:
  - Translucent frosted-glass Bento cards over an obsidian canvas with cursor-reactive flowing teal/amber radial gradients.
  - Embedded **3D PyVista viewport** (`pyvistaqt`), live **2D Flow Orientation Preview** panel (updating instantaneously with `view`, `facing`, and `rotation_deg`), and **mini incompatibility alerts** with a 1-click *ANSYS Safe Target (100k faces)* preset.
  - Non-blocking `QThreadPool` background workers with an elapsed-time simulation banner.
- **PDF Engineering Report (`report_pdf.py`)**:
  - Exports `post_processing/<stem>_cfd_report.pdf` containing diagnostics, CFD metrics, commercial solver compatibility table, and current-session simulation screenshots.
- **Interactive Rich TUI (`geometry-cleanup interactive`)**:
  - Terminal workflow for importing, inspecting, batch cleaning, 3D previewing, and running 2D LBM / Supersonic simulations.

---

## NACA Airfoil Lab (`NEWUI_Airfoil-V1`)

- **Single-Window Mode (`Geometry Cleanup ⇄ NACA Airfoil Lab`)**: Integrated directly into the main `QStackedWidget` window so users can switch between 3D Geometry Cleanup and Airfoil Analysis with 1 click and zero extra windows.
- **Public Database & Applications (`airfoil_db.py`)**: Exact analytical NACA 4/5-digit generator, live UIUC `.dat` fetcher + local cache, and AirfoilTools polar & engineering application/uses metadata.
- **High-Resolution Airfoil Solver & Live Monitors (`airfoil_sim.py`, `airfoil_gui.py`)**:
  - Dedicated `720×280` (`chord=260`) airfoil grid with smooth contour pressure integration (`scipy.ndimage.map_coordinates`) for accurate $C_l$ and $C_d$.
  - Live ANSYS-Fluent-style converging Residual (log10) and $C_l / C_d$ monitors verified against public subsonic polars and supersonic Ackeret theory.
  - Full-simulation timelapse GIF generation matching the configured GIF interval.
- **ANSYS Coordinate Exporters (`airfoil_export.py`)**: Exports DesignModeler 5-column `.txt` (`PointID=0` closed loop), SpaceClaim `.txt` (`3d=true`, `polyline=false`, `fit=false`), and standard `.csv`.
- **Editorial Startup & Performance**: Vectorized D2Q9 equilibrium and BLAS dot-product macroscopic velocity updates, plus an editorial typing-in startup animation (`Arial Black` + `Gotham Light`) with a curved perimeter glow and staggered Bento reveal.
