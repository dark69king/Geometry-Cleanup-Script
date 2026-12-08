# Geometry Cleanup Script

Code-based 3D model correction, watertight surface repair, and CFD/FEA characterization toolkit.

> See [FEATURES.md](FEATURES.md) for the full feature breakdown and recent updates.

## Features

- **Pre-meshing Diagnostics (`inspect`)**: Reports watertightness, winding consistency, Euler characteristic, boundary edges, non-manifold edges, degenerate faces, triangle aspect ratios, surface area, enclosed volume, and optional CFD characterization.
- **Automated Mesh Repair (`repair`)**:
  - Unit conversion (`m`, `cm`, `mm`, `in` via `--unit`) or custom scaling (`--scale`)
  - Vertex welding and degenerate/duplicate face removal
  - Primary topology repair via **PyMeshFix** (`pymeshfix`), with **voxel surface wrapping** (marching cubes) fallback for severely non-watertight scans
  - Optional quadric decimation (`--target-faces` via `fast-simplification`)
  - Optional stray-shell removal (`--keep-largest`)
  - Winding and outward normal correction
  - Optional CFD ground alignment (`--center-ground`: centers X/Y at origin and rests min Z on `Z = 0`)
- **CFD Characterization & Commercial Solver Compatibility**: Computes exact voxel-silhouette frontal projected area along `x`, `y`, or `z`, characteristic length, recommended external aerodynamics domain bounds (`<stem>_cfd_metrics.json`), and evaluates compatibility against **ANSYS Fluent/CFX (Meshing 2019+)**, **ANSYS Discovery/SpaceClaim**, **SOLIDWORKS Flow Simulation**, **Siemens STAR-CCM+**, and **OpenFOAM**.
- **2D Subsonic LBM Flow Preview & Timelapse (`flow-preview`)**:
  - Projects the repaired 3D model's upright view (`front` Y–Z or `side` X–Z) onto a 2D D2Q9 Lattice Boltzmann grid
  - Geometry-aware side-view orientation (`--facing default|left|right|flip`) to point the model's leading edge into or with the flow
  - Generates a 2-panel **Pressure $\Delta p$ (High/Low zones)** + **Wake Eddies (Vorticity + Streamlines)** PNG and animated timelapse GIF into `post_processing/`
- **2D Supersonic Shock-Wave Preview (`shock-preview`)**:
  - 2D Compressible Euler finite-volume solver (Rusanov flux + 2nd-order MUSCL TVD limiter, $\gamma = 1.4$) for $Ma > 1$
  - Captures body-specific **bow shocks**, **Prandtl–Meyer expansion fans**, and **tail shocks** as **Numerical Schlieren (`|∇ρ|`)** or **Mach** PNG + timelapse GIF
- **Liquid-Glass Bento Desktop GUI (`gui`) & Rich TUI (`tui` / `interactive`)**:
  - Standalone **PySide6 + PyVistaQt** Liquid-Glass Bento desktop window with editorial typing startup animation, flowing cursor-reactive gradients, embedded 3D viewport, live 2D orientation preview (`front`/`side`/`top` + `--rotate`), mini incompatibility alerts, background worker threads, and 1-click **PDF Engineering Report** export (`post_processing/<stem>_cfd_report.pdf`).
- **NACA Airfoil Lab (GUI Mode)**:
  - Integrated single-window mode (`Geometry Cleanup ⇄ NACA Airfoil Lab`) for analyzing **NACA 4/5-digit** and **UIUC Airfoil Database** profiles with **AirfoilTools** public polar & application data.
  - **Live Fluent-Style Convergence Monitors**: Real-time log-scale Residual and $C_l / C_d$ convergence graphs verified against public subsonic polars and supersonic Ackeret theory, with high-resolution (`720×280`) smooth-contour force integration and full-simulation timelapse GIFs.
  - **ANSYS Coordinate Export**: Exports properly formatted **DesignModeler** 5-column `.txt` (`PointID=0` closed loop), **SpaceClaim** `.txt` (`3d=true`), and `.csv` coordinate files, plus a detailed real-world **Applications & Uses** report.

### Simulation Previews

#### Supersonic Euler (Mach 2.0 — Numerical Schlieren `|∇ρ|`)
![2D Supersonic Mach 2.0 Schlieren](docs/assets/bat_side_mach2.0_shock.png)

#### Subsonic LBM (High/Low Pressure Zones & Wake Eddies + Streamlines)
![2D Subsonic LBM Pressure and Wake Eddies](docs/assets/bat_side_lbm_preview.png)

#### Timelapse Previews (Supersonic Schlieren vs. Subsonic Vorticity)
| Supersonic Mach 2.0 Schlieren Timelapse | Subsonic LBM Vorticity Timelapse |
| :---: | :---: |
| ![2D Supersonic Mach 2.0 Schlieren Timelapse](docs/assets/bat_side_mach2.0_shock_timelapse.gif) | ![2D LBM Side-View Flow Timelapse](docs/assets/bat_side_lbm_timelapse.gif) |

#### NACA Airfoil Lab (NACA 2412 • α = 4° • Mach 2.0 Supersonic)
| Shock-Wave Snapshot | Full Simulation Timelapse |
| :---: | :---: |
| ![NACA 2412 Mach 2.0 Shock](docs/assets/naca2412_supersonic_aoa4.png) | ![NACA 2412 Mach 2.0 Timelapse](docs/assets/naca2412_supersonic_aoa4_timelapse.gif) |

## Prerequisites

- **Python** `>= 3.11` (verified locally with Python 3.13)
- **Git** & **GitHub CLI (`gh`)**

## Quick Start

```powershell
# Create and activate a virtual environment
py -3.13 -m venv .venv
.\.venv\Scripts\Activate.ps1

# Install core package + dev tools (pytest, ruff)
python -m pip install --upgrade pip
pip install -e ".[dev]"

# Optional: install Liquid-Glass Desktop GUI, PyAnsys suite, and CFD/FEA backends
pip install -e ".[gui]"
pip install -e ".[pyansys,fea-cfd]"
```

## Usage

### Launch Liquid-Glass Desktop GUI or Interactive TUI

```powershell
# Desktop Bento-Grid Liquid-Glass GUI (PySide6 + PyVistaQt)
geometry-cleanup gui

# Interactive Rich Terminal UI
geometry-cleanup interactive
```

### Inspect a 3D Mesh

```powershell
geometry-cleanup inspect path\to\model.stl --flow-axis x
geometry-cleanup inspect path\to\model.stl --json
```

### Repair & Characterize for CFD / FEA

```powershell
geometry-cleanup repair path\to\raw_model.stl path\to\clean_model.stl `
  --unit mm --center-ground --keep-largest --flow-axis x --metrics-out metrics.json
```

### 2D LBM Flow-Field Preview & Timelapse GIF

```powershell
# Front upright view (saves PNG + timelapse GIF to post_processing/)
geometry-cleanup flow-preview path\to\clean_model.stl --view front --timesteps 1500

# Side upright view facing into the flow, capturing every 25th iteration
geometry-cleanup flow-preview path\to\clean_model.stl --view side --facing left --gif-interval 25

# Custom grid / skip GIF / JSON metadata
geometry-cleanup flow-preview path\to\clean_model.stl --nx 400 --ny 120 --no-gif --json
```

### 2D Supersonic Shock-Wave Preview (Compressible Euler, Mach > 1)

```powershell
# Side view facing into Mach 2.0 flow (Numerical Schlieren PNG + timelapse GIF)
geometry-cleanup shock-preview path\to\clean_model.stl --view side --facing left --mach 2.0

# Mach number field at Mach 3.0
geometry-cleanup shock-preview path\to\clean_model.stl --view front --mach 3.0 --field mach --timesteps 800
```

### Python API

```python
from geometry_cleanup import (
    CleanupConfig,
    characterize_cfd,
    cleanup_mesh,
    load_mesh,
    save_mesh,
)

mesh = load_mesh("raw_model.stl")
result = cleanup_mesh(
    mesh,
    CleanupConfig(unit="mm", keep_largest_component=True, center_xy_ground_z=True),
)
metrics = characterize_cfd(result.mesh, source_file="raw_model.stl", flow_axis="x")

print("Ready for CFD/FEA:", result.after.is_cfd_fea_ready)
save_mesh(result.mesh, "clean_model.stl")
```

## Development

```powershell
ruff check src tests
pytest
```

## Repository Layout

```text
.
├── docs/
│   ├── assets/
│   │   ├── bat_side_lbm_preview.png
│   │   ├── bat_side_lbm_timelapse.gif
│   │   ├── bat_side_mach2.0_shock.png
│   │   ├── bat_side_mach2.0_shock_timelapse.gif
│   │   ├── naca2412_supersonic_aoa4.png
│   │   └── naca2412_supersonic_aoa4_timelapse.gif
│   └── ci-workflow.yml
├── post_processing/
│   └── .gitkeep
├── src/geometry_cleanup/
│   ├── __init__.py
│   ├── airfoil_db.py
│   ├── airfoil_export.py
│   ├── airfoil_gui.py
│   ├── airfoil_sim.py
│   ├── cfd.py
│   ├── cli.py
│   ├── diagnostics.py
│   ├── gui.py
│   ├── io.py
│   ├── lbm_preview.py
│   ├── repair.py
│   ├── report_pdf.py
│   ├── supersonic_preview.py
│   └── tui.py
├── tests/
│   └── test_cleanup.py
├── LICENSE
├── pyproject.toml
└── README.md
```
