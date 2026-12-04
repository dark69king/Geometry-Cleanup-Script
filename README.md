# Geometry Cleanup Script

Code-based 3D model correction, watertight surface repair, and CFD/FEA characterization toolkit.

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
- **CFD Characterization**: Computes exact voxel-silhouette frontal projected area along `x`, `y`, or `z`, characteristic length, and recommended external aerodynamics domain bounds (`<stem>_cfd_metrics.json`).
- **2D LBM Flow Preview & Timelapse (`flow-preview`)**:
  - Projects the repaired 3D model's upright view (`front` Y–Z or `side` X–Z) onto a 2D D2Q9 Lattice Boltzmann grid
  - Geometry-aware side-view orientation (`--facing default|left|right|flip`) to point the model's leading edge into or with the flow
  - Saves both the final vorticity PNG and an animated simulation timelapse GIF (`--gif-interval`, `--no-gif`) into `post_processing/`
- **Interactive Mode (`tui` / `interactive`)**: Rich terminal studio for importing models, inspecting diagnostics & CFD metrics, configuring and running cleanup, viewing saved `*_cfd_metrics.json` reports, batch cleaning `models/`, launching a 3D PyVista viewport, and generating 2D LBM flow previews + timelapse GIFs.

![2D LBM Side-View Flow Timelapse](docs/assets/bat_side_lbm_timelapse.gif)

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

# Optional: install full PyAnsys suite and additional CFD/FEA meshing backends
pip install -e ".[pyansys,fea-cfd]"
```

## Usage

### Interactive Guided Cleanup

```powershell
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
│   │   └── bat_side_lbm_timelapse.gif
│   └── ci-workflow.yml
├── post_processing/
│   └── .gitkeep
├── src/geometry_cleanup/
│   ├── __init__.py
│   ├── cfd.py
│   ├── cli.py
│   ├── diagnostics.py
│   ├── io.py
│   ├── lbm_preview.py
│   ├── repair.py
│   └── tui.py
├── tests/
│   └── test_cleanup.py
├── LICENSE
├── pyproject.toml
└── README.md
```
