# Geometry Cleanup Script

Code-based 3D model correction and surface mesh diagnostics toolkit designed to prepare CAD/tessellated geometries for downstream **CFD** and **FEA** workflows.

## Features

- **Pre-meshing Diagnostics (`inspect`)**: Reports watertightness, winding consistency, Euler characteristic, boundary edges, non-manifold edges, degenerate faces, triangle aspect ratios, surface area, and enclosed volume.
- **Automated Mesh Repair (`repair`)**:
  - Coordinate scaling (e.g., `mm` to `m` via `--scale 0.001`)
  - Vertex welding within configurable precision
  - Degenerate and duplicate face removal
  - Optional removal of stray disconnected shells (`--keep-largest`)
  - Surface hole filling
  - Winding and outward normal correction
- **CLI & Python API**: Scriptable command-line interface (`geometry-cleanup`) and typed Python package (`geometry_cleanup`).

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

# Optional: install extended CFD/FEA meshing backends (meshio, pyvista, gmsh, pymeshfix)
pip install -e ".[fea-cfd]"
```

## Usage

### Inspect a 3D mesh

```powershell
geometry-cleanup inspect path\to\model.stl
geometry-cleanup inspect path\to\model.stl --json
```

### Repair a 3D mesh for CFD / FEA

```powershell
geometry-cleanup repair path\to\raw_model.stl path\to\clean_model.stl --scale 0.001 --keep-largest
```

### Python API

```python
from geometry_cleanup import CleanupConfig, cleanup_mesh, load_mesh, save_mesh

mesh = load_mesh("raw_model.stl")
result = cleanup_mesh(mesh, CleanupConfig(keep_largest_component=True, scale_factor=0.001))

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
│   └── ci-workflow.yml
├── src/geometry_cleanup/
│   ├── __init__.py
│   ├── cli.py
│   ├── diagnostics.py
│   ├── io.py
│   └── repair.py
├── tests/
│   └── test_cleanup.py
├── LICENSE
├── pyproject.toml
└── README.md
```
