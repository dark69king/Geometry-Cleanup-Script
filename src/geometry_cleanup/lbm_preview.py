"""2D Lattice Boltzmann (D2Q9) flow-field preview from a 3D model's upright view."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import trimesh

# D2Q9 lattice constants
_NL = 9
_IDXS = np.arange(_NL)
_CXS = np.array([0, 0, 1, 1, 1, 0, -1, -1, -1], dtype=np.int64)
_CYS = np.array([0, 1, 1, 0, -1, -1, -1, 0, 1], dtype=np.int64)
_WEIGHTS = np.array(
    [4 / 9, 1 / 9, 1 / 36, 1 / 9, 1 / 36, 1 / 9, 1 / 36, 1 / 9, 1 / 36],
    dtype=np.float64,
)
_BOUNCE_IDX = [0, 5, 6, 7, 8, 1, 2, 3, 4]


@dataclass(frozen=True)
class LBMConfig:
    """Configuration for the 2D D2Q9 Lattice Boltzmann flow preview."""

    nx: int = 400
    ny: int = 120
    rho0: float = 100.0
    tau: float = 0.60
    timesteps: int = 1500
    view: str = "front"
    obstacle_height_fraction: float = 0.30
    inlet_velocity: float = 0.07
    seed: int = 42
    live_plot: bool = False


@dataclass
class LBMResult:
    """Outputs of a 2D LBM flow preview run."""

    vorticity: np.ndarray
    speed: np.ndarray
    obstacle_mask: np.ndarray
    nx: int
    ny: int
    timesteps: int
    view: str
    output_image: Path | None = None


def mesh_to_upright_mask(
    mesh: trimesh.Trimesh,
    nx: int = 400,
    ny: int = 120,
    view: str = "front",
    height_fraction: float = 0.30,
) -> np.ndarray:
    """Project a 3D mesh into a 2D upright boolean obstacle mask of shape (ny, nx).

    - ``view="front"`` projects along X onto the upright (Y horizontal, Z vertical) plane.
    - ``view="side"`` projects along Y onto the upright (X horizontal, Z vertical) plane.
    """
    view_key = view.lower()
    if view_key not in {"front", "side"}:
        raise ValueError(f"Unsupported view '{view}'. Choose 'front' or 'side'.")

    extents = np.asarray(mesh.extents, dtype=np.float64)
    max_extent = float(np.max(extents))
    if max_extent <= 0.0:
        raise ValueError("Cannot project degenerate mesh with zero extent.")

    # Target height in lattice cells, preserving 3D aspect ratio
    target_h = max(6, int(round(ny * height_fraction)))
    z_extent = max(float(extents[2]), 1e-9)
    pitch = z_extent / target_h
    # Ensure voxel grid stays fast even for extreme aspect ratios
    pitch = max(pitch, max_extent / 220.0)

    vox = mesh.voxelized(pitch=pitch).matrix  # shape: (vx, vy, vz)
    # Project along depth axis: front -> collapse X (axis 0) => (vy, vz)
    # side -> collapse Y (axis 1) => (vx, vz)
    proj_2d = vox.any(axis=0 if view_key == "front" else 1)  # (horiz, vert_z)

    # Transpose so rows=Z (vertical) and cols=horizontal
    sil = proj_2d.T  # shape: (h_cells, w_cells)
    h_src, w_src = sil.shape
    if h_src == 0 or w_src == 0:
        raise ValueError("Mesh projection produced an empty 2D silhouette.")

    # Resample nearest-neighbor to fit target_h while preserving aspect ratio
    scale = target_h / h_src
    w_dst = max(4, min(nx // 3, int(round(w_src * scale))))
    h_dst = max(4, min(ny - 8, target_h))

    r_idx = np.clip((np.arange(h_dst) * h_src / h_dst).astype(int), 0, h_src - 1)
    c_idx = np.clip((np.arange(w_dst) * w_src / w_dst).astype(int), 0, w_src - 1)
    resized = sil[np.ix_(r_idx, c_idx)]

    mask = np.zeros((ny, nx), dtype=bool)
    y0 = max(2, (ny - h_dst) // 2)
    x0 = max(4, nx // 4 - w_dst // 2)
    mask[y0 : y0 + h_dst, x0 : x0 + w_dst] = resized
    return mask


def _equilibrium(
    rho: np.ndarray | float, ux: np.ndarray | float, uy: np.ndarray | float
) -> np.ndarray:
    """Compute D2Q9 equilibrium distributions."""
    u_sq = ux**2 + uy**2
    feq = np.empty((*np.broadcast_shapes(np.shape(rho), np.shape(ux), np.shape(uy)), _NL))
    for i, cx, cy, w in zip(_IDXS, _CXS, _CYS, _WEIGHTS, strict=True):
        cu = cx * ux + cy * uy
        feq[..., i] = rho * w * (1.0 + 3.0 * cu + 4.5 * (cu**2) - 1.5 * u_sq)
    return feq


def run_lbm_2d(
    obstacle_mask: np.ndarray,
    config: LBMConfig | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Run D2Q9 Lattice Boltzmann flow around a 2D boolean obstacle mask."""
    cfg = config or LBMConfig()
    ny, nx = obstacle_mask.shape

    rng = np.random.default_rng(cfg.seed)
    u0 = cfg.inlet_velocity
    ux_init = np.full((ny, nx), u0, dtype=np.float64)
    uy_init = 0.002 * rng.standard_normal((ny, nx))
    f = _equilibrium(cfg.rho0, ux_init, uy_init)

    # Precompute steady inlet equilibrium (with slight y-asymmetry to trigger shedding)
    y_coords = np.linspace(0.0, 2.0 * np.pi, ny)
    inlet_uy = 0.001 * np.sin(y_coords)
    inlet_feq = _equilibrium(cfg.rho0, np.full(ny, u0), inlet_uy)

    ux = np.zeros((ny, nx), dtype=np.float64)
    uy = np.zeros((ny, nx), dtype=np.float64)

    for _ in range(cfg.timesteps):
        # Streaming
        for i, cx, cy in zip(_IDXS, _CXS, _CYS, strict=True):
            f[:, :, i] = np.roll(f[:, :, i], int(cx), axis=1)
            f[:, :, i] = np.roll(f[:, :, i], int(cy), axis=0)

        # Open wind-tunnel boundary conditions (inlet at x=0, zero-gradient outlet at x=-1)
        f[:, 0, :] = inlet_feq
        f[:, -1, :] = f[:, -2, :]

        # Bounce-back on obstacle
        bndry_f = f[obstacle_mask, :][:, _BOUNCE_IDX]

        # Macroscopic variables
        rho = np.maximum(np.sum(f, axis=2), 1e-6)
        ux = np.sum(f * _CXS, axis=2) / rho
        uy = np.sum(f * _CYS, axis=2) / rho

        # Clamp extreme local speeds at sharp voxel corners to keep BGK stable
        speed_sq = ux**2 + uy**2
        max_u = 0.25
        excess = speed_sq > (max_u**2)
        if np.any(excess):
            scale = max_u / np.sqrt(speed_sq[excess])
            ux[excess] *= scale
            uy[excess] *= scale

        # BGK Collision
        feq = _equilibrium(rho, ux, uy)
        f += -(1.0 / cfg.tau) * (f - feq)
        f[obstacle_mask, :] = bndry_f

    ux[obstacle_mask] = 0.0
    uy[obstacle_mask] = 0.0
    vorticity = (np.roll(ux, -1, axis=0) - np.roll(ux, 1, axis=0)) - (
        np.roll(uy, -1, axis=1) - np.roll(uy, 1, axis=1)
    )
    vorticity[obstacle_mask] = np.nan
    speed = np.sqrt(ux**2 + uy**2)
    speed[obstacle_mask] = 0.0
    return vorticity, speed


def save_lbm_preview(
    mesh: trimesh.Trimesh,
    output_image: str | Path,
    config: LBMConfig | None = None,
    title: str | None = None,
) -> LBMResult:
    """Project a 3D mesh's upright view, run 2D LBM, and save a vorticity preview PNG."""
    cfg = config or LBMConfig()
    if not cfg.live_plot:
        import matplotlib

        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    mask = mesh_to_upright_mask(
        mesh,
        nx=cfg.nx,
        ny=cfg.ny,
        view=cfg.view,
        height_fraction=cfg.obstacle_height_fraction,
    )
    vorticity, speed = run_lbm_2d(mask, config=cfg)

    out_path = Path(output_image)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(8, 3), dpi=180)
    masked_vort = np.ma.array(vorticity, mask=mask)
    valid_vort = np.abs(vorticity[~mask])
    v_lim = float(np.nanpercentile(valid_vort, 98.5)) if valid_vort.size else 0.02
    v_lim = max(v_lim, 1e-4)
    ax.imshow(masked_vort, cmap="bwr", vmin=-v_lim, vmax=v_lim, origin="lower")
    ax.imshow(np.where(mask, 0.25, np.nan), cmap="gray", vmin=0, vmax=1, origin="lower")
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    chart_title = title or (
        f"2D LBM Flow Preview ({cfg.view.title()} Upright View, {cfg.timesteps} steps)"
    )
    ax.set_title(chart_title, fontsize=10)
    fig.tight_layout()
    fig.savefig(out_path, dpi=240)
    if cfg.live_plot:
        plt.show()
    plt.close(fig)

    return LBMResult(
        vorticity=vorticity,
        speed=speed,
        obstacle_mask=mask,
        nx=cfg.nx,
        ny=cfg.ny,
        timesteps=cfg.timesteps,
        view=cfg.view,
        output_image=out_path,
    )
