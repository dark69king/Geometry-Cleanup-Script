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

    nx: int = 480
    ny: int = 160
    rho0: float = 100.0
    tau: float = 0.545
    timesteps: int = 1500
    view: str = "front"
    side_facing: str = "default"
    rotation_deg: float = 0.0
    obstacle_height_fraction: float = 0.30
    inlet_velocity: float = 0.08
    seed: int = 42
    live_plot: bool = False
    save_gif: bool = True
    gif_frame_interval: int = 25
    gif_fps: int = 12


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
    output_gif: Path | None = None
    pressure: np.ndarray | None = None


def _orient_silhouette_for_flow(sil: np.ndarray, side_facing: str) -> np.ndarray:
    """Orient a 2D side-view silhouette horizontally relative to left-to-right flow."""
    facing_key = side_facing.lower()
    if facing_key not in {"default", "left", "right", "flip"}:
        raise ValueError(
            f"Unsupported side_facing '{side_facing}'. "
            "Choose 'default', 'left', 'right', or 'flip'."
        )
    if facing_key == "default":
        return sil
    if facing_key == "flip":
        return sil[:, ::-1]

    w = sil.shape[1]
    band = max(1, w // 4)
    left_fill = int(sil[:, :band].sum())
    right_fill = int(sil[:, -band:].sum())
    if left_fill == right_fill:
        return sil

    # Treat the narrower/smaller-area end as the leading nose of the geometry.
    nose_on_left = left_fill < right_fill
    if (facing_key == "left" and not nose_on_left) or (
        facing_key == "right" and nose_on_left
    ):
        return sil[:, ::-1]
    return sil


def mesh_to_upright_mask(
    mesh: trimesh.Trimesh,
    nx: int = 480,
    ny: int = 160,
    view: str = "front",
    height_fraction: float = 0.30,
    side_facing: str = "default",
    rotation_deg: float = 0.0,
) -> np.ndarray:
    """Project a 3D mesh into a 2D boolean obstacle mask of shape (ny, nx).

    - ``view="front"`` projects along X onto the upright (Y horizontal, Z vertical) plane.
    - ``view="side"`` projects along Y onto the upright (X horizontal, Z vertical) plane.
    - ``view="top"`` projects along Z onto the planform (X horizontal, Y vertical) plane.
    - ``side_facing`` controls horizontal orientation: ``'default'``, ``'left'``,
      ``'right'``, or ``'flip'``.
    - ``rotation_deg`` rotates the 2D silhouette in-plane (angle of attack in degrees).
    """
    view_key = view.lower()
    if view_key not in {"front", "side", "top"}:
        raise ValueError(f"Unsupported view '{view}'. Choose 'front', 'side', or 'top'.")

    extents = np.asarray(mesh.extents, dtype=np.float64)
    max_extent = float(np.max(extents))
    if max_extent <= 0.0:
        raise ValueError("Cannot project degenerate mesh with zero extent.")

    # Target height in lattice cells, preserving 3D aspect ratio
    target_h = max(6, int(round(ny * height_fraction)))
    vert_idx = 1 if view_key == "top" else 2
    vert_extent = max(float(extents[vert_idx]), 1e-9)
    pitch = vert_extent / max(target_h, 24)
    # High-resolution voxel grid bounded to keep runtime fast
    pitch = max(pitch, max_extent / 360.0)

    vox = mesh.voxelized(pitch=pitch).matrix  # shape: (vx, vy, vz)
    axis_map = {"front": 0, "side": 1, "top": 2}
    proj_2d = vox.any(axis=axis_map[view_key])

    # Transpose so rows=vertical and cols=horizontal
    sil = proj_2d.T  # shape: (h_cells, w_cells)
    h_src, w_src = sil.shape
    if h_src == 0 or w_src == 0:
        raise ValueError("Mesh projection produced an empty 2D silhouette.")

    if view_key == "side":
        sil = _orient_silhouette_for_flow(sil, side_facing)
    elif side_facing.lower() == "flip":
        sil = sil[:, ::-1]

    if abs(rotation_deg) > 1e-6:
        from scipy.ndimage import rotate

        sil = rotate(sil.astype(np.uint8), angle=rotation_deg, reshape=True, order=0) > 0
        h_src, w_src = sil.shape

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
    """Compute D2Q9 equilibrium distributions using vectorized broadcasting."""
    rho_arr = np.asarray(rho, dtype=np.float64)[..., None]
    ux_arr = np.asarray(ux, dtype=np.float64)[..., None]
    uy_arr = np.asarray(uy, dtype=np.float64)[..., None]
    cu = ux_arr * _CXS + uy_arr * _CYS
    u_sq = ux_arr**2 + uy_arr**2
    return rho_arr * _WEIGHTS * (1.0 + 3.0 * cu + 4.5 * (cu**2) - 1.5 * u_sq)


def _compute_vorticity(ux: np.ndarray, uy: np.ndarray, obstacle_mask: np.ndarray) -> np.ndarray:
    """Compute 2D curl (vorticity) with obstacle cells masked as NaN."""
    vorticity = (np.roll(ux, -1, axis=0) - np.roll(ux, 1, axis=0)) - (
        np.roll(uy, -1, axis=1) - np.roll(uy, 1, axis=1)
    )
    vorticity[obstacle_mask] = np.nan
    return vorticity


def run_lbm_2d(
    obstacle_mask: np.ndarray,
    config: LBMConfig | None = None,
    frames_out: list[tuple[int, np.ndarray]] | None = None,
    capture_interval: int = 0,
    pressure_frames_out: list[tuple[int, np.ndarray]] | None = None,
    fields_out: dict[str, np.ndarray] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Run D2Q9 Lattice Boltzmann flow around a 2D boolean obstacle mask."""
    cfg = config or LBMConfig()
    ny, nx = obstacle_mask.shape

    rng = np.random.default_rng(cfg.seed)
    u0 = cfg.inlet_velocity
    ux_init = np.full((ny, nx), u0, dtype=np.float64)
    uy_init = 0.004 * rng.standard_normal((ny, nx))
    f = _equilibrium(cfg.rho0, ux_init, uy_init)

    # Precompute steady inlet equilibrium (with slight y-asymmetry to trigger wake eddy shedding)
    y_coords = np.linspace(0.0, 2.0 * np.pi, ny)
    inlet_uy = 0.002 * np.sin(y_coords)
    inlet_feq = _equilibrium(cfg.rho0, np.full(ny, u0), inlet_uy)

    rho = np.full((ny, nx), cfg.rho0, dtype=np.float64)
    ux = np.zeros((ny, nx), dtype=np.float64)
    uy = np.zeros((ny, nx), dtype=np.float64)

    omega = 1.0 / cfg.tau
    for step in range(1, cfg.timesteps + 1):
        # Streaming
        for i, cx, cy in zip(_IDXS, _CXS, _CYS, strict=True):
            if cx != 0:
                f[:, :, i] = np.roll(f[:, :, i], int(cx), axis=1)
            if cy != 0:
                f[:, :, i] = np.roll(f[:, :, i], int(cy), axis=0)

        # Open wind-tunnel boundary conditions (inlet at x=0, zero-gradient outlet at x=-1)
        f[:, 0, :] = inlet_feq
        f[:, -1, :] = f[:, -2, :]

        # Bounce-back on obstacle
        bndry_f = f[obstacle_mask, :][:, _BOUNCE_IDX]

        # Macroscopic variables (BLAS dot product avoids temporary 3D array allocations)
        rho = np.maximum(np.sum(f, axis=2), 1e-6)
        ux = (f @ _CXS) / rho
        uy = (f @ _CYS) / rho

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
        f += -omega * (f - feq)
        f[obstacle_mask, :] = bndry_f

        if capture_interval > 0 and (
            step == 1 or step % capture_interval == 0 or step == cfg.timesteps
        ):
            if frames_out is not None:
                ux_snap = ux.copy()
                uy_snap = uy.copy()
                ux_snap[obstacle_mask] = 0.0
                uy_snap[obstacle_mask] = 0.0
                frames_out.append((step, _compute_vorticity(ux_snap, uy_snap, obstacle_mask)))
            if pressure_frames_out is not None:
                dp_snap = (rho - cfg.rho0) / 3.0
                dp_snap[obstacle_mask] = np.nan
                pressure_frames_out.append((step, dp_snap))

    ux[obstacle_mask] = 0.0
    uy[obstacle_mask] = 0.0
    vorticity = _compute_vorticity(ux, uy, obstacle_mask)
    speed = np.sqrt(ux**2 + uy**2)
    speed[obstacle_mask] = 0.0
    if fields_out is not None:
        dp = (rho - cfg.rho0) / 3.0
        dp[obstacle_mask] = np.nan
        fields_out["pressure"] = dp
        fields_out["ux"] = ux.copy()
        fields_out["uy"] = uy.copy()
    return vorticity, speed


def save_lbm_preview(
    mesh: trimesh.Trimesh,
    output_image: str | Path,
    config: LBMConfig | None = None,
    title: str | None = None,
    output_gif: str | Path | None = None,
) -> LBMResult:
    """Project a 3D mesh's upright view, run 2D LBM, and save Pressure+Eddy PNG + GIF."""
    cfg = config or LBMConfig()
    if not cfg.live_plot:
        import matplotlib

        matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from PIL import Image

    mask = mesh_to_upright_mask(
        mesh,
        nx=cfg.nx,
        ny=cfg.ny,
        view=cfg.view,
        height_fraction=cfg.obstacle_height_fraction,
        side_facing=cfg.side_facing,
        rotation_deg=cfg.rotation_deg,
    )
    frames: list[tuple[int, np.ndarray]] = []
    p_frames: list[tuple[int, np.ndarray]] = []
    fields: dict[str, np.ndarray] = {}
    interval = max(1, cfg.gif_frame_interval) if cfg.save_gif else 0
    vorticity, speed = run_lbm_2d(
        mask,
        config=cfg,
        frames_out=frames if cfg.save_gif else None,
        capture_interval=interval,
        pressure_frames_out=p_frames if cfg.save_gif else None,
        fields_out=fields,
    )
    pressure = fields["pressure"]
    ux = fields["ux"]
    uy = fields["uy"]

    out_path = Path(output_image)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    fig, (ax_p, ax_v) = plt.subplots(2, 1, figsize=(8.5, 5.2), dpi=180, sharex=True)

    # Top panel: High (red) & Low (blue) Pressure Deviation Zones
    valid_p = np.abs(pressure[~mask])
    p_lim = float(np.nanpercentile(valid_p, 98.5)) if valid_p.size else 0.05
    p_lim = max(p_lim, 1e-4)
    p_im = ax_p.imshow(
        np.ma.array(pressure, mask=mask), cmap="RdBu_r", vmin=-p_lim, vmax=p_lim, origin="lower"
    )
    ax_p.imshow(np.where(mask, 0.22, np.nan), cmap="gray", vmin=0, vmax=1, origin="lower")
    ax_p.set_aspect("equal")
    ax_p.set_xticks([])
    ax_p.set_yticks([])
    ax_p.set_ylabel("Pressure Δp\n(Low ← → High)", fontsize=8)
    cbar_p = fig.colorbar(p_im, ax=ax_p, fraction=0.02, pad=0.02)
    cbar_p.ax.tick_params(labelsize=7)

    # Bottom panel: Wake Eddies (Vorticity) + Streamlines
    valid_vort = np.abs(vorticity[~mask])
    v_lim = float(np.nanpercentile(valid_vort, 98.5)) if valid_vort.size else 0.02
    v_lim = max(v_lim, 1e-4)
    vort_im = ax_v.imshow(
        np.ma.array(vorticity, mask=mask), cmap="bwr", vmin=-v_lim, vmax=v_lim, origin="lower"
    )
    ax_v.imshow(np.where(mask, 0.22, np.nan), cmap="gray", vmin=0, vmax=1, origin="lower")
    gx = np.arange(cfg.nx)
    gy = np.arange(cfg.ny)
    ax_v.streamplot(
        gx,
        gy,
        ux,
        uy,
        color=(0.15, 0.15, 0.15, 0.45),
        linewidth=0.6,
        density=1.1,
        arrowsize=0.6,
    )
    ax_v.set_aspect("equal")
    ax_v.set_xticks([])
    ax_v.set_yticks([])
    ax_v.set_ylabel("Wake Eddies\n(Vorticity + Flow)", fontsize=8)
    cbar_v = fig.colorbar(vort_im, ax=ax_v, fraction=0.02, pad=0.02)
    cbar_v.ax.tick_params(labelsize=7)

    base_title = title or (
        f"2D LBM Flow Preview ({cfg.view.title()} Upright View, {cfg.timesteps} steps)"
    )
    title_obj = fig.suptitle(base_title, fontsize=10, y=0.98)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(out_path, dpi=220)
    if cfg.live_plot:
        plt.show()

    gif_path: Path | None = None
    if cfg.save_gif and frames:
        gif_path = (
            Path(output_gif)
            if output_gif is not None
            else out_path.with_name(f"{out_path.stem}_timelapse.gif")
        )
        gif_path.parent.mkdir(parents=True, exist_ok=True)
        # Remove static streamlines before animating frames quickly
        for coll in list(ax_v.collections):
            coll.remove()
        for patch in list(ax_v.patches):
            patch.remove()

        pil_frames: list[Image.Image] = []
        for (step_num, frame_vort), (_, frame_p) in zip(frames, p_frames, strict=True):
            p_im.set_data(np.ma.array(frame_p, mask=mask))
            vort_im.set_data(np.ma.array(frame_vort, mask=mask))
            title_obj.set_text(f"{base_title} [step {step_num}/{cfg.timesteps}]")
            fig.canvas.draw()
            rgba = np.asarray(fig.canvas.buffer_rgba())
            pil_frames.append(Image.fromarray(rgba[..., :3]).copy())

        # Quantize all frames against a single shared palette to prevent colorbar/legend twitches
        master_palette = pil_frames[-1].quantize(colors=256, method=Image.Quantize.MEDIANCUT)
        quantized_frames = [
            frame.quantize(palette=master_palette, dither=Image.Dither.NONE)
            for frame in pil_frames
        ]
        duration_ms = max(20, int(1000 / max(1, cfg.gif_fps)))
        quantized_frames[0].save(
            gif_path,
            save_all=True,
            append_images=quantized_frames[1:],
            duration=duration_ms,
            loop=0,
        )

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
        output_gif=gif_path,
        pressure=pressure,
    )
