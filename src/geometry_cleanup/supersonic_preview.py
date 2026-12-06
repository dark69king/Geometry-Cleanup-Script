"""2D Compressible Euler shock-capturing supersonic flow preview from an upright 3D view."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import trimesh

from geometry_cleanup.lbm_preview import mesh_to_upright_mask


@dataclass(frozen=True)
class SupersonicConfig:
    """Configuration for the 2D Compressible Euler supersonic shock preview."""

    nx: int = 480
    ny: int = 192
    mach: float = 2.0
    gamma: float = 1.4
    cfl: float = 0.45
    timesteps: int = 600
    view: str = "side"
    side_facing: str = "left"
    rotation_deg: float = 0.0
    obstacle_height_fraction: float = 0.25
    seed: int = 42
    live_plot: bool = False
    save_gif: bool = True
    gif_frame_interval: int = 15
    gif_fps: int = 12
    field: str = "schlieren"


@dataclass
class SupersonicResult:
    """Outputs of a 2D Compressible Euler supersonic shock preview run."""

    schlieren: np.ndarray
    mach_field: np.ndarray
    pressure: np.ndarray
    density: np.ndarray
    obstacle_mask: np.ndarray
    nx: int
    ny: int
    timesteps: int
    mach_inlet: float
    view: str
    output_image: Path | None = None
    output_gif: Path | None = None


def _minmod(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """TVD minmod slope limiter."""
    return 0.5 * (np.sign(a) + np.sign(b)) * np.minimum(np.abs(a), np.abs(b))


def _cons_to_prim(
    u: np.ndarray, gamma: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Convert conserved variables [rho, rho*u, rho*v, E] to (rho, vx, vy, p)."""
    rho = np.maximum(u[..., 0], 1e-6)
    vx = u[..., 1] / rho
    vy = u[..., 2] / rho
    ke = 0.5 * rho * (vx**2 + vy**2)
    p = np.maximum((gamma - 1.0) * (u[..., 3] - ke), 1e-6)
    return rho, vx, vy, p


def _prim_to_cons(
    rho: np.ndarray, vx: np.ndarray, vy: np.ndarray, p: np.ndarray, gamma: float
) -> np.ndarray:
    """Convert primitive variables (rho, vx, vy, p) to conserved [rho, rho*u, rho*v, E]."""
    u = np.empty((*rho.shape, 4), dtype=np.float64)
    u[..., 0] = rho
    u[..., 1] = rho * vx
    u[..., 2] = rho * vy
    u[..., 3] = p / (gamma - 1.0) + 0.5 * rho * (vx**2 + vy**2)
    return u


def _rusanov_flux_x(
    ul: np.ndarray, ur: np.ndarray, gamma: float
) -> np.ndarray:
    """Compute Rusanov (Local Lax-Friedrichs) numerical flux along x-interfaces."""
    rhol, vxl, vyl, pl = _cons_to_prim(ul, gamma)
    rhor, vxr, vyr, pr = _cons_to_prim(ur, gamma)

    fl = np.empty_like(ul)
    fl[..., 0] = ul[..., 1]
    fl[..., 1] = ul[..., 1] * vxl + pl
    fl[..., 2] = ul[..., 1] * vyl
    fl[..., 3] = (ul[..., 3] + pl) * vxl

    fr = np.empty_like(ur)
    fr[..., 0] = ur[..., 1]
    fr[..., 1] = ur[..., 1] * vxr + pr
    fr[..., 2] = ur[..., 1] * vyr
    fr[..., 3] = (ur[..., 3] + pr) * vxr

    al = np.sqrt(gamma * pl / rhol)
    ar = np.sqrt(gamma * pr / rhor)
    smax = np.maximum(np.abs(vxl) + al, np.abs(vxr) + ar)[..., None]

    return 0.5 * (fl + fr) - 0.5 * smax * (ur - ul)


def _rusanov_flux_y(
    ub: np.ndarray, ut: np.ndarray, gamma: float
) -> np.ndarray:
    """Compute Rusanov (Local Lax-Friedrichs) numerical flux along y-interfaces."""
    rhob, vxb, vyb, pb = _cons_to_prim(ub, gamma)
    rhot, vxt, vyt, pt = _cons_to_prim(ut, gamma)

    fb = np.empty_like(ub)
    fb[..., 0] = ub[..., 2]
    fb[..., 1] = ub[..., 2] * vxb
    fb[..., 2] = ub[..., 2] * vyb + pb
    fb[..., 3] = (ub[..., 3] + pb) * vyb

    ft = np.empty_like(ut)
    ft[..., 0] = ut[..., 2]
    ft[..., 1] = ut[..., 2] * vxt
    ft[..., 2] = ut[..., 2] * vyt + pt
    ft[..., 3] = (ut[..., 3] + pt) * vyt

    ab = np.sqrt(gamma * pb / rhob)
    at = np.sqrt(gamma * pt / rhot)
    smax = np.maximum(np.abs(vyb) + ab, np.abs(vyt) + at)[..., None]

    return 0.5 * (fb + ft) - 0.5 * smax * (ut - ub)


def _compute_schlieren(rho: np.ndarray, obstacle_mask: np.ndarray) -> np.ndarray:
    """Compute normalized density gradient magnitude |grad(rho)| (numerical Schlieren)."""
    # Zero out solid gradient influence by filling solid cells with local fluid neighbor mean
    rho_clean = rho.copy()
    if np.any(obstacle_mask):
        fluid = ~obstacle_mask
        mean_rho = float(np.mean(rho[fluid])) if np.any(fluid) else 1.0
        rho_clean[obstacle_mask] = mean_rho
    drho_dy, drho_dx = np.gradient(rho_clean)
    grad_mag = np.sqrt(drho_dx**2 + drho_dy**2)
    grad_mag[obstacle_mask] = np.nan
    return grad_mag


def _apply_obstacle_bc(
    u: np.ndarray,
    obstacle_mask: np.ndarray,
    gamma: float,
) -> None:
    """Enforce no-penetration / slip wall reflection on immersed solid cells."""
    if not np.any(obstacle_mask):
        return
    # Zero momentum inside solid while keeping ambient/local pressure positive
    rho, _, _, p = _cons_to_prim(u, gamma)
    u[obstacle_mask, 0] = rho[obstacle_mask]
    u[obstacle_mask, 1] = 0.0
    u[obstacle_mask, 2] = 0.0
    u[obstacle_mask, 3] = p[obstacle_mask] / (gamma - 1.0)


def run_supersonic_euler_2d(
    obstacle_mask: np.ndarray,
    config: SupersonicConfig | None = None,
    frames_out: list[tuple[int, np.ndarray]] | None = None,
    capture_interval: int = 0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Run 2D Compressible Euler finite-volume solver around a 2D boolean obstacle mask.

    Returns ``(schlieren, mach_field, pressure, density)`` arrays of shape ``(ny, nx)``.
    """
    cfg = config or SupersonicConfig()
    if cfg.mach <= 0.0:
        raise ValueError(f"Mach number must be positive, got {cfg.mach}.")
    ny, nx = obstacle_mask.shape
    gamma = cfg.gamma

    # Dimensionless freestream: rho_inf = 1.0, p_inf = 1.0 / gamma => c_inf = 1.0, vx_inf = Mach
    rho_inf = 1.0
    p_inf = 1.0 / gamma
    vx_inf = float(cfg.mach)
    vy_inf = 0.0
    u_inf = _prim_to_cons(
        np.array(rho_inf), np.array(vx_inf), np.array(vy_inf), np.array(p_inf), gamma
    )

    u = np.empty((ny, nx, 4), dtype=np.float64)
    u[:, :, :] = u_inf
    _apply_obstacle_bc(u, obstacle_mask, gamma)

    # Precompute solid-fluid interface masks for reflective wall fluxes
    solid_left_of_fluid = obstacle_mask[:, :-1] & (~obstacle_mask[:, 1:])
    solid_right_of_fluid = (~obstacle_mask[:, :-1]) & obstacle_mask[:, 1:]
    solid_below_fluid = obstacle_mask[:-1, :] & (~obstacle_mask[1:, :])
    solid_above_fluid = (~obstacle_mask[:-1, :]) & obstacle_mask[1:, :]

    for step in range(1, cfg.timesteps + 1):
        rho, vx, vy, p = _cons_to_prim(u, gamma)
        c = np.sqrt(gamma * p / rho)
        max_sx = float(np.max(np.abs(vx) + c))
        max_sy = float(np.max(np.abs(vy) + c))
        dt = cfg.cfl / max(max_sx + max_sy, 1e-6)

        # 2nd-order MUSCL reconstruction in X (interior interfaces)
        du_x = np.diff(u, axis=1)
        slope_x = np.zeros_like(u)
        slope_x[:, 1:-1, :] = _minmod(du_x[:, :-1, :], du_x[:, 1:, :])
        # Suppress slopes touching solid cells to avoid Gibbs oscillations at walls
        slope_x[obstacle_mask, :] = 0.0
        slope_x[:, 1:, :][obstacle_mask[:, :-1], :] = 0.0
        slope_x[:, :-1, :][obstacle_mask[:, 1:], :] = 0.0

        ul_x = u[:, :-1, :] + 0.5 * slope_x[:, :-1, :]
        ur_x = u[:, 1:, :] - 0.5 * slope_x[:, 1:, :]

        # Mirror momentum across solid-fluid interfaces for slip-wall reflection
        if np.any(solid_left_of_fluid):
            ul_x[solid_left_of_fluid, 0] = ur_x[solid_left_of_fluid, 0]
            ul_x[solid_left_of_fluid, 1] = -ur_x[solid_left_of_fluid, 1]
            ul_x[solid_left_of_fluid, 2] = ur_x[solid_left_of_fluid, 2]
            ul_x[solid_left_of_fluid, 3] = ur_x[solid_left_of_fluid, 3]
        if np.any(solid_right_of_fluid):
            ur_x[solid_right_of_fluid, 0] = ul_x[solid_right_of_fluid, 0]
            ur_x[solid_right_of_fluid, 1] = -ul_x[solid_right_of_fluid, 1]
            ur_x[solid_right_of_fluid, 2] = ul_x[solid_right_of_fluid, 2]
            ur_x[solid_right_of_fluid, 3] = ul_x[solid_right_of_fluid, 3]

        fx = _rusanov_flux_x(ul_x, ur_x, gamma)

        # 2nd-order MUSCL reconstruction in Y (interior interfaces)
        du_y = np.diff(u, axis=0)
        slope_y = np.zeros_like(u)
        slope_y[1:-1, :, :] = _minmod(du_y[:-1, :, :], du_y[1:, :, :])
        slope_y[obstacle_mask, :] = 0.0
        slope_y[1:, :, :][obstacle_mask[:-1, :], :] = 0.0
        slope_y[:-1, :, :][obstacle_mask[1:, :], :] = 0.0

        ub_y = u[:-1, :, :] + 0.5 * slope_y[:-1, :, :]
        ut_y = u[1:, :, :] - 0.5 * slope_y[1:, :, :]

        if np.any(solid_below_fluid):
            ub_y[solid_below_fluid, 0] = ut_y[solid_below_fluid, 0]
            ub_y[solid_below_fluid, 1] = ut_y[solid_below_fluid, 1]
            ub_y[solid_below_fluid, 2] = -ut_y[solid_below_fluid, 2]
            ub_y[solid_below_fluid, 3] = ut_y[solid_below_fluid, 3]
        if np.any(solid_above_fluid):
            ut_y[solid_above_fluid, 0] = ub_y[solid_above_fluid, 0]
            ut_y[solid_above_fluid, 1] = ub_y[solid_above_fluid, 1]
            ut_y[solid_above_fluid, 2] = -ub_y[solid_above_fluid, 2]
            ut_y[solid_above_fluid, 3] = ub_y[solid_above_fluid, 3]

        fy = _rusanov_flux_y(ub_y, ut_y, gamma)

        # Update interior fluid cells
        u[1:-1, 1:-1, :] -= dt * (
            (fx[1:-1, 1:, :] - fx[1:-1, :-1, :]) + (fy[1:, 1:-1, :] - fy[:-1, 1:-1, :])
        )

        # Supersonic inlet (x=0), zero-gradient outlet (x=-1), transmissive top/bottom
        u[:, 0, :] = u_inf
        u[:, -1, :] = u[:, -2, :]
        u[0, :, :] = u[1, :, :]
        u[-1, :, :] = u[-2, :, :]

        _apply_obstacle_bc(u, obstacle_mask, gamma)

        if frames_out is not None and capture_interval > 0 and (
            step == 1 or step % capture_interval == 0 or step == cfg.timesteps
        ):
            rho_s, vx_s, vy_s, p_s = _cons_to_prim(u, gamma)
            if cfg.field == "mach":
                c_s = np.sqrt(gamma * p_s / rho_s)
                snap = np.sqrt(vx_s**2 + vy_s**2) / c_s
                snap[obstacle_mask] = np.nan
            else:
                snap = _compute_schlieren(rho_s, obstacle_mask)
            frames_out.append((step, snap))

    rho, vx, vy, pressure = _cons_to_prim(u, gamma)
    c = np.sqrt(gamma * pressure / rho)
    mach_field = np.sqrt(vx**2 + vy**2) / c
    mach_field[obstacle_mask] = np.nan
    pressure[obstacle_mask] = np.nan
    density = rho.copy()
    density[obstacle_mask] = np.nan
    schlieren = _compute_schlieren(rho, obstacle_mask)
    return schlieren, mach_field, pressure, density


def save_supersonic_preview(
    mesh: trimesh.Trimesh,
    output_image: str | Path,
    config: SupersonicConfig | None = None,
    title: str | None = None,
    output_gif: str | Path | None = None,
) -> SupersonicResult:
    """Project a 3D mesh's upright view, run 2D Euler supersonic solver, and save PNG + GIF."""
    cfg = config or SupersonicConfig()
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
    interval = max(1, cfg.gif_frame_interval) if cfg.save_gif else 0
    schlieren, mach_field, pressure, density = run_supersonic_euler_2d(
        mask,
        config=cfg,
        frames_out=frames if cfg.save_gif else None,
        capture_interval=interval,
    )

    out_path = Path(output_image)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    display_field = mach_field if cfg.field == "mach" else schlieren
    valid_vals = display_field[~mask]
    if cfg.field == "mach":
        cmap = "inferno"
        vmin = 0.0
        vmax = max(cfg.mach * 1.15, float(np.nanmax(valid_vals)) if valid_vals.size else cfg.mach)
    else:
        cmap = "gray_r"
        vmin = 0.0
        vmax = max(float(np.nanpercentile(valid_vals, 99.0)) if valid_vals.size else 0.1, 1e-4)

    fig, ax = plt.subplots(figsize=(8, 3.2), dpi=180)
    im = ax.imshow(
        np.ma.array(display_field, mask=mask),
        cmap=cmap,
        vmin=vmin,
        vmax=vmax,
        origin="lower",
    )
    ax.imshow(np.where(mask, 0.15, np.nan), cmap="Blues_r", vmin=0, vmax=1, origin="lower")
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    field_label = "Mach Number" if cfg.field == "mach" else "Numerical Schlieren |∇ρ|"
    base_title = title or (
        f"2D Supersonic Euler ({cfg.view.title()} View, Mach {cfg.mach:.2f}, {field_label})"
    )
    title_obj = ax.set_title(base_title, fontsize=10)
    fig.tight_layout()
    fig.savefig(out_path, dpi=240)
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
        pil_frames: list[Image.Image] = []
        for step_num, frame_data in frames:
            im.set_data(np.ma.array(frame_data, mask=mask))
            title_obj.set_text(f"{base_title} [step {step_num}/{cfg.timesteps}]")
            fig.canvas.draw()
            rgba = np.asarray(fig.canvas.buffer_rgba())
            pil_frames.append(Image.fromarray(rgba[..., :3]).copy())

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

    return SupersonicResult(
        schlieren=schlieren,
        mach_field=mach_field,
        pressure=pressure,
        density=density,
        obstacle_mask=mask,
        nx=cfg.nx,
        ny=cfg.ny,
        timesteps=cfg.timesteps,
        mach_inlet=cfg.mach,
        view=cfg.view,
        output_image=out_path,
        output_gif=gif_path,
    )
