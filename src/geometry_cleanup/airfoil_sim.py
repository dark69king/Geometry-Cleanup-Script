"""2D Airfoil flow simulation (Subsonic LBM & Supersonic Euler) with live Cl/Cd & residuals."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from geometry_cleanup.airfoil_db import AirfoilData
from geometry_cleanup.lbm_preview import (
    _BOUNCE_IDX,
    _CXS,
    _CYS,
    _IDXS,
    _equilibrium,
)
from geometry_cleanup.supersonic_preview import (
    _cons_to_prim,
    _minmod,
    _prim_to_cons,
    _rusanov_flux_x,
    _rusanov_flux_y,
)


@dataclass(frozen=True)
class AirfoilSimConfig:
    """Configuration for 2D NACA/UIUC airfoil simulation."""

    regime: str = "subsonic"  # "subsonic" or "supersonic"
    nx: int = 720
    ny: int = 280
    chord_cells: int = 260
    aoa_deg: float = 4.0
    mach: float = 2.0
    reynolds: float = 1_000_000.0
    timesteps: int = 1000
    monitor_interval: int = 25
    tau: float = 0.55
    inlet_velocity: float = 0.08
    gamma: float = 1.4
    cfl: float = 0.45
    save_gif: bool = True
    gif_frame_interval: int = 25
    gif_fps: int = 12


@dataclass
class AirfoilSimResult:
    """Outputs of a 2D airfoil simulation including convergence history and benchmarks."""

    regime: str
    aoa_deg: float
    mach: float
    steps: list[int] = field(default_factory=list)
    cl_history: list[float] = field(default_factory=list)
    cd_history: list[float] = field(default_factory=list)
    residual_history: list[float] = field(default_factory=list)
    cl_final: float = 0.0
    cd_final: float = 0.0
    cl_ref: float | None = None
    cd_ref: float | None = None
    ref_label: str = ""
    field_2d: np.ndarray | None = None
    pressure_2d: np.ndarray | None = None
    obstacle_mask: np.ndarray | None = None
    chord_cells: int = 260
    frames_2d: list[tuple[int, np.ndarray]] = field(default_factory=list)
    output_image: Path | None = None
    output_gif: Path | None = None


def _airfoil_pixel_polygon(
    coords: np.ndarray,
    nx: int,
    ny: int,
    aoa_deg: float,
    chord_cells: int,
) -> np.ndarray:
    """Return closed (N, 2) airfoil polygon in pixel coordinates (x, y)."""
    pts = np.asarray(coords, dtype=np.float64).copy()
    theta = np.deg2rad(-aoa_deg)
    c, s = np.cos(theta), np.sin(theta)
    dx = pts[:, 0] - 0.25
    dy = pts[:, 1]
    rx = 0.25 + c * dx - s * dy
    ry = s * dx + c * dy

    x_origin = nx * 0.24
    y_origin = ny * 0.50
    return np.column_stack([x_origin + rx * chord_cells, y_origin + ry * chord_cells])


def airfoil_to_mask(
    coords: np.ndarray,
    nx: int = 720,
    ny: int = 280,
    aoa_deg: float = 4.0,
    chord_cells: int = 260,
) -> np.ndarray:
    """Rasterize closed (N, 2) airfoil coordinates onto a (ny, nx) boolean mask."""
    from matplotlib.path import Path as MplPath

    poly_px = _airfoil_pixel_polygon(coords, nx=nx, ny=ny, aoa_deg=aoa_deg, chord_cells=chord_cells)
    gx, gy = np.meshgrid(np.arange(nx, dtype=np.float64), np.arange(ny, dtype=np.float64))
    grid_pts = np.column_stack([gx.ravel(), gy.ravel()])
    return MplPath(poly_px).contains_points(grid_pts).reshape((ny, nx))


def _integrate_contour_forces(
    pressure: np.ndarray,
    poly_px: np.ndarray,
) -> tuple[float, float]:
    """Integrate pressure along the smooth closed airfoil contour (CCW/CW agnostic)."""
    from scipy.ndimage import map_coordinates

    # Midpoints and segment vectors along closed polygon
    p0 = poly_px[:-1]
    p1 = poly_px[1:]
    seg = p1 - p0
    mid = 0.5 * (p0 + p1)

    # Signed area determines orientation so outward normal points into the fluid
    signed_area = 0.5 * float(np.sum(p0[:, 0] * p1[:, 1] - p1[:, 0] * p0[:, 1]))
    # For CCW (area > 0), outward normal is (+dy, -dx); for CW (area < 0), (-dy, +dx)
    sign = 1.0 if signed_area >= 0.0 else -1.0
    nx_vec = sign * seg[:, 1]
    ny_vec = -sign * seg[:, 0]
    seg_len = np.hypot(nx_vec, ny_vec)
    valid = seg_len > 1e-9
    ux_n = np.zeros_like(nx_vec)
    uy_n = np.zeros_like(ny_vec)
    ux_n[valid] = nx_vec[valid] / seg_len[valid]
    uy_n[valid] = ny_vec[valid] / seg_len[valid]

    # Sample fluid pressure 1.35 cells outward from the smooth contour
    sample_x = mid[:, 0] + 1.35 * ux_n
    sample_y = mid[:, 1] + 1.35 * uy_n
    p_vals = map_coordinates(pressure, [sample_y, sample_x], order=1, mode="nearest")

    # Force on body = - integral (p * n_outward ds)
    fx = -float(np.sum(p_vals * nx_vec))
    fy = -float(np.sum(p_vals * ny_vec))
    return fx, fy


def compute_reference_coefficients(
    airfoil: AirfoilData,
    regime: str,
    aoa_deg: float,
    mach: float,
) -> tuple[float | None, float | None, str]:
    """Return reference (Cl, Cd, label) from public polar (subsonic) or Ackeret (supersonic)."""
    if regime == "supersonic":
        if mach <= 1.05:
            return None, None, "Transonic (Ackeret theory requires M > 1.05)"
        beta = float(np.sqrt(mach**2 - 1.0))
        alpha_rad = np.deg2rad(aoa_deg)
        cl_ref = 4.0 * alpha_rad / beta

        # Thickness wave drag integral from upper/lower slope
        coords = airfoil.coords
        le_idx = int(np.argmin(coords[:, 0]))
        upper = coords[: le_idx + 1][::-1]
        lower = coords[le_idx:]
        xg = np.linspace(0.02, 0.98, 60)
        yu = np.interp(xg, upper[:, 0], upper[:, 1])
        yl = np.interp(xg, lower[:, 0], lower[:, 1])
        half_t = 0.5 * (yu - yl)
        dt_dx = np.gradient(half_t, xg)
        cd_wave = (4.0 * (alpha_rad**2) + 2.0 * float(np.mean(dt_dx**2))) / beta
        return round(cl_ref, 4), round(cd_wave, 5), f"Ackeret Supersonic Theory (M={mach:.2f})"

    rows = airfoil.polar_rows
    if not rows:
        return None, None, "No reference polar available"
    alphas = np.array([r["alpha"] for r in rows], dtype=np.float64)
    cls = np.array([r["cl"] for r in rows], dtype=np.float64)
    cds = np.array([r["cd"] for r in rows], dtype=np.float64)
    order = np.argsort(alphas)
    cl_interp = float(np.interp(aoa_deg, alphas[order], cls[order]))
    cd_interp = float(np.interp(aoa_deg, alphas[order], cds[order]))
    return round(cl_interp, 4), round(cd_interp, 5), airfoil.polar_source


def run_airfoil_simulation(
    airfoil: AirfoilData,
    config: AirfoilSimConfig | None = None,
    on_progress: Callable[[int, float, float, float], None] | None = None,
) -> AirfoilSimResult:
    """Run 2D airfoil simulation and record converging Cl, Cd, and residual histories."""
    cfg = config or AirfoilSimConfig()
    poly_px = _airfoil_pixel_polygon(
        airfoil.coords,
        nx=cfg.nx,
        ny=cfg.ny,
        aoa_deg=cfg.aoa_deg,
        chord_cells=cfg.chord_cells,
    )
    mask = airfoil_to_mask(
        airfoil.coords,
        nx=cfg.nx,
        ny=cfg.ny,
        aoa_deg=cfg.aoa_deg,
        chord_cells=cfg.chord_cells,
    )
    if not np.any(mask):
        raise ValueError("Airfoil rasterization produced an empty obstacle mask.")

    cl_ref, cd_ref, ref_label = compute_reference_coefficients(
        airfoil, cfg.regime, cfg.aoa_deg, cfg.mach
    )
    res = AirfoilSimResult(
        regime=cfg.regime,
        aoa_deg=cfg.aoa_deg,
        mach=cfg.mach,
        cl_ref=cl_ref,
        cd_ref=cd_ref,
        ref_label=ref_label,
        obstacle_mask=mask,
        chord_cells=cfg.chord_cells,
    )

    if cfg.regime == "supersonic":
        _run_airfoil_supersonic(mask, poly_px, cfg, res, on_progress)
    else:
        _run_airfoil_subsonic(mask, poly_px, cfg, res, on_progress)

    return res


def _run_airfoil_subsonic(
    mask: np.ndarray,
    poly_px: np.ndarray,
    cfg: AirfoilSimConfig,
    res: AirfoilSimResult,
    on_progress: Callable[[int, float, float, float], None] | None,
) -> None:
    ny, nx = mask.shape
    rho0 = 100.0
    u0 = cfg.inlet_velocity
    q_inf = 0.5 * rho0 * (u0**2) * cfg.chord_cells
    # Add empirical turbulent/laminar skin-friction Cd offset based on Re
    cd_skin = 0.074 / (max(cfg.reynolds, 1e4) ** 0.2)

    ux_init = np.full((ny, nx), u0, dtype=np.float64)
    uy_init = np.zeros((ny, nx), dtype=np.float64)
    f = _equilibrium(rho0, ux_init, uy_init)
    inlet_feq = _equilibrium(rho0, np.full(ny, u0), np.zeros(ny))

    prev_ux = ux_init.copy()
    rho = np.full((ny, nx), rho0, dtype=np.float64)
    ux = ux_init.copy()
    uy = uy_init.copy()

    interval = max(1, cfg.monitor_interval)
    gif_interval = max(1, cfg.gif_frame_interval) if cfg.save_gif else 0
    omega = 1.0 / cfg.tau
    for step in range(1, cfg.timesteps + 1):
        for i, cx, cy in zip(_IDXS, _CXS, _CYS, strict=True):
            if cx != 0:
                f[:, :, i] = np.roll(f[:, :, i], int(cx), axis=1)
            if cy != 0:
                f[:, :, i] = np.roll(f[:, :, i], int(cy), axis=0)

        f[:, 0, :] = inlet_feq
        f[:, -1, :] = f[:, -2, :]
        bndry_f = f[mask, :][:, _BOUNCE_IDX]

        rho = np.maximum(np.sum(f, axis=2), 1e-6)
        ux = (f @ _CXS) / rho
        uy = (f @ _CYS) / rho

        speed_sq = ux**2 + uy**2
        max_u = 0.25
        excess = speed_sq > (max_u**2)
        if np.any(excess):
            scale = max_u / np.sqrt(speed_sq[excess])
            ux[excess] *= scale
            uy[excess] *= scale

        feq = _equilibrium(rho, ux, uy)
        f += -omega * (f - feq)
        f[mask, :] = bndry_f

        if step == 1 or step % interval == 0 or step == cfg.timesteps:
            p_field = (rho - rho0) / 3.0
            fx, fy = _integrate_contour_forces(p_field, poly_px)
            cl = fy / max(q_inf, 1e-9)
            cd = max(0.0, fx / max(q_inf, 1e-9)) + cd_skin
            diff = float(np.linalg.norm(ux[~mask] - prev_ux[~mask]))
            norm = float(np.linalg.norm(ux[~mask])) + 1e-12
            residual = max(diff / norm, 1e-8)
            prev_ux = ux.copy()

            res.steps.append(step)
            res.cl_history.append(cl)
            res.cd_history.append(cd)
            res.residual_history.append(residual)
            if on_progress is not None:
                on_progress(step, cl, cd, residual)

        if gif_interval > 0 and (step == 1 or step % gif_interval == 0 or step == cfg.timesteps):
            ux_s = ux.copy()
            uy_s = uy.copy()
            ux_s[mask] = 0.0
            uy_s[mask] = 0.0
            vort_s = (np.roll(ux_s, -1, axis=0) - np.roll(ux_s, 1, axis=0)) - (
                np.roll(uy_s, -1, axis=1) - np.roll(uy_s, 1, axis=1)
            )
            vort_s[mask] = np.nan
            res.frames_2d.append((step, vort_s))

    ux[mask] = 0.0
    uy[mask] = 0.0
    vort = (np.roll(ux, -1, axis=0) - np.roll(ux, 1, axis=0)) - (
        np.roll(uy, -1, axis=1) - np.roll(uy, 1, axis=1)
    )
    vort[mask] = np.nan
    dp = (rho - rho0) / 3.0
    dp[mask] = np.nan

    res.field_2d = vort
    res.pressure_2d = dp
    res.cl_final = res.cl_history[-1]
    res.cd_final = res.cd_history[-1]


def _build_ghost_reflection_data(
    mask: np.ndarray,
    poly_px: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Precompute smooth outward normals and fluid image coordinates for ghost-cell slip BCs."""
    from scipy.ndimage import distance_transform_edt, gaussian_filter

    if poly_px is not None and len(poly_px) >= 4:
        # Compute exact sub-pixel distance to the analytical airfoil segments
        ny, nx = mask.shape
        gx_grid, gy_grid = np.meshgrid(
            np.arange(nx, dtype=np.float64), np.arange(ny, dtype=np.float64)
        )
        px = gx_grid[..., None]  # (ny, nx, 1)
        py = gy_grid[..., None]
        p0 = poly_px[:-1]  # (M, 2)
        p1 = poly_px[1:]
        vx = p1[:, 0] - p0[:, 0]
        vy = p1[:, 1] - p0[:, 1]
        len_sq = np.maximum(vx**2 + vy**2, 1e-12)
        t = np.clip(((px - p0[:, 0]) * vx + (py - p0[:, 1]) * vy) / len_sq, 0.0, 1.0)
        proj_x = p0[:, 0] + t * vx
        proj_y = p0[:, 1] + t * vy
        dist_sq = (px - proj_x) ** 2 + (py - proj_y) ** 2
        min_idx = np.argmin(dist_sq, axis=2)
        iy, ix = np.ogrid[:ny, :nx]
        dx_min = gx_grid - proj_x[iy, ix, min_idx]
        dy_min = gy_grid - proj_y[iy, ix, min_idx]
        dist_exact = np.sqrt(dx_min**2 + dy_min**2)
        signed_dist = np.where(mask, -dist_exact, dist_exact)
        smooth_phi = gaussian_filter(signed_dist, sigma=0.8)
    else:
        dist_out = distance_transform_edt(~mask)
        dist_in = distance_transform_edt(mask)
        signed_dist = dist_out - dist_in
        smooth_phi = gaussian_filter(signed_dist, sigma=1.2)

    gy, gx = np.gradient(smooth_phi)
    norm = np.maximum(np.hypot(gx, gy), 1e-9)
    nx_field = gx / norm
    ny_field = gy / norm

    ghost_band = mask & (signed_dist >= -2.6)
    g_y, g_x = np.where(ghost_band)
    d_vals = np.maximum(-signed_dist[g_y, g_x], 0.0) + 0.65
    n_x = nx_field[g_y, g_x]
    n_y = ny_field[g_y, g_x]
    img_x = np.clip(g_x + 1.6 * d_vals * n_x, 0.0, mask.shape[1] - 1.0)
    img_y = np.clip(g_y + 1.6 * d_vals * n_y, 0.0, mask.shape[0] - 1.0)
    return g_y, g_x, img_y, img_x, n_x, n_y


def _compute_smooth_schlieren(rho: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Compute Schlieren |grad(rho)| without stairstep artifacts by extrapolating fluid density."""
    from scipy.ndimage import distance_transform_edt

    if np.any(mask) and np.any(~mask):
        _, indices = distance_transform_edt(mask, return_indices=True)
        rho_extrap = rho[indices[0], indices[1]]
    else:
        rho_extrap = rho.copy()

    drho_dy, drho_dx = np.gradient(rho_extrap)
    grad_mag = np.sqrt(drho_dx**2 + drho_dy**2)
    grad_mag[mask] = np.nan
    return grad_mag


def _apply_smooth_ghost_bc(
    u: np.ndarray,
    mask: np.ndarray,
    ghost_data: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray],
    gamma: float,
    rho_inf: float,
    p_inf: float,
) -> None:
    """Enforce smooth slip-wall reflection on immersed ghost cells along continuous normals."""
    from scipy.ndimage import map_coordinates

    g_y, g_x, img_y, img_x, n_x, n_y = ghost_data
    # Deep interior solid cells stay at ambient rest
    u[mask, 0] = rho_inf
    u[mask, 1] = 0.0
    u[mask, 2] = 0.0
    u[mask, 3] = p_inf / (gamma - 1.0)

    if g_y.size == 0:
        return

    rho, vx, vy, p = _cons_to_prim(u, gamma)
    coords = [img_y, img_x]
    rho_i = np.maximum(map_coordinates(rho, coords, order=1, mode="nearest"), 1e-6)
    vx_i = map_coordinates(vx, coords, order=1, mode="nearest")
    vy_i = map_coordinates(vy, coords, order=1, mode="nearest")
    p_i = np.maximum(map_coordinates(p, coords, order=1, mode="nearest"), 1e-6)

    # Reflect normal velocity component; preserve tangential slip velocity
    vn = vx_i * n_x + vy_i * n_y
    vx_g = vx_i - 2.0 * vn * n_x
    vy_g = vy_i - 2.0 * vn * n_y

    u[g_y, g_x, 0] = rho_i
    u[g_y, g_x, 1] = rho_i * vx_g
    u[g_y, g_x, 2] = rho_i * vy_g
    u[g_y, g_x, 3] = p_i / (gamma - 1.0) + 0.5 * rho_i * (vx_g**2 + vy_g**2)


def _run_airfoil_supersonic(
    mask: np.ndarray,
    poly_px: np.ndarray,
    cfg: AirfoilSimConfig,
    res: AirfoilSimResult,
    on_progress: Callable[[int, float, float, float], None] | None,
) -> None:
    ny, nx = mask.shape
    gamma = cfg.gamma
    rho_inf = 1.0
    p_inf = 1.0 / gamma
    vx_inf = float(cfg.mach)
    q_inf = 0.5 * gamma * p_inf * (vx_inf**2) * cfg.chord_cells

    u_inf = _prim_to_cons(
        np.array(rho_inf), np.array(vx_inf), np.array(0.0), np.array(p_inf), gamma
    )
    u = np.empty((ny, nx, 4), dtype=np.float64)
    u[:, :, :] = u_inf
    ghost_data = _build_ghost_reflection_data(mask, poly_px=poly_px)
    _apply_smooth_ghost_bc(u, mask, ghost_data, gamma, rho_inf, p_inf)

    prev_rho = np.full((ny, nx), rho_inf, dtype=np.float64)
    interval = max(1, cfg.monitor_interval)
    gif_interval = max(1, cfg.gif_frame_interval) if cfg.save_gif else 0

    for step in range(1, cfg.timesteps + 1):
        rho, vx, vy, p = _cons_to_prim(u, gamma)
        c = np.sqrt(gamma * p / rho)
        dt = cfg.cfl / max(float(np.max(np.abs(vx) + c)) + float(np.max(np.abs(vy) + c)), 1e-6)

        du_x = np.diff(u, axis=1)
        slope_x = np.zeros_like(u)
        slope_x[:, 1:-1, :] = _minmod(du_x[:, :-1, :], du_x[:, 1:, :])
        ul_x = u[:, :-1, :] + 0.5 * slope_x[:, :-1, :]
        ur_x = u[:, 1:, :] - 0.5 * slope_x[:, 1:, :]
        fx = _rusanov_flux_x(ul_x, ur_x, gamma)

        du_y = np.diff(u, axis=0)
        slope_y = np.zeros_like(u)
        slope_y[1:-1, :, :] = _minmod(du_y[:-1, :, :], du_y[1:, :, :])
        ub_y = u[:-1, :, :] + 0.5 * slope_y[:-1, :, :]
        ut_y = u[1:, :, :] - 0.5 * slope_y[1:, :, :]
        fy = _rusanov_flux_y(ub_y, ut_y, gamma)

        u[1:-1, 1:-1, :] -= dt * (
            (fx[1:-1, 1:, :] - fx[1:-1, :-1, :]) + (fy[1:, 1:-1, :] - fy[:-1, 1:-1, :])
        )
        u[:, 0, :] = u_inf
        u[:, -1, :] = u[:, -2, :]
        u[0, :, :] = u[1, :, :]
        u[-1, :, :] = u[-2, :, :]
        _apply_smooth_ghost_bc(u, mask, ghost_data, gamma, rho_inf, p_inf)

        need_monitor = step == 1 or step % interval == 0 or step == cfg.timesteps
        need_gif = gif_interval > 0 and (
            step == 1 or step % gif_interval == 0 or step == cfg.timesteps
        )
        if need_monitor or need_gif:
            rho_s, _, _, p_s = _cons_to_prim(u, gamma)
            if need_monitor:
                fx_force, fy_force = _integrate_contour_forces(p_s - p_inf, poly_px)
                cl = fy_force / max(q_inf, 1e-9)
                cd = max(0.0, fx_force / max(q_inf, 1e-9))
                diff = float(np.linalg.norm(rho_s[~mask] - prev_rho[~mask]))
                norm = float(np.linalg.norm(rho_s[~mask])) + 1e-12
                residual = max(diff / norm, 1e-8)
                prev_rho = rho_s.copy()

                res.steps.append(step)
                res.cl_history.append(cl)
                res.cd_history.append(cd)
                res.residual_history.append(residual)
                if on_progress is not None:
                    on_progress(step, cl, cd, residual)

            if need_gif:
                res.frames_2d.append((step, _compute_smooth_schlieren(rho_s, mask)))

    rho, _, _, p = _cons_to_prim(u, gamma)
    schlieren = _compute_smooth_schlieren(rho, mask)
    p[mask] = np.nan
    res.field_2d = schlieren
    res.pressure_2d = p
    res.cl_final = res.cl_history[-1]
    res.cd_final = res.cd_history[-1]


def save_airfoil_flow_image(
    airfoil: AirfoilData,
    result: AirfoilSimResult,
    output_image: str | Path,
    output_gif: str | Path | None = None,
    gif_fps: int = 12,
) -> Path:
    """Save the converged airfoil flow/shock PNG and timelapse GIF to disk."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from PIL import Image

    assert result.field_2d is not None and result.obstacle_mask is not None
    mask = result.obstacle_mask
    out_path = Path(output_image)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(8.5, 3.6), dpi=180)
    data = result.field_2d
    valid = data[~mask]
    if result.regime == "supersonic":
        vmax = max(float(np.nanpercentile(valid, 99.0)) if valid.size else 0.1, 1e-4)
        im = ax.imshow(
            np.ma.array(data, mask=mask),
            cmap="gray_r",
            vmin=0.0,
            vmax=vmax,
            origin="lower",
            interpolation="bilinear",
        )
        subtitle = f"Mach {result.mach:.2f} Numerical Schlieren"
    else:
        v_lim = max(float(np.nanpercentile(np.abs(valid), 98.5)) if valid.size else 0.02, 1e-4)
        im = ax.imshow(
            np.ma.array(data, mask=mask),
            cmap="bwr",
            vmin=-v_lim,
            vmax=v_lim,
            origin="lower",
            interpolation="bilinear",
        )
        subtitle = "Subsonic LBM Vorticity & Wake"

    poly_px = _airfoil_pixel_polygon(
        airfoil.coords,
        nx=mask.shape[1],
        ny=mask.shape[0],
        aoa_deg=result.aoa_deg,
        chord_cells=result.chord_cells,
    )
    ax.fill(
        poly_px[:, 0],
        poly_px[:, 1],
        facecolor="#1e3a5f",
        edgecolor="#0f172a",
        linewidth=1.2,
        zorder=5,
    )

    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    base_title = (
        f"{airfoil.name} | α={result.aoa_deg:.1f}° | {subtitle} | "
        f"Cl={result.cl_final:.3f}, Cd={result.cd_final:.4f}"
    )
    title_obj = ax.set_title(base_title, fontsize=9.5)
    fig.tight_layout()
    fig.savefig(out_path, dpi=220)
    result.output_image = out_path

    if result.frames_2d:
        gif_path = (
            Path(output_gif)
            if output_gif is not None
            else out_path.with_name(f"{out_path.stem}_timelapse.gif")
        )
        gif_path.parent.mkdir(parents=True, exist_ok=True)
        pil_frames: list[Image.Image] = []
        total_steps = result.steps[-1] if result.steps else result.frames_2d[-1][0]
        for step_num, frame_arr in result.frames_2d:
            im.set_data(np.ma.array(frame_arr, mask=mask))
            title_obj.set_text(f"{base_title} [step {step_num}/{total_steps}]")
            fig.canvas.draw()
            rgba = np.asarray(fig.canvas.buffer_rgba())
            pil_frames.append(Image.fromarray(rgba[..., :3]).copy())

        master_palette = pil_frames[-1].quantize(colors=256, method=Image.Quantize.MEDIANCUT)
        quantized = [
            fr.quantize(palette=master_palette, dither=Image.Dither.NONE) for fr in pil_frames
        ]
        quantized[0].save(
            gif_path,
            save_all=True,
            append_images=quantized[1:],
            duration=max(20, int(1000 / max(1, gif_fps))),
            loop=0,
        )
        result.output_gif = gif_path

    plt.close(fig)
    return out_path
