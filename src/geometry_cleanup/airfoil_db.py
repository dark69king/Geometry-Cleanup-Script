"""NACA 4/5-digit generator, UIUC coordinate fetcher, and AirfoilTools polar/application loader."""

from __future__ import annotations

import csv
import io
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

_UIUC_BASE = "https://m-selig.ae.illinois.edu/ads"
_AIRFOILTOOLS_BASE = "https://airfoiltools.com"

# Standard 5-digit NACA camber parameters: (xf_code) -> (r, k1)
_NACA5_CONSTANTS: dict[int, tuple[float, float]] = {
    10: (0.0580, 361.4),
    20: (0.1260, 51.64),
    30: (0.2025, 15.957),
    40: (0.2900, 6.643),
    50: (0.3910, 3.230),
}

# Curated catalog of popular NACA & UIUC airfoils with engineering applications
AIRFOIL_APPLICATIONS: dict[str, dict[str, Any]] = {
    "0012": {
        "name": "NACA 0012",
        "category": "Symmetric 4-Digit",
        "applications": (
            "Widely used in helicopter rotor blades (e.g., UH-1, early Apache tail rotors), "
            "horizontal/vertical stabilizers, wind-tunnel CFD validation benchmarks, "
            "and symmetric aerobatic wings."
        ),
        "characteristics": (
            "Zero camber (Cl=0 at alpha=0), gentle stall behavior around alpha=14-16 deg, "
            "low pitching moment (Cm~0), and well-documented NASA/AGARD wind-tunnel data."
        ),
    },
    "0009": {
        "name": "NACA 0009",
        "category": "Thin Symmetric 4-Digit",
        "applications": (
            "Empennage tailplanes, control surfaces, hydrofoils, and high-speed model fins "
            "requiring minimal profile drag."
        ),
        "characteristics": (
            "9% thickness-to-chord ratio; lower zero-lift drag than 0012 but sharper leading-edge "
            "stall at moderate Reynolds numbers."
        ),
    },
    "2412": {
        "name": "NACA 2412",
        "category": "Cambered 4-Digit",
        "applications": (
            "Iconic general aviation wing section used on the Cessna 152, Cessna 172 Skyhawk, "
            "Cessna 182, and many trainer/utility aircraft."
        ),
        "characteristics": (
            "2% max camber at 40% chord, 12% thickness. Produces positive lift at alpha=0 "
            "(Cl0~0.25), benign stall, and strong structural depth for wing spars."
        ),
    },
    "4412": {
        "name": "NACA 4412",
        "category": "High-Camber 4-Digit",
        "applications": (
            "High-lift general aviation wings, STOL aircraft, UAVs, and low-speed wind-turbine "
            "blade sections (e.g., Aeronca, Piper models)."
        ),
        "characteristics": (
            "4% max camber at 40% chord, 12% thickness. High Cl_max (~1.5-1.6) and strong "
            "lift-to-drag ratio at low-to-moderate speeds, with higher nose-down pitching moment."
        ),
    },
    "23012": {
        "name": "NACA 23012",
        "category": "Standard 5-Digit",
        "applications": (
            "Classic transport, twin-engine, and WWII/early-postwar aircraft wings (e.g., DC-3 "
            "root/tip family, Beechcraft Bonanza, Cessna 210, Bell helicopter rotors)."
        ),
        "characteristics": (
            "Forward-loaded camber (max camber at 15% chord) yields very low pitching moment "
            "and high Cl_max, though stall can be more abrupt than 4-digit sections."
        ),
    },
    "23015": {
        "name": "NACA 23015",
        "category": "Thick Standard 5-Digit",
        "applications": (
            "Inboard wing root sections of regional transports, propellers, and heavy-lift "
            "aircraft needing extra spar depth."
        ),
        "characteristics": (
            "15% thickness with forward-loaded camber; balances structural stiffness and low Cm."
        ),
    },
    "clarky": {
        "name": "Clark Y",
        "category": "Classic Flat-Bottom (UIUC)",
        "applications": (
            "Propeller blades, RC trainers, light aircraft, and general-purpose aerodynamic "
            "benchmarking (Spirit of St. Louis / early Lockheed designs)."
        ),
        "characteristics": (
            "Flat lower surface from ~30% chord to trailing edge simplifies fabrication and "
            "provides predictable lift and gentle stall."
        ),
    },
}


@dataclass
class AirfoilData:
    """Container for airfoil coordinates, polar benchmarks, and application metadata."""

    code: str
    name: str
    source: str
    coords: np.ndarray  # shape (N, 2), closed loop TE -> upper -> LE -> lower -> TE
    max_thickness_pct: float
    max_camber_pct: float
    applications: str
    characteristics: str
    polar_source: str = "Analytical Thin-Airfoil + Viscous Estimate"
    polar_rows: list[dict[str, float]] = field(default_factory=list)


def _cosine_x(n_points_per_side: int) -> np.ndarray:
    """Generate cosine-clustered x coordinates in [0, 1] for dense LE/TE resolution."""
    beta = np.linspace(0.0, np.pi, n_points_per_side)
    return 0.5 * (1.0 - np.cos(beta))


def _thickness_distribution(x: np.ndarray, t: float) -> np.ndarray:
    """Standard NACA closed-trailing-edge thickness half-profile."""
    return (
        5.0
        * t
        * (
            0.2969 * np.sqrt(np.maximum(x, 0.0))
            - 0.1260 * x
            - 0.3516 * (x**2)
            + 0.2843 * (x**3)
            - 0.1036 * (x**4)
        )
    )


def generate_naca_coords(code: str, n_points_per_side: int = 81) -> np.ndarray:
    """Generate ordered closed-loop (N, 2) coordinates for a NACA 4-digit or 5-digit airfoil."""
    digits = re.sub(r"[^0-9]", "", code)
    if len(digits) not in {4, 5}:
        raise ValueError(f"Expected 4- or 5-digit NACA code, got '{code}'.")

    x = _cosine_x(n_points_per_side)
    if len(digits) == 4:
        m = int(digits[0]) / 100.0
        p = int(digits[1]) / 10.0
        t = int(digits[2:]) / 100.0
        yt = _thickness_distribution(x, t)
        if m == 0.0 or p == 0.0:
            yc = np.zeros_like(x)
            dyc_dx = np.zeros_like(x)
        else:
            yc = np.where(
                x < p,
                (m / (p**2)) * (2.0 * p * x - x**2),
                (m / ((1.0 - p) ** 2)) * ((1.0 - 2.0 * p) + 2.0 * p * x - x**2),
            )
            dyc_dx = np.where(
                x < p,
                (2.0 * m / (p**2)) * (p - x),
                (2.0 * m / ((1.0 - p) ** 2)) * (p - x),
            )
    else:
        l_digit = int(digits[0])
        pq_code = int(digits[1:3])
        t = int(digits[3:]) / 100.0
        yt = _thickness_distribution(x, t)
        if pq_code not in _NACA5_CONSTANTS:
            raise ValueError(
                f"Unsupported 5-digit camber code '{digits[1:3]}' in '{code}'. "
                f"Supported: {sorted(_NACA5_CONSTANTS)}."
            )
        r, k1 = _NACA5_CONSTANTS[pq_code]
        scale = (l_digit * 0.15) / 0.30
        yc = np.where(
            x < r,
            (k1 / 6.0) * (x**3 - 3.0 * r * (x**2) + (r**2) * (3.0 - r) * x),
            (k1 * (r**3) / 6.0) * (1.0 - x),
        ) * scale
        dyc_dx = np.where(
            x < r,
            (k1 / 6.0) * (3.0 * (x**2) - 6.0 * r * x + (r**2) * (3.0 - r)),
            -(k1 * (r**3) / 6.0),
        ) * scale

    theta = np.arctan(dyc_dx)
    xu = x - yt * np.sin(theta)
    yu = yc + yt * np.cos(theta)
    xl = x + yt * np.sin(theta)
    yl = yc - yt * np.cos(theta)

    # Closed loop: TE (x=1) -> upper -> LE (x=0) -> lower -> TE (x=1)
    x_loop = np.concatenate([xu[::-1], xl[1:]])
    y_loop = np.concatenate([yu[::-1], yl[1:]])
    coords = np.column_stack([x_loop, y_loop]).astype(np.float64)
    coords[-1] = coords[0]
    return coords


def parse_dat_coordinates(text: str) -> np.ndarray:
    """Parse Selig or Lednicer .dat airfoil coordinates into a closed (N, 2) array."""
    pts: list[tuple[float, float]] = []
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        parts = line.split()
        if len(parts) >= 2:
            try:
                x_val = float(parts[0])
                y_val = float(parts[1])
            except ValueError:
                continue
            # Skip Lednicer header count lines like "65. 65."
            if x_val > 2.0 or y_val > 2.0:
                continue
            pts.append((x_val, y_val))

    if len(pts) < 10:
        raise ValueError("Airfoil .dat file contained fewer than 10 valid coordinate pairs.")

    arr = np.asarray(pts, dtype=np.float64)
    # Detect Lednicer format (starts near x=0 and jumps back to x=0 in the middle)
    if arr[0, 0] < 0.2:
        # Find where x drops back near 0 after reaching > 0.8
        le_restart = None
        for idx in range(2, len(arr) - 1):
            if arr[idx - 1, 0] > 0.8 and arr[idx, 0] < 0.2:
                le_restart = idx
                break
        if le_restart is not None:
            upper = arr[:le_restart]
            lower = arr[le_restart:]
            arr = np.vstack([upper[::-1], lower[1:]])

    if not np.allclose(arr[0], arr[-1], atol=1e-5):
        arr = np.vstack([arr, arr[0]])
    return arr


def _slug_candidates(query: str) -> list[str]:
    clean = query.strip().lower().replace(" ", "")
    candidates = [clean]
    if clean.startswith("naca"):
        digits = clean[4:]
        candidates.extend([f"naca{digits}", f"naca{digits}-il", f"n{digits}"])
    elif clean.isdigit():
        candidates.extend([f"naca{clean}", f"naca{clean}-il"])
    else:
        candidates.append(f"{clean}-il")
    return list(dict.fromkeys(candidates))


def fetch_uiuc_airfoil(
    query: str,
    cache_dir: Path | None = None,
    timeout: float = 6.0,
) -> tuple[np.ndarray, str] | None:
    """Try loading a .dat coordinate file from local cache or UIUC public database."""
    import requests

    cache = (cache_dir or Path("data/airfoils")).resolve()
    cache.mkdir(parents=True, exist_ok=True)

    for slug in _slug_candidates(query):
        base_slug = slug.removesuffix("-il")
        local_file = cache / f"{base_slug}.dat"
        if local_file.exists():
            return parse_dat_coordinates(local_file.read_text(encoding="utf-8", errors="ignore")), (
                f"UIUC Cache ({local_file.name})"
            )

        url = f"{_UIUC_BASE}/coord/{base_slug}.dat"
        try:
            resp = requests.get(url, timeout=timeout)
            if resp.status_code == 200 and len(resp.text) > 100:
                coords = parse_dat_coordinates(resp.text)
                local_file.write_text(resp.text, encoding="utf-8")
                return coords, f"UIUC Public Database ({base_slug}.dat)"
        except Exception:
            continue
    return None


def _estimate_subsonic_polar(coords: np.ndarray) -> list[dict[str, float]]:
    """Compute baseline analytical thin-airfoil + profile-drag polar for offline verification."""
    # Estimate zero-lift angle from mean camber near mid/aft chord
    le_idx = int(np.argmin(coords[:, 0]))
    upper = coords[: le_idx + 1][::-1]
    lower = coords[le_idx:]
    x_grid = np.linspace(0.05, 0.95, 25)
    yu = np.interp(x_grid, upper[:, 0], upper[:, 1])
    yl = np.interp(x_grid, lower[:, 0], lower[:, 1])
    camber = 0.5 * (yu + yl)
    alpha0_deg = -float(np.mean(camber)) * 110.0

    rows: list[dict[str, float]] = []
    for alpha_deg in range(-6, 17, 2):
        alpha_eff = np.deg2rad(alpha_deg - alpha0_deg)
        # Mild stall roll-off past ~13 deg
        cl_linear = 2.0 * np.pi * np.sin(alpha_eff)
        if abs(alpha_deg) > 13:
            stall_factor = max(0.55, 1.0 - 0.08 * (abs(alpha_deg) - 13))
            cl = cl_linear * stall_factor
        else:
            cl = cl_linear
        cd = 0.008 + 0.018 * (cl**2) + (0.04 if abs(alpha_deg) > 14 else 0.0)
        cm = -0.25 * float(np.max(np.abs(camber)))
        rows.append(
            {
                "alpha": float(alpha_deg),
                "cl": round(float(cl), 4),
                "cd": round(float(cd), 5),
                "cm": round(float(cm), 4),
            }
        )
    return rows


def fetch_airfoiltools_data(
    query: str,
    timeout: float = 6.0,
) -> tuple[str | None, list[dict[str, float]]]:
    """Fetch public description and XFoil polar CSV from AirfoilTools when online."""
    import requests
    from bs4 import BeautifulSoup

    for slug in _slug_candidates(query):
        il_slug = slug if slug.endswith("-il") else f"{slug}-il"
        url = f"{_AIRFOILTOOLS_BASE}/airfoil/details?airfoil={il_slug}"
        try:
            resp = requests.get(url, timeout=timeout)
            if resp.status_code != 200 or "Airfoil not found" in resp.text:
                continue
            soup = BeautifulSoup(resp.text, "html.parser")
            desc_parts = [p.get_text(" ", strip=True) for p in soup.select("p")[:3]]
            desc = " ".join(part for part in desc_parts if part and len(part) > 25) or None

            # Try downloading first available XFoil polar CSV
            polar_rows: list[dict[str, float]] = []
            for link in soup.find_all("a", href=True):
                href = str(link["href"])
                if "/polar/csv?polar=" in href:
                    csv_url = (
                        href if href.startswith("http") else f"{_AIRFOILTOOLS_BASE}{href}"
                    )
                    csv_resp = requests.get(csv_url, timeout=timeout)
                    if csv_resp.status_code == 200:
                        polar_rows = _parse_airfoiltools_polar_csv(csv_resp.text)
                        if polar_rows:
                            break
            return desc, polar_rows
        except Exception:
            continue
    return None, []


def _parse_airfoiltools_polar_csv(csv_text: str) -> list[dict[str, float]]:
    """Parse AirfoilTools polar CSV into list of {alpha, cl, cd, cm} dicts."""
    lines = csv_text.splitlines()
    header_idx = None
    for idx, line in enumerate(lines):
        if line.lower().startswith("alpha,cl,cd"):
            header_idx = idx
            break
    if header_idx is None:
        return []

    reader = csv.DictReader(io.StringIO("\n".join(lines[header_idx:])))
    rows: list[dict[str, float]] = []
    for row in reader:
        try:
            rows.append(
                {
                    "alpha": float(row["Alpha"]),
                    "cl": float(row["Cl"]),
                    "cd": float(row["Cd"]),
                    "cm": float(row.get("Cm", 0.0) or 0.0),
                }
            )
        except (KeyError, TypeError, ValueError):
            continue
    return rows


def load_airfoil(
    query: str,
    cache_dir: Path | None = None,
    fetch_web: bool = True,
) -> AirfoilData:
    """Load airfoil coordinates, public polar data, and application report."""
    raw_clean = query.strip()
    digits = re.sub(r"[^0-9]", "", raw_clean)
    is_naca_query = len(digits) in {4, 5} and raw_clean.lower().startswith(("naca", *digits))
    key = digits if is_naca_query else raw_clean.lower()

    coords: np.ndarray | None = None
    source = ""

    if len(digits) in {4, 5} and raw_clean.lower().replace(" ", "").startswith(("naca", digits)):
        coords = generate_naca_coords(digits)
        source = f"Analytical NACA {digits}"
        display_name = f"NACA {digits}"
    else:
        display_name = raw_clean.upper()

    if fetch_web:
        uiuc = fetch_uiuc_airfoil(raw_clean, cache_dir=cache_dir)
        if uiuc is not None:
            uiuc_coords, uiuc_src = uiuc
            if coords is None:
                coords = uiuc_coords
            source = f"{source} + {uiuc_src}" if source else uiuc_src

    if coords is None:
        raise ValueError(
            f"Could not generate or fetch airfoil '{query}'. "
            "Enter a 4/5-digit NACA code (e.g. 2412, 0012, 23012) or UIUC slug (e.g. clarky)."
        )

    # Compute geometric thickness & camber percentages
    le_idx = int(np.argmin(coords[:, 0]))
    upper = coords[: le_idx + 1][::-1]
    lower = coords[le_idx:]
    x_g = np.linspace(0.01, 0.99, 80)
    yu = np.interp(x_g, upper[:, 0], upper[:, 1])
    yl = np.interp(x_g, lower[:, 0], lower[:, 1])
    max_thick = float(np.max(yu - yl) * 100.0)
    max_camber = float(np.max(np.abs(0.5 * (yu + yl))) * 100.0)

    info = AIRFOIL_APPLICATIONS.get(key, {})
    apps = info.get(
        "applications",
        f"General aerodynamic lifting/control surface profile ({display_name}) suitable for "
        "subsonic/transonic CFD benchmarking and wind-tunnel validation.",
    )
    chars = info.get(
        "characteristics",
        f"Max thickness {max_thick:.1f}% chord, max camber {max_camber:.1f}% chord.",
    )

    polar_rows: list[dict[str, float]] = []
    polar_source = "Analytical Thin-Airfoil + Viscous Estimate"
    if fetch_web:
        web_desc, web_polar = fetch_airfoiltools_data(raw_clean)
        if web_desc and key not in AIRFOIL_APPLICATIONS:
            apps = web_desc
        if web_polar:
            polar_rows = web_polar
            polar_source = "AirfoilTools Public XFoil Polar"

    if not polar_rows:
        polar_rows = _estimate_subsonic_polar(coords)

    return AirfoilData(
        code=key,
        name=info.get("name", display_name),
        source=source,
        coords=coords,
        max_thickness_pct=round(max_thick, 2),
        max_camber_pct=round(max_camber, 2),
        applications=apps,
        characteristics=chars,
        polar_source=polar_source,
        polar_rows=polar_rows,
    )
