"""Cached, sanitized NASA / JPL Small-Body Database (SBDB) proxy."""

from __future__ import annotations

import math
import re
import time
from typing import Any

import requests
from pydantic import BaseModel

JPL_SBDB_URL = "https://ssd-api.jpl.nasa.gov/sbdb.api"
M_EARTH_KG = 5.9722e24
G_KM3_S2 = 6.67430e-20  # Gravitational constant in km^3 / (kg * s^2)
SBDB_CACHE_TTL_SEC = 3600
_SBDB_CACHE: dict[str, tuple[float, "SbdbBodyRecord"]] = {}

SAFE_QUERY_RE = re.compile(r"^[A-Za-z0-9\s\-\._/()]{1,64}$")


class SbdbBodyRecord(BaseModel):
    spkid: str | None = None
    full_name: str
    short_name: str
    kind: str
    diameter_km: float | None = None
    density_g_cm3: float | None = None
    mass_earth: float
    albedo: float | None = None
    orbit_class: str | None = None
    source: str = "NASA/JPL SBDB"


class SbdbSearchResponse(BaseModel):
    source: str
    cached: bool
    count: int
    bodies: list[SbdbBodyRecord]


# Featured Solar System bodies (masses in M_earth) for instant browsing & offline fallback
FEATURED_SOLAR_BODIES: list[SbdbBodyRecord] = [
    SbdbBodyRecord(
        spkid="2000001",
        full_name="1 Ceres (A801 AA)",
        short_name="Ceres",
        kind="Dwarf Planet",
        diameter_km=939.4,
        density_g_cm3=2.162,
        mass_earth=0.000157,
        albedo=0.09,
        orbit_class="Main-belt Asteroid",
        source="Curated JPL Physical Parameters",
    ),
    SbdbBodyRecord(
        spkid="2000004",
        full_name="4 Vesta (A807 FA)",
        short_name="Vesta",
        kind="Protoplanet / Asteroid",
        diameter_km=525.4,
        density_g_cm3=3.456,
        mass_earth=0.000043,
        albedo=0.423,
        orbit_class="Main-belt Asteroid",
        source="Curated JPL Physical Parameters",
    ),
    SbdbBodyRecord(
        spkid="2000002",
        full_name="2 Pallas (A802 FA)",
        short_name="Pallas",
        kind="Asteroid",
        diameter_km=513.0,
        density_g_cm3=2.92,
        mass_earth=0.000034,
        albedo=0.155,
        orbit_class="Main-belt Asteroid",
        source="Curated JPL Physical Parameters",
    ),
    SbdbBodyRecord(
        spkid="2000016",
        full_name="16 Psyche (A852 FA)",
        short_name="Psyche",
        kind="Metallic Core Asteroid",
        diameter_km=222.0,
        density_g_cm3=3.89,
        mass_earth=0.000004,
        albedo=0.12,
        orbit_class="Main-belt Asteroid",
        source="Curated JPL Physical Parameters",
    ),
    SbdbBodyRecord(
        spkid="2099942",
        full_name="99942 Apophis (2004 MN4)",
        short_name="Apophis",
        kind="Near-Earth Asteroid",
        diameter_km=0.34,
        density_g_cm3=3.2,
        mass_earth=0.00000000001,
        albedo=0.30,
        orbit_class="Aten NEA",
        source="Curated JPL Physical Parameters",
    ),
]


def _extract_phys_param(phys_par: list[dict[str, Any]], names: tuple[str, ...]) -> float | None:
    for item in phys_par:
        if item.get("name") in names:
            try:
                val = float(item.get("value"))
                if math.isfinite(val):
                    return val
            except (TypeError, ValueError):
                continue
    return None


def _estimate_mass_earth(
    gm_km3_s2: float | None,
    diameter_km: float | None,
    density_g_cm3: float | None,
) -> float:
    if gm_km3_s2 is not None and gm_km3_s2 > 0:
        mass_kg = gm_km3_s2 / G_KM3_S2
        return max(1e-12, mass_kg / M_EARTH_KG)
    if diameter_km is not None and diameter_km > 0:
        radius_m = (diameter_km * 1000.0) / 2.0
        vol_m3 = (4.0 / 3.0) * math.pi * (radius_m ** 3)
        rho_kg_m3 = (density_g_cm3 if (density_g_cm3 and density_g_cm3 > 0) else 2.5) * 1000.0
        mass_kg = vol_m3 * rho_kg_m3
        return max(1e-12, mass_kg / M_EARTH_KG)
    return 0.00001


def _fetch_single_sbdb(query: str) -> tuple[SbdbBodyRecord | None, bool]:
    clean = query.strip()
    if not clean or not SAFE_QUERY_RE.match(clean):
        return None, False

    key = clean.lower()
    now = time.time()
    cached = _SBDB_CACHE.get(key)
    if cached and (now - cached[0]) < SBDB_CACHE_TTL_SEC:
        return cached[1], True

    try:
        resp = requests.get(
            JPL_SBDB_URL,
            params={"sstr": clean, "phys-par": "1"},
            timeout=8,
        )
        if resp.status_code != 200:
            return None, False
        data = resp.json()
        obj = data.get("object")
        if not isinstance(obj, dict) or not obj.get("fullname"):
            return None, False

        phys_par = data.get("phys_par") or []
        diameter = _extract_phys_param(phys_par, ("diameter",))
        density = _extract_phys_param(phys_par, ("density",))
        gm = _extract_phys_param(phys_par, ("GM",))
        albedo = _extract_phys_param(phys_par, ("albedo",))
        mass_earth = _estimate_mass_earth(gm, diameter, density)

        fullname = str(obj.get("fullname")).strip()
        short_name = str(obj.get("shortname") or fullname).strip()
        orbit_class = None
        if isinstance(obj.get("orbit_class"), dict):
            orbit_class = obj["orbit_class"].get("name")
        kind = "Dwarf Planet" if obj.get("kind") == "an" and "ceres" in fullname.lower() else (
            "Comet" if str(obj.get("kind", "")).startswith("c") else "Solar System Small Body"
        )

        record = SbdbBodyRecord(
            spkid=str(obj.get("spkid")) if obj.get("spkid") else None,
            full_name=fullname,
            short_name=short_name,
            kind=kind,
            diameter_km=round(diameter, 3) if diameter is not None else None,
            density_g_cm3=round(density, 3) if density is not None else None,
            mass_earth=float(f"{mass_earth:.8g}"),
            albedo=round(albedo, 3) if albedo is not None else None,
            orbit_class=orbit_class,
            source="NASA/JPL SBDB",
        )
        _SBDB_CACHE[key] = (now, record)
        return record, False
    except Exception:
        return None, False


def search_sbdb_bodies(q: str | None = None) -> SbdbSearchResponse:
    """Search JPL SBDB for a small body or return featured Solar System bodies."""
    if not q or not q.strip():
        bodies: list[SbdbBodyRecord] = []
        any_live = False
        any_cached = False
        for fallback in FEATURED_SOLAR_BODIES:
            live_rec, from_cache = _fetch_single_sbdb(fallback.short_name)
            if live_rec is not None:
                # Preserve helpful fallback density/mass if JPL omits density for Apophis
                if live_rec.density_g_cm3 is None and fallback.density_g_cm3 is not None:
                    live_rec.density_g_cm3 = fallback.density_g_cm3
                if live_rec.mass_earth <= 1e-11 and fallback.mass_earth > 0:
                    live_rec.mass_earth = fallback.mass_earth
                bodies.append(live_rec)
                any_live = True
                any_cached = any_cached or from_cache
            else:
                bodies.append(fallback)
        return SbdbSearchResponse(
            source="NASA/JPL SBDB" if any_live else "Curated JPL Physical Parameters",
            cached=any_cached,
            count=len(bodies),
            bodies=bodies,
        )

    term = q.strip()
    live_rec, from_cache = _fetch_single_sbdb(term)
    if live_rec is not None:
        return SbdbSearchResponse(
            source="NASA/JPL SBDB",
            cached=from_cache,
            count=1,
            bodies=[live_rec],
        )

    # Local curated match fallback
    ql = term.lower()
    matches = [
        b
        for b in FEATURED_SOLAR_BODIES
        if ql in b.full_name.lower() or ql in b.short_name.lower()
    ]
    return SbdbSearchResponse(
        source="Curated JPL Physical Parameters",
        cached=False,
        count=len(matches),
        bodies=matches,
    )
