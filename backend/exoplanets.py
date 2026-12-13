import math
import time
from typing import Any
from urllib.parse import quote

import requests
from pydantic import BaseModel

NASA_TAP_SYNC_URL = "https://exoplanetarchive.ipac.caltech.edu/TAP/sync"
EXOPLANET_CACHE_TTL_SEC = 3600
_CACHE: dict[str, Any] = {"timestamp": 0.0, "records": None}


class ExoplanetRecord(BaseModel):
    pl_name: str
    hostname: str
    pl_bmasse: float
    pl_rade: float | None = None
    pl_orbper: float | None = None
    sy_dist: float | None = None
    discoverymethod: str | None = None
    disc_year: int | None = None
    is_super_mercury_candidate: bool = False


class ExoplanetsResponse(BaseModel):
    source: str
    cached: bool
    count: int
    exoplanets: list[ExoplanetRecord]


FALLBACK_EXOPLANETS: list[ExoplanetRecord] = [
    ExoplanetRecord(pl_name="GJ 367 b", hostname="GJ 367", pl_bmasse=0.633, pl_rade=0.699, pl_orbper=0.3219, sy_dist=9.41, discoverymethod="Radial Velocity", disc_year=2021, is_super_mercury_candidate=True),
    ExoplanetRecord(pl_name="Kepler-10 b", hostname="Kepler-10", pl_bmasse=3.26, pl_rade=1.47, pl_orbper=0.8375, sy_dist=186.5, discoverymethod="Transit", disc_year=2011, is_super_mercury_candidate=False),
    ExoplanetRecord(pl_name="TRAPPIST-1 e", hostname="TRAPPIST-1", pl_bmasse=0.692, pl_rade=0.92, pl_orbper=6.101, sy_dist=12.43, discoverymethod="Transit", disc_year=2017, is_super_mercury_candidate=False),
    ExoplanetRecord(pl_name="Kepler-78 b", hostname="Kepler-78", pl_bmasse=1.77, pl_rade=1.228, pl_orbper=0.355, sy_dist=124.8, discoverymethod="Transit", disc_year=2013, is_super_mercury_candidate=False),
    ExoplanetRecord(pl_name="LHS 1140 b", hostname="LHS 1140", pl_bmasse=5.6, pl_rade=1.73, pl_orbper=24.737, sy_dist=14.99, discoverymethod="Transit", disc_year=2017, is_super_mercury_candidate=False),
    ExoplanetRecord(pl_name="TOI-561 b", hostname="TOI-561", pl_bmasse=2.24, pl_rade=1.42, pl_orbper=0.4466, sy_dist=85.8, discoverymethod="Transit", disc_year=2020, is_super_mercury_candidate=False),
]


def _safe_float(val: Any) -> float | None:
    if val is None or val == "":
        return None
    try:
        num = float(val)
        return None if math.isnan(num) or math.isinf(num) else num
    except (TypeError, ValueError):
        return None


def fetch_nasa_exoplanets(search: str | None = None, limit: int = 250) -> ExoplanetsResponse:
    now = time.time()
    cached_records: list[ExoplanetRecord] | None = _CACHE.get("records")
    is_fresh = cached_records is not None and (now - float(_CACHE.get("timestamp", 0.0))) < EXOPLANET_CACHE_TTL_SEC

    source_label = "NASA Exoplanet Archive (pscomppars)"
    used_cache = is_fresh

    if not is_fresh:
        adql = (
            "select top 1000 pl_name,hostname,pl_bmasse,pl_rade,pl_orbper,sy_dist,discoverymethod,disc_year "
            "from pscomppars "
            "where default_flag=1 and pl_bmasse is not null and pl_bmasse > 0 and pl_bmasse <= 20 "
            "order by pl_bmasse asc"
        )
        tap_url = f"{NASA_TAP_SYNC_URL}?query={quote(adql)}&format=json"
        try:
            resp = requests.get(tap_url, timeout=12)
            resp.raise_for_status()
            parsed: list[ExoplanetRecord] = []
            for row in resp.json():
                mass = _safe_float(row.get("pl_bmasse"))
                name = str(row.get("pl_name") or "").strip()
                host = str(row.get("hostname") or "").strip()
                if not name or not host or mass is None or mass <= 0 or mass > 20.0:
                    continue
                rad = _safe_float(row.get("pl_rade"))
                density_ratio = (mass / (rad ** 3)) if (rad is not None and rad > 0.2) else 0.0
                orb = _safe_float(row.get("pl_orbper"))
                dist = _safe_float(row.get("sy_dist"))
                yr = _safe_float(row.get("disc_year"))
                parsed.append(
                    ExoplanetRecord(
                        pl_name=name,
                        hostname=host,
                        pl_bmasse=round(mass, 4),
                        pl_rade=round(rad, 3) if rad is not None else None,
                        pl_orbper=round(orb, 4) if orb is not None else None,
                        sy_dist=round(dist, 2) if dist is not None else None,
                        discoverymethod=str(row.get("discoverymethod")).strip() if row.get("discoverymethod") else None,
                        disc_year=int(round(yr)) if yr is not None else None,
                        is_super_mercury_candidate=bool(density_ratio >= 1.35 and mass <= 5.0),
                    )
                )
            if parsed:
                cached_records = parsed
                _CACHE["records"] = parsed
                _CACHE["timestamp"] = now
                used_cache = False
        except Exception:
            if cached_records is None:
                cached_records = FALLBACK_EXOPLANETS
                source_label = "Curated NASA Exoplanet Fallback"

    records = cached_records or FALLBACK_EXOPLANETS
    if search and search.strip():
        q = search.strip().lower()
        records = [
            r for r in records
            if q in r.pl_name.lower() or q in r.hostname.lower() or (r.discoverymethod and q in r.discoverymethod.lower())
        ]

    sliced = records[: max(1, min(limit, 1000))]
    return ExoplanetsResponse(
        source=source_label,
        cached=used_cache,
        count=len(sliced),
        exoplanets=sliced,
    )
