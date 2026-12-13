"""FastAPI inference server for Orbital Impact — Prediction of Planetary Collisions."""

from __future__ import annotations

import json
import math
import os
import re
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import requests
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

BASE_DIR = Path(__file__).resolve().parent
MODELS_DIR = BASE_DIR / "models"
DATASET_SOURCE = "Jingyao Dou et al. SPH Planetary Collision Dataset"
NASA_TAP_URL = "https://exoplanetarchive.ipac.caltech.edu/TAP/sync"

EARTH_ESCAPE_VELOCITY_KMS = 11.186


class PredictRequest(BaseModel):
    """Astrophysical collision input parameters."""

    target_mass: float = Field(
        ...,
        gt=0.0,
        le=50.0,
        description="Target planet mass in Earth masses (M_earth).",
        examples=[0.9],
    )
    projectile_mass: float = Field(
        ...,
        gt=0.0,
        le=50.0,
        description="Impactor/projectile planet mass in Earth masses (M_earth).",
        examples=[0.13],
    )
    impact_velocity_kms: float = Field(
        ...,
        gt=0.0,
        le=200.0,
        description="Pre-impact relative velocity in km/s.",
        examples=[11.5],
    )
    impact_angle_deg: float = Field(
        ...,
        ge=0.0,
        le=90.0,
        description="Impact angle in degrees (0 = head-on, 90 = grazing).",
        examples=[45.0],
    )


class PredictResponse(BaseModel):
    """Predicted collision regime, remnant masses, debris fraction, and derived physics."""

    regime: str
    regime_probabilities: dict[str, float]
    largest_remnant_mass: float
    second_remnant_mass: float
    debris_mass_fraction: float
    escape_velocity_kms: float
    v_mutual: float
    impact_parameter_b: float
    gamma: float


class PresetScenario(BaseModel):
    """Curated astrophysical collision scenario."""

    id: str
    name: str
    description: str
    target_mass: float
    projectile_mass: float
    impact_velocity_kms: float
    impact_angle_deg: float


class PresetsResponse(BaseModel):
    """List of curated collision presets."""

    presets: list[PresetScenario]


class HealthResponse(BaseModel):
    """Service readiness and loaded model metrics."""

    status: str
    dataset_source: str
    row_count: int
    validation_metrics: dict[str, Any]


class ExoplanetRecord(BaseModel):
    """Confirmed rocky or low-to-moderate mass exoplanet record."""

    pl_name: str
    hostname: str
    pl_bmasse: float
    pl_rade: float | None = None
    pl_orbper: float | None = None
    sy_dist: float | None = None
    st_spectype: str | None = None
    st_teff: float | None = None
    disc_year: int | None = None


class ExoplanetsResponse(BaseModel):
    """Exoplanet catalog query response."""

    source: str
    count: int
    exoplanets: list[ExoplanetRecord]


FALLBACK_EXOPLANETS: list[ExoplanetRecord] = [
    ExoplanetRecord(
        pl_name="GJ 367 b",
        hostname="GJ 367",
        pl_bmasse=0.503,
        pl_rade=0.736,
        pl_orbper=0.321923,
        sy_dist=9.41263,
        st_spectype="M V",
        st_teff=3535.0,
        disc_year=2021,
    ),
    ExoplanetRecord(
        pl_name="Kepler-10 b",
        hostname="Kepler-10",
        pl_bmasse=3.24,
        pl_rade=1.47,
        pl_orbper=0.837491,
        sy_dist=185.506,
        st_spectype="G V",
        st_teff=5708.0,
        disc_year=2011,
    ),
    ExoplanetRecord(
        pl_name="Proxima Cen b",
        hostname="Proxima Cen",
        pl_bmasse=1.07,
        pl_rade=1.03,
        pl_orbper=11.186,
        sy_dist=1.30119,
        st_spectype="M5.5 V",
        st_teff=2900.0,
        disc_year=2016,
    ),
    ExoplanetRecord(
        pl_name="TRAPPIST-1 e",
        hostname="TRAPPIST-1",
        pl_bmasse=0.692,
        pl_rade=0.92,
        pl_orbper=6.101013,
        sy_dist=12.4299,
        st_spectype="M8 V",
        st_teff=2566.0,
        disc_year=2017,
    ),
    ExoplanetRecord(
        pl_name="TRAPPIST-1 b",
        hostname="TRAPPIST-1",
        pl_bmasse=1.374,
        pl_rade=1.116,
        pl_orbper=1.510826,
        sy_dist=12.4299,
        st_spectype="M8 V",
        st_teff=2566.0,
        disc_year=2016,
    ),
    ExoplanetRecord(
        pl_name="LHS 1140 b",
        hostname="LHS 1140",
        pl_bmasse=5.6,
        pl_rade=1.73,
        pl_orbper=24.73723,
        sy_dist=14.986,
        st_spectype="M4.5 V",
        st_teff=3096.0,
        disc_year=2017,
    ),
    ExoplanetRecord(
        pl_name="55 Cnc e",
        hostname="55 Cnc",
        pl_bmasse=7.99,
        pl_rade=1.875,
        pl_orbper=0.736547,
        sy_dist=12.5855,
        st_spectype="K0 IV-V",
        st_teff=5172.0,
        disc_year=2004,
    ),
    ExoplanetRecord(
        pl_name="L 98-59 b",
        hostname="L 98-59",
        pl_bmasse=0.4,
        pl_rade=0.85,
        pl_orbper=2.253114,
        sy_dist=10.6194,
        st_spectype="M3 V",
        st_teff=3415.0,
        disc_year=2019,
    ),
    ExoplanetRecord(
        pl_name="CoRoT-7 b",
        hostname="CoRoT-7",
        pl_bmasse=4.73,
        pl_rade=1.585,
        pl_orbper=0.853592,
        sy_dist=160.343,
        st_spectype="G9 V",
        st_teff=5275.0,
        disc_year=2009,
    ),
    ExoplanetRecord(
        pl_name="TOI-700 d",
        hostname="TOI-700",
        pl_bmasse=1.25,
        pl_rade=1.073,
        pl_orbper=37.424,
        sy_dist=31.1265,
        st_spectype="M2 V",
        st_teff=3480.0,
        disc_year=2020,
    ),
    ExoplanetRecord(
        pl_name="HD 219134 b",
        hostname="HD 219134",
        pl_bmasse=4.74,
        pl_rade=1.602,
        pl_orbper=3.092926,
        sy_dist=6.53127,
        st_spectype="K3 V",
        st_teff=4699.0,
        disc_year=2015,
    ),
    ExoplanetRecord(
        pl_name="K2-18 b",
        hostname="K2-18",
        pl_bmasse=8.63,
        pl_rade=2.61,
        pl_orbper=32.940045,
        sy_dist=38.0266,
        st_spectype="M2.5 V",
        st_teff=3457.0,
        disc_year=2015,
    ),
]


CURATED_PRESETS: list[PresetScenario] = [
    PresetScenario(
        id="theia-impact",
        name="Theia Impact (Moon Formation)",
        description="Proto-Earth (0.9 M_earth) vs. Mars-sized Theia (0.13 M_earth) at 11.5 km/s and 45 deg.",
        target_mass=0.9,
        projectile_mass=0.13,
        impact_velocity_kms=11.5,
        impact_angle_deg=45.0,
    ),
    PresetScenario(
        id="mercury-mantle-stripping",
        name="Mercury Mantle Stripping",
        description="Proto-Mercury (0.11 M_earth) struck by a 0.04 M_earth impactor at 32 km/s and 34 deg.",
        target_mass=0.11,
        projectile_mass=0.04,
        impact_velocity_kms=32.0,
        impact_angle_deg=34.0,
    ),
    PresetScenario(
        id="super-earth-disruption",
        name="Super-Earth Catastrophic Disruption",
        description="Two super-Earths (4.5 M_earth and 2.2 M_earth) colliding at 48 km/s and 12 deg.",
        target_mass=4.5,
        projectile_mass=2.2,
        impact_velocity_kms=48.0,
        impact_angle_deg=12.0,
    ),
    PresetScenario(
        id="gentle-accretion",
        name="Gentle Protoplanetary Accretion",
        description="Early planetary embryos (0.4 M_earth and 0.15 M_earth) merging at 7.5 km/s and 22 deg.",
        target_mass=0.4,
        projectile_mass=0.15,
        impact_velocity_kms=7.5,
        impact_angle_deg=22.0,
    ),
]


def load_artifacts(app: FastAPI) -> None:
    """Load trained XGBoost models, LabelEncoder, and metrics.json into app.state."""
    classifier_path = MODELS_DIR / "regime_classifier.joblib"
    regressor_path = MODELS_DIR / "remnant_regressor.joblib"
    encoder_path = MODELS_DIR / "label_encoder.joblib"
    metrics_path = MODELS_DIR / "metrics.json"

    for artifact in (classifier_path, regressor_path, encoder_path, metrics_path):
        if not artifact.exists():
            raise RuntimeError(f"Missing required model artifact: {artifact}")

    app.state.classifier = joblib.load(classifier_path)
    app.state.regressor = joblib.load(regressor_path)
    app.state.label_encoder = joblib.load(encoder_path)
    app.state.metrics = json.loads(metrics_path.read_text(encoding="utf-8"))


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Initialize ML models on application startup."""
    load_artifacts(app)
    yield


app = FastAPI(
    title="Orbital Impact API",
    description="SPH-trained ML surrogate API for predicting planetary collision regimes and remnant outcomes.",
    version="1.0.0",
    lifespan=lifespan,
)

raw_origins = os.getenv("ALLOWED_ORIGINS", "*")
allowed_origins = [
    origin.strip() for origin in raw_origins.split(",") if origin.strip()
] or ["*"]

app.add_middleware(
    CORSMiddleware,
    allow_origins=allowed_origins,
    allow_credentials="*" not in allowed_origins,
    allow_methods=["*"],
    allow_headers=["*"],
)


def compute_mutual_escape_velocity(m_tar: float, m_imp: float) -> float:
    """Compute mutual escape velocity (km/s) using Earth-like bulk density scaling R ~ M^(1/3)."""
    return EARTH_ESCAPE_VELOCITY_KMS * math.sqrt(
        (m_tar + m_imp) / (math.pow(m_tar, 1.0 / 3.0) + math.pow(m_imp, 1.0 / 3.0))
    )


@app.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    """Return service status, dataset provenance, row count, and validation metrics."""
    metrics = getattr(app.state, "metrics", None)
    if metrics is None:
        raise HTTPException(status_code=503, detail="Models are not loaded.")

    return HealthResponse(
        status="ok",
        dataset_source=DATASET_SOURCE,
        row_count=int(metrics.get("dataset_row_count", 0)),
        validation_metrics={
            "validation_accuracy": metrics.get("validation_accuracy"),
            "r2_scores": metrics.get("r2_scores"),
            "train_row_count": metrics.get("train_row_count"),
            "validation_row_count": metrics.get("validation_row_count"),
            "regime_classes": metrics.get("regime_classes"),
            "trained_at_utc": metrics.get("trained_at_utc"),
        },
    )


@app.get("/presets", response_model=PresetsResponse)
def presets() -> PresetsResponse:
    """Return 4 curated astrophysical collision scenarios."""
    return PresetsResponse(presets=CURATED_PRESETS)


def _normalize_search_token(raw: str) -> str:
    """Sanitize and compact user search input for safe ADQL and fallback filtering."""
    cleaned = re.sub(r"[^A-Za-z0-9 .+-]", "", raw).strip()
    return re.sub(r"\s+", "", cleaned).lower()


def _filter_fallback_exoplanets(compact_q: str, limit: int) -> list[ExoplanetRecord]:
    if not compact_q:
        return FALLBACK_EXOPLANETS[:limit]

    matches = [
        item
        for item in FALLBACK_EXOPLANETS
        if compact_q in re.sub(r"\s+", "", item.pl_name).lower()
        or compact_q in re.sub(r"\s+", "", item.hostname).lower()
    ]
    return matches[:limit]


def _parse_optional_float(value: Any) -> float | None:
    if value is None:
        return None
    try:
        num = float(value)
        return num if math.isfinite(num) else None
    except (TypeError, ValueError):
        return None


def _parse_optional_int(value: Any) -> int | None:
    if value is None:
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


@app.get("/exoplanets", response_model=ExoplanetsResponse)
def exoplanets(
    q: str | None = Query(
        default=None,
        max_length=80,
        description="Optional filter matching planet name or host star name.",
    ),
    limit: int = Query(
        default=25,
        ge=1,
        le=100,
        description="Maximum number of exoplanets to return.",
    ),
) -> ExoplanetsResponse:
    """Proxy confirmed rocky/low-to-moderate mass exoplanets (pl_bmasse <= 20) from NASA TAP."""
    compact_q = _normalize_search_token(q or "")
    fetch_limit = min(100, max(limit, limit * 2 if compact_q else limit))

    where_clauses = [
        "pl_bmasse is not null",
        "pl_bmasse > 0",
        "pl_bmasse <= 20",
    ]
    if compact_q:
        safe_q = compact_q.replace("'", "")
        where_clauses.append(
            "("
            f"replace(lower(pl_name), ' ', '') like '%{safe_q}%' "
            f"or replace(lower(hostname), ' ', '') like '%{safe_q}%'"
            ")"
        )
    else:
        where_clauses.append("sy_dist is not null")

    adql = (
        f"select top {fetch_limit} "
        "pl_name, hostname, pl_bmasse, pl_rade, pl_orbper, sy_dist, st_spectype, st_teff, disc_year "
        "from pscomppars "
        f"where {' and '.join(where_clauses)} "
        "order by sy_dist asc"
    )

    try:
        response = requests.get(
            NASA_TAP_URL,
            params={"query": adql, "format": "json"},
            timeout=12,
        )
        response.raise_for_status()
        rows = response.json()
        if not isinstance(rows, list):
            raise ValueError("Unexpected TAP response shape.")

        records: list[ExoplanetRecord] = []
        for row in rows:
            if not isinstance(row, dict):
                continue
            mass = _parse_optional_float(row.get("pl_bmasse"))
            pl_name = str(row.get("pl_name") or "").strip()
            hostname = str(row.get("hostname") or "").strip()
            if not pl_name or not hostname or mass is None or mass <= 0.0 or mass > 20.0:
                continue

            spectype_raw = row.get("st_spectype")
            st_spectype = str(spectype_raw).strip() if spectype_raw else None

            records.append(
                ExoplanetRecord(
                    pl_name=pl_name,
                    hostname=hostname,
                    pl_bmasse=round(mass, 4),
                    pl_rade=_parse_optional_float(row.get("pl_rade")),
                    pl_orbper=_parse_optional_float(row.get("pl_orbper")),
                    sy_dist=_parse_optional_float(row.get("sy_dist")),
                    st_spectype=st_spectype,
                    st_teff=_parse_optional_float(row.get("st_teff")),
                    disc_year=_parse_optional_int(row.get("disc_year")),
                )
            )

        if compact_q:
            records.sort(
                key=lambda rec: (
                    0
                    if re.sub(r"\s+", "", rec.pl_name).lower() == compact_q
                    else 1,
                    len(rec.pl_name),
                    rec.sy_dist if rec.sy_dist is not None else 1e9,
                )
            )

        trimmed = records[:limit]
        return ExoplanetsResponse(
            source="nasa_tap",
            count=len(trimmed),
            exoplanets=trimmed,
        )
    except Exception:
        fallback = _filter_fallback_exoplanets(compact_q, limit)
        return ExoplanetsResponse(
            source="fallback_catalog",
            count=len(fallback),
            exoplanets=fallback,
        )


@app.post("/predict", response_model=PredictResponse)
def predict(payload: PredictRequest) -> PredictResponse:
    """Transform physical inputs into SPH features and predict collision outcomes."""
    classifier = getattr(app.state, "classifier", None)
    regressor = getattr(app.state, "regressor", None)
    label_encoder = getattr(app.state, "label_encoder", None)
    if classifier is None or regressor is None or label_encoder is None:
        raise HTTPException(status_code=503, detail="Inference models are not initialized.")

    m_tar = float(payload.target_mass)
    m_imp = float(payload.projectile_mass)
    v_esc = compute_mutual_escape_velocity(m_tar, m_imp)
    gamma = m_imp / m_tar
    b = math.sin(math.radians(payload.impact_angle_deg))
    v_mutual = payload.impact_velocity_kms / v_esc

    features = np.array([[m_tar, gamma, b, v_mutual]], dtype=np.float32)

    class_probs = classifier.predict_proba(features)[0]
    best_idx = int(np.argmax(class_probs))
    predicted_regime = str(label_encoder.inverse_transform([best_idx])[0])
    regime_probabilities = {
        str(label): round(float(prob), 6)
        for label, prob in zip(label_encoder.classes_, class_probs)
    }

    reg_pred = regressor.predict(features)[0]
    largest_remnant_mass = max(0.0, float(reg_pred[0]))
    second_remnant_mass = max(0.0, float(reg_pred[1]))
    debris_mass_fraction = float(np.clip(reg_pred[2], 0.0, 1.0))

    return PredictResponse(
        regime=predicted_regime,
        regime_probabilities=regime_probabilities,
        largest_remnant_mass=round(largest_remnant_mass, 6),
        second_remnant_mass=round(second_remnant_mass, 6),
        debris_mass_fraction=round(debris_mass_fraction, 6),
        escape_velocity_kms=round(v_esc, 6),
        v_mutual=round(v_mutual, 6),
        impact_parameter_b=round(b, 6),
        gamma=round(gamma, 6),
    )
