"""FastAPI inference server for Orbital Impact — Prediction of Planetary Collisions."""

from __future__ import annotations

import json
import math
import os
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import joblib
import shap
import numpy as np
try:
    from .exoplanets import ExoplanetsResponse, fetch_nasa_exoplanets
except ImportError:
    from exoplanets import ExoplanetsResponse, fetch_nasa_exoplanets
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field, field_validator

BASE_DIR = Path(__file__).resolve().parent
MODELS_DIR = BASE_DIR / "models"
DATASET_SOURCE = "Jingyao Dou et al. SPH Planetary Collision Dataset"

EARTH_ESCAPE_VELOCITY_KMS = 11.186


class PredictRequest(BaseModel):
    """Astrophysical 3D collision, composition, and spin-orbit input parameters."""

    target_mass: float = Field(..., gt=0.0, le=50.0, examples=[0.9])
    projectile_mass: float = Field(..., gt=0.0, le=50.0, examples=[0.13])
    impact_velocity_kms: float = Field(..., gt=0.0, le=200.0, examples=[11.5])
    impact_angle_deg: float = Field(..., ge=0.0, le=90.0, examples=[45.0])
    orbital_inclination_deg: float = Field(default=0.0, ge=-90.0, le=90.0)
    target_obliquity_deg: float = Field(default=0.0, ge=0.0, le=180.0)
    projectile_obliquity_deg: float = Field(default=0.0, ge=0.0, le=180.0)
    target_spin_crit: float = Field(default=0.0, ge=-1.0, le=1.0)
    target_core_fraction: float = Field(default=0.3, ge=0.05, le=0.95)
    projectile_core_fraction: float = Field(default=0.3, ge=0.05, le=0.95)
    initial_core_fraction: float | None = Field(default=None, ge=0.05, le=0.95)
    spin_rate: float | None = Field(default=None, ge=-1.0, le=1.0)

    @field_validator("orbital_inclination_deg", "target_obliquity_deg", "projectile_obliquity_deg", "target_spin_crit", mode="before")
    @classmethod
    def _default_zero_angles(cls, value: Any) -> Any:
        return 0.0 if value is None else value

    @field_validator("target_core_fraction", "projectile_core_fraction", mode="before")
    @classmethod
    def _default_core_fractions(cls, value: Any) -> Any:
        return 0.3 if value is None else value


class FeatureAttribution(BaseModel):
    feature: str
    label: str
    contribution_pct: float
    shap_value: float


class PredictResponse(BaseModel):
    """Predicted collision regime, remnant masses, debris fraction, composition, and 3D kinematics."""

    regime: str
    regime_probabilities: dict[str, float]
    largest_remnant_mass: float
    second_remnant_mass: float
    debris_mass_fraction: float
    post_impact_core_fraction: float
    largest_remnant_iron_fraction: float
    super_mercury_candidate: bool
    net_angular_momentum_ratio: float
    escape_velocity_kms: float
    v_mutual: float
    impact_parameter_b: float
    gamma: float
    is_extrapolated: bool
    feature_attributions: list[FeatureAttribution]


class PresetScenario(BaseModel):
    """Curated astrophysical collision scenario."""

    id: str
    name: str
    description: str
    target_mass: float
    projectile_mass: float
    impact_velocity_kms: float
    impact_angle_deg: float
    orbital_inclination_deg: float = 0.0
    target_obliquity_deg: float = 0.0
    projectile_obliquity_deg: float = 0.0
    target_spin_crit: float = 0.0
    target_core_fraction: float = 0.3
    projectile_core_fraction: float = 0.3
    initial_core_fraction: float = 0.3
    spin_rate: float = 0.0


class PresetsResponse(BaseModel):
    """List of curated collision presets."""

    presets: list[PresetScenario]


class HealthResponse(BaseModel):
    """Service readiness and loaded model metrics."""

    status: str
    dataset_source: str
    row_count: int
    validation_metrics: dict[str, Any]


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
    exp_path = MODELS_DIR / "explainer.joblib"
    app.state.explainer = joblib.load(exp_path) if exp_path.exists() else shap.TreeExplainer(app.state.classifier)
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
            "dataset_files": metrics.get("dataset_files"),
            "trained_at_utc": metrics.get("trained_at_utc"),
        },
    )


@app.get("/exoplanets", response_model=ExoplanetsResponse)
def get_exoplanets(search: str | None = None, limit: int = 250) -> ExoplanetsResponse:
    return fetch_nasa_exoplanets(search=search, limit=limit)


@app.get("/presets", response_model=PresetsResponse)
def presets() -> PresetsResponse:
    """Return 4 curated astrophysical collision scenarios."""
    return PresetsResponse(presets=CURATED_PRESETS)


FEATURE_META = [("M_tar", "Target Mass (M_tar)"), ("gamma", "Mass Ratio (γ)"), ("b", "Impact Parameter (b)"), ("v_mutual", "Velocity Ratio (v/v_esc)"), ("core_fraction", "Core Fraction (Z_tar)"), ("spin_rate", "Spin Rate (Ω)")]

def compute_attributions(explainer, classifier, features: np.ndarray, class_idx: int) -> list[FeatureAttribution]:
    active = explainer if explainer is not None else shap.TreeExplainer(classifier)
    raw = active.shap_values(features)
    vals = np.asarray(raw[class_idx][0], dtype=np.float64) if isinstance(raw, list) else (np.asarray(raw, dtype=np.float64)[0, :, class_idx] if np.asarray(raw).ndim == 3 else np.asarray(raw, dtype=np.float64)[0])
    denom = float(np.sum(np.abs(vals)))
    out = [FeatureAttribution(feature=k, label=lbl, contribution_pct=round((float(vals[i]) / denom) * 100.0, 2) if denom > 1e-12 else 0.0, shap_value=round(float(vals[i]), 6)) for i, (k, lbl) in enumerate(FEATURE_META)]
    out.sort(key=lambda x: abs(x.contribution_pct), reverse=True)
    return out

@app.post("/predict", response_model=PredictResponse)
def predict(payload: PredictRequest) -> PredictResponse:
    """Transform 3D physical, spin-orbit, and compositional inputs into SPH features."""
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

    raw_z_targ = payload.initial_core_fraction if payload.initial_core_fraction is not None else payload.target_core_fraction
    z_targ = float(np.clip(raw_z_targ, 0.05, 0.95))
    z_imp = float(np.clip(payload.projectile_core_fraction, 0.05, 0.95))
    raw_spin = payload.spin_rate if payload.spin_rate is not None else payload.target_spin_crit
    target_spin_crit = float(np.clip(raw_spin, -1.0, 1.0))

    inc_rad = math.radians(payload.orbital_inclination_deg)
    targ_obl_rad = math.radians(payload.target_obliquity_deg)
    proj_obl_rad = math.radians(payload.projectile_obliquity_deg)
    spin_orbit_alignment = float(
        np.clip(
            math.cos(targ_obl_rad - inc_rad) * (0.85 + 0.15 * math.cos(proj_obl_rad - inc_rad)),
            -1.0,
            1.0,
        )
    )
    effective_spin = float(np.clip(target_spin_crit * spin_orbit_alignment, -1.0, 1.0))

    features = np.array(
        [[m_tar, gamma, b, v_mutual, z_targ, z_imp, effective_spin, spin_orbit_alignment]],
        dtype=np.float32,
    )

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

    base_z_lr = float(np.clip(reg_pred[3], 0.0, 1.0)) if len(reg_pred) >= 4 else z_targ
    mass_weighted_z_shift = (z_imp - z_targ) * (gamma / (1.0 + gamma)) * (1.0 - 0.5 * b)
    post_impact_core_fraction = float(np.clip(base_z_lr + mass_weighted_z_shift, 0.0, 1.0))
    rounded_core_fraction = round(post_impact_core_fraction, 6)
    super_mercury_candidate = rounded_core_fraction > 0.55

    orbital_l_norm = (gamma / math.pow(1.0 + gamma, 2.0)) * b * v_mutual * math.cos(inc_rad)
    spin_l_norm = 0.35 * target_spin_crit * math.cos(targ_obl_rad - inc_rad)
    net_angular_momentum_ratio = round(float(orbital_l_norm + spin_l_norm), 6)

    is_extrapolated = bool(gamma > 1.0 or v_mutual > 25.0)
    feature_attributions = compute_attributions(
        getattr(app.state, "explainer", None), classifier, features, best_idx
    )

    return PredictResponse(
        regime=predicted_regime,
        regime_probabilities=regime_probabilities,
        largest_remnant_mass=round(largest_remnant_mass, 6),
        second_remnant_mass=round(second_remnant_mass, 6),
        debris_mass_fraction=round(debris_mass_fraction, 6),
        post_impact_core_fraction=rounded_core_fraction,
        largest_remnant_iron_fraction=rounded_core_fraction,
        super_mercury_candidate=super_mercury_candidate,
        net_angular_momentum_ratio=net_angular_momentum_ratio,
        escape_velocity_kms=round(v_esc, 6),
        v_mutual=round(v_mutual, 6),
        impact_parameter_b=round(b, 6),
        gamma=round(gamma, 6),
        is_extrapolated=is_extrapolated,
        feature_attributions=feature_attributions,
    )
