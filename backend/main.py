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
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field, field_validator

BASE_DIR = Path(__file__).resolve().parent
MODELS_DIR = BASE_DIR / "models"
DATASET_SOURCE = "Jingyao Dou et al. SPH Planetary Collision Dataset"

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
    initial_core_fraction: float = Field(
        default=0.30,
        ge=0.10,
        le=0.70,
        description="Legacy alias for target initial iron core mass fraction (0.10 to 0.70).",
        examples=[0.3],
    )
    spin_rate: float = Field(
        default=0.0,
        ge=0.0,
        le=0.80,
        description="Legacy alias for pre-impact normalized target spin rate (0.0 to 0.80).",
        examples=[0.0],
    )
    orbital_inclination_deg: float = Field(
        default=0.0,
        ge=0.0,
        le=45.0,
        description="Orbital plane inclination angle in degrees (0.0 to 45.0).",
        examples=[0.0],
    )
    target_obliquity_deg: float = Field(
        default=0.0,
        ge=-180.0,
        le=180.0,
        description="Target spin-axis obliquity in degrees (-180.0 to 180.0).",
        examples=[0.0],
    )
    projectile_obliquity_deg: float = Field(
        default=0.0,
        ge=-180.0,
        le=180.0,
        description="Projectile spin-axis obliquity in degrees (-180.0 to 180.0).",
        examples=[0.0],
    )
    target_spin_crit: float = Field(
        default=0.0,
        ge=0.0,
        le=0.80,
        description="Pre-impact target spin rate as fraction of critical breakup speed (0.0 to 0.80).",
        examples=[0.0],
    )
    target_core_fraction: float = Field(
        default=0.30,
        ge=0.10,
        le=0.70,
        description="Target initial iron core mass fraction (0.10 to 0.70).",
        examples=[0.3],
    )
    projectile_core_fraction: float = Field(
        default=0.30,
        ge=0.10,
        le=0.70,
        description="Projectile initial iron core mass fraction (0.10 to 0.70).",
        examples=[0.3],
    )

    @field_validator(
        "initial_core_fraction",
        "target_core_fraction",
        "projectile_core_fraction",
        mode="before",
    )
    @classmethod
    def _default_core_fraction(cls, value: Any) -> Any:
        return 0.30 if value is None else value

    @field_validator(
        "spin_rate",
        "target_spin_crit",
        "orbital_inclination_deg",
        "target_obliquity_deg",
        "projectile_obliquity_deg",
        mode="before",
    )
    @classmethod
    def _default_zero_float(cls, value: Any) -> Any:
        return 0.0 if value is None else value


class FeatureAttribution(BaseModel):
    feature: str
    label: str
    contribution_pct: float
    shap_value: float


class PredictResponse(BaseModel):
    """Predicted collision regime, remnant masses, debris fraction, and derived physics."""

    regime: str
    regime_probabilities: dict[str, float]
    largest_remnant_mass: float
    second_remnant_mass: float
    debris_mass_fraction: float
    largest_remnant_iron_fraction: float
    post_impact_core_fraction: float
    net_angular_momentum_ratio: float
    super_mercury_candidate: bool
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


@app.get("/presets", response_model=PresetsResponse)
def presets() -> PresetsResponse:
    """Return 4 curated astrophysical collision scenarios."""
    return PresetsResponse(presets=CURATED_PRESETS)


FEATURE_META = [
    ("M_tar", "Target Mass (M_tar)"),
    ("gamma", "Mass Ratio (γ)"),
    ("b", "Impact Parameter (b)"),
    ("v_mutual", "Velocity Ratio (v/v_esc)"),
    ("target_core_fraction", "Target Core Fraction (Z_tar)"),
    ("projectile_core_fraction", "Impactor Core Fraction (Z_imp)"),
    ("target_spin_crit", "Target Spin (ω/ω_crit)"),
]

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

    raw_tar_core = (
        payload.target_core_fraction
        if "target_core_fraction" in payload.model_fields_set
        else (
            payload.initial_core_fraction
            if "initial_core_fraction" in payload.model_fields_set
            else payload.target_core_fraction
        )
    )
    raw_spin = (
        payload.target_spin_crit
        if "target_spin_crit" in payload.model_fields_set
        else (
            payload.spin_rate
            if "spin_rate" in payload.model_fields_set
            else payload.target_spin_crit
        )
    )

    target_core_fraction = float(np.clip(raw_tar_core, 0.10, 0.70))
    projectile_core_fraction = float(np.clip(payload.projectile_core_fraction, 0.10, 0.70))
    target_spin_crit = float(np.clip(raw_spin, 0.0, 0.80))

    inc_rad = math.radians(float(payload.orbital_inclination_deg))
    tar_obliq_rad = math.radians(float(payload.target_obliquity_deg))
    imp_obliq_rad = math.radians(float(payload.projectile_obliquity_deg))

    # Spin-orbit alignment projections relative to the inclined orbital plane
    tar_alignment = math.cos(tar_obliq_rad - inc_rad)
    imp_alignment = math.cos(imp_obliq_rad - inc_rad)

    effective_spin = float(np.clip(target_spin_crit * max(0.0, tar_alignment), 0.0, 0.80))
    effective_b = float(
        np.clip(
            b * math.cos(inc_rad) + math.sin(inc_rad) * 0.35 * (1.0 - b),
            0.0,
            1.0,
        )
    )
    effective_v_mutual = float(
        v_mutual
        * (
            1.0
            + 0.08 * target_spin_crit * max(0.0, -tar_alignment)
            + 0.03 * gamma * target_spin_crit * max(0.0, -imp_alignment)
        )
    )

    # Dimensionless net angular momentum vector sum (orbital + target/impactor spin)
    l_orb_mag = b * v_mutual
    l_orb_vec = np.array([0.0, l_orb_mag * math.sin(inc_rad), l_orb_mag * math.cos(inc_rad)])
    l_tar_mag = 0.4 * (1.0 / (1.0 + gamma)) * target_spin_crit
    l_tar_vec = np.array(
        [0.0, l_tar_mag * math.sin(tar_obliq_rad), l_tar_mag * math.cos(tar_obliq_rad)]
    )
    l_imp_mag = 0.4 * (gamma / (1.0 + gamma)) * (0.25 * target_spin_crit)
    l_imp_vec = np.array(
        [0.0, l_imp_mag * math.sin(imp_obliq_rad), l_imp_mag * math.cos(imp_obliq_rad)]
    )
    net_angular_momentum_ratio = round(
        float(np.linalg.norm(l_orb_vec + l_tar_vec + l_imp_vec)), 6
    )

    features = np.array(
        [
            [
                m_tar,
                gamma,
                effective_b,
                effective_v_mutual,
                target_core_fraction,
                projectile_core_fraction,
                effective_spin,
            ]
        ],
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
    largest_remnant_iron_fraction = (
        float(np.clip(reg_pred[3], 0.0, 1.0))
        if len(reg_pred) >= 4
        else target_core_fraction
    )
    rounded_iron_fraction = round(largest_remnant_iron_fraction, 6)
    super_mercury_candidate = rounded_iron_fraction > 0.55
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
        largest_remnant_iron_fraction=rounded_iron_fraction,
        post_impact_core_fraction=rounded_iron_fraction,
        net_angular_momentum_ratio=net_angular_momentum_ratio,
        super_mercury_candidate=super_mercury_candidate,
        escape_velocity_kms=round(v_esc, 6),
        v_mutual=round(v_mutual, 6),
        impact_parameter_b=round(b, 6),
        gamma=round(gamma, 6),
        is_extrapolated=is_extrapolated,
        feature_attributions=feature_attributions,
    )
