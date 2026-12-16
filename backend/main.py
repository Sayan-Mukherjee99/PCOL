"""FastAPI inference server for Orbital Impact — Prediction of Planetary Collisions."""

from __future__ import annotations

import json
import math
import os
import struct
import time
from contextlib import asynccontextmanager, contextmanager
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import shap
import xgboost as xgb
from fastapi import APIRouter, FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field, field_validator
from scipy.optimize import differential_evolution

try:
    from .benchmarks import BenchmarkGridSummary, BenchmarkStore
    from .exoplanets import ExoplanetsResponse, fetch_nasa_exoplanets
    from .physics import (
        compute_disruption_boundary_curve,
        compute_leinhardt_stewart_metrics,
        compute_mutual_escape_velocity,
        reconcile_collision_outputs,
    )
    from .sbdb import SbdbSearchResponse, search_sbdb_bodies
except ImportError:
    from benchmarks import BenchmarkGridSummary, BenchmarkStore
    from exoplanets import ExoplanetsResponse, fetch_nasa_exoplanets
    from physics import (
        compute_disruption_boundary_curve,
        compute_leinhardt_stewart_metrics,
        compute_mutual_escape_velocity,
        reconcile_collision_outputs,
    )
    from sbdb import SbdbSearchResponse, search_sbdb_bodies

BASE_DIR = Path(__file__).resolve().parent
MODELS_DIR = BASE_DIR / "models"
DATASET_SOURCE = "Jingyao Dou et al. SPH Planetary Collision Dataset"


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

    @field_validator(
        "orbital_inclination_deg",
        "target_obliquity_deg",
        "projectile_obliquity_deg",
        "target_spin_crit",
        mode="before",
    )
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
    """Predicted collision regime, remnant masses, uncertainty bands, analytical laws, and diagnostics."""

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
    # Leinhardt & Stewart (2012) analytical benchmarks
    analytical_q_r_j_kg: float
    analytical_q_rd_star_j_kg: float
    analytical_energy_ratio: float
    analytical_remnant_mass_ratio: float
    analytical_remnant_mass: float
    # Cambioni / Emsenhuber giant-impact estimators
    debris_disk_mass_ratio: float
    debris_disk_mass: float
    volatile_retention_fraction: float
    # 80% Quantile uncertainty intervals
    remnant_mass_ci_low: float
    remnant_mass_ci_high: float
    core_fraction_ci_low: float
    core_fraction_ci_high: float


class PresetScenario(BaseModel):
    """Curated historical astrophysical collision scenario."""

    id: str
    name: str
    short_label: str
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


class PresetsResponse(BaseModel):
    presets: list[PresetScenario]


class HealthResponse(BaseModel):
    status: str
    dataset_source: str
    row_count: int
    benchmark_grid_rows: int = 0
    validation_metrics: dict[str, Any]


class BatchSweepRequest(BaseModel):
    """Vectorized 2D regime phase-map sweep over Impact Angle and Normalized Velocity."""

    target_mass: float = Field(default=0.9, gt=0.0, le=50.0)
    projectile_mass: float = Field(default=0.13, gt=0.0, le=50.0)
    orbital_inclination_deg: float = Field(default=0.0, ge=-90.0, le=90.0)
    target_obliquity_deg: float = Field(default=0.0, ge=0.0, le=180.0)
    projectile_obliquity_deg: float = Field(default=0.0, ge=0.0, le=180.0)
    target_spin_crit: float = Field(default=0.0, ge=-1.0, le=1.0)
    target_core_fraction: float = Field(default=0.3, ge=0.05, le=0.95)
    projectile_core_fraction: float = Field(default=0.3, ge=0.05, le=0.95)
    angles_deg: list[float] = Field(
        default_factory=lambda: [round(x, 2) for x in np.linspace(0.0, 89.0, 20).tolist()]
    )
    v_mutual_values: list[float] = Field(
        default_factory=lambda: [round(x, 3) for x in np.linspace(0.8, 7.2, 20).tolist()]
    )

    @field_validator("angles_deg")
    @classmethod
    def _validate_angles(cls, v: list[float]) -> list[float]:
        if not v or len(v) > 40:
            raise ValueError("angles_deg must contain between 1 and 40 values.")
        return [float(np.clip(a, 0.0, 90.0)) for a in v]

    @field_validator("v_mutual_values")
    @classmethod
    def _validate_velocities(cls, v: list[float]) -> list[float]:
        if not v or len(v) > 40:
            raise ValueError("v_mutual_values must contain between 1 and 40 values.")
        return [float(np.clip(val, 0.5, 25.0)) for val in v]


class BatchSweepPoint(BaseModel):
    impact_angle_deg: float
    v_mutual: float
    regime: str
    confidence: float
    largest_remnant_mass_ratio: float
    uncertainty_ci_halfwidth: float = 0.0


class AnalyticalCurvePoint(BaseModel):
    impact_angle_deg: float
    v_mutual: float


class BatchSweepResponse(BaseModel):
    total_points: int
    elapsed_ms: float
    points: list[BatchSweepPoint]
    analytical_disruption_curve: list[AnalyticalCurvePoint]


class InverseSolveRequest(BaseModel):
    """Target post-impact remnant properties for reverse collision reconstruction."""

    target_remnant_mass: float = Field(..., gt=0.01, le=20.0, examples=[0.055])
    target_core_fraction: float = Field(..., ge=0.05, le=0.95, examples=[0.70])
    preferred_regime: str | None = Field(default=None)
    max_time_sec: float = Field(default=1.5, ge=0.3, le=1.9)


class InverseCandidate(BaseModel):
    rank: int
    target_mass: float
    projectile_mass: float
    impact_velocity_kms: float
    impact_angle_deg: float
    orbital_inclination_deg: float
    target_obliquity_deg: float
    projectile_obliquity_deg: float
    target_spin_crit: float
    target_core_fraction: float
    projectile_core_fraction: float
    predicted_regime: str
    predicted_remnant_mass: float
    predicted_core_fraction: float
    residual_error: float


class InverseSolveResponse(BaseModel):
    elapsed_ms: float
    target_remnant_mass: float
    target_core_fraction: float
    candidates: list[InverseCandidate]


CURATED_PRESETS: list[PresetScenario] = [
    PresetScenario(
        id="theia-impact",
        name="Theia → Proto-Earth",
        short_label="Theia → Earth",
        description="Proto-Earth (0.90 M⊕) struck obliquely by Mars-sized Theia (0.13 M⊕) at 11.5 km/s and 45°.",
        target_mass=0.9,
        projectile_mass=0.13,
        impact_velocity_kms=11.5,
        impact_angle_deg=45.0,
        target_core_fraction=0.32,
        projectile_core_fraction=0.30,
    ),
    PresetScenario(
        id="mercury-mantle-stripping",
        name="Mercury Mantle Strip",
        short_label="Mercury Strip",
        description="Proto-Mercury (0.11 M⊕) stripped of silicate mantle by a 0.04 M⊕ impactor at 32 km/s and 34°.",
        target_mass=0.11,
        projectile_mass=0.04,
        impact_velocity_kms=32.0,
        impact_angle_deg=34.0,
        target_core_fraction=0.35,
        projectile_core_fraction=0.30,
    ),
    PresetScenario(
        id="pluto-charon-capture",
        name="Pluto–Charon Capture",
        short_label="Pluto–Charon",
        description="Low-velocity grazing Kuiper embryo encounter (0.0022 M⊕ vs. 0.0003 M⊕) at 1.1 km/s and 52°.",
        target_mass=0.0022,
        projectile_mass=0.0003,
        impact_velocity_kms=1.1,
        impact_angle_deg=52.0,
        target_core_fraction=0.30,
        projectile_core_fraction=0.25,
    ),
    PresetScenario(
        id="super-earth-merger",
        name="Super-Earth Head-On Merger",
        short_label="Super-Earth",
        description="Two massive terrestrial worlds (3.2 M⊕ and 1.1 M⊕) coalescing in an 8° near-head-on impact at 18.5 km/s.",
        target_mass=3.2,
        projectile_mass=1.1,
        impact_velocity_kms=18.5,
        impact_angle_deg=8.0,
        target_core_fraction=0.30,
        projectile_core_fraction=0.30,
    ),
]


def _ubjson_read_int(buf: bytes, pos: int) -> tuple[int, int]:
    tag = buf[pos]
    pos += 1
    fmt_map = {
        ord("i"): (">b", 1),
        ord("U"): ("B", 1),
        ord("I"): (">h", 2),
        ord("l"): (">i", 4),
        ord("L"): (">q", 8),
    }
    if tag not in fmt_map:
        raise ValueError(f"Unsupported UBJSON length tag: {chr(tag)!r}")
    fmt, size = fmt_map[tag]
    return struct.unpack(fmt, buf[pos : pos + size])[0], pos + size


def _ubjson_skip_value(buf: bytes, pos: int) -> int:
    tag = buf[pos]
    pos += 1
    if tag in (ord("Z"), ord("N"), ord("T"), ord("F")):
        return pos
    fixed_sizes = {
        ord("i"): 1,
        ord("U"): 1,
        ord("I"): 2,
        ord("l"): 4,
        ord("L"): 8,
        ord("d"): 4,
        ord("D"): 8,
        ord("C"): 1,
    }
    if tag in fixed_sizes:
        return pos + fixed_sizes[tag]
    if tag == ord("S"):
        slen, pos = _ubjson_read_int(buf, pos)
        return pos + slen
    if tag == ord("{"):
        while buf[pos] != ord("}"):
            klen, pos = _ubjson_read_int(buf, pos)
            pos += klen
            pos = _ubjson_skip_value(buf, pos)
        return pos + 1
    if tag == ord("["):
        if buf[pos] == ord("$"):
            elem_tag = buf[pos + 1]
            pos += 2  # skip '$' and element type
            if buf[pos] != ord("#"):
                raise ValueError("Expected '#' after UBJSON typed array element")
            pos += 1
            count, pos = _ubjson_read_int(buf, pos)
            return pos + count * fixed_sizes[elem_tag]
        if buf[pos] == ord("#"):
            pos += 1
            count, pos = _ubjson_read_int(buf, pos)
            for _ in range(count):
                pos = _ubjson_skip_value(buf, pos)
            return pos
        while buf[pos] != ord("]"):
            pos = _ubjson_skip_value(buf, pos)
        return pos + 1
    raise ValueError(f"Unsupported UBJSON type tag: {chr(tag)!r}")


def _extract_ubjson_model_payload(buf: bytes) -> bytearray | None:
    """Extract the 'Model' UBJSON object from an XGBoost {Config, Model} buffer."""
    if not buf or buf[0] != ord("{"):
        return None
    pos = 1
    while pos < len(buf) and buf[pos] != ord("}"):
        klen, pos = _ubjson_read_int(buf, pos)
        key = buf[pos : pos + klen].decode("utf-8", errors="replace")
        pos += klen
        val_start = pos
        val_end = _ubjson_skip_value(buf, pos)
        if key == "Model":
            return bytearray(buf[val_start:val_end])
        pos = val_end
    return None


@contextmanager
def _cross_platform_xgboost_unpickling():
    """Fallback to Booster.load_model when cross-OS Config rng_state fails unserialization."""
    orig_setstate = xgb.Booster.__setstate__

    def _compat_setstate(self: xgb.Booster, state: dict[str, Any]) -> None:
        try:
            orig_setstate(self, state)
        except xgb.core.XGBoostError as exc:
            buf = state.get("handle")
            if "input stream corrupted" not in str(exc) or buf is None:
                raise
            model_ubj = _extract_ubjson_model_payload(bytes(buf))
            if model_ubj is None:
                raise
            bst = xgb.Booster()
            bst.load_model(model_ubj)
            new_state = dict(state)
            new_state["handle"] = bst.handle
            bst.handle = None
            self.__dict__.update(new_state)

    xgb.Booster.__setstate__ = _compat_setstate  # type: ignore[method-assign]
    try:
        yield
    finally:
        xgb.Booster.__setstate__ = orig_setstate  # type: ignore[method-assign]


def load_artifacts(app: FastAPI) -> None:
    """Load trained XGBoost models, quantile regressors, LabelEncoder, and metrics.json."""
    classifier_path = MODELS_DIR / "regime_classifier.joblib"
    regressor_path = MODELS_DIR / "remnant_regressor.joblib"
    quantile_path = MODELS_DIR / "quantile_regressors.joblib"
    encoder_path = MODELS_DIR / "label_encoder.joblib"
    metrics_path = MODELS_DIR / "metrics.json"

    for artifact in (classifier_path, regressor_path, encoder_path, metrics_path):
        if not artifact.exists():
            raise RuntimeError(f"Missing required model artifact: {artifact}")

    with _cross_platform_xgboost_unpickling():
        app.state.classifier = joblib.load(classifier_path)
        app.state.regressor = joblib.load(regressor_path)
        app.state.quantile_regressors = (
            joblib.load(quantile_path) if quantile_path.exists() else None
        )
        app.state.label_encoder = joblib.load(encoder_path)
        exp_path = MODELS_DIR / "explainer.joblib"
        app.state.explainer = (
            joblib.load(exp_path)
            if exp_path.exists()
            else shap.TreeExplainer(app.state.classifier)
        )
    app.state.metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    app.state.benchmark_store = BenchmarkStore.load(BASE_DIR / "data")


@asynccontextmanager
async def lifespan(app: FastAPI):
    load_artifacts(app)
    yield


app = FastAPI(
    title="Orbital Impact API",
    description="SPH-trained ML surrogate API with Leinhardt-Stewart scaling laws, quantile uncertainty, JPL SBDB, batch sweep, and inverse collision solver.",
    version="2.0.0",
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

router = APIRouter()

FEATURE_META = [
    ("M_tar", "Target Mass (M_tar)"),
    ("gamma", "Mass Ratio (γ)"),
    ("b", "Impact Parameter (b)"),
    ("v_mutual", "Velocity Ratio (v/v_esc)"),
    ("target_core_fraction", "Target Core (Z_tar)"),
    ("projectile_core_fraction", "Projectile Core (Z_imp)"),
    ("target_spin_crit", "Target Spin (ω/ω_c)"),
    ("spin_orbit_alignment", "Spin-Orbit Alignment"),
]


def _compute_alignment_and_spin(
    orbital_inclination_deg: float,
    target_obliquity_deg: float,
    projectile_obliquity_deg: float,
    target_spin_crit: float,
) -> tuple[float, float, float, float, float]:
    inc_rad = math.radians(orbital_inclination_deg)
    targ_obl_rad = math.radians(target_obliquity_deg)
    proj_obl_rad = math.radians(projectile_obliquity_deg)
    spin_orbit_alignment = float(
        np.clip(
            math.cos(targ_obl_rad - inc_rad)
            * (0.85 + 0.15 * math.cos(proj_obl_rad - inc_rad)),
            -1.0,
            1.0,
        )
    )
    effective_spin = float(np.clip(target_spin_crit * spin_orbit_alignment, -1.0, 1.0))
    return inc_rad, targ_obl_rad, proj_obl_rad, spin_orbit_alignment, effective_spin


def compute_attributions(
    explainer: Any, classifier: Any, features: np.ndarray, class_idx: int
) -> list[FeatureAttribution]:
    active = explainer if explainer is not None else shap.TreeExplainer(classifier)
    raw = active.shap_values(features)
    vals = (
        np.asarray(raw[class_idx][0], dtype=np.float64)
        if isinstance(raw, list)
        else (
            np.asarray(raw, dtype=np.float64)[0, :, class_idx]
            if np.asarray(raw).ndim == 3
            else np.asarray(raw, dtype=np.float64)[0]
        )
    )
    denom = float(np.sum(np.abs(vals[: len(FEATURE_META)])))
    out = [
        FeatureAttribution(
            feature=k,
            label=lbl,
            contribution_pct=round((float(vals[i]) / denom) * 100.0, 2)
            if denom > 1e-12
            else 0.0,
            shap_value=round(float(vals[i]), 6),
        )
        for i, (k, lbl) in enumerate(FEATURE_META)
    ]
    out.sort(key=lambda x: abs(x.contribution_pct), reverse=True)
    return out


@router.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    metrics = getattr(app.state, "metrics", None)
    if metrics is None:
        raise HTTPException(status_code=503, detail="Models are not loaded.")

    benchmark_store = getattr(app.state, "benchmark_store", None)
    benchmark_rows = benchmark_store.total_rows if benchmark_store is not None else 0

    return HealthResponse(
        status="ok",
        dataset_source=DATASET_SOURCE,
        row_count=int(metrics.get("dataset_row_count", 0)),
        benchmark_grid_rows=benchmark_rows,
        validation_metrics={
            "validation_accuracy": metrics.get("validation_accuracy"),
            "r2_scores": metrics.get("r2_scores"),
            "quantile_80_coverage": metrics.get("quantile_80_coverage"),
            "train_row_count": metrics.get("train_row_count"),
            "validation_row_count": metrics.get("validation_row_count"),
            "regime_classes": metrics.get("regime_classes"),
            "dataset_files": metrics.get("dataset_files"),
            "trained_at_utc": metrics.get("trained_at_utc"),
        },
    )


@router.get("/benchmarks", response_model=BenchmarkGridSummary)
def get_benchmarks(
    target_mass: float | None = Query(default=None, gt=0.0, le=50.0),
    projectile_mass: float | None = Query(default=None, gt=0.0, le=50.0),
    impact_angle_deg: float | None = Query(default=None, ge=0.0, le=90.0),
    v_mutual: float | None = Query(default=None, gt=0.0, le=50.0),
    target_core_fraction: float = Query(default=0.3, ge=0.05, le=0.95),
) -> BenchmarkGridSummary:
    """Return precomputed 105,840-row SPH & Leinhardt-Stewart grid summary and optional nearest lookup."""
    store = getattr(app.state, "benchmark_store", None)
    if store is None:
        raise HTTPException(status_code=503, detail="Benchmark grids are not initialized.")

    gamma = (
        projectile_mass / target_mass
        if target_mass is not None and projectile_mass is not None
        else None
    )
    return store.summary(
        m_tar=target_mass,
        gamma=gamma,
        impact_angle_deg=impact_angle_deg,
        v_mutual=v_mutual,
        target_core_fraction=target_core_fraction,
    )


@router.get("/presets", response_model=PresetsResponse)
def presets() -> PresetsResponse:
    return PresetsResponse(presets=CURATED_PRESETS)


@router.get("/exoplanets", response_model=ExoplanetsResponse)
def get_exoplanets(search: str | None = None, limit: int = 250) -> ExoplanetsResponse:
    return fetch_nasa_exoplanets(search=search, limit=limit)


@router.get("/sbdb/search", response_model=SbdbSearchResponse)
def get_sbdb_search(
    q: str | None = Query(default=None, max_length=64, description="Asteroid or dwarf planet name/SPK-ID"),
) -> SbdbSearchResponse:
    return search_sbdb_bodies(q=q)


@router.post("/predict", response_model=PredictResponse)
def predict(payload: PredictRequest) -> PredictResponse:
    classifier = getattr(app.state, "classifier", None)
    regressor = getattr(app.state, "regressor", None)
    label_encoder = getattr(app.state, "label_encoder", None)
    quantiles = getattr(app.state, "quantile_regressors", None)
    if classifier is None or regressor is None or label_encoder is None:
        raise HTTPException(status_code=503, detail="Inference models are not initialized.")

    m_tar = float(payload.target_mass)
    m_imp = float(payload.projectile_mass)
    v_esc = compute_mutual_escape_velocity(m_tar, m_imp)
    gamma = m_imp / m_tar
    b = math.sin(math.radians(payload.impact_angle_deg))
    v_mutual = payload.impact_velocity_kms / v_esc

    raw_z_targ = (
        payload.initial_core_fraction
        if payload.initial_core_fraction is not None
        else payload.target_core_fraction
    )
    z_targ = float(np.clip(raw_z_targ, 0.05, 0.95))
    z_imp = float(np.clip(payload.projectile_core_fraction, 0.05, 0.95))
    raw_spin = (
        payload.spin_rate
        if payload.spin_rate is not None
        else payload.target_spin_crit
    )
    target_spin_crit = float(np.clip(raw_spin, -1.0, 1.0))

    inc_rad, targ_obl_rad, _, spin_orbit_alignment, effective_spin = (
        _compute_alignment_and_spin(
            payload.orbital_inclination_deg,
            payload.target_obliquity_deg,
            payload.projectile_obliquity_deg,
            target_spin_crit,
        )
    )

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

    m_tot = m_tar + m_imp
    reg_preds = regressor.predict(features)
    m_lr_arr, m_slr_arr, f_deb_arr, z_lr_arr, z_low_arr, z_high_arr = reconcile_collision_outputs(
        np.array([m_tar]),
        np.array([m_imp]),
        np.array([b]),
        reg_preds,
        np.array([z_targ]),
        np.array([z_imp]),
    )
    largest_remnant_mass = float(m_lr_arr[0])
    second_remnant_mass = float(m_slr_arr[0])
    debris_mass_fraction = float(f_deb_arr[0])
    post_impact_core_fraction = float(z_lr_arr[0])
    z_min_fe_si = float(z_low_arr[0])
    z_max_fe_si = float(z_high_arr[0])
    has_remnant = largest_remnant_mass > 1e-9

    rounded_core_fraction = round(post_impact_core_fraction, 6)
    super_mercury_candidate = rounded_core_fraction > 0.55

    # Quantile 80% uncertainty bands
    oob_z_offset = min(0.0, z_targ - 0.30) + max(0.0, z_targ - 0.50)
    mass_weighted_z_shift = (z_imp - z_targ) * (gamma / (1.0 + gamma)) * (1.0 - 0.5 * b)
    total_z_shift = oob_z_offset + mass_weighted_z_shift

    if quantiles is not None:
        q_rem_low = float(np.clip(quantiles["remnant_low"].predict(features)[0], 0.0, m_tot))
        q_rem_high = float(np.clip(quantiles["remnant_high"].predict(features)[0], 0.0, m_tot))
        rem_ci_low = min(largest_remnant_mass, q_rem_low, q_rem_high)
        rem_ci_high = min(m_tot, max(largest_remnant_mass, q_rem_low, q_rem_high))

        q_core_low = float(np.clip(float(quantiles["core_low"].predict(features)[0]) + total_z_shift, 0.0, 1.0))
        q_core_high = float(np.clip(float(quantiles["core_high"].predict(features)[0]) + total_z_shift, 0.0, 1.0))
        if has_remnant:
            q_core_low = float(np.clip(q_core_low, z_min_fe_si, z_max_fe_si))
            q_core_high = float(np.clip(q_core_high, z_min_fe_si, z_max_fe_si))
        core_ci_low = min(post_impact_core_fraction, q_core_low, q_core_high)
        core_ci_high = max(post_impact_core_fraction, q_core_low, q_core_high)
    else:
        rem_ci_low = max(0.0, largest_remnant_mass * 0.88)
        rem_ci_high = min(m_tot, largest_remnant_mass * 1.12)
        core_ci_low = max(z_min_fe_si if has_remnant else 0.0, post_impact_core_fraction - 0.06)
        core_ci_high = min(z_max_fe_si if has_remnant else 1.0, post_impact_core_fraction + 0.06)

    # Leinhardt & Stewart (2012) analytical comparison & Cambioni/Emsenhuber estimators
    ls = compute_leinhardt_stewart_metrics(
        m_tar,
        m_imp,
        payload.impact_velocity_kms,
        payload.impact_angle_deg,
        debris_mass_fraction=debris_mass_fraction,
        post_impact_core_fraction=post_impact_core_fraction,
        initial_core_fraction=z_targ,
    )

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
        escape_velocity_kms=ls.v_esc_kms,
        v_mutual=ls.v_mutual,
        impact_parameter_b=ls.impact_parameter_b,
        gamma=ls.gamma,
        is_extrapolated=is_extrapolated,
        feature_attributions=feature_attributions,
        analytical_q_r_j_kg=ls.q_r_j_kg,
        analytical_q_rd_star_j_kg=ls.q_rd_star_j_kg,
        analytical_energy_ratio=ls.energy_ratio,
        analytical_remnant_mass_ratio=ls.analytical_remnant_mass_ratio,
        analytical_remnant_mass=ls.analytical_remnant_mass,
        debris_disk_mass_ratio=ls.debris_disk_mass_ratio,
        debris_disk_mass=ls.debris_disk_mass,
        volatile_retention_fraction=ls.volatile_retention_fraction,
        remnant_mass_ci_low=round(rem_ci_low, 6),
        remnant_mass_ci_high=round(rem_ci_high, 6),
        core_fraction_ci_low=round(core_ci_low, 6),
        core_fraction_ci_high=round(core_ci_high, 6),
    )


@router.post("/predict/batch", response_model=BatchSweepResponse)
def predict_batch(payload: BatchSweepRequest) -> BatchSweepResponse:
    """Vectorized batch inference over an (angle, v/v_esc) grid up to 400 points."""
    classifier = getattr(app.state, "classifier", None)
    regressor = getattr(app.state, "regressor", None)
    label_encoder = getattr(app.state, "label_encoder", None)
    if classifier is None or regressor is None or label_encoder is None:
        raise HTTPException(status_code=503, detail="Inference models are not initialized.")

    n_angles = len(payload.angles_deg)
    n_vels = len(payload.v_mutual_values)
    total_points = n_angles * n_vels
    if total_points > 400:
        raise HTTPException(
            status_code=422,
            detail=f"Grid exceeds 400 point limit ({total_points} requested).",
        )

    t0 = time.perf_counter()
    m_tar = float(payload.target_mass)
    m_imp = float(payload.projectile_mass)
    gamma = m_imp / m_tar
    m_tot = m_tar + m_imp
    z_targ = float(payload.target_core_fraction)
    z_imp = float(payload.projectile_core_fraction)
    _, _, _, spin_orbit_alignment, effective_spin = _compute_alignment_and_spin(
        payload.orbital_inclination_deg,
        payload.target_obliquity_deg,
        payload.projectile_obliquity_deg,
        payload.target_spin_crit,
    )

    angles_arr = np.repeat(np.asarray(payload.angles_deg, dtype=np.float32), n_vels)
    v_mut_arr = np.tile(np.asarray(payload.v_mutual_values, dtype=np.float32), n_angles)
    b_arr = np.sin(np.radians(angles_arr)).astype(np.float32)

    X = np.column_stack(
        [
            np.full(total_points, m_tar, dtype=np.float32),
            np.full(total_points, gamma, dtype=np.float32),
            b_arr,
            v_mut_arr,
            np.full(total_points, z_targ, dtype=np.float32),
            np.full(total_points, z_imp, dtype=np.float32),
            np.full(total_points, effective_spin, dtype=np.float32),
            np.full(total_points, spin_orbit_alignment, dtype=np.float32),
        ]
    )

    probs = classifier.predict_proba(X)
    best_indices = np.argmax(probs, axis=1)
    confidences = probs[np.arange(total_points), best_indices]
    regimes = label_encoder.inverse_transform(best_indices)

    reg_preds = regressor.predict(X)
    m_lr_batch, _, _, _, _, _ = reconcile_collision_outputs(
        np.full(total_points, m_tar, dtype=np.float64),
        np.full(total_points, m_imp, dtype=np.float64),
        b_arr,
        reg_preds,
        np.full(total_points, z_targ, dtype=np.float64),
        np.full(total_points, z_imp, dtype=np.float64),
    )
    remnant_ratios = np.clip(m_lr_batch / max(1e-9, m_tot), 0.0, 1.0)

    quantiles = getattr(app.state, "quantile_regressors", None)
    if quantiles is not None:
        q_low = np.clip(quantiles["remnant_low"].predict(X) / max(1e-6, m_tot), 0.0, 1.0)
        q_high = np.clip(quantiles["remnant_high"].predict(X) / max(1e-6, m_tot), 0.0, 1.0)
        ci_halfwidths = np.clip(0.5 * np.abs(q_high - q_low), 0.0, 0.5)
    else:
        ci_halfwidths = np.clip((1.0 - confidences) * 0.25, 0.0, 0.5)

    points = [
        BatchSweepPoint(
            impact_angle_deg=float(angles_arr[i]),
            v_mutual=float(v_mut_arr[i]),
            regime=str(regimes[i]),
            confidence=round(float(confidences[i]), 4),
            largest_remnant_mass_ratio=round(float(remnant_ratios[i]), 4),
            uncertainty_ci_halfwidth=round(float(ci_halfwidths[i]), 4),
        )
        for i in range(total_points)
    ]

    curve_raw = compute_disruption_boundary_curve(m_tar, m_imp, payload.angles_deg)
    curve = [AnalyticalCurvePoint(**pt) for pt in curve_raw]

    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    return BatchSweepResponse(
        total_points=total_points,
        elapsed_ms=elapsed_ms,
        points=points,
        analytical_disruption_curve=curve,
    )


@router.post("/inverse-solve", response_model=InverseSolveResponse)
def inverse_solve(payload: InverseSolveRequest) -> InverseSolveResponse:
    """Reconstruct top 3 pre-collision scenarios via vectorized differential_evolution (< 2s)."""
    classifier = getattr(app.state, "classifier", None)
    regressor = getattr(app.state, "regressor", None)
    label_encoder = getattr(app.state, "label_encoder", None)
    if classifier is None or regressor is None or label_encoder is None:
        raise HTTPException(status_code=503, detail="Inference models are not initialized.")

    t_start = time.perf_counter()
    deadline = min(1.85, float(payload.max_time_sec))

    target_m = float(payload.target_remnant_mass)
    target_z = float(payload.target_core_fraction)

    # Search bounds:
    # [m_tar, gamma (<=1), v_mutual (1..12), angle (2..78), inc (-45..45), spin (-0.8..0.8), z_targ, z_imp]
    m_low = max(0.02, target_m * 0.45)
    m_high = min(18.0, max(0.35, target_m * 2.8))
    bounds = [
        (m_low, m_high),
        (0.05, 1.0),
        (1.0, 11.5),
        (2.0, 78.0),
        (-35.0, 35.0),
        (-0.8, 0.8),
        (max(0.10, min(0.75, target_z * 0.65)), min(0.85, max(0.35, target_z))),
        (0.15, 0.70),
    ]

    archive: list[tuple[float, np.ndarray, str, float, float]] = []

    def _eval_batch(pop: np.ndarray) -> np.ndarray:
        # pop shape: (n_samples, 8)
        m_tar = pop[:, 0]
        gamma = pop[:, 1]
        v_mut = pop[:, 2]
        angle = pop[:, 3]
        inc_deg = pop[:, 4]
        spin_crit = pop[:, 5]
        z_tar = pop[:, 6]
        z_imp = pop[:, 7]

        b_arr = np.sin(np.radians(angle))
        inc_rad = np.radians(inc_deg)
        alignment = np.clip(np.cos(inc_rad) * (0.85 + 0.15 * np.cos(inc_rad)), -1.0, 1.0)
        eff_spin = np.clip(spin_crit * alignment, -1.0, 1.0)

        X = np.column_stack(
            [m_tar, gamma, b_arr, v_mut, z_tar, z_imp, eff_spin, alignment]
        ).astype(np.float32)

        reg_preds = regressor.predict(X)
        m_imp_vec = m_tar * gamma
        m_lr_vec, _, _, pred_z, _, _ = reconcile_collision_outputs(
            m_tar, m_imp_vec, b_arr, reg_preds, z_tar, z_imp
        )
        pred_m = m_lr_vec

        rel_m_err = (pred_m - target_m) / max(0.05, target_m)
        z_err = (pred_z - target_z) / 0.15
        loss = (rel_m_err ** 2) + (z_err ** 2)

        # Keep reconstructed impact velocities within frontend slider range (<= 60 km/s)
        v_esc_vec = 11.186 * np.sqrt(
            (m_tar * (1.0 + gamma))
            / (np.cbrt(m_tar) + np.cbrt(np.maximum(1e-6, m_tar * gamma)))
        )
        v_imp_vec = v_mut * v_esc_vec
        loss += np.where(v_imp_vec > 60.0, ((v_imp_vec - 60.0) / 10.0) ** 2 + 0.5, 0.0)

        probs = classifier.predict_proba(X)
        best_idx = np.argmax(probs, axis=1)
        regimes = label_encoder.inverse_transform(best_idx)

        if payload.preferred_regime:
            for idx in range(len(loss)):
                if str(regimes[idx]) != payload.preferred_regime:
                    loss[idx] += 0.35

        # Record top hits from every generation
        top_k = np.argsort(loss)[:6]
        for idx in top_k:
            archive.append(
                (float(loss[idx]), pop[idx].copy(), str(regimes[idx]), float(pred_m[idx]), float(pred_z[idx]))
            )
        return loss

    def _vectorized_objective(xk: np.ndarray) -> np.ndarray:
        # differential_evolution passes (D, N) when vectorized=True
        pop = xk.T
        return _eval_batch(pop)

    def _stop_on_deadline(*_args: Any, **_kwargs: Any) -> bool:
        return (time.perf_counter() - t_start) >= deadline

    differential_evolution(
        _vectorized_objective,
        bounds=bounds,
        maxiter=16,
        popsize=7,
        tol=1e-3,
        seed=42,
        updating="deferred",
        vectorized=True,
        polish=False,
        callback=_stop_on_deadline,
    )

    # Deduplicate archive so the top 3 solutions represent distinct physical trajectories
    archive.sort(key=lambda item: item[0])
    selected: list[InverseCandidate] = []
    for err, vec, regime, pred_m, pred_z in archive:
        m_tar, gamma, v_mut, angle, inc_deg, spin_crit, z_tar, z_imp = [float(x) for x in vec]
        m_imp = m_tar * gamma
        v_esc = compute_mutual_escape_velocity(m_tar, m_imp)
        v_imp = v_mut * v_esc

        is_distinct = all(
            abs(c.impact_angle_deg - angle) > 6.0
            or abs(c.impact_velocity_kms - v_imp) > max(1.5, v_imp * 0.12)
            or abs(c.projectile_mass - m_imp) > max(0.02, m_imp * 0.25)
            for c in selected
        )
        if not is_distinct:
            continue

        # Re-evaluate using rounded candidate inputs so forward /predict matches identically
        r_m_tar = round(m_tar, 4)
        r_m_imp = max(0.0001, round(m_imp, 4))
        r_v_imp = min(60.0, max(1.0, round(v_imp, 2)))
        r_angle = round(angle, 1)
        r_inc = round(inc_deg, 1)
        r_spin = round(spin_crit, 2)
        r_z1 = round(z_tar, 2)
        r_z2 = round(z_imp, 2)
        r_gamma = r_m_imp / max(1e-9, r_m_tar)
        r_b = math.sin(math.radians(r_angle))
        r_v_mut = r_v_imp / compute_mutual_escape_velocity(r_m_tar, r_m_imp)
        _, _, _, r_align, r_eff_spin = _compute_alignment_and_spin(r_inc, 0.0, 0.0, r_spin)
        X_cand = np.array(
            [[r_m_tar, r_gamma, r_b, r_v_mut, r_z1, r_z2, r_eff_spin, r_align]],
            dtype=np.float32,
        )
        c_probs = classifier.predict_proba(X_cand)[0]
        c_regime = str(label_encoder.inverse_transform([int(np.argmax(c_probs))])[0])
        c_m_lr, _, _, c_z_lr, _, _ = reconcile_collision_outputs(
            np.array([r_m_tar]),
            np.array([r_m_imp]),
            np.array([r_b]),
            regressor.predict(X_cand),
            np.array([r_z1]),
            np.array([r_z2]),
        )
        c_pred_m = float(c_m_lr[0])
        c_pred_z = float(c_z_lr[0])
        c_err = ((c_pred_m - target_m) / max(0.05, target_m)) ** 2 + ((c_pred_z - target_z) / 0.15) ** 2
        if payload.preferred_regime and c_regime != payload.preferred_regime:
            c_err += 0.35

        selected.append(
            InverseCandidate(
                rank=len(selected) + 1,
                target_mass=r_m_tar,
                projectile_mass=r_m_imp,
                impact_velocity_kms=r_v_imp,
                impact_angle_deg=r_angle,
                orbital_inclination_deg=r_inc,
                target_obliquity_deg=0.0,
                projectile_obliquity_deg=0.0,
                target_spin_crit=r_spin,
                target_core_fraction=r_z1,
                projectile_core_fraction=r_z2,
                predicted_regime=c_regime,
                predicted_remnant_mass=round(c_pred_m, 4),
                predicted_core_fraction=round(c_pred_z, 4),
                residual_error=round(math.sqrt(c_err), 4),
            )
        )
        if len(selected) >= 3:
            break

    elapsed_ms = round((time.perf_counter() - t_start) * 1000.0, 2)
    return InverseSolveResponse(
        elapsed_ms=elapsed_ms,
        target_remnant_mass=target_m,
        target_core_fraction=target_z,
        candidates=selected,
    )


# Mount endpoints cleanly at both root ("/predict") and "/api" ("/api/predict")
app.include_router(router)
app.include_router(router, prefix="/api")
