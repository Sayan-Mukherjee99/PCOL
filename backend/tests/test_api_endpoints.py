"""Integration tests for FastAPI prediction, quantile intervals, batch sweeps, benchmarks, and SBDB."""

from __future__ import annotations

import pytest
from fastapi import HTTPException

from backend import main as api_main
from backend import sbdb
from backend.main import (
    BatchSweepRequest,
    PredictRequest,
    app,
    get_benchmarks,
    health,
    load_artifacts,
    predict,
    predict_batch,
    presets,
)


@pytest.fixture(scope="module", autouse=True)
def _init_models() -> None:
    load_artifacts(app)


def test_health_and_presets_endpoints() -> None:
    h = health()
    assert h.status == "ok"
    assert h.row_count >= 20_000
    assert h.benchmark_grid_rows >= 85_000
    assert h.validation_metrics["validation_accuracy"] > 0.90

    p = presets()
    assert len(p.presets) == 4
    ids = {item.id for item in p.presets}
    assert {"theia-impact", "mercury-mantle-stripping", "pluto-charon-capture", "super-earth-merger"} == ids


def test_predict_quantile_intervals_and_conservation() -> None:
    req = PredictRequest(
        target_mass=0.9,
        projectile_mass=0.13,
        impact_velocity_kms=11.5,
        impact_angle_deg=45.0,
        target_core_fraction=0.3,
        projectile_core_fraction=0.3,
    )
    res = predict(req)

    m_tot = req.target_mass + req.projectile_mass
    assert res.regime in {"Perfect Merger", "Partial Accretion", "Hit-and-Run", "Catastrophic Disruption"}
    assert pytest.approx(sum(res.regime_probabilities.values()), abs=1e-2) == 1.0
    assert 0.0 <= res.largest_remnant_mass <= m_tot
    assert 0.0 <= res.remnant_mass_ci_low <= res.largest_remnant_mass <= res.remnant_mass_ci_high <= m_tot
    assert 0.0 <= res.core_fraction_ci_low <= res.post_impact_core_fraction <= res.core_fraction_ci_high <= 1.0
    assert 0.0 <= res.debris_mass_fraction <= 1.0
    assert 0.0 <= res.volatile_retention_fraction <= 1.0
    assert res.debris_disk_mass_ratio >= 0.0
    assert len(res.feature_attributions) == 8
    assert res.is_extrapolated is False


def test_predict_extrapolated_flag_and_super_mercury() -> None:
    req = PredictRequest(
        target_mass=0.2,
        projectile_mass=0.3,  # gamma = 1.5 > 1.0
        impact_velocity_kms=45.0,
        impact_angle_deg=35.0,
        target_core_fraction=0.65,
        projectile_core_fraction=0.60,
    )
    res = predict(req)
    assert res.is_extrapolated is True
    assert res.gamma == pytest.approx(1.5, abs=1e-4)


def test_batch_sweep_limits_and_outputs() -> None:
    sweep_req = BatchSweepRequest(
        target_mass=0.9,
        projectile_mass=0.13,
        angles_deg=[0.0, 20.0, 45.0, 70.0],
        v_mutual_values=[1.0, 2.0, 4.0, 6.0],
    )
    sweep_res = predict_batch(sweep_req)
    assert sweep_res.total_points == 16
    assert len(sweep_res.points) == 16
    assert all(0.0 <= pt.largest_remnant_mass_ratio <= 1.0 for pt in sweep_res.points)
    assert all(0.0 <= pt.uncertainty_ci_halfwidth <= 0.5 for pt in sweep_res.points)
    assert len(sweep_res.analytical_disruption_curve) == 4
    assert sweep_res.elapsed_ms >= 0.0

    # Grid > 400 points should raise 422 HTTPException
    oversized = BatchSweepRequest(
        angles_deg=list(range(25)),
        v_mutual_values=[1.0 + i * 0.2 for i in range(25)],
    )
    with pytest.raises(HTTPException) as exc_info:
        predict_batch(oversized)
    assert exc_info.value.status_code == 422


def test_benchmarks_lookup_endpoint() -> None:
    summary = get_benchmarks(
        target_mass=0.9,
        projectile_mass=0.13,
        impact_angle_deg=45.0,
        v_mutual=1.2,
        target_core_fraction=0.3,
    )
    assert summary.total_benchmark_rows >= 85_000
    assert summary.nearest_sph_match is not None
    assert summary.nearest_ls_match is not None


def test_sbdb_parsing_and_sanitization(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify JPL SBDB JSON parsing from GM without making external network calls."""
    class _FakeResp:
        def raise_for_status(self) -> None:
            return None

        def json(self) -> dict:
            return {
                "object": {
                    "spkid": "2000001",
                    "fullname": "1 Ceres (A801 AA)",
                    "shortname": "1 Ceres",
                    "kind": "ma",
                    "orbit_class": {"name": "Main-belt Asteroid"},
                },
                "phys_par": [
                    {"name": "diameter", "value": "939.4"},
                    {"name": "density", "value": "2.162"},
                    {"name": "GM", "value": "62.6284"},
                    {"name": "albedo", "value": "0.09"},
                ],
            }

    sbdb._SBDB_CACHE.clear()
    monkeypatch.setattr(sbdb.requests, "get", lambda *a, **kw: _FakeResp())

    res = sbdb.search_sbdb_bodies("Ceres")
    assert res.count == 1
    assert res.bodies[0].spkid == "2000001"
    assert res.bodies[0].mass_earth == pytest.approx(0.0001571, rel=1e-2)

    # Disallowed characters should fail regex sanitization and fall back cleanly
    unsafe_rec, cached = sbdb._fetch_single_sbdb("Ceres; DROP TABLE")
    assert unsafe_rec is None and cached is False


def _assert_prediction_conservation(req: PredictRequest, res) -> None:
    import math

    m_tot = req.target_mass + req.projectile_mass
    fe_init = (
        req.target_core_fraction * req.target_mass
        + req.projectile_core_fraction * req.projectile_mass
    )
    si_init = m_tot - fe_init
    debris_mass = m_tot * res.debris_mass_fraction
    reconstructed_total = res.largest_remnant_mass + res.second_remnant_mass + debris_mass

    assert math.isfinite(res.largest_remnant_mass)
    assert math.isfinite(res.second_remnant_mass)
    assert math.isfinite(res.debris_mass_fraction)
    assert math.isfinite(res.post_impact_core_fraction)
    assert math.isfinite(res.debris_disk_mass)
    assert math.isfinite(res.volatile_retention_fraction)

    assert pytest.approx(sum(res.regime_probabilities.values()), abs=1e-2) == 1.0
    assert 0.0 <= res.second_remnant_mass <= res.largest_remnant_mass <= m_tot
    assert 0.0 <= res.debris_mass_fraction <= 1.0
    assert 0.0 <= res.post_impact_core_fraction <= 1.0
    assert reconstructed_total == pytest.approx(m_tot, rel=1e-4, abs=1e-5)

    assert 0.0 <= res.debris_disk_mass_ratio <= res.debris_mass_fraction + 1e-6
    assert 0.0 <= res.debris_disk_mass <= debris_mass + 1e-5
    assert 0.0 <= res.volatile_retention_fraction <= 1.0

    assert 0.0 <= res.remnant_mass_ci_low <= res.largest_remnant_mass <= res.remnant_mass_ci_high <= m_tot + 1e-6
    assert 0.0 <= res.core_fraction_ci_low <= res.post_impact_core_fraction <= res.core_fraction_ci_high <= 1.0

    if res.largest_remnant_mass > 1e-6:
        fe_lr = res.post_impact_core_fraction * res.largest_remnant_mass
        si_lr = (1.0 - res.post_impact_core_fraction) * res.largest_remnant_mass
        assert fe_lr <= fe_init + 1e-5
        assert si_lr <= si_init + 1e-5


def test_conservation_across_presets_regimes_and_random_inputs() -> None:
    """Verify mass, remnant ordering, iron/silicate, disk, and CI invariants broadly."""
    import random

    for preset in presets().presets:
        req = PredictRequest(
            target_mass=preset.target_mass,
            projectile_mass=preset.projectile_mass,
            impact_velocity_kms=preset.impact_velocity_kms,
            impact_angle_deg=preset.impact_angle_deg,
            target_core_fraction=preset.target_core_fraction,
            projectile_core_fraction=preset.projectile_core_fraction,
        )
        _assert_prediction_conservation(req, predict(req))

    # Representative cases across all 4 regimes + extreme bounds
    representative = [
        PredictRequest(target_mass=1.0, projectile_mass=0.25, impact_velocity_kms=11.0, impact_angle_deg=5.0, target_core_fraction=0.10, projectile_core_fraction=0.10),
        PredictRequest(target_mass=1.0, projectile_mass=0.25, impact_velocity_kms=18.0, impact_angle_deg=45.0, target_core_fraction=0.35, projectile_core_fraction=0.45),
        PredictRequest(target_mass=1.0, projectile_mass=0.40, impact_velocity_kms=22.0, impact_angle_deg=72.0, target_core_fraction=0.30, projectile_core_fraction=0.30),
        PredictRequest(target_mass=0.11, projectile_mass=0.04, impact_velocity_kms=60.0, impact_angle_deg=15.0, target_core_fraction=0.80, projectile_core_fraction=0.80),
        PredictRequest(target_mass=0.001, projectile_mass=0.0001, impact_velocity_kms=1.0, impact_angle_deg=0.0, target_core_fraction=0.05, projectile_core_fraction=0.95),
        PredictRequest(target_mass=50.0, projectile_mass=50.0, impact_velocity_kms=200.0, impact_angle_deg=90.0, target_core_fraction=0.95, projectile_core_fraction=0.05),
    ]
    for req in representative:
        _assert_prediction_conservation(req, predict(req))

    rng = random.Random(42)
    for _ in range(40):
        m1 = 10 ** rng.uniform(-3.0, 1.5)
        m2 = 10 ** rng.uniform(-4.0, 1.5)
        req = PredictRequest(
            target_mass=round(m1, 5),
            projectile_mass=round(m2, 5),
            impact_velocity_kms=round(rng.uniform(1.0, 120.0), 2),
            impact_angle_deg=round(rng.uniform(0.0, 90.0), 1),
            orbital_inclination_deg=round(rng.uniform(-90.0, 90.0), 1),
            target_obliquity_deg=round(rng.uniform(0.0, 180.0), 1),
            projectile_obliquity_deg=round(rng.uniform(0.0, 180.0), 1),
            target_spin_crit=round(rng.uniform(-1.0, 1.0), 2),
            target_core_fraction=round(rng.uniform(0.05, 0.95), 2),
            projectile_core_fraction=round(rng.uniform(0.05, 0.95), 2),
        )
        _assert_prediction_conservation(req, predict(req))
