"""Tests for the SciPy differential-evolution inverse collision solver."""

from __future__ import annotations

import pytest

from backend.main import (
    InverseSolveRequest,
    PredictRequest,
    app,
    inverse_solve,
    load_artifacts,
    predict,
)


@pytest.fixture(scope="module", autouse=True)
def _init_models() -> None:
    load_artifacts(app)


def test_inverse_solve_mercury_reconstruction() -> None:
    """Solver should return distinct pre-collision candidates within the time budget."""
    req = InverseSolveRequest(
        target_remnant_mass=0.055,
        target_core_fraction=0.70,
        max_time_sec=1.6,
    )
    res = inverse_solve(req)

    assert len(res.candidates) >= 1
    assert len(res.candidates) <= 3
    assert res.elapsed_ms < 2500.0

    ranks = [c.rank for c in res.candidates]
    assert ranks == list(range(1, len(res.candidates) + 1))

    top = res.candidates[0]
    assert 0.01 <= top.target_mass <= 10.0
    assert 0.001 <= top.projectile_mass <= top.target_mass * 1.05
    assert 1.0 <= top.impact_velocity_kms <= 90.0
    assert 0.0 <= top.impact_angle_deg <= 89.0
    assert 0.0 <= top.predicted_core_fraction <= 1.0
    assert top.residual_error >= 0.0


def test_inverse_solve_with_preferred_regime() -> None:
    req = InverseSolveRequest(
        target_remnant_mass=1.0,
        target_core_fraction=0.32,
        preferred_regime="Partial Accretion",
        max_time_sec=1.4,
    )
    res = inverse_solve(req)
    assert len(res.candidates) >= 1
    assert all(c.predicted_remnant_mass >= 0.0 for c in res.candidates)


def test_inverse_candidates_match_forward_predict() -> None:
    """Loading an inverse candidate into forward /predict should reproduce its outcome."""
    res = inverse_solve(
        InverseSolveRequest(
            target_remnant_mass=0.055,
            target_core_fraction=0.70,
            preferred_regime="Catastrophic Disruption",
            max_time_sec=1.5,
        )
    )
    assert len(res.candidates) >= 1
    for cand in res.candidates:
        fwd = predict(
            PredictRequest(
                target_mass=cand.target_mass,
                projectile_mass=cand.projectile_mass,
                impact_velocity_kms=cand.impact_velocity_kms,
                impact_angle_deg=cand.impact_angle_deg,
                orbital_inclination_deg=cand.orbital_inclination_deg,
                target_obliquity_deg=cand.target_obliquity_deg,
                projectile_obliquity_deg=cand.projectile_obliquity_deg,
                target_spin_crit=cand.target_spin_crit,
                target_core_fraction=cand.target_core_fraction,
                projectile_core_fraction=cand.projectile_core_fraction,
            )
        )
        assert fwd.regime == cand.predicted_regime
        assert fwd.largest_remnant_mass == pytest.approx(cand.predicted_remnant_mass, abs=1e-3)
        assert fwd.post_impact_core_fraction == pytest.approx(cand.predicted_core_fraction, abs=1e-3)
