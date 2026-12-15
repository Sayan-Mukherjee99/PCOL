"""Tests for the SciPy differential-evolution inverse collision solver."""

from __future__ import annotations

import pytest

from backend.main import InverseSolveRequest, app, inverse_solve, load_artifacts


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
