"""Unit tests for Leinhardt & Stewart (2012) scaling laws, conservation checks, and benchmark grids."""

from __future__ import annotations

import math
from pathlib import Path

import pandas as pd
import pytest

from backend.benchmarks import BenchmarkStore
from backend.physics import (
    compute_disruption_boundary_curve,
    compute_leinhardt_stewart_metrics,
    compute_mutual_escape_velocity,
)

DATA_DIR = Path(__file__).resolve().parents[1] / "data"


def test_mutual_escape_velocity_earth_scaling() -> None:
    """Two small bodies merging to ~1 M_earth should produce physically consistent v_esc."""
    v_esc = compute_mutual_escape_velocity(0.9, 0.13)
    assert 9.0 < v_esc < 11.5


def test_leinhardt_stewart_monotonicity_in_velocity_and_angle() -> None:
    """Higher velocity raises Q_R and lowers remnant ratio; steeper grazing increases Q*_RD."""
    low_v = compute_leinhardt_stewart_metrics(1.0, 0.2, 12.0, 15.0)
    high_v = compute_leinhardt_stewart_metrics(1.0, 0.2, 48.0, 15.0)
    assert high_v.q_r_j_kg > low_v.q_r_j_kg
    assert high_v.energy_ratio > low_v.energy_ratio
    assert high_v.analytical_remnant_mass_ratio <= low_v.analytical_remnant_mass_ratio

    head_on = compute_leinhardt_stewart_metrics(1.0, 0.2, 25.0, 5.0)
    grazing = compute_leinhardt_stewart_metrics(1.0, 0.2, 25.0, 65.0)
    assert grazing.q_rd_star_j_kg >= head_on.q_rd_star_j_kg


def test_bounds_for_disk_mass_and_volatile_retention() -> None:
    """Circumplanetary disk ratio, remnant mass ratio, and volatile retention stay in physical bounds."""
    for angle in (0.0, 20.0, 45.0, 75.0):
        for vel in (8.0, 20.0, 50.0):
            res = compute_leinhardt_stewart_metrics(1.0, 0.25, vel, angle, initial_core_fraction=0.3)
            assert 0.0 <= res.analytical_remnant_mass_ratio <= 1.0
            assert 0.0 <= res.debris_disk_mass_ratio <= 0.25
            assert 0.0 <= res.volatile_retention_fraction <= 1.0
            assert math.isclose(res.debris_disk_mass, res.debris_disk_mass_ratio * 1.25, rel_tol=1e-4, abs_tol=1e-5)


def test_disruption_boundary_curve_increases_with_obliquity() -> None:
    curve = compute_disruption_boundary_curve(0.9, 0.13)
    assert len(curve) == 10
    assert curve[-1]["v_mutual"] > curve[0]["v_mutual"]


def test_benchmark_grids_loaded_and_calibrated() -> None:
    """Verify both generated grids exceed 85,000 rows and match live physics equations."""
    sph_path = DATA_DIR / "sph_extended_phase_grid.csv"
    ls_path = DATA_DIR / "leinhardt_stewart_benchmark_grid.csv"
    assert sph_path.exists()
    assert ls_path.exists()

    store = BenchmarkStore.load(DATA_DIR)
    assert store.total_rows >= 85_000
    assert len(store.sph_df) == 51_840
    assert len(store.ls_df) == 54_000

    # Cross-check a sample row from the L&S grid against compute_leinhardt_stewart_metrics
    sample = store.ls_df.iloc[1234]
    recomputed = compute_leinhardt_stewart_metrics(
        float(sample["M_tar"]),
        float(sample["M_imp"]),
        float(sample["v_imp_kms"]),
        float(sample["impact_angle_deg"]),
        initial_core_fraction=float(sample["initial_core_fraction"]),
    )
    assert recomputed.energy_ratio == pytest.approx(float(sample["energy_ratio"]), rel=1e-2, abs=1e-3)
    assert recomputed.analytical_remnant_mass_ratio == pytest.approx(
        float(sample["analytical_remnant_mass_ratio"]), rel=1e-2, abs=1e-3
    )

    # Nearest lookup check
    nearest_sph, nearest_ls = store.lookup(1.0, 0.2, 45.0, 1.3, 0.3)
    assert nearest_sph is not None and "predicted_regime" in nearest_sph
    assert nearest_ls is not None and "q_rd_star_j_kg" in nearest_ls
