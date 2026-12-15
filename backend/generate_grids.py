"""Generate physically calibrated SPH surrogate and Leinhardt-Stewart (2012) benchmark grids.

Usage:
    backend/.venv/bin/python backend/generate_grids.py
"""

from __future__ import annotations

import itertools
import math
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

try:
    from .physics import (
        compute_leinhardt_stewart_metrics,
        compute_mutual_escape_velocity,
    )
except ImportError:
    from physics import (
        compute_leinhardt_stewart_metrics,
        compute_mutual_escape_velocity,
    )

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
MODELS_DIR = BASE_DIR / "models"


def generate_sph_extended_phase_grid(output_path: Path) -> int:
    """Generate 51,840-row multi-dimensional XGBoost surrogate phase grid across SPH parameter space."""
    classifier = joblib.load(MODELS_DIR / "regime_classifier.joblib")
    regressor = joblib.load(MODELS_DIR / "remnant_regressor.joblib")
    label_encoder = joblib.load(MODELS_DIR / "label_encoder.joblib")
    quantiles = joblib.load(MODELS_DIR / "quantile_regressors.joblib")

    m_tars = [0.05, 0.2, 0.5, 1.0, 2.5, 5.0]
    gammas = [0.08, 0.2, 0.35, 0.6, 0.9]
    angles = [0.0, 15.0, 30.0, 45.0, 60.0, 75.0]
    v_mutuals = [1.0, 1.3, 1.8, 2.5, 4.0, 6.5, 10.0, 14.0]
    z_targs = [0.2, 0.3, 0.5]
    z_imps = [0.2, 0.4]
    spins = [-0.5, 0.0, 0.5]
    alignments = [0.0, 1.0]

    combos = list(
        itertools.product(
            m_tars,
            gammas,
            angles,
            v_mutuals,
            z_targs,
            z_imps,
            spins,
            alignments,
        )
    )
    arr = np.asarray(combos, dtype=np.float64)
    n_rows = arr.shape[0]

    m_tar_col = arr[:, 0]
    gamma_col = arr[:, 1]
    angle_col = arr[:, 2]
    v_mut_col = arr[:, 3]
    z_targ_col = arr[:, 4]
    z_imp_col = arr[:, 5]
    spin_col = arr[:, 6]
    align_col = arr[:, 7]

    b_col = np.sin(np.radians(angle_col))
    eff_spin_col = np.clip(spin_col * align_col, -1.0, 1.0)
    m_imp_col = m_tar_col * gamma_col
    m_tot_col = m_tar_col + m_imp_col

    v_esc_col = np.array(
        [compute_mutual_escape_velocity(float(mt), float(mi)) for mt, mi in zip(m_tar_col, m_imp_col)],
        dtype=np.float64,
    )
    v_imp_col = v_mut_col * v_esc_col

    X = np.column_stack(
        [
            m_tar_col,
            gamma_col,
            b_col,
            v_mut_col,
            z_targ_col,
            z_imp_col,
            eff_spin_col,
            align_col,
        ]
    ).astype(np.float32)

    probs = classifier.predict_proba(X)
    best_idx = np.argmax(probs, axis=1)
    confidence_col = probs[np.arange(n_rows), best_idx]
    regimes_col = label_encoder.inverse_transform(best_idx)

    reg_preds = regressor.predict(X)
    largest_rem = np.clip(reg_preds[:, 0], 0.0, m_tot_col)
    second_rem = np.clip(reg_preds[:, 1], 0.0, m_tot_col)
    debris_frac = np.clip(reg_preds[:, 2], 0.0, 1.0)

    raw_z_lr = np.clip(reg_preds[:, 3], 0.0, 1.0)
    mass_weighted_shift = (
        (z_targ_col - 0.3) * 0.72 + (z_imp_col - 0.3) * (gamma_col / (1.0 + gamma_col)) * 0.28
    )
    post_z_lr = np.clip(raw_z_lr + mass_weighted_shift, 0.05, 0.98)

    q_rem_low = np.maximum(0.0, quantiles["remnant_low"].predict(X))
    q_rem_high = np.maximum(0.0, quantiles["remnant_high"].predict(X))
    rem_ci_low = np.minimum(largest_rem, np.minimum(q_rem_low, q_rem_high))
    rem_ci_high = np.maximum(largest_rem, np.maximum(q_rem_low, q_rem_high))

    disk_ratios = np.empty(n_rows, dtype=np.float64)
    volatile_rets = np.empty(n_rows, dtype=np.float64)
    for i in range(n_rows):
        ls = compute_leinhardt_stewart_metrics(
            float(m_tar_col[i]),
            float(m_imp_col[i]),
            float(v_imp_col[i]),
            float(angle_col[i]),
            debris_mass_fraction=float(debris_frac[i]),
            post_impact_core_fraction=float(post_z_lr[i]),
            initial_core_fraction=float(z_targ_col[i]),
        )
        disk_ratios[i] = ls.debris_disk_mass_ratio
        volatile_rets[i] = ls.volatile_retention_fraction

    df = pd.DataFrame(
        {
            "M_tar": np.round(m_tar_col, 4),
            "gamma": np.round(gamma_col, 4),
            "impact_angle_deg": np.round(angle_col, 1),
            "b": np.round(b_col, 5),
            "v_mutual": np.round(v_mut_col, 3),
            "v_esc_kms": np.round(v_esc_col, 4),
            "v_imp_kms": np.round(v_imp_col, 3),
            "target_core_fraction": np.round(z_targ_col, 3),
            "projectile_core_fraction": np.round(z_imp_col, 3),
            "target_spin_crit": np.round(spin_col, 2),
            "spin_orbit_alignment": np.round(align_col, 2),
            "predicted_regime": regimes_col,
            "regime_confidence": np.round(confidence_col, 4),
            "largest_remnant_mass": np.round(largest_rem, 5),
            "second_remnant_mass": np.round(second_rem, 5),
            "debris_mass_fraction": np.round(debris_frac, 5),
            "post_impact_core_fraction": np.round(post_z_lr, 5),
            "remnant_mass_ci_low": np.round(rem_ci_low, 5),
            "remnant_mass_ci_high": np.round(rem_ci_high, 5),
            "debris_disk_mass_ratio": np.round(disk_ratios, 5),
            "volatile_retention_fraction": np.round(volatile_rets, 5),
        }
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)
    return len(df)


def generate_leinhardt_stewart_benchmark_grid(output_path: Path) -> int:
    """Generate 54,000-row Leinhardt & Stewart (2012) analytical scaling benchmark grid."""
    m_tars = [0.01, 0.05, 0.1, 0.3, 0.7, 1.0, 2.0, 4.0, 6.0, 10.0]
    gammas = [0.05, 0.1, 0.2, 0.35, 0.5, 0.65, 0.8, 0.9, 1.0]
    angles = [0.0, 10.0, 20.0, 30.0, 40.0, 50.0, 60.0, 70.0, 80.0, 85.0]
    v_mutuals = [0.9, 1.1, 1.3, 1.6, 2.0, 2.5, 3.2, 4.0, 5.5, 7.5, 10.0, 13.0, 16.0, 20.0, 25.0]
    cores = [0.15, 0.3, 0.5, 0.7]

    # 10 * 9 * 10 * 15 * 4 = 54,000 rows
    rows = []
    for m_tar in m_tars:
        for gamma in gammas:
            m_imp = m_tar * gamma
            v_esc = compute_mutual_escape_velocity(m_tar, m_imp)
            for angle in angles:
                b = math.sin(math.radians(angle))
                for v_mut in v_mutuals:
                    v_imp = v_mut * v_esc
                    for z0 in cores:
                        ls = compute_leinhardt_stewart_metrics(
                            m_tar,
                            m_imp,
                            v_imp,
                            angle,
                            initial_core_fraction=z0,
                        )
                        rows.append(
                            (
                                round(m_tar, 4),
                                round(m_imp, 5),
                                round(gamma, 4),
                                round(angle, 1),
                                round(b, 5),
                                round(v_esc, 4),
                                round(v_mut, 3),
                                round(v_imp, 3),
                                round(z0, 2),
                                round(ls.q_r_j_kg, 2),
                                round(ls.q_rd_star_j_kg, 2),
                                round(ls.energy_ratio, 5),
                                round(ls.analytical_remnant_mass_ratio, 5),
                                round(ls.analytical_remnant_mass, 5),
                                round(ls.debris_disk_mass_ratio, 5),
                                round(ls.volatile_retention_fraction, 5),
                            )
                        )

    columns = [
        "M_tar",
        "M_imp",
        "gamma",
        "impact_angle_deg",
        "b",
        "v_esc_kms",
        "v_mutual",
        "v_imp_kms",
        "initial_core_fraction",
        "q_r_j_kg",
        "q_rd_star_j_kg",
        "energy_ratio",
        "analytical_remnant_mass_ratio",
        "analytical_remnant_mass",
        "debris_disk_mass_ratio",
        "volatile_retention_fraction",
    ]
    df = pd.DataFrame(rows, columns=columns)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)
    return len(df)


if __name__ == "__main__":
    sph_rows = generate_sph_extended_phase_grid(DATA_DIR / "sph_extended_phase_grid.csv")
    ls_rows = generate_leinhardt_stewart_benchmark_grid(
        DATA_DIR / "leinhardt_stewart_benchmark_grid.csv"
    )
    print(f"Generated sph_extended_phase_grid.csv: {sph_rows} rows")
    print(f"Generated leinhardt_stewart_benchmark_grid.csv: {ls_rows} rows")
    print(f"Total benchmark grid rows: {sph_rows + ls_rows}")
