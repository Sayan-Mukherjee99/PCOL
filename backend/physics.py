"""Analytical giant-impact scaling laws (Leinhardt & Stewart 2012) and volatile/disk estimators."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

# Physical constants in SI units
G_SI = 6.67430e-11
M_EARTH_KG = 5.9722e24
R_EARTH_M = 6.371e6
EARTH_ESCAPE_VELOCITY_KMS = 11.186
BULK_DENSITY_SI = 5514.0  # Earth-like rocky/iron mean density (kg/m^3)

# Leinhardt & Stewart (2012) gravity-regime planetary disruption parameters
LS_C_STAR = 1.9
LS_MU_BAR = 0.37


@dataclass(frozen=True)
class AnalyticalScalingResult:
    v_esc_kms: float
    v_mutual: float
    gamma: float
    impact_parameter_b: float
    q_r_j_kg: float
    q_rd_star_j_kg: float
    energy_ratio: float
    analytical_remnant_mass_ratio: float
    analytical_remnant_mass: float
    debris_disk_mass_ratio: float
    debris_disk_mass: float
    volatile_retention_fraction: float


def compute_mutual_escape_velocity(m_tar: float, m_imp: float) -> float:
    """Compute mutual escape velocity (km/s) using Earth-like bulk density scaling R ~ M^(1/3)."""
    safe_tar = max(1e-6, m_tar)
    safe_imp = max(1e-6, m_imp)
    return EARTH_ESCAPE_VELOCITY_KMS * math.sqrt(
        (safe_tar + safe_imp)
        / (math.pow(safe_tar, 1.0 / 3.0) + math.pow(safe_imp, 1.0 / 3.0))
    )


def compute_leinhardt_stewart_metrics(
    m_tar_earth: float,
    m_imp_earth: float,
    v_imp_kms: float,
    impact_angle_deg: float,
    *,
    debris_mass_fraction: float | None = None,
    post_impact_core_fraction: float | None = None,
    initial_core_fraction: float = 0.3,
) -> AnalyticalScalingResult:
    """Evaluate exact Leinhardt & Stewart (2012) Q*_RD, analytical M_lr/M_tot, disk mass, and volatile retention."""
    m1_kg = max(1e-6, m_tar_earth) * M_EARTH_KG
    m2_kg = max(1e-6, m_imp_earth) * M_EARTH_KG
    m_tot_kg = m1_kg + m2_kg
    m_tot_earth = max(1e-6, m_tar_earth + m_imp_earth)

    gamma = m_imp_earth / max(1e-6, m_tar_earth)
    b = math.sin(math.radians(max(0.0, min(90.0, impact_angle_deg))))
    v_esc_kms = compute_mutual_escape_velocity(m_tar_earth, m_imp_earth)
    v_mutual = v_imp_kms / max(1e-6, v_esc_kms)

    # Reduced mass and specific impact energy Q_R (J/kg)
    mu_kg = (m1_kg * m2_kg) / m_tot_kg
    v_imp_ms = max(0.0, v_imp_kms) * 1000.0
    q_r = 0.5 * (mu_kg * v_imp_ms * v_imp_ms) / m_tot_kg

    # Combined spherical radius R_C1 at reference density rho_1
    r_c1 = math.pow((3.0 * m_tot_kg) / (4.0 * math.pi * BULK_DENSITY_SI), 1.0 / 3.0)
    r1 = R_EARTH_M * math.pow(max(1e-6, m_tar_earth), 1.0 / 3.0)
    r2 = R_EARTH_M * math.pow(max(1e-6, m_imp_earth), 1.0 / 3.0)

    # Head-on equal-mass catastrophic disruption energy (L&S 2012 Eq. 28)
    q_rd_eq1 = LS_C_STAR * (4.0 / 5.0) * math.pi * BULK_DENSITY_SI * G_SI * (r_c1 * r_c1)

    # Mass-ratio scaling factor (L&S 2012 Eq. 23)
    gamma_factor = math.pow((1.0 + gamma) ** 2 / max(1e-6, 4.0 * gamma), (2.0 / (3.0 * LS_MU_BAR)) - 1.0)
    q_rd_0 = q_rd_eq1 * gamma_factor

    # Interacting mass fraction alpha for oblique impacts (L&S 2012 Eq. 11)
    l_overlap = (r1 + r2) * (1.0 - b)
    if l_overlap <= 0.0:
        alpha = 0.02
    elif l_overlap >= 2.0 * r2:
        alpha = 1.0
    else:
        alpha = max(0.02, min(1.0, (3.0 * r2 * l_overlap * l_overlap - l_overlap ** 3) / (4.0 * (r2 ** 3))))

    mu_alpha = (alpha * m1_kg * m2_kg) / (m1_kg + alpha * m2_kg)
    oblique_exponent = 2.0 - 1.5 * LS_MU_BAR
    q_rd_star = q_rd_0 * math.pow(max(1.0, mu_kg / max(1e-12, mu_alpha)), oblique_exponent)

    energy_ratio = q_r / max(1e-6, q_rd_star)

    # Analytical largest remnant mass ratio (L&S 2012 Eqs. 5 & 44)
    b_crit = r1 / (r1 + r2)
    if b > b_crit and v_mutual > 1.05 and energy_ratio < 1.8:
        # Grazing hit-and-run regime: target retains most mass minus modest tidal erosion
        m_lr_ratio = max(0.0, min(1.0, (1.0 / (1.0 + gamma)) * (1.0 - 0.14 * min(2.0, energy_ratio))))
    elif energy_ratio < 1.8:
        m_lr_ratio = max(0.0, min(1.0, 1.0 - 0.5 * energy_ratio))
    else:
        # Super-catastrophic power law: M_lr / M_tot = (0.1 / 1.8^-1.5) * (Q_R / Q*_RD)^-1.5
        m_lr_ratio = max(0.0, min(1.0, 0.1 * math.pow(energy_ratio / 1.8, -1.5)))

    m_lr_analytical = m_lr_ratio * m_tot_earth

    # Circumplanetary debris disk mass (Cambioni et al. / Canup scaling)
    # Peaks for oblique giant impacts (sin(2*theta), moderate gamma, v_mutual ~ 1.0-2.2)
    theta_rad = math.radians(max(0.0, min(90.0, impact_angle_deg)))
    obliquity_coupling = math.sin(2.0 * theta_rad)
    mass_coupling = gamma / math.pow(1.0 + gamma, 2.0)
    energy_window = math.sqrt(min(2.0, max(0.005, energy_ratio))) * math.exp(
        -0.4 * max(0.0, energy_ratio - 0.9)
    )
    available_non_remnant = (
        max(0.0, min(1.0, debris_mass_fraction))
        if debris_mass_fraction is not None
        else max(0.0, 1.0 - m_lr_ratio)
    )
    disk_ratio = max(
        0.0,
        min(
            0.25,
            available_non_remnant,
            0.45 * mass_coupling * (0.2 + 0.8 * obliquity_coupling) * energy_window,
        ),
    )
    disk_mass = disk_ratio * m_tot_earth

    # Volatile / water retention fraction (Emsenhuber et al. / shock vaporization scaling)
    effective_debris = debris_mass_fraction if debris_mass_fraction is not None else max(0.0, 1.0 - m_lr_ratio)
    effective_core = post_impact_core_fraction if post_impact_core_fraction is not None else initial_core_fraction
    core_enrichment_penalty = max(0.0, effective_core - initial_core_fraction)
    volatile_retention = math.exp(-0.85 * min(4.0, energy_ratio)) * (1.0 - 0.65 * min(1.0, effective_debris)) * (
        1.0 - 0.45 * min(1.0, core_enrichment_penalty)
    )
    volatile_retention = max(0.0, min(1.0, volatile_retention))

    return AnalyticalScalingResult(
        v_esc_kms=round(v_esc_kms, 6),
        v_mutual=round(v_mutual, 6),
        gamma=round(gamma, 6),
        impact_parameter_b=round(b, 6),
        q_r_j_kg=float(q_r),
        q_rd_star_j_kg=float(q_rd_star),
        energy_ratio=round(energy_ratio, 6),
        analytical_remnant_mass_ratio=round(m_lr_ratio, 6),
        analytical_remnant_mass=round(m_lr_analytical, 6),
        debris_disk_mass_ratio=round(disk_ratio, 6),
        debris_disk_mass=round(disk_mass, 6),
        volatile_retention_fraction=round(volatile_retention, 6),
    )


def compute_disruption_boundary_curve(
    m_tar_earth: float,
    m_imp_earth: float,
    angles_deg: list[float] | None = None,
) -> list[dict[str, float]]:
    """Compute the analytical Leinhardt & Stewart (2012) Q_R = Q*_RD boundary curve v/v_esc vs angle."""
    if angles_deg is None:
        angles_deg = [0, 10, 20, 30, 40, 50, 60, 70, 80, 89]

    m1_kg = max(1e-6, m_tar_earth) * M_EARTH_KG
    m2_kg = max(1e-6, m_imp_earth) * M_EARTH_KG
    m_tot_kg = m1_kg + m2_kg
    mu_kg = (m1_kg * m2_kg) / m_tot_kg
    v_esc_ms = compute_mutual_escape_velocity(m_tar_earth, m_imp_earth) * 1000.0

    points: list[dict[str, float]] = []
    for angle in angles_deg:
        scaling = compute_leinhardt_stewart_metrics(m_tar_earth, m_imp_earth, 15.0, float(angle))
        # Solve 0.5 * mu * v^2 / m_tot = Q*_RD  =>  v = sqrt(2 * m_tot * Q*_RD / mu)
        v_crit_ms = math.sqrt((2.0 * m_tot_kg * scaling.q_rd_star_j_kg) / max(1e-12, mu_kg))
        v_ratio = v_crit_ms / max(1e-6, v_esc_ms)
        points.append({
            "impact_angle_deg": float(angle),
            "v_mutual": round(v_ratio, 4),
        })
    return points


def reconcile_collision_outputs(
    m_tar: np.ndarray,
    m_imp: np.ndarray,
    b: np.ndarray,
    reg_preds: np.ndarray,
    z_tar: np.ndarray,
    z_imp: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Enforce mass, remnant-ordering, and iron/silicate conservation on surrogate outputs.

    Anchors total surviving planetary mass to ``(1 - f_debris) * M_tot`` because the
    dimensionless ``debris_mass_fraction`` target is scale-invariant across 4+ orders of
    magnitude in target mass (validation R^2 = 0.9942), distributes surviving mass
    proportionally between ``M_lr`` and ``M_slr`` while enforcing ``M_lr >= M_slr >= 0``,
    and bounds ``Z_lr`` by initial iron and silicate inventories.

    Returns ``(m_lr, m_slr, f_debris, z_lr, z_low, z_high)``.
    """
    m_tar_arr = np.asarray(m_tar, dtype=np.float64)
    m_imp_arr = np.asarray(m_imp, dtype=np.float64)
    b_arr = np.asarray(b, dtype=np.float64)
    preds = np.asarray(reg_preds, dtype=np.float64)
    z_tar_arr = np.asarray(z_tar, dtype=np.float64)
    z_imp_arr = np.asarray(z_imp, dtype=np.float64)

    m_tot = m_tar_arr + m_imp_arr
    gamma = m_imp_arr / np.maximum(1e-12, m_tar_arr)

    f_debris = np.clip(preds[:, 2], 0.0, 1.0)
    m_surv = (1.0 - f_debris) * m_tot

    m1_raw = np.maximum(0.0, preds[:, 0])
    m2_raw = np.maximum(0.0, preds[:, 1])
    rem_sum = m1_raw + m2_raw
    w1 = np.where(rem_sum > 1e-12, m1_raw / np.maximum(1e-12, rem_sum), 1.0)

    m_lr = w1 * m_surv
    m_slr = (1.0 - w1) * m_surv
    swap = m_slr > m_lr
    if np.any(swap):
        m_lr, m_slr = np.where(swap, m_slr, m_lr), np.where(swap, m_lr, m_slr)

    fe_init = z_tar_arr * m_tar_arr + z_imp_arr * m_imp_arr
    si_init = m_tot - fe_init

    base_z = np.clip(preds[:, 3], 0.0, 1.0) if preds.shape[1] >= 4 else z_tar_arr
    # SPH training datasets span target_core_fraction in [0.30, 0.50]; preserve linear
    # sensitivity outside that support before applying physical Fe/Si bounds.
    oob_offset = np.minimum(0.0, z_tar_arr - 0.30) + np.maximum(0.0, z_tar_arr - 0.50)
    z_shift = (z_imp_arr - z_tar_arr) * (gamma / (1.0 + gamma)) * (1.0 - 0.5 * b_arr)
    z_unconstrained = np.clip(base_z + oob_offset + z_shift, 0.0, 1.0)

    has_remnant = m_lr > 1e-9
    safe_m_lr = np.maximum(1e-12, m_lr)
    z_low = np.where(has_remnant, np.maximum(0.0, 1.0 - si_init / safe_m_lr), 0.0)
    z_high = np.where(has_remnant, np.minimum(1.0, fe_init / safe_m_lr), 1.0)
    # Guard floating-point rounding inversion when m_lr == m_tot
    z_high = np.maximum(z_low, z_high)
    z_lr = np.where(has_remnant, np.clip(z_unconstrained, z_low, z_high), z_unconstrained)

    return m_lr, m_slr, f_debris, z_lr, z_low, z_high
