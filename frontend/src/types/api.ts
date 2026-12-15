export interface PredictRequest {
  target_mass: number;
  projectile_mass: number;
  impact_velocity_kms: number;
  impact_angle_deg: number;
  orbital_inclination_deg: number;
  target_obliquity_deg: number;
  projectile_obliquity_deg: number;
  target_spin_crit: number;
  target_core_fraction: number;
  projectile_core_fraction: number;
}

export interface FeatureAttribution {
  feature: string;
  label: string;
  contribution_pct: number;
  shap_value: number;
}

export interface PredictResponse {
  regime: string;
  regime_probabilities: Record<string, number>;
  largest_remnant_mass: number;
  second_remnant_mass: number;
  debris_mass_fraction: number;
  post_impact_core_fraction: number;
  largest_remnant_iron_fraction: number;
  super_mercury_candidate: boolean;
  net_angular_momentum_ratio: number;
  escape_velocity_kms: number;
  v_mutual: number;
  impact_parameter_b: number;
  gamma: number;
  is_extrapolated: boolean;
  feature_attributions: FeatureAttribution[];
  analytical_q_r_j_kg: number;
  analytical_q_rd_star_j_kg: number;
  analytical_energy_ratio: number;
  analytical_remnant_mass_ratio: number;
  analytical_remnant_mass: number;
  debris_disk_mass_ratio: number;
  debris_disk_mass: number;
  volatile_retention_fraction: number;
  remnant_mass_ci_low: number;
  remnant_mass_ci_high: number;
  core_fraction_ci_low: number;
  core_fraction_ci_high: number;
}

export interface PresetScenario {
  id: string;
  name: string;
  short_label?: string;
  description: string;
  target_mass: number;
  projectile_mass: number;
  impact_velocity_kms: number;
  impact_angle_deg: number;
  orbital_inclination_deg: number;
  target_obliquity_deg: number;
  projectile_obliquity_deg: number;
  target_spin_crit: number;
  target_core_fraction: number;
  projectile_core_fraction: number;
}

export interface PresetsResponse {
  presets: PresetScenario[];
}

export interface HealthResponse {
  status: string;
  dataset_source: string;
  row_count: number;
  validation_metrics: {
    validation_accuracy: number;
    r2_scores: {
      overall_mean: number;
      largest_remnant_mass: number;
      second_remnant_mass: number;
      debris_mass_fraction: number;
      largest_remnant_iron_fraction?: number;
      post_impact_core_fraction?: number;
    };
    quantile_80_coverage?: {
      largest_remnant_mass: number;
      post_impact_core_fraction: number;
    };
    train_row_count: number;
    validation_row_count: number;
    regime_classes: string[];
    dataset_files?: string[];
    trained_at_utc: string;
  };
}

export interface ExoplanetRecord {
  pl_name: string;
  hostname: string;
  pl_bmasse: number;
  pl_rade: number | null;
  pl_orbper: number | null;
  sy_dist: number | null;
  discoverymethod: string | null;
  disc_year: number | null;
  is_super_mercury_candidate: boolean;
}

export interface ExoplanetsResponse {
  source: string;
  cached: boolean;
  count: number;
  exoplanets: ExoplanetRecord[];
}

export interface SbdbBodyRecord {
  spkid: string | null;
  full_name: string;
  short_name: string;
  kind: string;
  diameter_km: number | null;
  density_g_cm3: number | null;
  mass_earth: number;
  albedo: number | null;
  orbit_class: string | null;
  source: string;
}

export interface SbdbSearchResponse {
  source: string;
  cached: boolean;
  count: number;
  bodies: SbdbBodyRecord[];
}

export interface BatchSweepRequest {
  target_mass: number;
  projectile_mass: number;
  orbital_inclination_deg: number;
  target_obliquity_deg: number;
  projectile_obliquity_deg: number;
  target_spin_crit: number;
  target_core_fraction: number;
  projectile_core_fraction: number;
  angles_deg?: number[];
  v_mutual_values?: number[];
}

export interface BatchSweepPoint {
  impact_angle_deg: number;
  v_mutual: number;
  regime: string;
  confidence: number;
  largest_remnant_mass_ratio: number;
  uncertainty_ci_halfwidth?: number;
}

export interface AnalyticalCurvePoint {
  impact_angle_deg: number;
  v_mutual: number;
}

export interface BatchSweepResponse {
  total_points: number;
  elapsed_ms: number;
  points: BatchSweepPoint[];
  analytical_disruption_curve: AnalyticalCurvePoint[];
}

export interface InverseSolveRequest {
  target_remnant_mass: number;
  target_core_fraction: number;
  preferred_regime?: string | null;
  max_time_sec?: number;
}

export interface InverseCandidate {
  rank: number;
  target_mass: number;
  projectile_mass: number;
  impact_velocity_kms: number;
  impact_angle_deg: number;
  orbital_inclination_deg: number;
  target_obliquity_deg: number;
  projectile_obliquity_deg: number;
  target_spin_crit: number;
  target_core_fraction: number;
  projectile_core_fraction: number;
  predicted_regime: string;
  predicted_remnant_mass: number;
  predicted_core_fraction: number;
  residual_error: number;
}

export interface InverseSolveResponse {
  elapsed_ms: number;
  target_remnant_mass: number;
  target_core_fraction: number;
  candidates: InverseCandidate[];
}
