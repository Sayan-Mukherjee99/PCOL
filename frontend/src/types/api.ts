export interface PredictRequest {
  target_mass: number;
  projectile_mass: number;
  impact_velocity_kms: number;
  impact_angle_deg: number;
  orbital_inclination_deg?: number;
  target_obliquity_deg?: number;
  projectile_obliquity_deg?: number;
  target_spin_crit?: number;
  target_core_fraction?: number;
  projectile_core_fraction?: number;
  initial_core_fraction?: number;
  spin_rate?: number;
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
  largest_remnant_iron_fraction: number;
  post_impact_core_fraction?: number;
  net_angular_momentum_ratio?: number;
  super_mercury_candidate: boolean;
  escape_velocity_kms: number;
  v_mutual: number;
  impact_parameter_b: number;
  gamma: number;
  is_extrapolated: boolean;
  feature_attributions: FeatureAttribution[];
}

export interface PresetScenario {
  id: string;
  name: string;
  description: string;
  target_mass: number;
  projectile_mass: number;
  impact_velocity_kms: number;
  impact_angle_deg: number;
  orbital_inclination_deg?: number;
  target_obliquity_deg?: number;
  projectile_obliquity_deg?: number;
  target_spin_crit?: number;
  target_core_fraction?: number;
  projectile_core_fraction?: number;
  initial_core_fraction?: number;
  spin_rate?: number;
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
