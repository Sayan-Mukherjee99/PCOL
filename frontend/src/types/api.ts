export interface PredictRequest {
  target_mass: number;
  projectile_mass: number;
  impact_velocity_kms: number;
  impact_angle_deg: number;
}

export interface PredictResponse {
  regime: string;
  regime_probabilities: Record<string, number>;
  largest_remnant_mass: number;
  second_remnant_mass: number;
  debris_mass_fraction: number;
  escape_velocity_kms: number;
  v_mutual: number;
  impact_parameter_b: number;
  gamma: number;
}

export interface PresetScenario {
  id: string;
  name: string;
  description: string;
  target_mass: number;
  projectile_mass: number;
  impact_velocity_kms: number;
  impact_angle_deg: number;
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
    };
    train_row_count: number;
    validation_row_count: number;
    regime_classes: string[];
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
  st_spectype: string | null;
  st_teff: number | null;
  disc_year: number | null;
}

export interface ExoplanetsResponse {
  source: string;
  count: number;
  exoplanets: ExoplanetRecord[];
}
