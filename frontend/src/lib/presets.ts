import type { PredictRequest, PresetScenario } from "../types/api";

export const PARAM_BOUNDS = {
  target_mass: { min: 0.001, max: 10.0, decimals: 4 },
  projectile_mass: { min: 0.0001, max: 5.0, decimals: 4 },
  impact_velocity_kms: { min: 1.0, max: 60.0, decimals: 1 },
  impact_angle_deg: { min: 0, max: 90, decimals: 0 },
  orbital_inclination_deg: { min: -90, max: 90, decimals: 0 },
  target_obliquity_deg: { min: 0, max: 180, decimals: 0 },
  projectile_obliquity_deg: { min: 0, max: 180, decimals: 0 },
  target_spin_crit: { min: -1.0, max: 1.0, decimals: 2 },
  target_core_fraction: { min: 0.05, max: 0.95, decimals: 2 },
  projectile_core_fraction: { min: 0.05, max: 0.95, decimals: 2 },
} as const;

export const DEFAULT_COMPLEX_ANGLES = {
  orbital_inclination_deg: 0,
  target_obliquity_deg: 0,
  projectile_obliquity_deg: 0,
  target_spin_crit: 0,
  target_core_fraction: 0.3,
  projectile_core_fraction: 0.3,
} as const;

export const PRESET_SHORT_LABELS: Record<string, string> = {
  "theia-impact": "Theia → Earth",
  "mercury-mantle-stripping": "Mercury Strip",
  "pluto-charon-capture": "Pluto–Charon",
  "super-earth-merger": "Super-Earth",
  "super-earth-disruption": "Super-Earth",
  "gentle-accretion": "Gentle Merger",
};

export function getPresetShortLabel(preset: PresetScenario): string {
  return (
    preset.short_label ??
    PRESET_SHORT_LABELS[preset.id] ??
    preset.name.split(" (")[0]
  );
}

function clampAndRound(
  value: number,
  min: number,
  max: number,
  decimals: number
): number {
  const clamped = Math.min(max, Math.max(min, value));
  return Number(clamped.toFixed(decimals));
}

function parseQueryFloat(
  searchParams: URLSearchParams,
  key: string
): number | null {
  const raw = searchParams.get(key);
  if (raw === null || raw.trim() === "") return null;
  const parsed = Number(raw);
  return Number.isFinite(parsed) ? parsed : null;
}

function resolveBounded(
  parsed: number | null,
  fallbackValue: number,
  bounds: { min: number; max: number; decimals: number }
): number {
  if (parsed === null) return fallbackValue;
  return clampAndRound(parsed, bounds.min, bounds.max, bounds.decimals);
}

export function parseParamsFromSearch(
  search: string,
  fallback: PredictRequest
): { params: PredictRequest; hasQueryParams: boolean } {
  const sp = new URLSearchParams(search);
  const m1 = parseQueryFloat(sp, "m1");
  const m2 = parseQueryFloat(sp, "m2");
  const v = parseQueryFloat(sp, "v");
  const angle = parseQueryFloat(sp, "angle");
  const inc = parseQueryFloat(sp, "inc");
  const tobl = parseQueryFloat(sp, "tobl");
  const pobl = parseQueryFloat(sp, "pobl");
  const spin = parseQueryFloat(sp, "spin");
  const z1 = parseQueryFloat(sp, "z1");
  const z2 = parseQueryFloat(sp, "z2");

  const hasQueryParams =
    m1 !== null ||
    m2 !== null ||
    v !== null ||
    angle !== null ||
    inc !== null ||
    tobl !== null ||
    pobl !== null ||
    spin !== null ||
    z1 !== null ||
    z2 !== null;

  return {
    hasQueryParams,
    params: {
      target_mass: resolveBounded(
        m1,
        fallback.target_mass,
        PARAM_BOUNDS.target_mass
      ),
      projectile_mass: resolveBounded(
        m2,
        fallback.projectile_mass,
        PARAM_BOUNDS.projectile_mass
      ),
      impact_velocity_kms: resolveBounded(
        v,
        fallback.impact_velocity_kms,
        PARAM_BOUNDS.impact_velocity_kms
      ),
      impact_angle_deg: resolveBounded(
        angle,
        fallback.impact_angle_deg,
        PARAM_BOUNDS.impact_angle_deg
      ),
      orbital_inclination_deg: resolveBounded(
        inc,
        fallback.orbital_inclination_deg ??
          DEFAULT_COMPLEX_ANGLES.orbital_inclination_deg,
        PARAM_BOUNDS.orbital_inclination_deg
      ),
      target_obliquity_deg: resolveBounded(
        tobl,
        fallback.target_obliquity_deg ??
          DEFAULT_COMPLEX_ANGLES.target_obliquity_deg,
        PARAM_BOUNDS.target_obliquity_deg
      ),
      projectile_obliquity_deg: resolveBounded(
        pobl,
        fallback.projectile_obliquity_deg ??
          DEFAULT_COMPLEX_ANGLES.projectile_obliquity_deg,
        PARAM_BOUNDS.projectile_obliquity_deg
      ),
      target_spin_crit: resolveBounded(
        spin,
        fallback.target_spin_crit ?? DEFAULT_COMPLEX_ANGLES.target_spin_crit,
        PARAM_BOUNDS.target_spin_crit
      ),
      target_core_fraction: resolveBounded(
        z1,
        fallback.target_core_fraction ??
          DEFAULT_COMPLEX_ANGLES.target_core_fraction,
        PARAM_BOUNDS.target_core_fraction
      ),
      projectile_core_fraction: resolveBounded(
        z2,
        fallback.projectile_core_fraction ??
          DEFAULT_COMPLEX_ANGLES.projectile_core_fraction,
        PARAM_BOUNDS.projectile_core_fraction
      ),
    },
  };
}

export function buildShareUrl(params: PredictRequest): string {
  const url = new URL(window.location.href);
  url.searchParams.set(
    "m1",
    Number(
      params.target_mass.toFixed(PARAM_BOUNDS.target_mass.decimals)
    ).toString()
  );
  url.searchParams.set(
    "m2",
    Number(
      params.projectile_mass.toFixed(PARAM_BOUNDS.projectile_mass.decimals)
    ).toString()
  );
  url.searchParams.set(
    "v",
    Number(
      params.impact_velocity_kms.toFixed(
        PARAM_BOUNDS.impact_velocity_kms.decimals
      )
    ).toString()
  );
  url.searchParams.set(
    "angle",
    Number(
      params.impact_angle_deg.toFixed(PARAM_BOUNDS.impact_angle_deg.decimals)
    ).toString()
  );
  url.searchParams.set(
    "inc",
    Number(
      params.orbital_inclination_deg.toFixed(
        PARAM_BOUNDS.orbital_inclination_deg.decimals
      )
    ).toString()
  );
  url.searchParams.set(
    "tobl",
    Number(
      params.target_obliquity_deg.toFixed(
        PARAM_BOUNDS.target_obliquity_deg.decimals
      )
    ).toString()
  );
  url.searchParams.set(
    "pobl",
    Number(
      params.projectile_obliquity_deg.toFixed(
        PARAM_BOUNDS.projectile_obliquity_deg.decimals
      )
    ).toString()
  );
  url.searchParams.set(
    "spin",
    Number(
      params.target_spin_crit.toFixed(PARAM_BOUNDS.target_spin_crit.decimals)
    ).toString()
  );
  url.searchParams.set(
    "z1",
    Number(
      params.target_core_fraction.toFixed(
        PARAM_BOUNDS.target_core_fraction.decimals
      )
    ).toString()
  );
  url.searchParams.set(
    "z2",
    Number(
      params.projectile_core_fraction.toFixed(
        PARAM_BOUNDS.projectile_core_fraction.decimals
      )
    ).toString()
  );
  return url.toString();
}

export function syncUrlWithParams(params: PredictRequest): void {
  if (typeof window === "undefined") return;
  const nextUrl = buildShareUrl(params);
  if (nextUrl !== window.location.href) {
    window.history.replaceState(null, "", nextUrl);
  }
}

export function findMatchingPresetId(
  params: PredictRequest,
  presets: PresetScenario[]
): string {
  const eps = 1e-4;
  const matched = presets.find(
    (p) =>
      Math.abs(p.target_mass - params.target_mass) < eps &&
      Math.abs(p.projectile_mass - params.projectile_mass) < eps &&
      Math.abs(p.impact_velocity_kms - params.impact_velocity_kms) < eps &&
      Math.abs(p.impact_angle_deg - params.impact_angle_deg) < eps &&
      Math.abs(
        (p.orbital_inclination_deg ??
          DEFAULT_COMPLEX_ANGLES.orbital_inclination_deg) -
          params.orbital_inclination_deg
      ) < eps &&
      Math.abs(
        (p.target_obliquity_deg ??
          DEFAULT_COMPLEX_ANGLES.target_obliquity_deg) -
          params.target_obliquity_deg
      ) < eps &&
      Math.abs(
        (p.projectile_obliquity_deg ??
          DEFAULT_COMPLEX_ANGLES.projectile_obliquity_deg) -
          params.projectile_obliquity_deg
      ) < eps &&
      Math.abs(
        (p.target_spin_crit ?? DEFAULT_COMPLEX_ANGLES.target_spin_crit) -
          params.target_spin_crit
      ) < eps &&
      Math.abs(
        (p.target_core_fraction ??
          DEFAULT_COMPLEX_ANGLES.target_core_fraction) -
          params.target_core_fraction
      ) < eps &&
      Math.abs(
        (p.projectile_core_fraction ??
          DEFAULT_COMPLEX_ANGLES.projectile_core_fraction) -
          params.projectile_core_fraction
      ) < eps
  );
  return matched ? matched.id : "custom";
}
