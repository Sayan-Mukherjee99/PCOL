import type { PredictRequest, PresetScenario } from "../types/api";

export const PARAM_BOUNDS = {
  target_mass: { min: 0.1, max: 10.0, decimals: 2 },
  projectile_mass: { min: 0.01, max: 5.0, decimals: 2 },
  impact_velocity_kms: { min: 5.0, max: 60.0, decimals: 1 },
  impact_angle_deg: { min: 0, max: 90, decimals: 0 },
} as const;

export const PRESET_SHORT_LABELS: Record<string, string> = {
  "theia-impact": "Theia Impact",
  "mercury-mantle-stripping": "Mercury Strip",
  "super-earth-disruption": "Super-Earth",
  "gentle-accretion": "Gentle Merger",
};

export function getPresetShortLabel(preset: PresetScenario): string {
  return PRESET_SHORT_LABELS[preset.id] ?? preset.name.split(" (")[0];
}

function clampAndRound(value: number, min: number, max: number, decimals: number): number {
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

export function parseParamsFromSearch(
  search: string,
  fallback: PredictRequest
): { params: PredictRequest; hasQueryParams: boolean } {
  const sp = new URLSearchParams(search);
  const m1 = parseQueryFloat(sp, "m1");
  const m2 = parseQueryFloat(sp, "m2");
  const v = parseQueryFloat(sp, "v");
  const angle = parseQueryFloat(sp, "angle");

  const hasQueryParams =
    m1 !== null || m2 !== null || v !== null || angle !== null;

  return {
    hasQueryParams,
    params: {
      ...fallback,
      target_mass:
        m1 !== null
          ? clampAndRound(
              m1,
              PARAM_BOUNDS.target_mass.min,
              PARAM_BOUNDS.target_mass.max,
              PARAM_BOUNDS.target_mass.decimals
            )
          : fallback.target_mass,
      projectile_mass:
        m2 !== null
          ? clampAndRound(
              m2,
              PARAM_BOUNDS.projectile_mass.min,
              PARAM_BOUNDS.projectile_mass.max,
              PARAM_BOUNDS.projectile_mass.decimals
            )
          : fallback.projectile_mass,
      impact_velocity_kms:
        v !== null
          ? clampAndRound(
              v,
              PARAM_BOUNDS.impact_velocity_kms.min,
              PARAM_BOUNDS.impact_velocity_kms.max,
              PARAM_BOUNDS.impact_velocity_kms.decimals
            )
          : fallback.impact_velocity_kms,
      impact_angle_deg:
        angle !== null
          ? clampAndRound(
              angle,
              PARAM_BOUNDS.impact_angle_deg.min,
              PARAM_BOUNDS.impact_angle_deg.max,
              PARAM_BOUNDS.impact_angle_deg.decimals
            )
          : fallback.impact_angle_deg,
    },
  };
}

export function buildShareUrl(params: PredictRequest): string {
  const url = new URL(window.location.href);
  url.searchParams.set(
    "m1",
    Number(params.target_mass.toFixed(PARAM_BOUNDS.target_mass.decimals)).toString()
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
      params.impact_velocity_kms.toFixed(PARAM_BOUNDS.impact_velocity_kms.decimals)
    ).toString()
  );
  url.searchParams.set(
    "angle",
    Number(
      params.impact_angle_deg.toFixed(PARAM_BOUNDS.impact_angle_deg.decimals)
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
      Math.abs(p.impact_angle_deg - params.impact_angle_deg) < eps
  );
  return matched ? matched.id : "custom";
}
