import { motion } from "framer-motion";
import { BookOpen, SlidersHorizontal } from "lucide-react";
import { computeDisruptionEnergyRatio } from "../../lib/physics";
import { getPresetShortLabel } from "../../lib/presets";
import type {
  PredictRequest,
  PredictResponse,
  PresetScenario,
} from "../../types/api";

interface ScenarioMeta {
  tag: string;
  citation: string;
  targetPrimary: string;
  targetSecondary: string;
  impactorColor: string;
  coreAccent?: string;
}

const SCENARIO_META: Record<string, ScenarioMeta> = {
  "theia-impact": {
    tag: "Moon-Forming",
    citation: "Canup & Asphaug (2001)",
    targetPrimary: "#0071E3",
    targetSecondary: "#5AC8FA",
    impactorColor: "#FF9F0A",
  },
  "mercury-mantle-stripping": {
    tag: "Mantle Strip",
    citation: "Benz et al. (2007)",
    targetPrimary: "#64748B",
    targetSecondary: "#D97706",
    impactorColor: "#F59E0B",
    coreAccent: "#CBD5E1",
  },
  "pluto-charon-capture": {
    tag: "Binary Capture",
    citation: "Canup (2005)",
    targetPrimary: "#06B6D4",
    targetSecondary: "#BAE6FD",
    impactorColor: "#64748B",
  },
  "super-earth-merger": {
    tag: "Giant Merger",
    citation: "Dou et al. SPH",
    targetPrimary: "#4F46E5",
    targetSecondary: "#818CF8",
    impactorColor: "#F59E0B",
  },
};

const DEFAULT_META: ScenarioMeta = {
  tag: "SPH Preset",
  citation: "Dou et al. SPH",
  targetPrimary: "#0071E3",
  targetSecondary: "#5AC8FA",
  impactorColor: "#FF9F0A",
};

function DualBodyGlyph({
  preset,
  meta,
}: {
  preset: PresetScenario;
  meta: ScenarioMeta;
}) {
  const gamma = Math.max(
    0.05,
    Math.min(1.0, preset.projectile_mass / Math.max(1e-6, preset.target_mass))
  );
  const rTar = 7.4;
  const rImp = Math.max(2.6, Math.min(5.6, rTar * Math.cbrt(gamma)));
  const angleOffset = (preset.impact_angle_deg / 90) * 4.2;
  const tarCx = 24;
  const tarCy = 12;
  const impCx = 8;
  const impCy = 12 - angleOffset;
  const gradId = `glyph-tar-${preset.id}`;

  return (
    <svg
      width="34"
      height="24"
      viewBox="0 0 34 24"
      fill="none"
      aria-hidden="true"
      className="shrink-0"
    >
      <defs>
        <linearGradient id={gradId} x1="0%" y1="0%" x2="100%" y2="100%">
          <stop offset="0%" stopColor={meta.targetSecondary} />
          <stop offset="100%" stopColor={meta.targetPrimary} />
        </linearGradient>
      </defs>

      {/* Incoming trajectory dashed arc */}
      <path
        d={`M ${impCx} ${impCy} Q ${(impCx + tarCx) / 2} ${Math.min(impCy, tarCy) - 2} ${tarCx - rTar + 1} ${tarCy - angleOffset * 0.45}`}
        stroke="#94A3B8"
        strokeWidth="1.1"
        strokeDasharray="2 2"
        strokeLinecap="round"
      />

      {/* Target Body */}
      <circle cx={tarCx} cy={tarCy} r={rTar} fill={`url(#${gradId})`} />

      {/* Metallic core highlight for mantle-stripping scenarios */}
      {meta.coreAccent && (
        <circle
          cx={tarCx}
          cy={tarCy}
          r={rTar * 0.56}
          fill={meta.coreAccent}
          fillOpacity="0.9"
          stroke="#475569"
          strokeWidth="0.6"
        />
      )}

      {/* Projectile Body */}
      <circle
        cx={impCx}
        cy={impCy}
        r={rImp}
        fill={meta.impactorColor}
        stroke="#FFFFFF"
        strokeWidth="0.8"
      />
    </svg>
  );
}

interface ScenarioSelectorBarProps {
  presets: PresetScenario[];
  activePresetId: string;
  params: PredictRequest;
  prediction: PredictResponse | null;
  onSelectPreset: (preset: PresetScenario) => void;
}

export function ScenarioSelectorBar({
  presets,
  activePresetId,
  params,
  prediction,
  onSelectPreset,
}: ScenarioSelectorBarProps) {
  const activePreset = presets.find((p) => p.id === activePresetId);
  const isCustom = activePresetId === "custom";
  const activeMeta = activePreset
    ? SCENARIO_META[activePreset.id] ?? DEFAULT_META
    : null;

  const liveGamma = params.projectile_mass / Math.max(1e-6, params.target_mass);
  const liveB = Math.sin((params.impact_angle_deg * Math.PI) / 180);
  const liveEnergyRatio =
    activePresetId !== "custom" && prediction
      ? prediction.analytical_energy_ratio
      : computeDisruptionEnergyRatio(
          params.target_mass,
          params.projectile_mass,
          params.impact_velocity_kms,
          params.impact_angle_deg
        );

  return (
    <div className="flex flex-col items-center gap-2">
      {/* Horizontal Astrophysical Scenario Selector Bar */}
      <div
        role="tablist"
        aria-label="Astrophysical collision scenarios"
        className="flex w-full flex-wrap lg:flex-nowrap items-stretch justify-center gap-1.5 bg-[#F5F5F7] p-1.5 rounded-2xl border border-black/[0.06] shadow-[inset_0_1px_2px_rgba(0,0,0,0.03)]"
      >
        {presets.length > 0 ? (
          <>
            {presets.map((preset) => {
              const isActive = preset.id === activePresetId;
              const shortLabel = getPresetShortLabel(preset);
              const meta = SCENARIO_META[preset.id] ?? DEFAULT_META;
              const presetGamma =
                preset.projectile_mass / Math.max(1e-6, preset.target_mass);

              return (
                <button
                  key={preset.id}
                  role="tab"
                  type="button"
                  aria-selected={isActive}
                  title={preset.name}
                  onClick={() => onSelectPreset(preset)}
                  className={`relative flex min-w-[165px] flex-1 items-center gap-2.5 rounded-xl px-3 py-2 text-left transition-colors ${
                    isActive
                      ? "text-[#1D1D1F]"
                      : "text-[#6E6E73] hover:text-[#1D1D1F]"
                  }`}
                >
                  {isActive && (
                    <motion.span
                      layoutId="collisionLabPresetPill"
                      transition={{ type: "spring", stiffness: 450, damping: 34 }}
                      className="absolute inset-0 rounded-xl bg-white shadow-sm ring-1 ring-black/[0.06]"
                    />
                  )}
                  <span className="relative z-10 flex items-center gap-2.5 min-w-0">
                    <DualBodyGlyph preset={preset} meta={meta} />
                    <span className="min-w-0">
                      <span className="block truncate text-[12px] sm:text-[13px] font-semibold tracking-[-0.01em] text-[#1D1D1F]">
                        {shortLabel}
                      </span>
                      <span className="block truncate font-mono tabular-nums text-[10px] text-[#6E6E73]">
                        γ={presetGamma.toFixed(2)} · {preset.impact_angle_deg.toFixed(0)}° ·{" "}
                        {meta.tag}
                      </span>
                    </span>
                  </span>
                </button>
              );
            })}

            {/* Dynamic Custom State Indicator Pill */}
            <div
              role="tab"
              aria-selected={isCustom}
              className={`relative flex shrink-0 items-center gap-2 rounded-xl px-3 py-2 transition-colors ${
                isCustom ? "text-[#1D1D1F]" : "text-[#6E6E73]/75"
              }`}
            >
              {isCustom && (
                <motion.span
                  layoutId="collisionLabPresetPill"
                  transition={{ type: "spring", stiffness: 450, damping: 34 }}
                  className="absolute inset-0 rounded-xl bg-white shadow-sm ring-1 ring-[#0071E3]/30"
                />
              )}
              <span className="relative z-10 flex items-center gap-2">
                <span
                  className={`inline-flex h-6 w-6 items-center justify-center rounded-lg ${
                    isCustom
                      ? "bg-[#0071E3]/10 text-[#0071E3]"
                      : "bg-black/[0.04] text-[#6E6E73]"
                  }`}
                >
                  <SlidersHorizontal className="h-3.5 w-3.5" />
                </span>
                <span className="leading-tight">
                  <span className="block text-[12px] font-semibold tracking-[-0.01em]">
                    Custom State
                  </span>
                  <span className="block font-mono tabular-nums text-[10px] text-[#6E6E73]">
                    {isCustom ? "Modified" : "Preset Match"}
                  </span>
                </span>
              </span>
            </div>
          </>
        ) : (
          <span className="px-4 py-2 text-[12px] text-[#6E6E73]">
            Loading astrophysical scenarios...
          </span>
        )}
      </div>

      {/* Live Mission & Physics Briefing Strip */}
      <div className="flex w-full flex-wrap items-center justify-between gap-2.5 rounded-2xl bg-[#F5F5F7]/85 backdrop-blur-md border border-black/[0.06] px-3.5 py-2">
        <div className="flex min-w-0 flex-1 flex-wrap items-center gap-2">
          <span className="inline-flex shrink-0 items-center gap-1.5 rounded-full bg-white border border-black/[0.08] px-2.5 py-0.5 text-[11px] font-semibold text-[#1D1D1F] shadow-[0_1px_2px_rgba(0,0,0,0.03)]">
            <BookOpen className="h-3 w-3 text-[#0071E3]" />
            <span>
              {activeMeta ? activeMeta.citation : "Custom Orbital Configuration"}
            </span>
          </span>
          <p className="truncate text-[12px] text-[#6E6E73]">
            {activePreset
              ? activePreset.description
              : "User-tuned orbital kinematics, planetary mass ratio, spin-orbit obliquity, and core composition."}
          </p>
        </div>

        <div className="flex shrink-0 flex-wrap items-center gap-1.5 font-mono text-[11px] tabular-nums">
          <span className="rounded-full bg-white border border-black/[0.06] px-2.5 py-0.5 text-[#1D1D1F]">
            <span className="text-[#6E6E73]">γ </span>
            <strong>{liveGamma.toFixed(2)}</strong>
          </span>
          <span className="rounded-full bg-white border border-black/[0.06] px-2.5 py-0.5 text-[#1D1D1F]">
            <span className="text-[#6E6E73]">b = sin θ </span>
            <strong>{liveB.toFixed(2)}</strong>
          </span>
          <span className="rounded-full bg-white border border-black/[0.06] px-2.5 py-0.5 text-[#1D1D1F]">
            <span className="text-[#6E6E73]">Q_R/Q*_RD </span>
            <strong className="text-[#0071E3]">
              {liveEnergyRatio.toFixed(2)}×
            </strong>
          </span>
        </div>
      </div>
    </div>
  );
}
