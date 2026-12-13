import type { CSSProperties } from "react";
import { motion } from "framer-motion";
import { Activity, CheckCircle2, Loader2, Play, Sparkles } from "lucide-react";
import { CoreEnrichmentMeter } from "./CoreEnrichmentMeter";
import { CopyShareLinkButton } from "./CopyShareLinkButton";
import type { CollisionSimulationController } from "../../hooks/useCollisionSimulation";
import { getPresetShortLabel } from "../../lib/presets";
import { CollisionViewport3D } from "../three/CollisionViewport3D";

const REGIME_ORDER = [
  "Perfect Merger",
  "Partial Accretion",
  "Hit-and-Run",
  "Catastrophic Disruption",
] as const;

const REGIME_BAR_COLOR: Record<string, string> = {
  "Perfect Merger": "bg-[#34C759]",
  "Partial Accretion": "bg-[#0071E3]",
  "Hit-and-Run": "bg-[#FF9F0A]",
  "Catastrophic Disruption": "bg-[#FF3B30]",
};

const REGIME_TEXT_COLOR: Record<string, string> = {
  "Perfect Merger": "text-[#248A3D]",
  "Partial Accretion": "text-[#0071E3]",
  "Hit-and-Run": "text-[#B25000]",
  "Catastrophic Disruption": "text-[#D70015]",
};

interface SliderRowProps {
  id: string;
  label: string;
  value: number;
  min: number;
  max: number;
  step: number;
  unit: string;
  decimals: number;
  onChange: (value: number) => void;
}

export function SliderRow({
  id,
  label,
  value,
  min,
  max,
  step,
  unit,
  decimals,
  onChange,
}: SliderRowProps) {
  const pct = Math.min(100, Math.max(0, ((value - min) / (max - min)) * 100));

  return (
    <div className="space-y-2">
      <div className="flex items-baseline justify-between">
        <label
          htmlFor={id}
          className="text-[13px] font-medium tracking-[-0.01em] text-[#1D1D1F]"
        >
          {label}
        </label>
        <span className="tabular-nums text-[14px] font-semibold text-[#1D1D1F]">
          {value.toFixed(decimals)}{" "}
          <span className="text-[12px] font-normal text-[#6E6E73]">{unit}</span>
        </span>
      </div>

      <input
        id={id}
        type="range"
        min={min}
        max={max}
        step={step}
        value={value}
        onChange={(e) => onChange(parseFloat(e.target.value))}
        style={{ "--range-progress": `${pct}%` } as CSSProperties}
        className="apple-slider"
      />

      <div className="flex justify-between text-[11px] tabular-nums text-[#6E6E73]">
        <span>
          {min} {unit}
        </span>
        <span>
          {max} {unit}
        </span>
      </div>
    </div>
  );
}

export function CollisionLab({ sim }: { sim: CollisionSimulationController }) {
  const {
    presets,
    activePresetId,
    params,
    prediction,
    health,
    isPredicting,
    error,
    simRunId,
    simPhase,
    setSimPhase,
    updateParam,
    selectPreset,
    simulateImpact,
  } = sim;

  const activePreset = presets.find((p) => p.id === activePresetId);
  const totalInputMass = params.target_mass + params.projectile_mass;
  const largestMass = prediction?.largest_remnant_mass ?? 0;
  const secondMass = prediction?.second_remnant_mass ?? 0;
  const debrisFrac = prediction?.debris_mass_fraction ?? 0;
  const debrisMass = totalInputMass * debrisFrac;

  const largestPct =
    totalInputMass > 0 ? Math.min(100, (largestMass / totalInputMass) * 100) : 0;
  const secondPct =
    totalInputMass > 0 ? Math.min(100, (secondMass / totalInputMass) * 100) : 0;
  const debrisPct = Math.min(100, debrisFrac * 100);

  const accuracyPct = health?.validation_metrics?.validation_accuracy
    ? (health.validation_metrics.validation_accuracy * 100).toFixed(1)
    : null;

  return (
    <div className="space-y-6">
      {/* Section Header */}
      <div className="text-center">
        <p className="text-[12px] font-semibold uppercase tracking-[0.06em] text-[#0071E3]">
          Interactive Collision Lab
        </p>
        <h2 className="mt-2 text-[34px] sm:text-[44px] font-semibold leading-[1.08] tracking-[-0.03em] text-[#1D1D1F]">
          Configure an impact. Watch physics unfold.
        </h2>
        <p className="mx-auto mt-3 max-w-[600px] text-[16px] leading-[1.5] text-[#6E6E73]">
          Choose a canonical giant-impact preset or tune the planetary masses,
          velocity, and obliquity to run live XGBoost surrogate inference.
        </p>
      </div>

      {/* 1. Segmented Preset Control */}
      <div className="flex flex-col items-center gap-2.5">
        <div
          role="tablist"
          aria-label="Astrophysical collision presets"
          className="inline-flex max-w-full flex-wrap items-center justify-center gap-1 bg-[#F5F5F7] p-1 rounded-2xl sm:rounded-full border border-black/[0.06]"
        >
          {presets.length > 0 ? (
            presets.map((preset) => {
              const isActive = preset.id === activePresetId;
              const shortLabel = getPresetShortLabel(preset);
              return (
                <button
                  key={preset.id}
                  role="tab"
                  type="button"
                  aria-selected={isActive}
                  title={preset.name}
                  onClick={() => selectPreset(preset)}
                  className={`relative whitespace-nowrap rounded-full px-3 sm:px-4 py-1.5 text-[12px] sm:text-[13px] font-medium transition-colors ${
                    isActive
                      ? "text-[#1D1D1F]"
                      : "text-[#6E6E73] hover:text-[#1D1D1F]"
                  }`}
                >
                  {isActive && (
                    <motion.span
                      layoutId="collisionLabPresetPill"
                      transition={{ type: "spring", stiffness: 420, damping: 34 }}
                      className="absolute inset-0 rounded-full bg-white shadow-sm border border-black/[0.04]"
                    />
                  )}
                  <span className="relative z-10">{shortLabel}</span>
                </button>
              );
            })
          ) : (
            <span className="px-4 py-1.5 text-[12px] text-[#6E6E73]">
              Loading presets...
            </span>
          )}
        </div>

        <p className="min-h-[20px] text-center text-[13px] text-[#6E6E73]">
          {activePreset
            ? activePreset.description
            : "Custom parameter configuration — click Simulate Impact to compute outcome."}
        </p>
      </div>

      {/* Main Bento Grid: Left Controls (4 cols) + Center 3D Viewport (8 cols) */}
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-5 items-stretch">
        {/* 2. Left Bento Card — Impact Parameters */}
        <div className="lg:col-span-4 bg-[#F5F5F7] rounded-3xl p-6 border border-black/[0.06] flex flex-col justify-between">
          <div>
            <div className="flex items-center justify-between mb-6">
              <div>
                <h3 className="text-[18px] font-semibold tracking-[-0.02em] text-[#1D1D1F]">
                  Impact Parameters
                </h3>
                <p className="text-[12px] text-[#6E6E73]">
                  Pre-collision orbital state
                </p>
              </div>
              <span className="rounded-full bg-white px-2.5 py-1 text-[11px] font-medium text-[#6E6E73] border border-black/[0.06]">
                {activePresetId === "custom" ? "Custom" : "Preset"}
              </span>
            </div>

            <div className="space-y-4">
              <SliderRow
                id="slider-target-mass"
                label="Target Mass"
                value={params.target_mass}
                min={0.1}
                max={10.0}
                step={0.05}
                unit="M⊕"
                decimals={2}
                onChange={(v) => updateParam("target_mass", v)}
              />
              <SliderRow
                id="slider-projectile-mass"
                label="Projectile Mass"
                value={params.projectile_mass}
                min={0.01}
                max={5.0}
                step={0.01}
                unit="M⊕"
                decimals={2}
                onChange={(v) => updateParam("projectile_mass", v)}
              />
              <SliderRow
                id="slider-velocity"
                label="Impact Velocity"
                value={params.impact_velocity_kms}
                min={5.0}
                max={60.0}
                step={0.5}
                unit="km/s"
                decimals={1}
                onChange={(v) => updateParam("impact_velocity_kms", v)}
              />
              <SliderRow
                id="slider-angle"
                label="Impact Angle"
                value={params.impact_angle_deg}
                min={0}
                max={90}
                step={1}
                unit="deg"
                decimals={0}
                onChange={(v) => updateParam("impact_angle_deg", v)}
              />
              <SliderRow
                id="slider-target-core"
                label="Target Core Fraction"
                value={params.target_core_fraction}
                min={0.05}
                max={0.95}
                step={0.05}
                unit="Z_tar"
                decimals={2}
                onChange={(v) => updateParam("target_core_fraction", v)}
              />
              <SliderRow
                id="slider-projectile-core"
                label="Projectile Core Fraction"
                value={params.projectile_core_fraction}
                min={0.05}
                max={0.95}
                step={0.05}
                unit="Z_imp"
                decimals={2}
                onChange={(v) => updateParam("projectile_core_fraction", v)}
              />
              <SliderRow
                id="slider-spin-rate"
                label="Target Spin Rate"
                value={params.target_spin_crit}
                min={-1.0}
                max={1.0}
                step={0.05}
                unit="ω/ω_c"
                decimals={2}
                onChange={(v) => updateParam("target_spin_crit", v)}
              />
              <SliderRow
                id="slider-orbital-inclination"
                label="Orbital Inclination"
                value={params.orbital_inclination_deg}
                min={-90}
                max={90}
                step={1}
                unit="deg"
                decimals={0}
                onChange={(v) => updateParam("orbital_inclination_deg", v)}
              />
              <SliderRow
                id="slider-target-obliquity"
                label="Target Obliquity"
                value={params.target_obliquity_deg}
                min={0}
                max={180}
                step={1}
                unit="deg"
                decimals={0}
                onChange={(v) => updateParam("target_obliquity_deg", v)}
              />
              <SliderRow
                id="slider-projectile-obliquity"
                label="Projectile Obliquity"
                value={params.projectile_obliquity_deg}
                min={0}
                max={180}
                step={1}
                unit="deg"
                decimals={0}
                onChange={(v) => updateParam("projectile_obliquity_deg", v)}
              />
            </div>
          </div>

          <div className="mt-7 space-y-2.5">
            {error && (
              <p className="rounded-2xl bg-[#FF3B30]/10 px-3 py-2 text-[12px] text-[#D70015]">
                {error}
              </p>
            )}
            <button
              type="button"
              onClick={simulateImpact}
              disabled={isPredicting}
              className="apple-pill-primary w-full h-11 text-[14px] font-medium gap-2 disabled:opacity-60"
            >
              {isPredicting ? (
                <>
                  <Loader2 className="h-4 w-4 animate-spin" />
                  <span>Computing Surrogate...</span>
                </>
              ) : (
                <>
                  <Play className="h-3.5 w-3.5 fill-current" />
                  <span>Simulate Impact</span>
                </>
              )}
            </button>
            <CopyShareLinkButton params={params} className="w-full h-10" />
          </div>
        </div>

        {/* 3. Center Bento Card — 3D Orbital Viewport */}
        <div className="lg:col-span-8 rounded-3xl overflow-hidden border border-black/[0.08] bg-[#0B0D14]">
          <CollisionViewport3D
            params={params}
            prediction={prediction}
            simRunId={simRunId}
            simPhase={simPhase}
            onPhaseChange={setSimPhase}
          />
        </div>
      </div>

      {/* 4. Bottom Bento Telemetry Row */}
      <div className="grid grid-cols-1 md:grid-cols-3 gap-5">
        {/* Card A: Predicted Regime & Confidence Bars */}
        <div className="bg-[#F5F5F7] rounded-3xl p-6 border border-black/[0.06]">
          <div className="flex items-start justify-between gap-2">
            <div>
              <p className="text-[12px] font-medium text-[#6E6E73]">
                Predicted Regime
              </p>
              <h3
                className={`mt-1 text-[20px] font-semibold tracking-[-0.02em] ${
                  prediction
                    ? REGIME_TEXT_COLOR[prediction.regime] ?? "text-[#1D1D1F]"
                    : "text-[#1D1D1F]"
                }`}
              >
                {prediction?.regime ?? "—"}
              </h3>
            </div>
            <Sparkles className="h-4 w-4 text-[#0071E3] mt-1 shrink-0" />
          </div>

          <div className="mt-5 space-y-3">
            {REGIME_ORDER.map((label) => {
              const prob = prediction?.regime_probabilities?.[label] ?? 0;
              const pct = Math.round(prob * 1000) / 10;
              const isWinner = prediction?.regime === label;

              return (
                <div key={label} className="space-y-1">
                  <div className="flex justify-between text-[12px]">
                    <span
                      className={
                        isWinner
                          ? "font-semibold text-[#1D1D1F]"
                          : "text-[#6E6E73]"
                      }
                    >
                      {label}
                    </span>
                    <span className="tabular-nums font-medium text-[#1D1D1F]">
                      {pct.toFixed(1)}%
                    </span>
                  </div>
                  <div className="h-2 w-full overflow-hidden rounded-full bg-[#E5E5EA]">
                    <motion.div
                      initial={{ width: 0 }}
                      animate={{ width: `${Math.min(100, pct)}%` }}
                      transition={{ duration: 0.45, ease: [0.22, 1, 0.36, 1] }}
                      className={`h-full rounded-full ${
                        REGIME_BAR_COLOR[label] ?? "bg-[#0071E3]"
                      }`}
                    />
                  </div>
                </div>
              );
            })}
          </div>
        </div>

        {/* Card B: Remnant Mass Breakdown */}
        <div className="bg-[#F5F5F7] rounded-3xl p-6 border border-black/[0.06]">
          <div className="flex items-start justify-between gap-2">
            <div>
              <p className="text-[12px] font-medium text-[#6E6E73]">
                Remnant Mass Breakdown
              </p>
              <h3 className="mt-1 tabular-nums text-[20px] font-semibold tracking-[-0.02em] text-[#1D1D1F]">
                {totalInputMass.toFixed(2)}{" "}
                <span className="text-[14px] font-normal text-[#6E6E73]">
                  M⊕ total input
                </span>
              </h3>
            </div>
          </div>

          <div className="mt-5 space-y-4">
            <div className="space-y-1.5">
              <div className="flex justify-between text-[12px]">
                <span className="font-medium text-[#1D1D1F]">
                  Largest Remnant
                </span>
                <span className="tabular-nums font-semibold text-[#1D1D1F]">
                  {largestMass.toFixed(3)} M⊕
                </span>
              </div>
              <div className="h-2 w-full overflow-hidden rounded-full bg-[#E5E5EA]">
                <motion.div
                  initial={{ width: 0 }}
                  animate={{ width: `${largestPct}%` }}
                  transition={{ duration: 0.45, ease: [0.22, 1, 0.36, 1] }}
                  className="h-full rounded-full bg-[#0071E3]"
                />
              </div>
            </div>

            <div className="space-y-1.5">
              <div className="flex justify-between text-[12px]">
                <span className="font-medium text-[#1D1D1F]">
                  Second Remnant
                </span>
                <span className="tabular-nums font-semibold text-[#1D1D1F]">
                  {secondMass.toFixed(3)} M⊕
                </span>
              </div>
              <div className="h-2 w-full overflow-hidden rounded-full bg-[#E5E5EA]">
                <motion.div
                  initial={{ width: 0 }}
                  animate={{ width: `${secondPct}%` }}
                  transition={{ duration: 0.45, ease: [0.22, 1, 0.36, 1] }}
                  className="h-full rounded-full bg-[#5856D6]"
                />
              </div>
            </div>

            <div className="space-y-1.5">
              <div className="flex justify-between text-[12px]">
                <span className="font-medium text-[#1D1D1F]">
                  Ejected Debris
                </span>
                <span className="tabular-nums font-semibold text-[#1D1D1F]">
                  {debrisPct.toFixed(1)}%{" "}
                  <span className="font-normal text-[#6E6E73]">
                    ({debrisMass.toFixed(3)} M⊕)
                  </span>
                </span>
              </div>
              <div className="h-2 w-full overflow-hidden rounded-full bg-[#E5E5EA]">
                <motion.div
                  initial={{ width: 0 }}
                  animate={{ width: `${debrisPct}%` }}
                  transition={{ duration: 0.45, ease: [0.22, 1, 0.36, 1] }}
                  className="h-full rounded-full bg-[#FF9F0A]"
                />
              </div>
            </div>

            <div className="pt-3 border-t border-black/[0.06]">
              <CoreEnrichmentMeter
                ironFraction={
                  prediction?.post_impact_core_fraction ??
                  prediction?.largest_remnant_iron_fraction ??
                  null
                }
                initialCoreFraction={params.target_core_fraction}
                isSuperMercury={prediction?.super_mercury_candidate ?? false}
              />
            </div>
          </div>
        </div>

        {/* Card C: Physics Diagnostics */}
        <div className="bg-[#F5F5F7] rounded-3xl p-6 border border-black/[0.06] flex flex-col justify-between">
          <div>
            <div className="flex items-start justify-between gap-2">
              <div>
                <p className="text-[12px] font-medium text-[#6E6E73]">
                  Physics Diagnostics
                </p>
                <h3 className="mt-1 text-[20px] font-semibold tracking-[-0.02em] text-[#1D1D1F]">
                  Dimensionless Scaling
                </h3>
              </div>
              <Activity className="h-4 w-4 text-[#0071E3] mt-1 shrink-0" />
            </div>

            <dl className="mt-5 grid grid-cols-1 gap-3">
              <div className="flex items-center justify-between rounded-2xl bg-white px-4 py-2.5 border border-black/[0.04]">
                <dt className="text-[12px] text-[#6E6E73]">
                  Escape Velocity (v_esc)
                </dt>
                <dd className="tabular-nums text-[14px] font-semibold text-[#1D1D1F]">
                  {prediction
                    ? `${prediction.escape_velocity_kms.toFixed(2)} km/s`
                    : "—"}
                </dd>
              </div>

              <div className="flex items-center justify-between rounded-2xl bg-white px-4 py-2.5 border border-black/[0.04]">
                <dt className="text-[12px] text-[#6E6E73]">
                  Normalized Velocity (v / v_esc)
                </dt>
                <dd className="tabular-nums text-[14px] font-semibold text-[#1D1D1F]">
                  {prediction ? `${prediction.v_mutual.toFixed(3)}×` : "—"}
                </dd>
              </div>

              <div className="flex items-center justify-between rounded-2xl bg-white px-4 py-2.5 border border-black/[0.04]">
                <dt className="text-[12px] text-[#6E6E73]">
                  Impact Parameter (b = sin θ)
                </dt>
                <dd className="tabular-nums text-[14px] font-semibold text-[#1D1D1F]">
                  {prediction ? prediction.impact_parameter_b.toFixed(3) : "—"}
                </dd>
              </div>

              <div className="flex items-center justify-between rounded-2xl bg-white px-4 py-2.5 border border-black/[0.04]">
                <dt className="text-[12px] text-[#6E6E73]">
                  Net Angular Momentum (L_net / L_crit)
                </dt>
                <dd className="tabular-nums text-[14px] font-semibold text-[#1D1D1F]">
                  {prediction
                    ? prediction.net_angular_momentum_ratio.toFixed(3)
                    : "—"}
                </dd>
              </div>
            </dl>
          </div>

          {/* Live SPH Model Accuracy Badge from /health */}
          <div className="mt-4 flex flex-wrap items-center justify-between gap-2 rounded-2xl sm:rounded-full bg-white px-3.5 py-2 border border-black/[0.06]">
            <div className="flex items-center gap-2 text-[12px] font-medium text-[#1D1D1F]">
              <CheckCircle2
                className={`h-3.5 w-3.5 ${
                  accuracyPct ? "text-[#34C759]" : "text-[#6E6E73]"
                }`}
              />
              <span>SPH Model Accuracy</span>
            </div>
            <span className="tabular-nums text-[12px] font-semibold text-[#0071E3]">
              {accuracyPct
                ? `${accuracyPct}% · ${health?.row_count.toLocaleString()} sims`
                : "Connecting..."}
            </span>
          </div>
        </div>
      </div>
    </div>
  );
}
