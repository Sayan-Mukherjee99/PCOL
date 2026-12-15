import { lazy, Suspense, useCallback, useEffect, useState, type CSSProperties } from "react";
import { Link } from "react-router-dom";
import { motion } from "framer-motion";
import {
  Activity,
  ArrowRight,
  CheckCircle2,
  Compass,
  Globe2,
  Loader2,
  Play,
  RotateCcw,
  Sparkles,
} from "lucide-react";
import { AdvancedAnglesSection } from "./AdvancedAnglesSection";
import { CoreEnrichmentMeter } from "./CoreEnrichmentMeter";
import { CopyShareLinkButton } from "./CopyShareLinkButton";
import { InverseSolverDrawer } from "./InverseSolverDrawer";
import { ExoplanetModal } from "../ExoplanetModal";
import type { CollisionSimulationController } from "../../hooks/useCollisionSimulation";
import { getPresetShortLabel } from "../../lib/presets";
import type { ExoplanetRecord, SbdbBodyRecord } from "../../types/api";

const CollisionViewport3D = lazy(() =>
  import("../three/CollisionViewport3D").then((m) => ({
    default: m.CollisionViewport3D,
  }))
);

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
  const [editing, setEditing] = useState(false);
  const [draft, setDraft] = useState("");
  const span = Math.max(1e-9, max - min);
  const pct = Math.min(100, Math.max(0, ((value - min) / span) * 100));

  const commitDraft = () => {
    setEditing(false);
    const parsed = parseFloat(draft);
    if (!Number.isNaN(parsed)) {
      const clamped = Math.min(max, Math.max(min, parsed));
      onChange(Number(clamped.toFixed(decimals)));
    }
  };

  return (
    <div className="group space-y-1.5">
      <div className="flex items-center justify-between gap-2">
        <label
          htmlFor={id}
          className="text-[13px] font-medium tracking-[-0.01em] text-[#1D1D1F]"
        >
          {label}
        </label>

        {editing ? (
          <div className="inline-flex items-center gap-1 rounded-lg bg-white px-2 py-0.5 border border-[#0071E3] shadow-sm ring-2 ring-[#0071E3]/15">
            <input
              type="number"
              autoFocus
              min={min}
              max={max}
              step={step}
              value={draft}
              onChange={(e) => setDraft(e.target.value)}
              onBlur={commitDraft}
              onKeyDown={(e) => {
                if (e.key === "Enter") commitDraft();
                if (e.key === "Escape") setEditing(false);
              }}
              aria-label={`Edit ${label} value`}
              className="w-16 bg-transparent text-right font-mono tabular-nums text-[12px] font-semibold text-[#1D1D1F] focus:outline-none"
            />
            <span className="text-[11px] font-normal text-[#6E6E73]">{unit}</span>
          </div>
        ) : (
          <button
            type="button"
            title="Click to enter exact value"
            onClick={() => {
              setDraft(value.toFixed(decimals));
              setEditing(true);
            }}
            className="inline-flex items-baseline gap-1 rounded-lg px-1.5 py-0.5 -mr-1.5 font-mono tabular-nums text-[13px] font-semibold text-[#1D1D1F] hover:bg-white hover:shadow-sm border border-transparent hover:border-black/[0.06] transition-all cursor-text"
          >
            <span>{value.toFixed(decimals)}</span>
            <span className="font-sans text-[11px] font-normal text-[#6E6E73]">
              {unit}
            </span>
          </button>
        )}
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

      <div className="flex justify-between font-mono text-[10px] tabular-nums text-[#6E6E73]/85">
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
    loadScenario,
    simulateImpact,
    resetSimulation,
  } = sim;

  const [bodyModalOpen, setBodyModalOpen] = useState(false);
  const [inverseOpen, setInverseOpen] = useState(false);
  const [outcomeRevealed, setOutcomeRevealed] = useState(false);

  useEffect(() => {
    if (simRunId === 0 || simPhase === "approaching") {
      setOutcomeRevealed(false);
    }
  }, [simRunId, simPhase]);

  const handleOutcomeStageReached = useCallback(() => {
    setOutcomeRevealed(true);
  }, []);

  const handleSelectExoplanet = (planet: ExoplanetRecord) => {
    const clampedTarget = Math.min(10.0, Math.max(0.001, planet.pl_bmasse));
    const clampedProj = Math.min(params.projectile_mass, clampedTarget);
    loadScenario(
      {
        ...params,
        target_mass: Number(clampedTarget.toFixed(4)),
        projectile_mass: Number(clampedProj.toFixed(4)),
      },
      `NASA: ${planet.pl_name}`
    );
  };

  const handleSelectSmallBody = (
    body: SbdbBodyRecord,
    role: "target" | "projectile"
  ) => {
    if (role === "target") {
      const clampedTarget = Math.min(10.0, Math.max(0.001, body.mass_earth));
      const clampedProj = Math.min(params.projectile_mass, clampedTarget);
      loadScenario(
        {
          ...params,
          target_mass: Number(clampedTarget.toFixed(4)),
          projectile_mass: Number(clampedProj.toFixed(4)),
        },
        `JPL SBDB: ${body.short_name}`
      );
    } else {
      const clampedProj = Math.min(
        params.target_mass,
        Math.max(0.0001, body.mass_earth)
      );
      loadScenario(
        {
          ...params,
          projectile_mass: Number(clampedProj.toFixed(4)),
        },
        `JPL SBDB: ${body.short_name}`
      );
    }
  };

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

  const isBackendConnected = Boolean(!error && (health || prediction));
  const topConfidencePct = prediction
    ? (prediction.regime_probabilities?.[prediction.regime] ?? 0) * 100
    : 0;
  const mlMassRatioPct =
    totalInputMass > 0 && prediction
      ? (prediction.largest_remnant_mass / totalInputMass) * 100
      : 0;
  const remCiHalfBandMass = prediction
    ? Math.max(
        Math.abs(prediction.remnant_mass_ci_high - prediction.largest_remnant_mass),
        Math.abs(prediction.largest_remnant_mass - prediction.remnant_mass_ci_low)
      )
    : 0;
  const remCiHalfBandPct =
    totalInputMass > 0 ? (remCiHalfBandMass / totalInputMass) * 100 : 0;
  const corePostFrac =
    prediction?.post_impact_core_fraction ??
    prediction?.largest_remnant_iron_fraction ??
    0;
  const analyticalDelta = prediction
    ? prediction.largest_remnant_mass - prediction.analytical_remnant_mass
    : 0;
  const topShapDrivers = prediction?.feature_attributions?.slice(0, 3) ?? [];
  const maxShapAbs = Math.max(
    1,
    ...topShapDrivers.map((d) => Math.abs(d.contribution_pct))
  );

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
          className="inline-flex max-w-full flex-wrap items-center justify-center gap-1 bg-[#F5F5F7] p-1.5 rounded-2xl sm:rounded-full border border-black/[0.06] shadow-[inset_0_1px_2px_rgba(0,0,0,0.03)]"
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
                  className={`relative whitespace-nowrap rounded-full px-3.5 sm:px-4 py-1.5 text-[12px] sm:text-[13px] font-medium transition-colors ${
                    isActive
                      ? "text-[#1D1D1F]"
                      : "text-[#6E6E73] hover:text-[#1D1D1F]"
                  }`}
                >
                  {isActive && (
                    <motion.span
                      layoutId="collisionLabPresetPill"
                      transition={{ type: "spring", stiffness: 450, damping: 34 }}
                      className="absolute inset-0 rounded-full bg-white shadow-sm ring-1 ring-black/[0.05]"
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

        <div className="flex flex-wrap items-center justify-center gap-2 text-center">
          <p className="text-[13px] text-[#6E6E73]">
            {activePreset
              ? activePreset.description
              : "Custom parameter configuration — click Start Simulation to compute outcome."}
          </p>
          <div className="inline-flex items-center gap-1.5 rounded-full bg-[#F5F5F7] border border-black/[0.06] px-2.5 py-0.5 font-mono text-[11px] tabular-nums text-[#1D1D1F]">
            <span>
              γ = {(params.projectile_mass / Math.max(1e-6, params.target_mass)).toFixed(2)}
            </span>
            <span className="text-[#D2D2D7]">|</span>
            <span>θ = {params.impact_angle_deg.toFixed(0)}°</span>
          </div>
        </div>
      </div>

      {/* Main Bento Grid: Left Controls (4 cols) + Sticky Right 3D Viewport & Controls (8 cols) */}
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-5 items-start">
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
                min={0.001}
                max={10.0}
                step={params.target_mass < 0.05 ? 0.001 : 0.05}
                unit="M⊕"
                decimals={params.target_mass < 0.05 ? 4 : 2}
                onChange={(v) => updateParam("target_mass", v)}
              />
              <SliderRow
                id="slider-projectile-mass"
                label="Projectile Mass"
                value={params.projectile_mass}
                min={0.0001}
                max={Math.max(0.001, params.target_mass)}
                step={params.projectile_mass < 0.02 ? 0.0005 : 0.01}
                unit="M⊕"
                decimals={params.projectile_mass < 0.02 ? 4 : 2}
                onChange={(v) => updateParam("projectile_mass", v)}
              />
              <SliderRow
                id="slider-velocity"
                label="Impact Velocity"
                value={params.impact_velocity_kms}
                min={1.0}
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
              <AdvancedAnglesSection
                idPrefix="lab"
                params={params}
                onUpdateParam={updateParam}
              />
            </div>
          </div>

          <div className="mt-6 space-y-2.5">
            {error && (
              <p className="rounded-2xl bg-[#FF3B30]/10 px-3 py-2 text-[12px] text-[#D70015]">
                {error}
              </p>
            )}
            <div className="rounded-2xl bg-white/75 border border-black/[0.06] p-2 space-y-2 shadow-[0_1px_3px_rgba(0,0,0,0.03)]">
              <div className="grid grid-cols-2 gap-2">
                <button
                  type="button"
                  onClick={() => setBodyModalOpen(true)}
                  className="inline-flex items-center justify-center gap-1.5 rounded-xl bg-white hover:bg-[#F5F5F7] border border-black/[0.08] px-3 h-9 text-[12px] font-medium text-[#1D1D1F] shadow-sm transition-all duration-150 hover:-translate-y-0.5 hover:shadow"
                >
                  <Globe2 className="h-3.5 w-3.5 text-[#0071E3] shrink-0" />
                  <span>Import Body</span>
                </button>
                <button
                  type="button"
                  onClick={() => setInverseOpen(true)}
                  className="inline-flex items-center justify-center gap-1.5 rounded-xl bg-white hover:bg-[#F5F5F7] border border-black/[0.08] px-3 h-9 text-[12px] font-medium text-[#1D1D1F] shadow-sm transition-all duration-150 hover:-translate-y-0.5 hover:shadow"
                >
                  <Compass className="h-3.5 w-3.5 text-[#5856D6] shrink-0" />
                  <span>Inverse Solver</span>
                </button>
              </div>
              <CopyShareLinkButton
                params={params}
                className="w-full h-9 rounded-xl transition-all duration-150 hover:-translate-y-0.5"
              />
            </div>
          </div>
        </div>

        {/* 3. Right Sticky Bento Column — Fixed-Height 3D Orbital Viewport + Start/Reset Bar */}
        <div className="lg:col-span-8 lg:sticky lg:top-20 flex flex-col gap-3 lg:h-[calc(100vh-110px)] max-h-[680px]">
          <div className="flex-1 min-h-0 rounded-3xl overflow-hidden border border-black/[0.08] bg-[#0B0D14]">
            <Suspense
              fallback={
                <div className="flex h-full w-full items-center justify-center bg-[#0B0D14] text-[13px] text-white/60">
                  Initializing 3D orbital viewport...
                </div>
              }
            >
              <CollisionViewport3D
                params={params}
                prediction={prediction}
                simRunId={simRunId}
                simPhase={simPhase}
                onPhaseChange={setSimPhase}
                onOutcomeStageReached={handleOutcomeStageReached}
              />
            </Suspense>
          </div>

          <div className="shrink-0 bg-[#F5F5F7] rounded-2xl px-4 py-3 border border-black/[0.06] flex flex-wrap items-center justify-between gap-3">
            <div className="flex flex-wrap items-center gap-2 text-[12px] text-[#6E6E73]">
              <span
                className={`inline-flex items-center gap-1.5 rounded-full px-2.5 py-0.5 text-[11px] font-medium border ${
                  isBackendConnected
                    ? "bg-white text-[#1D1D1F] border-black/[0.06]"
                    : "bg-[#FF3B30]/10 text-[#C41E16] border-[#FF3B30]/20"
                }`}
              >
                <span
                  className={`h-1.5 w-1.5 rounded-full ${
                    isBackendConnected
                      ? "bg-[#34C759] animate-pulse"
                      : "bg-[#FF3B30]"
                  }`}
                />
                <span>
                  {isBackendConnected
                    ? "ML Engine Connected · XGBoost + SHAP"
                    : "ML Engine Offline"}
                </span>
              </span>
              <span className="font-medium text-[#1D1D1F]">
                {prediction?.regime ?? "Ready"}
              </span>
              <span>·</span>
              <span className="tabular-nums">
                {params.target_mass.toFixed(2)} vs {params.projectile_mass.toFixed(2)} M⊕ at{" "}
                {params.impact_velocity_kms.toFixed(1)} km/s
              </span>
            </div>

            <div className="flex items-center gap-2.5 ml-auto">
              <button
                type="button"
                onClick={resetSimulation}
                disabled={isPredicting}
                className="inline-flex items-center justify-center gap-1.5 rounded-full bg-white hover:bg-black/[0.03] border border-black/[0.08] px-4 h-10 text-[13px] font-medium text-[#1D1D1F] shadow-sm transition-colors disabled:opacity-50"
              >
                <RotateCcw className="h-3.5 w-3.5 text-[#6E6E73]" />
                <span>Reset</span>
              </button>

              <button
                type="button"
                onClick={simulateImpact}
                disabled={isPredicting}
                className="apple-pill-primary h-10 px-6 text-[14px] font-medium gap-2 disabled:opacity-60"
              >
                {isPredicting ? (
                  <>
                    <Loader2 className="h-4 w-4 animate-spin" />
                    <span>Computing Surrogate...</span>
                  </>
                ) : (
                  <>
                    <Play className="h-3.5 w-3.5 fill-current" />
                    <span>Start Simulation</span>
                  </>
                )}
              </button>
            </div>
          </div>
        </div>
      </div>

      {/* 3.5 Prominent Live ML & SHAP Outcome Summary Card */}
      {prediction && (
        <motion.section
          aria-label="XGBoost and SHAP prediction outcome"
          initial={{ opacity: 0, y: 8 }}
          animate={{
            opacity: 1,
            y: 0,
            scale: outcomeRevealed ? [1, 1.006, 1] : 1,
          }}
          transition={{ duration: 0.35, ease: [0.22, 1, 0.36, 1] }}
          className={`rounded-3xl p-5 sm:p-6 border transition-shadow ${
            outcomeRevealed
              ? "bg-white border-[#0071E3]/35 shadow-[0_10px_30px_rgba(0,113,227,0.08)]"
              : "bg-[#F5F5F7] border-black/[0.06]"
          }`}
        >
          <div className="flex flex-wrap items-center justify-between gap-3 pb-4 border-b border-black/[0.06]">
            <div className="flex flex-wrap items-center gap-2.5">
              <span className="inline-flex items-center gap-1.5 rounded-full bg-[#0071E3]/10 text-[#0071E3] px-2.5 py-1 text-[11px] font-semibold">
                <Sparkles className="h-3 w-3" />
                <span>
                  {outcomeRevealed
                    ? "Post-Impact ML Outcome"
                    : "Live XGBoost + SHAP Prediction"}
                </span>
              </span>
              <h3
                className={`text-[18px] sm:text-[20px] font-semibold tracking-[-0.02em] ${
                  REGIME_TEXT_COLOR[prediction.regime] ?? "text-[#1D1D1F]"
                }`}
              >
                {prediction.regime}
              </h3>
              <span className="rounded-full bg-white px-2.5 py-0.5 font-mono tabular-nums text-[12px] font-semibold text-[#1D1D1F] border border-black/[0.08]">
                {topConfidencePct.toFixed(1)}% confidence
              </span>
            </div>

            <div className="flex flex-wrap items-center gap-2">
              <button
                type="button"
                onClick={() =>
                  document
                    .getElementById("phase-physics")
                    ?.scrollIntoView({ behavior: "smooth" })
                }
                className="inline-flex items-center gap-1 rounded-full bg-white hover:bg-black/[0.03] border border-black/[0.08] px-3 py-1.5 text-[12px] font-medium text-[#1D1D1F] transition-colors"
              >
                <span>Phase Physics Map</span>
              </button>
              <Link
                to="/dashboard"
                className="inline-flex items-center gap-1 rounded-full bg-[#0071E3] hover:bg-[#0077ED] px-3.5 py-1.5 text-[12px] font-medium text-white shadow-sm transition-colors"
              >
                <span>View Full SHAP &amp; Phase Analysis</span>
                <ArrowRight className="h-3.5 w-3.5" />
              </Link>
            </div>
          </div>

          <div className="mt-4 grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-3.5">
            {/* Remnant Mass + 80% CI + M_earth */}
            <div className="rounded-2xl bg-[#F5F5F7] border border-black/[0.05] p-3.5">
              <p className="text-[11px] font-medium text-[#6E6E73]">
                Largest Remnant (M_lr / M_tot)
              </p>
              <div className="mt-1 flex items-baseline gap-1.5">
                <span className="font-mono tabular-nums text-[20px] font-semibold text-[#1D1D1F]">
                  {mlMassRatioPct.toFixed(1)}%
                </span>
                <span className="font-mono tabular-nums text-[12px] font-medium text-[#6E6E73]">
                  ± {remCiHalfBandPct.toFixed(1)}%
                </span>
              </div>
              <p className="mt-1 font-mono tabular-nums text-[11px] text-[#6E6E73]">
                {largestMass < 0.01
                  ? largestMass.toFixed(4)
                  : largestMass.toFixed(3)}{" "}
                M⊕ · 80% CI [{prediction.remnant_mass_ci_low.toFixed(2)}–
                {prediction.remnant_mass_ci_high.toFixed(2)}]
              </p>
            </div>

            {/* Core Fraction + Debris Disk */}
            <div className="rounded-2xl bg-[#F5F5F7] border border-black/[0.05] p-3.5">
              <p className="text-[11px] font-medium text-[#6E6E73]">
                Core Fraction (Z_lr) &amp; Disk Mass
              </p>
              <div className="mt-1 flex items-baseline justify-between gap-2">
                <span className="font-mono tabular-nums text-[20px] font-semibold text-[#1D1D1F]">
                  {(corePostFrac * 100).toFixed(1)}%
                </span>
                {prediction.super_mercury_candidate && (
                  <span className="rounded-full bg-[#FF9F0A]/15 text-[#A85A00] px-2 py-0.5 text-[10px] font-semibold">
                    Super-Mercury
                  </span>
                )}
              </div>
              <p className="mt-1 font-mono tabular-nums text-[11px] text-[#6E6E73]">
                Disk M_disk/M_tot: {(prediction.debris_disk_mass_ratio * 100).toFixed(2)}% (
                {prediction.debris_disk_mass.toFixed(3)} M⊕)
              </p>
            </div>

            {/* Volatile Retention + ML vs L&S Delta */}
            <div className="rounded-2xl bg-[#F5F5F7] border border-black/[0.05] p-3.5">
              <p className="text-[11px] font-medium text-[#6E6E73]">
                Volatiles Retained &amp; L&amp;S Delta
              </p>
              <div className="mt-1 flex items-baseline justify-between gap-2">
                <span className="font-mono tabular-nums text-[20px] font-semibold text-[#1D1D1F]">
                  {(prediction.volatile_retention_fraction * 100).toFixed(0)}%
                </span>
                <span className="text-[11px] text-[#6E6E73]">H₂O / atm</span>
              </div>
              <p className="mt-1 font-mono tabular-nums text-[11px] text-[#6E6E73]">
                ML vs L&amp;S (2012): {analyticalDelta >= 0 ? "+" : ""}
                {analyticalDelta.toFixed(3)} M⊕
              </p>
            </div>

            {/* Top 3 SHAP Feature Drivers */}
            <div className="rounded-2xl bg-[#F5F5F7] border border-black/[0.05] p-3.5">
              <p className="text-[11px] font-medium text-[#6E6E73] mb-1.5">
                Top 3 SHAP Feature Drivers
              </p>
              <div className="space-y-1.5">
                {topShapDrivers.map((driver) => {
                  const positive = driver.contribution_pct >= 0;
                  const widthPct = Math.min(
                    100,
                    (Math.abs(driver.contribution_pct) / maxShapAbs) * 100
                  );
                  return (
                    <div key={driver.feature} className="space-y-0.5">
                      <div className="flex items-center justify-between text-[10px]">
                        <span className="truncate font-medium text-[#1D1D1F] max-w-[140px]">
                          {positive ? "+" : ""}
                          {driver.label}
                        </span>
                        <span
                          className={`font-mono tabular-nums font-semibold ${
                            positive ? "text-[#0071E3]" : "text-[#B25000]"
                          }`}
                        >
                          {positive ? "+" : ""}
                          {driver.contribution_pct.toFixed(1)}%
                        </span>
                      </div>
                      <div className="h-1 w-full rounded-full bg-[#E5E5EA] overflow-hidden">
                        <div
                          style={{ width: `${widthPct}%` }}
                          className={`h-full rounded-full ${
                            positive ? "bg-[#0071E3]" : "bg-[#FF9F0A]"
                          }`}
                        />
                      </div>
                    </div>
                  );
                })}
              </div>
            </div>
          </div>
        </motion.section>
      )}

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
                  {largestMass < 0.01
                    ? largestMass.toFixed(4)
                    : largestMass.toFixed(3)}{" "}
                  M⊕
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
              {prediction && (
                <div className="flex items-center justify-between text-[11px] tabular-nums text-[#6E6E73]">
                  <span>
                    80% CI: {prediction.remnant_mass_ci_low.toFixed(3)}–
                    {prediction.remnant_mass_ci_high.toFixed(3)} M⊕
                  </span>
                  <span>
                    L&amp;S: {prediction.analytical_remnant_mass.toFixed(3)} M⊕
                  </span>
                </div>
              )}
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

            <div className="pt-3 border-t border-black/[0.06] space-y-3">
              <CoreEnrichmentMeter
                ironFraction={
                  prediction?.post_impact_core_fraction ??
                  prediction?.largest_remnant_iron_fraction ??
                  null
                }
                initialCoreFraction={params.target_core_fraction}
                ciLow={prediction?.core_fraction_ci_low ?? null}
                ciHigh={prediction?.core_fraction_ci_high ?? null}
                isSuperMercury={prediction?.super_mercury_candidate ?? false}
              />

              <div className="grid grid-cols-2 gap-2">
                <div className="rounded-2xl bg-white px-3 py-2 border border-black/[0.04]">
                  <p className="text-[11px] text-[#6E6E73]">Debris Disk</p>
                  <p className="mt-0.5 tabular-nums text-[13px] font-semibold text-[#1D1D1F]">
                    {prediction
                      ? `${(prediction.debris_disk_mass_ratio * 100).toFixed(1)}%`
                      : "—"}
                    {prediction && (
                      <span className="ml-1 text-[11px] font-normal text-[#6E6E73]">
                        ({prediction.debris_disk_mass.toFixed(3)} M⊕)
                      </span>
                    )}
                  </p>
                </div>
                <div className="rounded-2xl bg-white px-3 py-2 border border-black/[0.04]">
                  <p className="text-[11px] text-[#6E6E73]">Volatile Retention</p>
                  <p className="mt-0.5 tabular-nums text-[13px] font-semibold text-[#1D1D1F]">
                    {prediction
                      ? `${(prediction.volatile_retention_fraction * 100).toFixed(0)}%`
                      : "—"}
                  </p>
                </div>
              </div>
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

              <div className="flex items-center justify-between rounded-2xl bg-white px-4 py-2.5 border border-black/[0.04]">
                <dt className="text-[12px] text-[#6E6E73]">
                  L&amp;S Disruption Ratio (Q_R / Q*_RD)
                </dt>
                <dd className="tabular-nums text-[14px] font-semibold text-[#1D1D1F]">
                  {prediction
                    ? `${prediction.analytical_energy_ratio.toFixed(2)}×`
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

      <ExoplanetModal
        open={bodyModalOpen}
        onClose={() => setBodyModalOpen(false)}
        onSelectPlanet={handleSelectExoplanet}
        onSelectSmallBody={handleSelectSmallBody}
      />

      <InverseSolverDrawer
        open={inverseOpen}
        onClose={() => setInverseOpen(false)}
        onLoadCandidate={(candidateParams, label) =>
          loadScenario(candidateParams, label)
        }
      />
    </div>
  );
}
