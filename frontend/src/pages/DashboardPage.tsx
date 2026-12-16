import { lazy, Suspense, useCallback, useState } from "react";
import {
  AlertTriangle,
  CheckCircle2,
  Compass,
  Download,
  GitMerge,
  Globe,
  Loader2,
  Play,
  RefreshCw,
  RotateCcw,
  SlidersHorizontal,
  WifiOff,
} from "lucide-react";
import { ExoplanetModal } from "../components/ExoplanetModal";
import { CoreEnrichmentMeter } from "../components/lab/CoreEnrichmentMeter";
import { ParameterAttributionCard } from "../components/lab/ParameterAttributionCard";
import { AdvancedAnglesSection } from "../components/lab/AdvancedAnglesSection";
import { CopyShareLinkButton } from "../components/lab/CopyShareLinkButton";
import { InverseSolverDrawer } from "../components/lab/InverseSolverDrawer";
import { SliderRow } from "../components/lab/CollisionLab";
import { PhaseSpacePlot } from "../components/physics/PhaseSpacePlot";
import { useCollisionSimulation } from "../hooks/useCollisionSimulation";
import { getPresetShortLabel } from "../lib/presets";
import type {
  ExoplanetRecord,
  PredictRequest,
  PredictResponse,
  SbdbBodyRecord,
} from "../types/api";

const CollisionViewport3D = lazy(() =>
  import("../components/three/CollisionViewport3D").then((m) => ({
    default: m.CollisionViewport3D,
  }))
);

interface SimulationRunEntry {
  id: string;
  timestamp: string;
  source: string;
  chainIndex: number | null;
  inputs: PredictRequest;
  result: PredictResponse;
}

const REGIME_PILL_STYLES: Record<string, string> = {
  "Perfect Merger":
    "bg-[#34C759]/12 text-[#1F7A35] border-[#34C759]/25",
  "Partial Accretion":
    "bg-[#0071E3]/12 text-[#005BB5] border-[#0071E3]/25",
  "Hit-and-Run":
    "bg-[#FF9F0A]/14 text-[#A85A00] border-[#FF9F0A]/30",
  "Catastrophic Disruption":
    "bg-[#FF3B30]/12 text-[#C41E16] border-[#FF3B30]/25",
};

export function DashboardPage() {
  const [history, setHistory] = useState<SimulationRunEntry[]>([]);
  const [exoplanetModalOpen, setExoplanetModalOpen] = useState<boolean>(false);
  const [inverseDrawerOpen, setInverseDrawerOpen] = useState<boolean>(false);
  const [importedExoplanet, setImportedExoplanet] = useState<ExoplanetRecord | null>(null);
  const [importedSmallBody, setImportedSmallBody] = useState<{
    body: SbdbBodyRecord;
    role: "target" | "projectile";
  } | null>(null);

  const handlePredictSuccess = useCallback(
    (
      input: PredictRequest,
      result: PredictResponse,
      sourceLabel: string,
      isSimulatedRun: boolean,
      runChainIndex: number | null
    ) => {
      if (!isSimulatedRun) return;

      const entry: SimulationRunEntry = {
        id: `${Date.now()}-${Math.random().toString(36).slice(2, 7)}`,
        timestamp: new Date().toLocaleTimeString([], {
          hour: "2-digit",
          minute: "2-digit",
          second: "2-digit",
        }),
        source: sourceLabel,
        chainIndex: runChainIndex,
        inputs: { ...input },
        result,
      };
      setHistory((prev) => [entry, ...prev]);
    },
    []
  );

  const sim = useCollisionSimulation({
    onPredictSuccess: handlePredictSuccess,
  });

  const {
    presets,
    activePresetId,
    params,
    prediction,
    predictionParams,
    health,
    connectionStatus,
    connectionMessage,
    isPredicting,
    error,
    simRunId,
    simPhase,
    chainIndex,
    setSimPhase,
    updateParam,
    selectPreset,
    loadScenario,
    simulateImpact,
    reloadParamsAndSimulate,
    chainRemnantToNextTarget,
    retryConnection,
  } = sim;

  const activeModelParams = prediction && predictionParams ? predictionParams : params;
  const totalMass = activeModelParams.target_mass + activeModelParams.projectile_mass;
  const largestRemnant = prediction?.largest_remnant_mass ?? 0;
  const debrisPct = (prediction?.debris_mass_fraction ?? 0) * 100;
  const topProb = prediction
    ? (prediction.regime_probabilities[prediction.regime] ?? 0) * 100
    : 0;
  const canChainRemnant =
    simPhase === "post_impact" &&
    !isPredicting &&
    prediction !== null &&
    prediction.regime !== "Catastrophic Disruption" &&
    prediction.largest_remnant_mass >= 0.05;

  const sidebarError = error ?? connectionMessage;
  const connectionBadge = {
    connecting: {
      label: "Connecting...",
      textClass: "text-[#6E6E73]",
    },
    connected: {
      label: "API Connected",
      textClass: "text-[#1D1D1F]",
    },
    degraded: {
      label: "API Degraded",
      textClass: "text-[#A85A00]",
    },
    disconnected: {
      label: "API Disconnected",
      textClass: "text-[#C41E16]",
    },
  }[connectionStatus];

  const exportCsv = () => {
    if (history.length === 0) return;
    const headers = [
      "Timestamp",
      "Scenario",
      "Target_Mass_M_earth",
      "Projectile_Mass_M_earth",
      "Impact_Velocity_kms",
      "Impact_Angle_deg",
      "Orbital_Inclination_deg",
      "Target_Obliquity_deg",
      "Projectile_Obliquity_deg",
      "Target_Spin_Crit",
      "Target_Core_Fraction",
      "Projectile_Core_Fraction",
      "Regime",
      "Largest_Remnant_M_earth",
      "Second_Remnant_M_earth",
      "Debris_Fraction",
      "Post_Impact_Core_Fraction",
      "Net_Angular_Momentum_Ratio",
      "Super_Mercury_Candidate",
      "Escape_Velocity_kms",
      "Normalized_Velocity_v_vesc",
      "Impact_Parameter_b",
      "Analytical_Remnant_M_earth",
      "Analytical_Energy_Ratio_QR_QRD",
      "Debris_Disk_Mass_Ratio",
      "Volatile_Retention_Fraction",
      "Remnant_Mass_CI_Low",
      "Remnant_Mass_CI_High",
      "Core_Fraction_CI_Low",
      "Core_Fraction_CI_High",
    ];

    const rows = history.map((item) => [
      item.timestamp,
      `"${item.source.replace(/"/g, '""')}"`,
      item.inputs.target_mass.toFixed(4),
      item.inputs.projectile_mass.toFixed(4),
      item.inputs.impact_velocity_kms.toFixed(2),
      item.inputs.impact_angle_deg.toFixed(1),
      item.inputs.orbital_inclination_deg.toFixed(1),
      item.inputs.target_obliquity_deg.toFixed(1),
      item.inputs.projectile_obliquity_deg.toFixed(1),
      item.inputs.target_spin_crit.toFixed(2),
      item.inputs.target_core_fraction.toFixed(2),
      item.inputs.projectile_core_fraction.toFixed(2),
      `"${item.result.regime}"`,
      item.result.largest_remnant_mass.toFixed(4),
      item.result.second_remnant_mass.toFixed(4),
      item.result.debris_mass_fraction.toFixed(4),
      (
        item.result.post_impact_core_fraction ??
        item.result.largest_remnant_iron_fraction
      ).toFixed(4),
      item.result.net_angular_momentum_ratio.toFixed(4),
      item.result.super_mercury_candidate ? "true" : "false",
      item.result.escape_velocity_kms.toFixed(3),
      item.result.v_mutual.toFixed(4),
      item.result.impact_parameter_b.toFixed(4),
      item.result.analytical_remnant_mass.toFixed(4),
      item.result.analytical_energy_ratio.toFixed(4),
      item.result.debris_disk_mass_ratio.toFixed(4),
      item.result.volatile_retention_fraction.toFixed(4),
      item.result.remnant_mass_ci_low.toFixed(4),
      item.result.remnant_mass_ci_high.toFixed(4),
      item.result.core_fraction_ci_low.toFixed(4),
      item.result.core_fraction_ci_high.toFixed(4),
    ]);

    const csvContent = [headers.join(","), ...rows.map((r) => r.join(","))].join(
      "\n"
    );
    const blob = new Blob([csvContent], { type: "text/csv;charset=utf-8;" });
    const url = URL.createObjectURL(blob);
    const link = document.createElement("a");
    link.href = url;
    link.download = `orbital-impact-runs-${new Date().toISOString().slice(0, 10)}.csv`;
    link.click();
    URL.revokeObjectURL(url);
  };

  return (
    <div className="flex flex-col lg:flex-row lg:h-[calc(100vh-3rem)] lg:overflow-hidden bg-white text-[#1D1D1F]">
      {/* Left Fixed Sidebar (280px, #F5F5F7, border-r) */}
      <aside className="w-full lg:w-[280px] shrink-0 bg-[#F5F5F7] border-b lg:border-b-0 lg:border-r border-black/[0.08] flex flex-col justify-between p-5 lg:overflow-y-auto">
        <div className="space-y-6">
          <div className="flex items-center justify-between">
            <div className="flex items-center gap-2">
              <SlidersHorizontal className="h-4 w-4 text-[#0071E3]" />
              <h1 className="text-[15px] font-semibold tracking-[-0.02em] text-[#1D1D1F]">
                Mission Control
              </h1>
            </div>
            <span
              className={`rounded-full px-2 py-0.5 text-[10px] font-medium border ${
                chainIndex !== null
                  ? "bg-[#0071E3]/10 text-[#0071E3] border-[#0071E3]/25 font-semibold"
                  : "bg-white text-[#6E6E73] border-black/[0.06]"
              }`}
            >
              {chainIndex !== null ? `Chain #${chainIndex}` : "XGBoost"}
            </span>
          </div>

          {/* Preset Selector */}
          <div className="space-y-2">
            <label
              htmlFor="dashboard-preset-select"
              className="block text-[11px] font-semibold uppercase tracking-[0.05em] text-[#6E6E73]"
            >
              Astrophysical Preset
            </label>
            <select
              id="dashboard-preset-select"
              value={activePresetId}
              onChange={(e) => {
                const chosen = presets.find((p) => p.id === e.target.value);
                if (chosen) selectPreset(chosen);
              }}
              className="w-full rounded-xl bg-white border border-black/[0.08] px-3 py-2 text-[12px] font-medium text-[#1D1D1F] shadow-sm focus:outline-none focus:ring-2 focus:ring-[#0071E3]/30"
            >
              {presets.map((p) => (
                <option key={p.id} value={p.id}>
                  {p.name}
                </option>
              ))}
              {activePresetId === "custom" && (
                <option value="custom">Custom Configuration</option>
              )}
            </select>

            <div className="grid grid-cols-2 gap-1.5 pt-1">
              {presets.map((preset) => {
                const active = preset.id === activePresetId;
                const shortLabel = getPresetShortLabel(preset);
                return (
                  <button
                    key={preset.id}
                    type="button"
                    onClick={() => {
                      setImportedExoplanet(null);
                      setImportedSmallBody(null);
                      selectPreset(preset);
                    }}
                    className={`min-w-0 whitespace-nowrap rounded-lg px-1.5 py-1.5 text-center text-[11px] font-medium transition-colors border ${
                      active
                        ? "bg-white text-[#1D1D1F] border-black/[0.08] shadow-sm"
                        : "bg-transparent text-[#6E6E73] border-transparent hover:bg-white/60 hover:text-[#1D1D1F]"
                    }`}
                    title={preset.name}
                  >
                    {shortLabel}
                  </button>
                );
              })}
            </div>

            <div className="mt-2 grid grid-cols-1 gap-1.5">
              <button
                type="button"
                onClick={() => setExoplanetModalOpen(true)}
                className="inline-flex w-full items-center justify-center gap-1.5 rounded-xl bg-white hover:bg-[#FFFFFF] border border-black/[0.08] px-3 py-2 text-[12px] font-medium text-[#0071E3] shadow-sm transition-colors"
              >
                <Globe className="h-3.5 w-3.5 shrink-0" />
                <span>Import NASA / JPL Body</span>
              </button>
              <button
                type="button"
                onClick={() => setInverseDrawerOpen(true)}
                className="inline-flex w-full items-center justify-center gap-1.5 rounded-xl bg-white hover:bg-[#FFFFFF] border border-black/[0.08] px-3 py-2 text-[12px] font-medium text-[#5856D6] shadow-sm transition-colors"
              >
                <Compass className="h-3.5 w-3.5 shrink-0" />
                <span>Inverse Collision Solver</span>
              </button>
            </div>

            {importedExoplanet && (
              <div className="rounded-xl bg-white border border-[#0071E3]/25 px-3 py-2 text-[11px] space-y-0.5">
                <div className="flex items-center justify-between gap-1">
                  <span className="font-semibold text-[#1D1D1F] truncate">
                    {importedExoplanet.pl_name}
                  </span>
                  <span className="tabular-nums font-semibold text-[#0071E3]">
                    {importedExoplanet.pl_bmasse.toFixed(3)} M⊕
                  </span>
                </div>
                <p className="text-[#6E6E73] truncate">
                  Host: {importedExoplanet.hostname}
                  {importedExoplanet.pl_rade !== null ? ` · ${importedExoplanet.pl_rade.toFixed(2)} R⊕` : ""}
                  {importedExoplanet.sy_dist !== null ? ` · ${importedExoplanet.sy_dist.toFixed(1)} pc` : ""}
                </p>
              </div>
            )}

            {importedSmallBody && (
              <div className="rounded-xl bg-white border border-[#5856D6]/25 px-3 py-2 text-[11px] space-y-0.5">
                <div className="flex items-center justify-between gap-1">
                  <span className="font-semibold text-[#1D1D1F] truncate">
                    {importedSmallBody.body.short_name} ({importedSmallBody.role})
                  </span>
                  <span className="tabular-nums font-semibold text-[#5856D6]">
                    {importedSmallBody.body.mass_earth.toFixed(4)} M⊕
                  </span>
                </div>
                <p className="text-[#6E6E73] truncate">
                  JPL SBDB · {importedSmallBody.body.orbit_class ?? importedSmallBody.body.kind}
                  {importedSmallBody.body.diameter_km !== null
                    ? ` · ${importedSmallBody.body.diameter_km.toFixed(0)} km`
                    : ""}
                </p>
              </div>
            )}
          </div>

          {/* Parameter Sliders */}
          <div className="space-y-4 pt-1 border-t border-black/[0.06]">
            <p className="text-[11px] font-semibold uppercase tracking-[0.05em] text-[#6E6E73] pt-2">
              Orbital Parameters
            </p>

            <SliderRow
              id="dash-target-mass"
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
              id="dash-projectile-mass"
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
              id="dash-velocity"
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
              id="dash-angle"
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
              idPrefix="dash"
              params={params}
              onUpdateParam={updateParam}
            />
          </div>
        </div>

        {/* Bottom Sidebar Action + Health */}
        <div className="mt-6 space-y-3 pt-4 border-t border-black/[0.06]">
          {sidebarError && (
            <div
              role="alert"
              className="rounded-xl bg-[#FF3B30]/10 border border-[#FF3B30]/20 px-3 py-2 text-[11px] text-[#C41E16] space-y-1.5"
            >
              <p>{sidebarError}</p>
              {(connectionStatus === "disconnected" ||
                connectionStatus === "degraded") && (
                <button
                  type="button"
                  onClick={() => void retryConnection()}
                  className="inline-flex items-center gap-1 font-semibold text-[#0071E3] hover:underline"
                >
                  <RefreshCw className="h-3 w-3" />
                  <span>Retry connection</span>
                </button>
              )}
            </div>
          )}

          <button
            type="button"
            onClick={simulateImpact}
            disabled={isPredicting}
            className="apple-pill-primary w-full h-10 text-[13px] font-medium gap-2 disabled:opacity-60"
          >
            {isPredicting ? (
              <>
                <Loader2 className="h-3.5 w-3.5 animate-spin" />
                <span>Simulating...</span>
              </>
            ) : (
              <>
                <Play className="h-3.5 w-3.5 fill-current" />
                <span>Run Simulation</span>
              </>
            )}
          </button>

          <CopyShareLinkButton params={params} className="w-full h-9 text-[12px]" />

          <div className="flex items-center justify-between text-[11px] text-[#6E6E73]">
            <span
              data-testid="dashboard-connection-status"
              data-status={connectionStatus}
              title={connectionMessage ?? undefined}
              className={`inline-flex items-center gap-1.5 font-medium ${connectionBadge.textClass}`}
            >
              {connectionStatus === "connected" && (
                <CheckCircle2 className="h-3.5 w-3.5 text-[#34C759]" />
              )}
              {connectionStatus === "connecting" && (
                <Loader2 className="h-3.5 w-3.5 animate-spin text-[#0071E3]" />
              )}
              {connectionStatus === "degraded" && (
                <AlertTriangle className="h-3.5 w-3.5 text-[#FF9F0A]" />
              )}
              {connectionStatus === "disconnected" && (
                <WifiOff className="h-3.5 w-3.5 text-[#FF3B30]" />
              )}
              <span>{connectionBadge.label}</span>
            </span>
            {health && connectionStatus === "connected" ? (
              <span className="tabular-nums font-medium text-[#1D1D1F]">
                {(health.validation_metrics.validation_accuracy * 100).toFixed(1)}% Acc
              </span>
            ) : connectionStatus !== "connecting" ? (
              <button
                type="button"
                onClick={() => void retryConnection()}
                className="font-medium text-[#0071E3] hover:underline"
              >
                Reconnect
              </button>
            ) : null}
          </div>
        </div>
      </aside>

      {/* Main Workspace (bg-[#FFFFFF]) */}
      <main className="flex-1 min-w-0 bg-white p-4 sm:p-5 lg:overflow-y-auto flex flex-col gap-4">
        {/* Top KPI Strip: 4 Crisp Metric Cards */}
        <section
          aria-label="Key telemetry metrics"
          className="grid grid-cols-1 sm:grid-cols-2 xl:grid-cols-4 gap-3.5"
        >
          <div className="min-w-0 rounded-2xl bg-[#F5F5F7] border border-black/[0.06] px-4 py-3.5">
            <div className="flex items-center justify-between gap-2">
              <p className="text-[11px] font-medium text-[#6E6E73]">
                Predicted Outcome
              </p>
              {prediction?.is_extrapolated && (
                <span
                  title="Input exceeds SPH training bounds (γ > 1.0 or v/v_esc > 25)"
                  className="inline-flex items-center gap-1 rounded-full bg-[#FF9F0A]/14 text-[#A85A00] border border-[#FF9F0A]/30 px-2 py-0.5 text-[10px] font-semibold"
                >
                  <AlertTriangle className="h-2.5 w-2.5 shrink-0" />
                  <span>Extrapolated Bounds</span>
                </span>
              )}
            </div>
            <div className="mt-1.5 flex items-center justify-between gap-2">
              <p className="truncate text-[17px] font-semibold tracking-[-0.02em] text-[#1D1D1F]">
                {prediction?.regime ?? "—"}
              </p>
              {prediction && (
                <span className="shrink-0 tabular-nums text-[12px] font-semibold text-[#0071E3]">
                  {topProb.toFixed(1)}%
                </span>
              )}
            </div>
          </div>

          <div className="min-w-0 rounded-2xl bg-[#F5F5F7] border border-black/[0.06] px-4 py-3.5">
            <p className="text-[11px] font-medium text-[#6E6E73]">
              Largest Remnant Mass
            </p>
            <div className="mt-1.5 flex flex-wrap items-baseline justify-between gap-x-2 gap-y-0.5">
              <p className="tabular-nums text-[18px] font-semibold tracking-[-0.02em] text-[#1D1D1F]">
                {prediction
                  ? `${
                      largestRemnant < 0.01
                        ? largestRemnant.toFixed(4)
                        : largestRemnant.toFixed(3)
                    } M⊕`
                  : "—"}
              </p>
              <span className="tabular-nums text-[11px] text-[#6E6E73]">
                {totalMass > 0 && prediction
                  ? `${((largestRemnant / totalMass) * 100).toFixed(1)}% M_tot`
                  : ""}
              </span>
            </div>
            {prediction && (
              <div className="mt-1 flex flex-wrap items-center justify-between gap-x-2 text-[10px] tabular-nums text-[#6E6E73]">
                <span>
                  80% CI: {prediction.remnant_mass_ci_low.toFixed(3)}–
                  {prediction.remnant_mass_ci_high.toFixed(3)}
                </span>
                <span>L&amp;S: {prediction.analytical_remnant_mass.toFixed(3)} M⊕</span>
              </div>
            )}
            {canChainRemnant && (
              <button
                type="button"
                onClick={chainRemnantToNextTarget}
                className="mt-2.5 inline-flex w-full items-center justify-center gap-1.5 rounded-full bg-[#0071E3] hover:bg-[#0077ED] px-2.5 py-1.5 text-[11px] font-medium text-white shadow-sm transition-colors focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#0071E3]/40"
              >
                <GitMerge className="h-3.5 w-3.5 shrink-0" />
                <span>Chain Remnant → Next Target</span>
              </button>
            )}
          </div>

          <div className="min-w-0 rounded-2xl bg-[#F5F5F7] border border-black/[0.06] px-4 py-3.5">
            <p className="text-[11px] font-medium text-[#6E6E73]">
              Ejected Debris %
            </p>
            <div className="mt-1.5 flex flex-wrap items-baseline justify-between gap-x-2 gap-y-0.5">
              <p className="tabular-nums text-[18px] font-semibold tracking-[-0.02em] text-[#1D1D1F]">
                {prediction ? `${debrisPct.toFixed(1)}%` : "—"}
              </p>
              <span className="tabular-nums text-[11px] text-[#6E6E73]">
                {prediction
                  ? `${(totalMass * prediction.debris_mass_fraction).toFixed(3)} M⊕`
                  : ""}
              </span>
            </div>
            {prediction && (
              <div className="mt-1 flex flex-wrap items-center justify-between gap-x-2 text-[10px] tabular-nums text-[#6E6E73]">
                <span>
                  Disk {(prediction.debris_disk_mass_ratio * 100).toFixed(1)}%
                </span>
                <span>
                  Volatiles {(prediction.volatile_retention_fraction * 100).toFixed(0)}%
                </span>
              </div>
            )}
          </div>

          <div className="min-w-0 rounded-2xl bg-[#F5F5F7] border border-black/[0.06] px-4 py-3.5">
            <p className="text-[11px] font-medium text-[#6E6E73]">
              Energy Ratio v / v_esc
            </p>
            <div className="mt-1.5 flex flex-wrap items-baseline justify-between gap-x-2 gap-y-0.5">
              <p className="tabular-nums text-[18px] font-semibold tracking-[-0.02em] text-[#1D1D1F]">
                {prediction ? `${prediction.v_mutual.toFixed(3)}×` : "—"}
              </p>
              <span className="tabular-nums text-[11px] text-[#6E6E73]">
                {prediction
                  ? `v_esc ${prediction.escape_velocity_kms.toFixed(1)} km/s`
                  : ""}
              </span>
            </div>
            {prediction && (
              <div className="mt-1 flex items-center justify-between text-[10px] tabular-nums text-[#6E6E73]">
                <span>L&amp;S Q_R / Q*_RD</span>
                <span>{prediction.analytical_energy_ratio.toFixed(2)}×</span>
              </div>
            )}
          </div>
        </section>

        {/* Middle Split Row: 3D Collision Viewport (60%) + Live Phase Space Plot (40%) */}
        <section className="grid grid-cols-1 lg:grid-cols-10 gap-4 items-stretch">
          <div className="lg:col-span-6 rounded-3xl overflow-hidden border border-black/[0.08] bg-[#0B0D14] min-h-[300px] sm:min-h-[380px]">
            <Suspense
              fallback={
                <div className="flex h-full min-h-[300px] w-full items-center justify-center bg-[#0B0D14] text-[13px] text-white/60">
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
              />
            </Suspense>
          </div>

          <div className="lg:col-span-4 rounded-3xl bg-[#F5F5F7] border border-black/[0.06] p-4 flex flex-col justify-between gap-4">
            <PhaseSpacePlot
              params={params}
              prediction={prediction}
              compact
              onSelectPhasePoint={(angleDeg, velocityKms) =>
                loadScenario(
                  {
                    ...params,
                    impact_angle_deg: angleDeg,
                    impact_velocity_kms: velocityKms,
                  },
                  "Phase Map Point"
                )
              }
              onLoadPointInLab={(angleDeg, velocityKms) =>
                reloadParamsAndSimulate(
                  {
                    ...params,
                    impact_angle_deg: angleDeg,
                    impact_velocity_kms: velocityKms,
                  },
                  "Phase Map Sweep",
                  null
                )
              }
            />

            <div className="rounded-2xl bg-white border border-black/[0.06] p-3.5 space-y-3">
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
                compact
              />

              <div className="flex items-center justify-between pt-2.5 border-t border-black/[0.06] text-[11px]">
                <span className="font-medium text-[#6E6E73]">
                  Net Angular Momentum (L_net / L_crit)
                </span>
                <span className="tabular-nums font-semibold text-[#1D1D1F]">
                  {prediction
                    ? prediction.net_angular_momentum_ratio.toFixed(3)
                    : "—"}
                </span>
              </div>
            </div>

            <ParameterAttributionCard
              attributions={prediction?.feature_attributions}
              regime={prediction?.regime}
            />
          </div>
        </section>

        {/* Bottom Simulation Run History Table */}
        <section className="rounded-3xl bg-[#F5F5F7] border border-black/[0.06] p-4 sm:p-5">
          <div className="flex flex-wrap items-center justify-between gap-3 mb-3.5">
            <div>
              <h2 className="text-[16px] font-semibold tracking-[-0.02em] text-[#1D1D1F]">
                Simulation Run History
              </h2>
              <p className="text-[12px] text-[#6E6E73]">
                {history.length}{" "}
                {history.length === 1 ? "run logged" : "runs logged"} in this
                session
              </p>
            </div>

            <button
              type="button"
              onClick={exportCsv}
              disabled={history.length === 0}
              className="inline-flex items-center gap-1.5 rounded-full bg-white hover:bg-[#FFFFFF] border border-black/[0.08] px-3.5 py-1.5 text-[12px] font-medium text-[#1D1D1F] shadow-sm transition-colors disabled:opacity-45"
            >
              <Download className="h-3.5 w-3.5 text-[#0071E3]" />
              <span>Export CSV</span>
            </button>
          </div>

          <div className="overflow-x-auto rounded-2xl bg-white border border-black/[0.06]">
            <table className="w-full text-left border-collapse text-[12px]">
              <thead>
                <tr className="border-b border-black/[0.06] text-[11px] font-semibold text-[#6E6E73]">
                  <th className="py-2.5 px-3.5">Time</th>
                  <th className="py-2.5 px-3.5">Scenario</th>
                  <th className="py-2.5 px-3.5">Inputs (M_tar / M_imp / v / θ)</th>
                  <th className="py-2.5 px-3.5">Regime</th>
                  <th className="py-2.5 px-3.5">Remnant (M_lr)</th>
                  <th className="py-2.5 px-3.5">Debris</th>
                  <th className="py-2.5 px-3.5 text-right">Action</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-black/[0.05]">
                {history.length === 0 ? (
                  <tr>
                    <td
                      colSpan={7}
                      className="py-6 text-center text-[12px] text-[#6E6E73]"
                    >
                      Run a simulation to record telemetry snapshots here.
                    </td>
                  </tr>
                ) : (
                  history.map((entry) => {
                    const pillClass =
                      REGIME_PILL_STYLES[entry.result.regime] ??
                      "bg-[#F5F5F7] text-[#1D1D1F] border-black/10";
                    return (
                      <tr
                        key={entry.id}
                        className="hover:bg-[#F5F5F7]/60 transition-colors"
                      >
                        <td className="py-2.5 px-3.5 tabular-nums text-[#6E6E73] whitespace-nowrap">
                          {entry.timestamp}
                        </td>
                        <td className="py-2.5 px-3.5 font-medium text-[#1D1D1F] max-w-[220px]">
                          <div className="flex items-center gap-1.5 min-w-0">
                            {entry.chainIndex !== null && (
                              <span className="shrink-0 inline-flex items-center rounded-full bg-[#0071E3]/10 text-[#0071E3] border border-[#0071E3]/20 px-2 py-0.5 text-[10px] font-semibold">
                                Chain #{entry.chainIndex}
                              </span>
                            )}
                            <span className="truncate">{entry.source}</span>
                          </div>
                        </td>
                        <td className="py-2.5 px-3.5 tabular-nums text-[#1D1D1F] whitespace-nowrap">
                          {entry.inputs.target_mass.toFixed(2)} M⊕ ·{" "}
                          {entry.inputs.projectile_mass.toFixed(2)} M⊕ ·{" "}
                          {entry.inputs.impact_velocity_kms.toFixed(1)} km/s ·{" "}
                          {entry.inputs.impact_angle_deg.toFixed(0)}°
                        </td>
                        <td className="py-2.5 px-3.5 whitespace-nowrap">
                          <span
                            className={`inline-flex items-center rounded-full border px-2.5 py-0.5 text-[11px] font-medium ${pillClass}`}
                          >
                            {entry.result.regime}
                          </span>
                        </td>
                        <td className="py-2.5 px-3.5 tabular-nums font-medium text-[#1D1D1F] whitespace-nowrap">
                          {entry.result.largest_remnant_mass.toFixed(3)} M⊕
                        </td>
                        <td className="py-2.5 px-3.5 tabular-nums text-[#6E6E73] whitespace-nowrap">
                          {(entry.result.debris_mass_fraction * 100).toFixed(1)}%
                        </td>
                        <td className="py-2.5 px-3.5 text-right whitespace-nowrap">
                          <button
                            type="button"
                            onClick={() =>
                              reloadParamsAndSimulate(
                                entry.inputs,
                                entry.source,
                                entry.chainIndex
                              )
                            }
                            className="inline-flex items-center gap-1 rounded-full bg-[#F5F5F7] hover:bg-[#E5E5EA] px-2.5 py-1 text-[11px] font-medium text-[#0071E3] transition-colors"
                          >
                            <RotateCcw className="h-3 w-3" />
                            <span>Reload</span>
                          </button>
                        </td>
                      </tr>
                    );
                  })
                )}
              </tbody>
            </table>
          </div>
        </section>
      </main>
      <ExoplanetModal
        open={exoplanetModalOpen}
        onClose={() => setExoplanetModalOpen(false)}
        onSelectPlanet={(planet) => {
          setImportedSmallBody(null);
          setImportedExoplanet(planet);
          const clampedTarget = Number(
            Math.min(10.0, Math.max(0.001, planet.pl_bmasse)).toFixed(4)
          );
          const clampedProj = Math.min(params.projectile_mass, clampedTarget);
          loadScenario(
            {
              ...params,
              target_mass: clampedTarget,
              projectile_mass: clampedProj,
              target_core_fraction: planet.is_super_mercury_candidate
                ? 0.55
                : params.target_core_fraction,
            },
            `NASA: ${planet.pl_name}`
          );
        }}
        onSelectSmallBody={(body, role) => {
          setImportedExoplanet(null);
          setImportedSmallBody({ body, role });
          if (role === "target") {
            const clampedTarget = Number(
              Math.min(10.0, Math.max(0.001, body.mass_earth)).toFixed(4)
            );
            const clampedProj = Math.min(params.projectile_mass, clampedTarget);
            loadScenario(
              {
                ...params,
                target_mass: clampedTarget,
                projectile_mass: clampedProj,
              },
              `JPL SBDB: ${body.short_name}`
            );
          } else {
            const clampedProj = Number(
              Math.min(params.target_mass, Math.max(0.0001, body.mass_earth)).toFixed(4)
            );
            loadScenario(
              {
                ...params,
                projectile_mass: clampedProj,
              },
              `JPL SBDB: ${body.short_name}`
            );
          }
        }}
      />

      <InverseSolverDrawer
        open={inverseDrawerOpen}
        onClose={() => setInverseDrawerOpen(false)}
        onLoadCandidate={(candidateParams, label) => {
          setImportedExoplanet(null);
          setImportedSmallBody(null);
          loadScenario(candidateParams, label);
        }}
      />
    </div>
  );
}
