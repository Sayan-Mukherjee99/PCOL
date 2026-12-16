import { useEffect, useId, useMemo, useState } from "react";
import { AlertCircle, ArrowRight, Loader2, RefreshCw } from "lucide-react";
import { predictBatchSweep, subscribeApiActivity } from "../../lib/api";
import {
  computeMutualEscapeVelocity,
  computeNormalizedVelocity,
} from "../../lib/physics";
import type {
  AnalyticalCurvePoint,
  BatchSweepPoint,
  PredictRequest,
  PredictResponse,
} from "../../types/api";

type HeatmapMode = "regime" | "remnant" | "uncertainty";

interface PhaseSpacePlotProps {
  params: PredictRequest;
  prediction: PredictResponse | null;
  compact?: boolean;
  onSelectPhasePoint?: (angleDeg: number, velocityKms: number) => void;
  onLoadPointInLab?: (angleDeg: number, velocityKms: number) => void;
}

const CHART = {
  width: 680,
  height: 365,
  padLeft: 64,
  padRight: 26,
  padTop: 18,
  padBottom: 48,
  xMin: 0,
  xMax: 90,
  yMin: 0.5,
  yMax: 7.5,
};

const N_ANGLES = 20;
const N_VELS = 20;

// Cell-center coordinates tiling [0, 90] deg x [0.5, 7.5] v/v_esc uniformly
const ANGLES_GRID = Array.from({ length: N_ANGLES }, (_, i) =>
  Number((((i + 0.5) / N_ANGLES) * (CHART.xMax - CHART.xMin) + CHART.xMin).toFixed(2))
);
const V_GRID = Array.from({ length: N_VELS }, (_, i) =>
  Number((((i + 0.5) / N_VELS) * (CHART.yMax - CHART.yMin) + CHART.yMin).toFixed(3))
);

const REGIME_RGBA: Record<string, [number, number, number]> = {
  "Perfect Merger": [52, 199, 89],
  "Partial Accretion": [0, 113, 227],
  "Hit-and-Run": [255, 159, 10],
  "Catastrophic Disruption": [255, 59, 48],
};

function interpolateStops(
  t: number,
  stops: [number, [number, number, number]][]
): [number, number, number] {
  const clamped = Math.min(1, Math.max(0, t));
  for (let i = 0; i < stops.length - 1; i++) {
    const [t0, c0] = stops[i];
    const [t1, c1] = stops[i + 1];
    if (clamped >= t0 && clamped <= t1) {
      const u = (clamped - t0) / Math.max(1e-6, t1 - t0);
      return [
        Math.round(c0[0] + (c1[0] - c0[0]) * u),
        Math.round(c0[1] + (c1[1] - c0[1]) * u),
        Math.round(c0[2] + (c1[2] - c0[2]) * u),
      ];
    }
  }
  return stops[stops.length - 1][1];
}

// Viridis-inspired continuous colormap for M_lr / M_tot in [0, 1]
const VIRIDIS_STOPS: [number, [number, number, number]][] = [
  [0.0, [68, 1, 84]],
  [0.25, [59, 82, 139]],
  [0.5, [33, 145, 140]],
  [0.75, [94, 201, 98]],
  [1.0, [253, 231, 37]],
];

// Slate-to-amber/crimson ramp for 80% quantile uncertainty halfwidth
const UNCERTAINTY_STOPS: [number, [number, number, number]][] = [
  [0.0, [226, 232, 240]],
  [0.35, [56, 189, 248]],
  [0.7, [245, 158, 11]],
  [1.0, [239, 68, 68]],
];

function xToPx(angleDeg: number): number {
  const plotW = CHART.width - CHART.padLeft - CHART.padRight;
  const clamped = Math.min(CHART.xMax, Math.max(CHART.xMin, angleDeg));
  return (
    CHART.padLeft +
    ((clamped - CHART.xMin) / (CHART.xMax - CHART.xMin)) * plotW
  );
}

function yToPxRaw(vNorm: number): number {
  const plotH = CHART.height - CHART.padTop - CHART.padBottom;
  return (
    CHART.padTop +
    plotH -
    ((vNorm - CHART.yMin) / (CHART.yMax - CHART.yMin)) * plotH
  );
}

function yToPx(vNorm: number): number {
  const clamped = Math.min(CHART.yMax, Math.max(CHART.yMin, vNorm));
  return yToPxRaw(clamped);
}

function buildSmoothHeatmapUrl(
  gridPoints: BatchSweepPoint[],
  mode: HeatmapMode
): string | null {
  if (typeof document === "undefined" || gridPoints.length !== N_ANGLES * N_VELS) {
    return null;
  }

  // Render at native 20x20 lattice then upscale smoothly with bilinear filtering onto 240x240 canvas
  const srcCanvas = document.createElement("canvas");
  srcCanvas.width = N_ANGLES;
  srcCanvas.height = N_VELS;
  const sCtx = srcCanvas.getContext("2d");
  if (!sCtx) return null;

  const imgData = sCtx.createImageData(N_ANGLES, N_VELS);
  for (let ai = 0; ai < N_ANGLES; ai++) {
    for (let vi = 0; vi < N_VELS; vi++) {
      const pt = gridPoints[ai * N_VELS + vi];
      if (!pt) continue;

      // Canvas Y=0 is top (highest v_mutual), so invert vi
      const py = N_VELS - 1 - vi;
      const offset = (py * N_ANGLES + ai) * 4;

      let r = 0;
      let g = 113;
      let b = 227;
      let a = 90;

      if (mode === "regime") {
        const rgb = REGIME_RGBA[pt.regime] ?? [0, 113, 227];
        r = rgb[0];
        g = rgb[1];
        b = rgb[2];
        a = Math.round((0.16 + pt.confidence * 0.24) * 255);
      } else if (mode === "remnant") {
        const clampedRatio = Math.min(1, Math.max(0, pt.largest_remnant_mass_ratio));
        [r, g, b] = interpolateStops(clampedRatio, VIRIDIS_STOPS);
        a = 175;
      } else {
        const ciHalf = pt.uncertainty_ci_halfwidth ?? (1 - pt.confidence) * 0.22;
        const normUnc = Math.min(1, Math.max(0, ciHalf / 0.22));
        [r, g, b] = interpolateStops(normUnc, UNCERTAINTY_STOPS);
        a = Math.round((0.35 + normUnc * 0.45) * 255);
      }

      imgData.data[offset] = r;
      imgData.data[offset + 1] = g;
      imgData.data[offset + 2] = b;
      imgData.data[offset + 3] = a;
    }
  }
  sCtx.putImageData(imgData, 0, 0);

  const outCanvas = document.createElement("canvas");
  outCanvas.width = 240;
  outCanvas.height = 240;
  const oCtx = outCanvas.getContext("2d");
  if (!oCtx) return null;
  oCtx.imageSmoothingEnabled = true;
  oCtx.imageSmoothingQuality = "high";
  oCtx.drawImage(srcCanvas, 0, 0, outCanvas.width, outCanvas.height);

  return outCanvas.toDataURL("image/png");
}

export function PhaseSpacePlot({
  params,
  prediction,
  compact = false,
  onSelectPhasePoint,
  onLoadPointInLab,
}: PhaseSpacePlotProps) {
  const clipId = useId();
  const [gridPoints, setGridPoints] = useState<BatchSweepPoint[]>([]);
  const [analyticalCurve, setAnalyticalCurve] = useState<AnalyticalCurvePoint[]>([]);
  const [sweepMs, setSweepMs] = useState<number | null>(null);
  const [loadingSweep, setLoadingSweep] = useState<boolean>(false);
  const [sweepError, setSweepError] = useState<string | null>(null);
  const [retryNonce, setRetryNonce] = useState<number>(0);
  const [showAnalytical, setShowAnalytical] = useState<boolean>(true);
  const [mode, setMode] = useState<HeatmapMode>("regime");
  const [hovered, setHovered] = useState<BatchSweepPoint | null>(null);
  const [selectedPoint, setSelectedPoint] = useState<{
    angleDeg: number;
    vMutual: number;
    velocityKms: number;
    wasClamped: boolean;
    regime: string;
  } | null>(null);

  useEffect(() => {
    const controller = new AbortController();
    const timer = window.setTimeout(() => {
      setLoadingSweep(true);
      setSweepError(null);
      predictBatchSweep(
        {
          target_mass: params.target_mass,
          projectile_mass: params.projectile_mass,
          orbital_inclination_deg: params.orbital_inclination_deg,
          target_obliquity_deg: params.target_obliquity_deg,
          projectile_obliquity_deg: params.projectile_obliquity_deg,
          target_spin_crit: params.target_spin_crit,
          target_core_fraction: params.target_core_fraction,
          projectile_core_fraction: params.projectile_core_fraction,
          angles_deg: ANGLES_GRID,
          v_mutual_values: V_GRID,
        },
        controller.signal
      )
        .then((res) => {
          setGridPoints(res.points);
          setAnalyticalCurve(res.analytical_disruption_curve);
          setSweepMs(res.elapsed_ms);
          setSweepError(null);
        })
        .catch((err) => {
          if ((err as Error).name !== "AbortError") {
            setGridPoints([]);
            setAnalyticalCurve([]);
            setSweepMs(null);
            setSweepError(
              err instanceof Error
                ? err.message
                : "Failed to load 2D phase-space sweep."
            );
          }
        })
        .finally(() => {
          if (!controller.signal.aborted) setLoadingSweep(false);
        });
    }, 180);

    return () => {
      window.clearTimeout(timer);
      controller.abort();
    };
  }, [
    params.target_mass,
    params.projectile_mass,
    params.orbital_inclination_deg,
    params.target_obliquity_deg,
    params.projectile_obliquity_deg,
    params.target_spin_crit,
    params.target_core_fraction,
    params.projectile_core_fraction,
    retryNonce,
  ]);

  // Automatically re-run a failed sweep as soon as backend connectivity recovers.
  useEffect(() => {
    if (!sweepError) return;
    return subscribeApiActivity((event) => {
      if (event.ok && event.path !== "/api/predict/batch") {
        setRetryNonce((n) => n + 1);
      }
    });
  }, [sweepError]);

  const liveVMutual =
    prediction &&
    Math.abs(
      prediction.impact_parameter_b -
        Math.sin((params.impact_angle_deg * Math.PI) / 180)
    ) < 0.005
      ? prediction.v_mutual
      : computeNormalizedVelocity(
          params.target_mass,
          params.projectile_mass,
          params.impact_velocity_kms
        );

  const cx = xToPx(params.impact_angle_deg);
  const cy = yToPx(liveVMutual);

  const xTicks = [0, 15, 30, 45, 60, 75, 90];
  const yTicks = [1, 2, 3, 4, 5, 6, 7];

  const plotRight = CHART.width - CHART.padRight;
  const plotBottom = CHART.height - CHART.padBottom;
  const plotW = plotRight - CHART.padLeft;
  const plotH = plotBottom - CHART.padTop;

  const cellW = plotW / N_ANGLES;
  const cellH = plotH / N_VELS;

  const heatmapUrl = useMemo(
    () => buildSmoothHeatmapUrl(gridPoints, mode),
    [gridPoints, mode]
  );

  // Crisp vector contour segments separating distinct collision regime domains
  const boundaryContourPath = useMemo(() => {
    if (gridPoints.length !== N_ANGLES * N_VELS) return "";
    const segs: string[] = [];
    for (let ai = 0; ai < N_ANGLES; ai++) {
      for (let vi = 0; vi < N_VELS; vi++) {
        const pt = gridPoints[ai * N_VELS + vi];
        if (!pt) continue;
        const cellBottom = plotBottom - vi * cellH;
        const cellTop = cellBottom - cellH;
        const cellLeft = CHART.padLeft + ai * cellW;
        const cellRight = cellLeft + cellW;
        if (ai + 1 < N_ANGLES) {
          const right = gridPoints[(ai + 1) * N_VELS + vi];
          if (right && right.regime !== pt.regime) {
            segs.push(`M${cellRight.toFixed(1)},${cellTop.toFixed(1)}L${cellRight.toFixed(1)},${cellBottom.toFixed(1)}`);
          }
        }
        if (vi + 1 < N_VELS) {
          const top = gridPoints[ai * N_VELS + (vi + 1)];
          if (top && top.regime !== pt.regime) {
            segs.push(`M${cellLeft.toFixed(1)},${cellTop.toFixed(1)}L${cellRight.toFixed(1)},${cellTop.toFixed(1)}`);
          }
        }
      }
    }
    return segs.join(" ");
  }, [gridPoints, cellW, cellH, plotBottom]);

  const analyticalPath = useMemo(() => {
    if (analyticalCurve.length === 0) return "";
    return analyticalCurve
      .map((pt, idx) => {
        const px = xToPx(pt.impact_angle_deg);
        const py = yToPxRaw(pt.v_mutual);
        return `${idx === 0 ? "M" : "L"}${px.toFixed(1)},${py.toFixed(1)}`;
      })
      .join(" ");
  }, [analyticalCurve]);

  const handleCellClick = (pt: BatchSweepPoint) => {
    const vEsc = computeMutualEscapeVelocity(
      params.target_mass,
      params.projectile_mass
    );
    const rawVelocityKms = pt.v_mutual * vEsc;
    const velocityKms = Number(
      Math.min(60.0, Math.max(1.0, rawVelocityKms)).toFixed(1)
    );
    const wasClamped = rawVelocityKms > 60.0 || rawVelocityKms < 1.0;
    const angleDeg = Math.round(pt.impact_angle_deg);
    setSelectedPoint({
      angleDeg,
      vMutual: pt.v_mutual,
      velocityKms,
      wasClamped,
      regime: pt.regime,
    });
    onSelectPhasePoint?.(angleDeg, velocityKms);
  };

  // Compute cursor-following tooltip coordinates inside SVG plot container
  const hoveredTooltipStyle = useMemo(() => {
    if (!hovered) return null;
    const px = xToPx(hovered.impact_angle_deg);
    const py = yToPx(hovered.v_mutual);
    const xPct = (px / CHART.width) * 100;
    const yPct = (py / CHART.height) * 100;
    const flipX = xPct > 56;
    const flipY = yPct < 30;
    return {
      left: `${xPct}%`,
      top: `${yPct}%`,
      transform: `translate(${flipX ? "calc(-100% - 10px)" : "10px"}, ${
        flipY ? "10px" : "calc(-100% - 10px)"
      })`,
    };
  }, [hovered]);

  const clampedHoveredRatio = hovered
    ? Math.min(1, Math.max(0, hovered.largest_remnant_mass_ratio))
    : 0;
  const hoveredCiHalf = hovered
    ? hovered.uncertainty_ci_halfwidth ?? (1 - hovered.confidence) * 0.22
    : 0;

  return (
    <div className="w-full space-y-3">
      {/* Header Row + Multi-Layer Heatmap Mode Segmented Toggle */}
      <div className="flex flex-wrap items-center justify-between gap-2.5">
        <div>
          <div className="flex items-center gap-2">
            <h3
              className={`${
                compact ? "text-[16px]" : "text-[20px]"
              } font-semibold tracking-[-0.02em] text-[#1D1D1F]`}
            >
              2D Regime Phase Map
            </h3>
            {loadingSweep && (
              <Loader2 className="h-3.5 w-3.5 animate-spin text-[#0071E3]" />
            )}
          </div>
          <p className="text-[12px] text-[#6E6E73]">
            400-point XGBoost sweep · θ vs. v / vₑₛ𝒸
            {sweepMs !== null ? ` · ${sweepMs.toFixed(1)} ms` : ""}
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          {/* Segmented Heatmap Mode Switcher */}
          <div
            role="tablist"
            aria-label="Phase map visualization layer"
            className="inline-flex items-center rounded-full bg-[#F5F5F7] p-0.5 border border-black/[0.06]"
          >
            {(
              [
                { id: "regime", label: "Collision Regime" },
                { id: "remnant", label: "Mₗᵣ / Mₜₒₜ" },
                { id: "uncertainty", label: "Uncertainty (±CI)" },
              ] as const
            ).map((tab) => {
              const active = mode === tab.id;
              return (
                <button
                  key={tab.id}
                  role="tab"
                  type="button"
                  aria-selected={active}
                  onClick={() => setMode(tab.id)}
                  className={`rounded-full px-2.5 py-1 text-[11px] font-medium transition-colors ${
                    active
                      ? "bg-white text-[#1D1D1F] shadow-sm border border-black/[0.05]"
                      : "text-[#6E6E73] hover:text-[#1D1D1F]"
                  }`}
                >
                  {tab.label}
                </button>
              );
            })}
          </div>

          <button
            type="button"
            aria-pressed={showAnalytical}
            onClick={() => setShowAnalytical((v) => !v)}
            className={`inline-flex items-center gap-1.5 rounded-full border px-3 py-1 text-[11px] font-medium transition-colors ${
              showAnalytical
                ? "bg-[#1D1D1F] text-white border-[#1D1D1F]"
                : "bg-[#F5F5F7] text-[#6E6E73] border-black/[0.08] hover:text-[#1D1D1F]"
            }`}
          >
            <span className="h-0.5 w-3 rounded-full bg-current" />
            <span>Q*ᵣᴅ Curve</span>
          </button>

          <div
            data-testid="phase-crosshair-readout"
            className="flex items-center gap-1.5 rounded-full bg-[#F5F5F7] border border-black/[0.06] px-2.5 py-1 text-[11px] font-medium tabular-nums text-[#1D1D1F]"
          >
            <span className="h-2 w-2 rounded-full bg-[#0071E3] animate-pulse" />
            <span>
              θ={params.impact_angle_deg.toFixed(0)}° · v/vₑₛ𝒸={liveVMutual.toFixed(2)}×
              {liveVMutual > CHART.yMax ? " (clipped)" : ""}
            </span>
          </div>
        </div>
      </div>

      {sweepError && (
        <div
          role="alert"
          className="flex flex-wrap items-center justify-between gap-2 rounded-2xl bg-[#FF3B30]/10 border border-[#FF3B30]/20 px-3.5 py-2 text-[12px] text-[#C41E16]"
        >
          <span className="inline-flex items-center gap-1.5">
            <AlertCircle className="h-3.5 w-3.5 shrink-0" />
            <span>{sweepError}</span>
          </span>
          <button
            type="button"
            onClick={() => setRetryNonce((n) => n + 1)}
            className="inline-flex items-center gap-1 rounded-full bg-white px-2.5 py-0.5 text-[11px] font-semibold text-[#0071E3] border border-black/[0.08] hover:bg-[#F5F5F7]"
          >
            <RefreshCw className="h-3 w-3" />
            <span>Retry sweep</span>
          </button>
        </div>
      )}

      {/* Inline Legend Strip Visibly Above the Plot */}
      <div className="flex flex-wrap items-center justify-between gap-2 rounded-2xl bg-[#F5F5F7]/80 border border-black/[0.05] px-3.5 py-2 text-[11px] text-[#6E6E73]">
        {mode === "regime" && (
          <div className="flex flex-wrap items-center gap-3">
            <span className="inline-flex items-center gap-1.5">
              <span className="h-2.5 w-2.5 rounded-full bg-[#34C759]/45 border border-[#34C759]" />
              Perfect Merger
            </span>
            <span className="inline-flex items-center gap-1.5">
              <span className="h-2.5 w-2.5 rounded-full bg-[#0071E3]/45 border border-[#0071E3]" />
              Partial Accretion
            </span>
            <span className="inline-flex items-center gap-1.5">
              <span className="h-2.5 w-2.5 rounded-full bg-[#FF9F0A]/45 border border-[#FF9F0A]" />
              Hit-and-Run
            </span>
            <span className="inline-flex items-center gap-1.5">
              <span className="h-2.5 w-2.5 rounded-full bg-[#FF3B30]/45 border border-[#FF3B30]" />
              Catastrophic Disruption
            </span>
          </div>
        )}

        {mode === "remnant" && (
          <div className="flex items-center gap-2.5">
            <span className="font-medium text-[#1D1D1F]">Mₗᵣ / Mₜₒₜ</span>
            <span className="font-mono tabular-nums text-[10px]">0.00</span>
            <span
              aria-hidden="true"
              className="h-2.5 w-32 rounded-full border border-black/10"
              style={{
                background:
                  "linear-gradient(to right, rgb(68,1,84), rgb(59,82,139), rgb(33,145,140), rgb(94,201,98), rgb(253,231,37))",
              }}
            />
            <span className="font-mono tabular-nums text-[10px]">1.00</span>
          </div>
        )}

        {mode === "uncertainty" && (
          <div className="flex items-center gap-2.5">
            <span className="font-medium text-[#1D1D1F]">80% Quantile ±CI</span>
            <span className="font-mono tabular-nums text-[10px]">Low (±0.02)</span>
            <span
              aria-hidden="true"
              className="h-2.5 w-32 rounded-full border border-black/10"
              style={{
                background:
                  "linear-gradient(to right, rgb(226,232,240), rgb(56,189,248), rgb(245,158,11), rgb(239,68,68))",
              }}
            />
            <span className="font-mono tabular-nums text-[10px]">Sparse SPH (±0.22+)</span>
          </div>
        )}

        <div className="flex flex-wrap items-center gap-3 ml-auto">
          {showAnalytical && (
            <span className="inline-flex items-center gap-1.5 text-[#1D1D1F] font-medium">
              <span className="inline-block w-4 border-t-2 border-dashed border-[#1D1D1F]" />
              <span>L&amp;S (2012) Q*ᵣᴅ</span>
            </span>
          )}
          <span className="text-[10px] text-[#6E6E73]">
            Click any cell to sync sliders
          </span>
        </div>
      </div>

      {/* Main SVG Phase Plot */}
      <div className="relative w-full rounded-2xl bg-white border border-black/[0.06] p-2 sm:p-3">
        {gridPoints.length === 0 && loadingSweep && (
          <div className="absolute inset-0 z-10 flex items-center justify-center rounded-2xl bg-white/80 backdrop-blur-[1px] text-[12px] font-medium text-[#6E6E73] gap-2">
            <Loader2 className="h-4 w-4 animate-spin text-[#0071E3]" />
            <span>Computing 400-point phase sweep...</span>
          </div>
        )}

        <svg
          viewBox={`0 0 ${CHART.width} ${CHART.height}`}
          className="w-full h-auto overflow-visible"
          role="img"
          aria-label="2D Collision Regime Phase Map"
          onMouseLeave={() => setHovered(null)}
        >
          <defs>
            <clipPath id={clipId}>
              <rect
                x={CHART.padLeft}
                y={CHART.padTop}
                width={plotW}
                height={plotH}
              />
            </clipPath>
          </defs>

          {/* Smooth bilinearly interpolated heatmap canvas */}
          {heatmapUrl && (
            <image
              href={heatmapUrl}
              x={CHART.padLeft}
              y={CHART.padTop}
              width={plotW}
              height={plotH}
              preserveAspectRatio="none"
              className="pointer-events-none"
            />
          )}

          {/* Crisp Regime Boundary Contours */}
          {boundaryContourPath && (
            <path
              d={boundaryContourPath}
              fill="none"
              stroke="#1D1D1F"
              strokeOpacity={mode === "regime" ? 0.28 : 0.18}
              strokeWidth={1.1}
              className="pointer-events-none"
            />
          )}

          {/* Interactive Click & Hover Hit-Test Lattice */}
          {gridPoints.map((pt, idx) => {
            const ai = Math.floor(idx / N_VELS);
            const vi = idx % N_VELS;
            const x = CHART.padLeft + ai * cellW;
            const y = plotBottom - (vi + 1) * cellH;
            const isHovered =
              hovered?.impact_angle_deg === pt.impact_angle_deg &&
              hovered?.v_mutual === pt.v_mutual;
            return (
              <rect
                key={idx}
                x={x}
                y={y}
                width={cellW}
                height={cellH}
                role="button"
                tabIndex={0}
                data-testid="phase-cell"
                data-angle={pt.impact_angle_deg}
                data-v-mutual={pt.v_mutual}
                data-regime={pt.regime}
                aria-label={`${pt.regime} at ${pt.impact_angle_deg.toFixed(1)} degrees, ${pt.v_mutual.toFixed(2)} times escape velocity`}
                fill={isHovered ? "rgba(29,29,31,0.10)" : "transparent"}
                stroke={isHovered ? "#1D1D1F" : "none"}
                strokeWidth={isHovered ? 1.2 : 0}
                onMouseEnter={() => setHovered(pt)}
                onFocus={() => setHovered(pt)}
                onBlur={() => setHovered((curr) => (curr === pt ? null : curr))}
                onClick={() => handleCellClick(pt)}
                onKeyDown={(e) => {
                  if (e.key === "Enter" || e.key === " ") {
                    e.preventDefault();
                    handleCellClick(pt);
                  }
                }}
                className="cursor-crosshair focus:outline-none"
              />
            );
          })}

          {/* Crisp #D2D2D7 Gridlines */}
          {xTicks.map((tick) => {
            const x = xToPx(tick);
            return (
              <g key={`x-${tick}`} className="pointer-events-none">
                <line
                  x1={x}
                  y1={CHART.padTop}
                  x2={x}
                  y2={plotBottom}
                  stroke="#D2D2D7"
                  strokeWidth={tick === 0 ? 1.2 : 0.75}
                  strokeDasharray={tick === 0 ? undefined : "3 3"}
                />
                <text
                  x={x}
                  y={plotBottom + 18}
                  textAnchor="middle"
                  className="fill-[#6E6E73] text-[11px] tabular-nums"
                >
                  {tick}°
                </text>
              </g>
            );
          })}

          {yTicks.map((tick) => {
            const y = yToPx(tick);
            return (
              <g key={`y-${tick}`} className="pointer-events-none">
                <line
                  x1={CHART.padLeft}
                  y1={y}
                  x2={plotRight}
                  y2={y}
                  stroke="#D2D2D7"
                  strokeWidth={0.75}
                  strokeDasharray="3 3"
                />
                <text
                  x={CHART.padLeft - 10}
                  y={y + 4}
                  textAnchor="end"
                  className="fill-[#6E6E73] text-[11px] tabular-nums"
                >
                  {tick.toFixed(0)}×
                </text>
              </g>
            );
          })}

          {/* Leinhardt & Stewart (2012) Analytical Q_R = Q*_RD Curve */}
          {showAnalytical && analyticalPath && (
            <g clipPath={`url(#${clipId})`}>
              <path
                data-testid="analytical-disruption-curve"
                d={analyticalPath}
                fill="none"
                stroke="#1D1D1F"
                strokeWidth={2}
                strokeDasharray="6 4"
                className="pointer-events-none"
              />
            </g>
          )}

          {/* Outer Plot Frame */}
          <rect
            x={CHART.padLeft}
            y={CHART.padTop}
            width={plotW}
            height={plotH}
            fill="none"
            stroke="#D2D2D7"
            strokeWidth={1}
            className="pointer-events-none"
          />

          {/* Axis Titles */}
          <text
            x={(CHART.padLeft + plotRight) / 2}
            y={CHART.height - 6}
            textAnchor="middle"
            className="fill-[#1D1D1F] text-[12px] font-medium pointer-events-none"
          >
            Impact Angle θ (deg)
          </text>
          <text
            x={16}
            y={(CHART.padTop + plotBottom) / 2}
            textAnchor="middle"
            transform={`rotate(-90 16 ${(CHART.padTop + plotBottom) / 2})`}
            className="fill-[#1D1D1F] text-[12px] font-medium pointer-events-none"
          >
            Normalized Velocity (v / vₑₛ𝒸)
          </text>

          {/* Crosshair Guide Lines */}
          <line
            x1={cx}
            y1={CHART.padTop}
            x2={cx}
            y2={plotBottom}
            stroke="#0071E3"
            strokeWidth={1}
            strokeOpacity={0.45}
            strokeDasharray="4 4"
            className="pointer-events-none"
          />
          <line
            x1={CHART.padLeft}
            y1={cy}
            x2={plotRight}
            y2={cy}
            stroke="#0071E3"
            strokeWidth={1}
            strokeOpacity={0.45}
            strokeDasharray="4 4"
            className="pointer-events-none"
          />

          {/* Pulsing #0071E3 Crosshair Dot */}
          <circle
            cx={cx}
            cy={cy}
            r={11}
            fill="#0071E3"
            fillOpacity={0.18}
            className="pointer-events-none"
          >
            <animate
              attributeName="r"
              values="8;15;8"
              dur="2s"
              repeatCount="indefinite"
            />
            <animate
              attributeName="fill-opacity"
              values="0.28;0.06;0.28"
              dur="2s"
              repeatCount="indefinite"
            />
          </circle>
          <circle
            cx={cx}
            cy={cy}
            r={5.5}
            fill="#0071E3"
            stroke="#FFFFFF"
            strokeWidth={2}
            className="pointer-events-none"
          />
        </svg>

        {/* Cursor-Following Tooltip */}
        {hovered && hoveredTooltipStyle && (
          <div
            data-testid="phase-tooltip"
            style={hoveredTooltipStyle}
            className="pointer-events-none absolute z-20 min-w-[185px] rounded-xl bg-white/95 backdrop-blur-md border border-black/[0.08] px-3 py-2 text-[11px] shadow-lg tabular-nums"
          >
            <p className="font-semibold text-[#1D1D1F]">{hovered.regime}</p>
            <p className="font-mono text-[#6E6E73]">
              θ={hovered.impact_angle_deg.toFixed(1)}° · v/vₑₛ𝒸={hovered.v_mutual.toFixed(2)}×
            </p>
            <p className="mt-0.5 font-mono text-[#0071E3] font-medium">
              Conf {(hovered.confidence * 100).toFixed(0)}% · Mₗᵣ/Mₜₒₜ{" "}
              {clampedHoveredRatio.toFixed(2)}
            </p>
            <p className="font-mono text-[10px] text-[#6E6E73]">
              80% CI Band: ±{hoveredCiHalf.toFixed(3)} · Click to select
            </p>
          </div>
        )}
      </div>

      {/* Selected Point Action Strip ("Load Point in 3D Lab →") */}
      {selectedPoint && (
        <div
          data-testid="selected-phase-strip"
          className="flex flex-wrap items-center justify-between gap-2.5 rounded-2xl bg-[#F5F5F7] border border-[#0071E3]/25 px-4 py-2.5"
        >
          <div className="flex flex-wrap items-center gap-2 text-[12px]">
            <span className="h-2 w-2 rounded-full bg-[#0071E3]" />
            <span className="font-semibold text-[#1D1D1F]">
              Selected Phase Point:
            </span>
            <span className="font-mono tabular-nums text-[#6E6E73]">
              θ={selectedPoint.angleDeg}° · v/vₑₛ𝒸={selectedPoint.vMutual.toFixed(2)}× (
              {selectedPoint.velocityKms.toFixed(1)} km/s
              {selectedPoint.wasClamped ? ", clamped to slider bounds" : ""}) · {selectedPoint.regime}
            </span>
          </div>

          {onLoadPointInLab && (
            <button
              type="button"
              onClick={() =>
                onLoadPointInLab(selectedPoint.angleDeg, selectedPoint.velocityKms)
              }
              className="inline-flex items-center gap-1.5 rounded-full bg-[#0071E3] hover:bg-[#0077ED] px-3.5 py-1.5 text-[12px] font-medium text-white shadow-sm transition-colors"
            >
              <span>Load Point in 3D Lab</span>
              <ArrowRight className="h-3.5 w-3.5" />
            </button>
          )}
        </div>
      )}
    </div>
  );
}
