import { useEffect, useMemo, useState } from "react";
import { Loader2 } from "lucide-react";
import { predictBatchSweep } from "../../lib/api";
import { computeNormalizedVelocity } from "../../lib/physics";
import type {
  AnalyticalCurvePoint,
  BatchSweepPoint,
  PredictRequest,
  PredictResponse,
} from "../../types/api";

interface PhaseSpacePlotProps {
  params: PredictRequest;
  prediction: PredictResponse | null;
  compact?: boolean;
}

const CHART = {
  width: 680,
  height: 380,
  padLeft: 64,
  padRight: 28,
  padTop: 24,
  padBottom: 52,
  xMin: 0,
  xMax: 90,
  yMin: 0.5,
  yMax: 7.5,
};

const ANGLES_GRID = Array.from({ length: 20 }, (_, i) =>
  Number(((i / 19) * 89).toFixed(1))
);
const V_GRID = Array.from({ length: 20 }, (_, i) =>
  Number((0.8 + (i / 19) * 6.4).toFixed(3))
);

const REGIME_RGBA: Record<string, [number, number, number]> = {
  "Perfect Merger": [52, 199, 89],
  "Partial Accretion": [0, 113, 227],
  "Hit-and-Run": [255, 159, 10],
  "Catastrophic Disruption": [255, 59, 48],
};

function xToPx(angleDeg: number): number {
  const plotW = CHART.width - CHART.padLeft - CHART.padRight;
  const clamped = Math.min(CHART.xMax, Math.max(CHART.xMin, angleDeg));
  return (
    CHART.padLeft +
    ((clamped - CHART.xMin) / (CHART.xMax - CHART.xMin)) * plotW
  );
}

function yToPx(vNorm: number): number {
  const plotH = CHART.height - CHART.padTop - CHART.padBottom;
  const clamped = Math.min(CHART.yMax, Math.max(CHART.yMin, vNorm));
  return (
    CHART.padTop +
    plotH -
    ((clamped - CHART.yMin) / (CHART.yMax - CHART.yMin)) * plotH
  );
}

export function PhaseSpacePlot({
  params,
  prediction,
  compact = false,
}: PhaseSpacePlotProps) {
  const [gridPoints, setGridPoints] = useState<BatchSweepPoint[]>([]);
  const [analyticalCurve, setAnalyticalCurve] = useState<AnalyticalCurvePoint[]>([]);
  const [sweepMs, setSweepMs] = useState<number | null>(null);
  const [loadingSweep, setLoadingSweep] = useState<boolean>(false);
  const [showAnalytical, setShowAnalytical] = useState<boolean>(true);
  const [hovered, setHovered] = useState<BatchSweepPoint | null>(null);

  useEffect(() => {
    const controller = new AbortController();
    const timer = window.setTimeout(() => {
      setLoadingSweep(true);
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
        })
        .catch(() => {
          // Retain previous map if aborted or offline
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
  ]);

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

  const cellW = plotW / ANGLES_GRID.length + 0.6;
  const cellH = plotH / V_GRID.length + 0.6;

  const analyticalPath = useMemo(() => {
    if (analyticalCurve.length === 0) return "";
    return analyticalCurve
      .map((pt, idx) => {
        const px = xToPx(pt.impact_angle_deg);
        const py = yToPx(pt.v_mutual);
        return `${idx === 0 ? "M" : "L"}${px.toFixed(1)},${py.toFixed(1)}`;
      })
      .join(" ");
  }, [analyticalCurve]);

  return (
    <div className="w-full">
      <div className="flex flex-wrap items-center justify-between gap-2 mb-3">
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
            400-point XGBoost sweep: Impact Angle (θ) vs. Normalized Velocity (v / v_esc)
            {sweepMs !== null ? ` · ${sweepMs.toFixed(1)} ms` : ""}
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-2">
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
            <span className="h-1.5 w-3 rounded-full bg-current" />
            <span>L&amp;S (2012) Q*_RD Curve</span>
          </button>

          <div className="flex items-center gap-2 rounded-full bg-[#F5F5F7] border border-black/[0.06] px-3 py-1 text-[11px] font-medium tabular-nums text-[#1D1D1F]">
            <span className="h-2 w-2 rounded-full bg-[#0071E3] animate-pulse" />
            <span>
              θ = {params.impact_angle_deg.toFixed(0)}° · v/v_esc ={" "}
              {liveVMutual.toFixed(2)}×
            </span>
          </div>
        </div>
      </div>

      <div className="relative w-full rounded-2xl bg-white border border-black/[0.06] p-2 sm:p-3">
        <svg
          viewBox={`0 0 ${CHART.width} ${CHART.height}`}
          className="w-full h-auto overflow-visible"
          role="img"
          aria-label="2D Collision Regime Phase Map"
          onMouseLeave={() => setHovered(null)}
        >
          {/* Vectorized 20x20 ML Phase Cells */}
          {gridPoints.map((pt, idx) => {
            const rgb = REGIME_RGBA[pt.regime] ?? [0, 113, 227];
            const alpha = (0.10 + pt.confidence * 0.18).toFixed(3);
            const x = xToPx(pt.impact_angle_deg) - cellW * 0.5;
            const y = yToPx(pt.v_mutual) - cellH * 0.5;
            return (
              <rect
                key={idx}
                x={Math.max(CHART.padLeft, x)}
                y={Math.max(CHART.padTop, y)}
                width={cellW}
                height={cellH}
                fill={`rgba(${rgb[0]}, ${rgb[1]}, ${rgb[2]}, ${alpha})`}
                onMouseEnter={() => setHovered(pt)}
                className="cursor-crosshair"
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
            <path
              d={analyticalPath}
              fill="none"
              stroke="#1D1D1F"
              strokeWidth={2}
              strokeDasharray="6 4"
              className="pointer-events-none"
            />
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
            y={CHART.height - 8}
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
            Normalized Velocity (v / v_esc)
          </text>

          {/* Crosshair Guide Lines */}
          <line
            x1={cx}
            y1={CHART.padTop}
            x2={cx}
            y2={plotBottom}
            stroke="#0071E3"
            strokeWidth={1}
            strokeOpacity={0.4}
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
            strokeOpacity={0.4}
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

        {hovered && (
          <div className="pointer-events-none absolute top-4 right-4 rounded-xl bg-white/95 backdrop-blur-md border border-black/[0.08] px-3 py-2 text-[11px] shadow-sm tabular-nums">
            <p className="font-semibold text-[#1D1D1F]">{hovered.regime}</p>
            <p className="text-[#6E6E73]">
              θ={hovered.impact_angle_deg.toFixed(0)}° · v/v_esc={hovered.v_mutual.toFixed(2)}×
            </p>
            <p className="text-[#0071E3] font-medium">
              Conf {(hovered.confidence * 100).toFixed(0)}% · M_lr/M_tot{" "}
              {hovered.largest_remnant_mass_ratio.toFixed(2)}
            </p>
          </div>
        )}
      </div>

      {/* Legend Pills */}
      <div className="mt-3 flex flex-wrap items-center gap-3 text-[11px] text-[#6E6E73]">
        <span className="inline-flex items-center gap-1.5">
          <span className="h-2.5 w-2.5 rounded-full bg-[#34C759]/40 border border-[#34C759]" />
          Perfect Merger
        </span>
        <span className="inline-flex items-center gap-1.5">
          <span className="h-2.5 w-2.5 rounded-full bg-[#0071E3]/40 border border-[#0071E3]" />
          Partial Accretion
        </span>
        <span className="inline-flex items-center gap-1.5">
          <span className="h-2.5 w-2.5 rounded-full bg-[#FF9F0A]/40 border border-[#FF9F0A]" />
          Hit-and-Run
        </span>
        <span className="inline-flex items-center gap-1.5">
          <span className="h-2.5 w-2.5 rounded-full bg-[#FF3B30]/40 border border-[#FF3B30]" />
          Catastrophic Disruption
        </span>
        {showAnalytical && (
          <span className="inline-flex items-center gap-1.5 ml-auto text-[#1D1D1F] font-medium">
            <span className="inline-block w-4 border-t-2 border-dashed border-[#1D1D1F]" />
            L&amp;S (2012) Disruption Threshold
          </span>
        )}
      </div>
    </div>
  );
}
