import { computeNormalizedVelocity } from "../../lib/physics";
import type { PredictRequest, PredictResponse } from "../../types/api";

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

function xToPx(angleDeg: number): number {
  const plotW = CHART.width - CHART.padLeft - CHART.padRight;
  const clamped = Math.min(CHART.xMax, Math.max(CHART.xMin, angleDeg));
  return CHART.padLeft + ((clamped - CHART.xMin) / (CHART.xMax - CHART.xMin)) * plotW;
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
  const liveVMutual =
    prediction && Math.abs(prediction.impact_parameter_b - Math.sin((params.impact_angle_deg * Math.PI) / 180)) < 0.005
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

  // Approximate Leinhardt-Stewart regime boundary polygons in (angle, v/v_esc)
  // 1. Perfect Merger: low v/v_esc (0.5 -> 1.35 at 0 deg, tapering to 1.05 at 55 deg)
  const mergerPoints = [
    [0, 0.5],
    [55, 0.5],
    [55, 1.02],
    [30, 1.15],
    [0, 1.38],
  ]
    .map(([x, y]) => `${xToPx(x)},${yToPx(y)}`)
    .join(" ");

  // 2. Partial Accretion: intermediate velocity below catastrophic disruption & below grazing hit-and-run
  const accretionPoints = [
    [0, 1.38],
    [30, 1.15],
    [55, 1.02],
    [55, 1.25],
    [34, 1.55],
    [34, 3.05],
    [15, 2.55],
    [0, 2.25],
  ]
    .map(([x, y]) => `${xToPx(x)},${yToPx(y)}`)
    .join(" ");

  // 3. Hit-and-Run: oblique collisions (angle >= 34 deg) at moderate-to-high velocity below super-disruption
  const hitAndRunPoints = [
    [34, 1.55],
    [55, 1.25],
    [55, 1.02],
    [55, 0.5],
    [90, 0.5],
    [90, 6.4],
    [60, 4.9],
    [34, 3.05],
  ]
    .map(([x, y]) => `${xToPx(x)},${yToPx(y)}`)
    .join(" ");

  // 4. Catastrophic Disruption: high specific impact energy above critical velocity curve
  const disruptionPoints = [
    [0, 2.25],
    [15, 2.55],
    [34, 3.05],
    [60, 4.9],
    [90, 6.4],
    [90, 7.5],
    [0, 7.5],
  ]
    .map(([x, y]) => `${xToPx(x)},${yToPx(y)}`)
    .join(" ");

  return (
    <div className="w-full">
      <div className="flex flex-wrap items-center justify-between gap-2 mb-3">
        <div>
          <h3
            className={`${
              compact ? "text-[16px]" : "text-[20px]"
            } font-semibold tracking-[-0.02em] text-[#1D1D1F]`}
          >
            Collision Regime Phase Space
          </h3>
          <p className="text-[12px] text-[#6E6E73]">
            Impact Angle (θ) vs. Normalized Velocity (v / v_esc)
          </p>
        </div>

        <div className="flex items-center gap-2 rounded-full bg-[#F5F5F7] border border-black/[0.06] px-3 py-1 text-[11px] font-medium tabular-nums text-[#1D1D1F]">
          <span className="h-2 w-2 rounded-full bg-[#0071E3] animate-pulse" />
          <span>
            θ = {params.impact_angle_deg.toFixed(0)}° · v/v_esc ={" "}
            {liveVMutual.toFixed(2)}×
          </span>
        </div>
      </div>

      <div className="w-full rounded-2xl bg-white border border-black/[0.06] p-2 sm:p-3">
        <svg
          viewBox={`0 0 ${CHART.width} ${CHART.height}`}
          className="w-full h-auto overflow-visible"
          role="img"
          aria-label="Collision Regime Phase Space Plot"
        >
          {/* Soft Apple Regime Region Fills */}
          <polygon points={mergerPoints} fill="rgba(52, 199, 89, 0.12)" />
          <polygon points={accretionPoints} fill="rgba(0, 113, 227, 0.12)" />
          <polygon points={hitAndRunPoints} fill="rgba(255, 159, 10, 0.12)" />
          <polygon points={disruptionPoints} fill="rgba(255, 59, 48, 0.12)" />

          {/* Crisp #D2D2D7 Gridlines */}
          {xTicks.map((tick) => {
            const x = xToPx(tick);
            return (
              <g key={`x-${tick}`}>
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
              <g key={`y-${tick}`}>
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

          {/* Outer Plot Frame */}
          <rect
            x={CHART.padLeft}
            y={CHART.padTop}
            width={plotRight - CHART.padLeft}
            height={plotBottom - CHART.padTop}
            fill="none"
            stroke="#D2D2D7"
            strokeWidth={1}
          />

          {/* Subtle Region Labels */}
          <text
            x={xToPx(16)}
            y={yToPx(0.88)}
            textAnchor="middle"
            className="fill-[#248A3D] text-[11px] font-semibold"
          >
            Perfect Merger
          </text>
          <text
            x={xToPx(17)}
            y={yToPx(1.85)}
            textAnchor="middle"
            className="fill-[#0071E3] text-[11px] font-semibold"
          >
            Partial Accretion
          </text>
          <text
            x={xToPx(64)}
            y={yToPx(2.45)}
            textAnchor="middle"
            className="fill-[#B25000] text-[11px] font-semibold"
          >
            Hit-and-Run
          </text>
          <text
            x={xToPx(28)}
            y={yToPx(5.4)}
            textAnchor="middle"
            className="fill-[#D70015] text-[11px] font-semibold"
          >
            Catastrophic Disruption
          </text>

          {/* Axis Titles (#1D1D1F) */}
          <text
            x={(CHART.padLeft + plotRight) / 2}
            y={CHART.height - 8}
            textAnchor="middle"
            className="fill-[#1D1D1F] text-[12px] font-medium"
          >
            Impact Angle θ (deg)
          </text>
          <text
            x={16}
            y={(CHART.padTop + plotBottom) / 2}
            textAnchor="middle"
            transform={`rotate(-90 16 ${(CHART.padTop + plotBottom) / 2})`}
            className="fill-[#1D1D1F] text-[12px] font-medium"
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
            strokeOpacity={0.35}
            strokeDasharray="4 4"
          />
          <line
            x1={CHART.padLeft}
            y1={cy}
            x2={plotRight}
            y2={cy}
            stroke="#0071E3"
            strokeWidth={1}
            strokeOpacity={0.35}
            strokeDasharray="4 4"
          />

          {/* Pulsing #0071E3 Crosshair Dot */}
          <circle cx={cx} cy={cy} r={11} fill="#0071E3" fillOpacity={0.18}>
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
          />
        </svg>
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
      </div>
    </div>
  );
}
