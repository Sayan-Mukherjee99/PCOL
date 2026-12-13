import { type CSSProperties, useState } from "react";
import { AnimatePresence, motion } from "framer-motion";
import { ChevronDown, SlidersHorizontal } from "lucide-react";
import { PARAM_BOUNDS } from "../../lib/presets";
import type { PredictRequest } from "../../types/api";

interface CompactSliderProps {
  id: string;
  label: string;
  value: number;
  min: number;
  max: number;
  step: number;
  minLabel: string;
  maxLabel: string;
  formattedValue: string;
  unit?: string;
  onChange: (value: number) => void;
}

function CompactSlider({
  id,
  label,
  value,
  min,
  max,
  step,
  minLabel,
  maxLabel,
  formattedValue,
  unit,
  onChange,
}: CompactSliderProps) {
  const pct = Math.min(100, Math.max(0, ((value - min) / (max - min)) * 100));

  return (
    <div className="space-y-1.5">
      <div className="flex items-baseline justify-between gap-2">
        <label
          htmlFor={id}
          className="text-[12px] font-medium tracking-[-0.01em] text-[#1D1D1F]"
        >
          {label}
        </label>
        <span className="tabular-nums text-[12px] font-semibold text-[#1D1D1F]">
          {formattedValue}
          {unit ? (
            <span className="ml-1 text-[11px] font-normal text-[#6E6E73]">
              {unit}
            </span>
          ) : null}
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

      <div className="flex justify-between text-[10px] tabular-nums text-[#6E6E73]">
        <span>{minLabel}</span>
        <span>{maxLabel}</span>
      </div>
    </div>
  );
}

interface AdvancedAnglesSectionProps {
  idPrefix: string;
  params: PredictRequest;
  onUpdateParam: <K extends keyof PredictRequest>(
    key: K,
    value: PredictRequest[K]
  ) => void;
}

function formatSignedDegrees(deg: number): string {
  const rounded = Math.round(deg);
  return rounded > 0 ? `+${rounded}°` : `${rounded}°`;
}

export function AdvancedAnglesSection({
  idPrefix,
  params,
  onUpdateParam,
}: AdvancedAnglesSectionProps) {
  const [isOpen, setIsOpen] = useState(false);

  const orbitalInclination = params.orbital_inclination_deg;
  const targetObliquity = params.target_obliquity_deg;
  const projectileObliquity = params.projectile_obliquity_deg;
  const targetSpinCrit = params.target_spin_crit;
  const targetCorePct = Math.round(params.target_core_fraction * 100);
  const projectileCorePct = Math.round(params.projectile_core_fraction * 100);

  return (
    <div className="pt-2 border-t border-black/[0.06]">
      <button
        type="button"
        aria-expanded={isOpen}
        onClick={() => setIsOpen((prev) => !prev)}
        className="flex w-full items-center justify-between gap-2 rounded-xl bg-white/80 hover:bg-white border border-black/[0.06] px-3 py-2 text-left text-[12px] font-medium text-[#1D1D1F] transition-colors focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#0071E3]/30"
      >
        <span className="inline-flex items-center gap-1.5 min-w-0">
          <SlidersHorizontal className="h-3.5 w-3.5 shrink-0 text-[#0071E3]" />
          <span className="truncate">Advanced Angles &amp; Composition</span>
        </span>
        <motion.span
          animate={{ rotate: isOpen ? 180 : 0 }}
          transition={{ duration: 0.2 }}
          className="shrink-0 text-[#6E6E73]"
        >
          <ChevronDown className="h-3.5 w-3.5" />
        </motion.span>
      </button>

      <AnimatePresence initial={false}>
        {isOpen && (
          <motion.div
            initial={{ height: 0, opacity: 0 }}
            animate={{ height: "auto", opacity: 1 }}
            exit={{ height: 0, opacity: 0 }}
            transition={{ duration: 0.28, ease: [0.22, 1, 0.36, 1] }}
            className="overflow-hidden"
          >
            <div className="pt-3.5 space-y-3.5">
              <CompactSlider
                id={`${idPrefix}-orbital-inclination`}
                label="Orbital Inclination"
                value={orbitalInclination}
                min={PARAM_BOUNDS.orbital_inclination_deg.min}
                max={PARAM_BOUNDS.orbital_inclination_deg.max}
                step={1}
                minLabel="-90°"
                maxLabel="+90°"
                formattedValue={formatSignedDegrees(orbitalInclination)}
                onChange={(v) => onUpdateParam("orbital_inclination_deg", v)}
              />

              <CompactSlider
                id={`${idPrefix}-target-obliquity`}
                label="Target Spin Tilt"
                value={targetObliquity}
                min={PARAM_BOUNDS.target_obliquity_deg.min}
                max={PARAM_BOUNDS.target_obliquity_deg.max}
                step={1}
                minLabel="0°"
                maxLabel="180°"
                formattedValue={`${Math.round(targetObliquity)}°`}
                onChange={(v) => onUpdateParam("target_obliquity_deg", v)}
              />

              <CompactSlider
                id={`${idPrefix}-projectile-obliquity`}
                label="Projectile Spin Tilt"
                value={projectileObliquity}
                min={PARAM_BOUNDS.projectile_obliquity_deg.min}
                max={PARAM_BOUNDS.projectile_obliquity_deg.max}
                step={1}
                minLabel="0°"
                maxLabel="180°"
                formattedValue={`${Math.round(projectileObliquity)}°`}
                onChange={(v) => onUpdateParam("projectile_obliquity_deg", v)}
              />

              <CompactSlider
                id={`${idPrefix}-target-spin-crit`}
                label="Target Spin Rate"
                value={targetSpinCrit}
                min={PARAM_BOUNDS.target_spin_crit.min}
                max={PARAM_BOUNDS.target_spin_crit.max}
                step={0.05}
                minLabel="-1.00"
                maxLabel="+1.00"
                formattedValue={
                  targetSpinCrit > 0
                    ? `+${targetSpinCrit.toFixed(2)}`
                    : targetSpinCrit.toFixed(2)
                }
                unit="ω/ω_c"
                onChange={(v) => onUpdateParam("target_spin_crit", v)}
              />

              <CompactSlider
                id={`${idPrefix}-target-core-fraction`}
                label="Target Iron Core"
                value={targetCorePct}
                min={5}
                max={95}
                step={5}
                minLabel="5%"
                maxLabel="95%"
                formattedValue={`${targetCorePct}%`}
                unit={`(${(targetCorePct / 100).toFixed(2)})`}
                onChange={(v) =>
                  onUpdateParam("target_core_fraction", Number((v / 100).toFixed(2)))
                }
              />

              <CompactSlider
                id={`${idPrefix}-projectile-core-fraction`}
                label="Projectile Iron Core"
                value={projectileCorePct}
                min={5}
                max={95}
                step={5}
                minLabel="5%"
                maxLabel="95%"
                formattedValue={`${projectileCorePct}%`}
                unit={`(${(projectileCorePct / 100).toFixed(2)})`}
                onChange={(v) =>
                  onUpdateParam(
                    "projectile_core_fraction",
                    Number((v / 100).toFixed(2))
                  )
                }
              />
            </div>
          </motion.div>
        )}
      </AnimatePresence>
    </div>
  );
}
