import { useEffect, useState } from "react";
import { AnimatePresence, motion } from "framer-motion";
import { ArrowRight, Loader2, Sparkles, Wand2, X } from "lucide-react";
import { solveInverseCollision } from "../../lib/api";
import type { InverseCandidate, PredictRequest } from "../../types/api";

interface InverseSolverDrawerProps {
  open: boolean;
  onClose: () => void;
  onLoadCandidate: (params: PredictRequest, label: string) => void;
}

const QUICK_TARGETS = [
  {
    label: "Reconstruct Mercury (Z_lr = 0.70)",
    mass: 0.055,
    core: 0.70,
    regime: "Catastrophic Disruption",
  },
  {
    label: "Reconstruct Earth (Z_lr = 0.32)",
    mass: 1.0,
    core: 0.32,
    regime: "Partial Accretion",
  },
  {
    label: "Super-Mercury GJ 367b (Z_lr = 0.62)",
    mass: 0.63,
    core: 0.62,
    regime: "Catastrophic Disruption",
  },
] as const;

const REGIME_BADGE: Record<string, string> = {
  "Perfect Merger": "bg-[#34C759]/12 text-[#1F7A35] border-[#34C759]/25",
  "Partial Accretion": "bg-[#0071E3]/12 text-[#005BB5] border-[#0071E3]/25",
  "Hit-and-Run": "bg-[#FF9F0A]/14 text-[#A85A00] border-[#FF9F0A]/30",
  "Catastrophic Disruption": "bg-[#FF3B30]/12 text-[#C41E16] border-[#FF3B30]/25",
};

export function InverseSolverDrawer({
  open,
  onClose,
  onLoadCandidate,
}: InverseSolverDrawerProps) {
  const [targetMass, setTargetMass] = useState<number>(0.055);
  const [targetCore, setTargetCore] = useState<number>(0.70);
  const [preferredRegime, setPreferredRegime] = useState<string>("");
  const [loading, setLoading] = useState<boolean>(false);
  const [elapsedMs, setElapsedMs] = useState<number | null>(null);
  const [candidates, setCandidates] = useState<InverseCandidate[]>([]);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    if (!open) return;
    const handleKey = (e: KeyboardEvent) => {
      if (e.key === "Escape") onClose();
    };
    window.addEventListener("keydown", handleKey);
    return () => window.removeEventListener("keydown", handleKey);
  }, [open, onClose]);

  const runSolver = async (
    m = targetMass,
    z = targetCore,
    regime = preferredRegime
  ) => {
    setLoading(true);
    setError(null);
    try {
      const res = await solveInverseCollision({
        target_remnant_mass: m,
        target_core_fraction: z,
        preferred_regime: regime || null,
        max_time_sec: 1.5,
      });
      setCandidates(res.candidates);
      setElapsedMs(res.elapsed_ms);
    } catch (err) {
      setError(
        err instanceof Error ? err.message : "Inverse optimization failed."
      );
    } finally {
      setLoading(false);
    }
  };

  return (
    <AnimatePresence>
      {open && (
        <div
          role="dialog"
          aria-modal="true"
          aria-labelledby="inverse-solver-title"
          className="fixed inset-0 z-50 flex items-center justify-end"
        >
          <motion.div
            initial={{ opacity: 0 }}
            animate={{ opacity: 1 }}
            exit={{ opacity: 0 }}
            onClick={onClose}
            className="fixed inset-0 bg-black/25 backdrop-blur-sm"
          />

          <motion.div
            initial={{ x: "100%" }}
            animate={{ x: 0 }}
            exit={{ x: "100%" }}
            transition={{ type: "spring", stiffness: 380, damping: 36 }}
            className="relative z-10 h-full w-full max-w-lg bg-white border-l border-black/[0.08] shadow-2xl flex flex-col"
          >
            {/* Header */}
            <div className="flex items-start justify-between gap-4 border-b border-black/[0.06] bg-[#F5F5F7] px-6 py-4">
              <div>
                <div className="flex items-center gap-2">
                  <Wand2 className="h-4 w-4 text-[#0071E3]" />
                  <h2
                    id="inverse-solver-title"
                    className="text-[17px] font-semibold tracking-[-0.02em] text-[#1D1D1F]"
                  >
                    Reverse Collision Inverse Solver
                  </h2>
                </div>
                <p className="mt-0.5 text-[12px] text-[#6E6E73]">
                  Reconstructs pre-impact trajectories via differential evolution
                </p>
              </div>
              <button
                type="button"
                onClick={onClose}
                aria-label="Close inverse solver"
                className="rounded-full bg-white p-1.5 text-[#6E6E73] hover:text-[#1D1D1F] border border-black/[0.08]"
              >
                <X className="h-4 w-4" />
              </button>
            </div>

            {/* Target Controls */}
            <div className="p-6 space-y-5 overflow-y-auto flex-1">
              <div className="space-y-2">
                <p className="text-[11px] font-semibold uppercase tracking-[0.05em] text-[#6E6E73]">
                  Quick Reconstruction Targets
                </p>
                <div className="flex flex-wrap gap-1.5">
                  {QUICK_TARGETS.map((preset) => (
                    <button
                      key={preset.label}
                      type="button"
                      onClick={() => {
                        setTargetMass(preset.mass);
                        setTargetCore(preset.core);
                        setPreferredRegime(preset.regime);
                        void runSolver(preset.mass, preset.core, preset.regime);
                      }}
                      className="rounded-full bg-[#F5F5F7] hover:bg-[#E5E5EA] border border-black/[0.06] px-3 py-1.5 text-[11px] font-medium text-[#1D1D1F] transition-colors"
                    >
                      {preset.label}
                    </button>
                  ))}
                </div>
              </div>

              <div className="grid grid-cols-2 gap-3 rounded-2xl bg-[#F5F5F7] p-4 border border-black/[0.06]">
                <div>
                  <label
                    htmlFor="inv-target-mass"
                    className="block text-[11px] font-medium text-[#6E6E73] mb-1"
                  >
                    Target Remnant Mass (M⊕)
                  </label>
                  <input
                    id="inv-target-mass"
                    type="number"
                    min={0.01}
                    max={18}
                    step={0.01}
                    value={targetMass}
                    onChange={(e) =>
                      setTargetMass(Math.max(0.01, Number(e.target.value) || 0.01))
                    }
                    className="w-full rounded-xl bg-white border border-black/[0.08] px-3 py-2 text-[13px] font-semibold tabular-nums text-[#1D1D1F] focus:outline-none focus:ring-2 focus:ring-[#0071E3]/30"
                  />
                </div>

                <div>
                  <label
                    htmlFor="inv-target-core"
                    className="block text-[11px] font-medium text-[#6E6E73] mb-1"
                  >
                    Target Core Fraction (Z_lr)
                  </label>
                  <input
                    id="inv-target-core"
                    type="number"
                    min={0.05}
                    max={0.95}
                    step={0.01}
                    value={targetCore}
                    onChange={(e) =>
                      setTargetCore(
                        Math.min(0.95, Math.max(0.05, Number(e.target.value) || 0.3))
                      )
                    }
                    className="w-full rounded-xl bg-white border border-black/[0.08] px-3 py-2 text-[13px] font-semibold tabular-nums text-[#1D1D1F] focus:outline-none focus:ring-2 focus:ring-[#0071E3]/30"
                  />
                </div>

                <div className="col-span-2">
                  <label
                    htmlFor="inv-preferred-regime"
                    className="block text-[11px] font-medium text-[#6E6E73] mb-1"
                  >
                    Preferred Regime (optional)
                  </label>
                  <select
                    id="inv-preferred-regime"
                    value={preferredRegime}
                    onChange={(e) => setPreferredRegime(e.target.value)}
                    className="w-full rounded-xl bg-white border border-black/[0.08] px-3 py-2 text-[12px] font-medium text-[#1D1D1F] focus:outline-none focus:ring-2 focus:ring-[#0071E3]/30"
                  >
                    <option value="">Any Collision Regime</option>
                    <option value="Catastrophic Disruption">Catastrophic Disruption</option>
                    <option value="Partial Accretion">Partial Accretion</option>
                    <option value="Hit-and-Run">Hit-and-Run</option>
                    <option value="Perfect Merger">Perfect Merger</option>
                  </select>
                </div>
              </div>

              <button
                type="button"
                onClick={() => void runSolver()}
                disabled={loading}
                className="apple-pill-primary w-full h-10 text-[13px] font-medium gap-2 disabled:opacity-60"
              >
                {loading ? (
                  <>
                    <Loader2 className="h-4 w-4 animate-spin" />
                    <span>Solving Inverse Trajectories...</span>
                  </>
                ) : (
                  <>
                    <Sparkles className="h-3.5 w-3.5" />
                    <span>Solve Pre-Collision Scenarios</span>
                  </>
                )}
              </button>

              {error && (
                <p className="rounded-2xl bg-[#FF3B30]/10 px-3.5 py-2.5 text-[12px] text-[#C41E16]">
                  {error}
                </p>
              )}

              {/* Results */}
              {candidates.length > 0 && (
                <div className="space-y-3 pt-2">
                  <div className="flex items-center justify-between text-[12px]">
                    <span className="font-semibold text-[#1D1D1F]">
                      Top {candidates.length} Reconstructed Impacts
                    </span>
                    {elapsedMs !== null && (
                      <span className="tabular-nums text-[#6E6E73]">
                        Solved in {elapsedMs.toFixed(0)} ms
                      </span>
                    )}
                  </div>

                  {candidates.map((cand) => {
                    const badgeCls =
                      REGIME_BADGE[cand.predicted_regime] ??
                      "bg-[#F5F5F7] text-[#1D1D1F] border-black/10";
                    return (
                      <div
                        key={cand.rank}
                        className="rounded-2xl bg-[#F5F5F7] border border-black/[0.06] p-4 space-y-3"
                      >
                        <div className="flex items-center justify-between gap-2">
                          <div className="flex items-center gap-2">
                            <span className="flex h-5 w-5 items-center justify-center rounded-full bg-white text-[11px] font-semibold text-[#1D1D1F] border border-black/[0.06]">
                              #{cand.rank}
                            </span>
                            <span
                              className={`rounded-full border px-2.5 py-0.5 text-[11px] font-medium ${badgeCls}`}
                            >
                              {cand.predicted_regime}
                            </span>
                          </div>
                          <span className="tabular-nums text-[11px] text-[#6E6E73]">
                            Loss: {cand.residual_error.toFixed(3)}
                          </span>
                        </div>

                        <div className="grid grid-cols-2 gap-2 text-[11px] tabular-nums">
                          <div className="rounded-xl bg-white px-3 py-2 border border-black/[0.04]">
                            <span className="text-[#6E6E73] block">Pre-Impact Masses</span>
                            <strong className="text-[#1D1D1F]">
                              {cand.target_mass.toFixed(3)} vs {cand.projectile_mass.toFixed(3)} M⊕
                            </strong>
                          </div>
                          <div className="rounded-xl bg-white px-3 py-2 border border-black/[0.04]">
                            <span className="text-[#6E6E73] block">Velocity &amp; Angle</span>
                            <strong className="text-[#1D1D1F]">
                              {cand.impact_velocity_kms.toFixed(1)} km/s · {cand.impact_angle_deg.toFixed(0)}°
                            </strong>
                          </div>
                          <div className="rounded-xl bg-white px-3 py-2 border border-black/[0.04]">
                            <span className="text-[#6E6E73] block">Initial Cores &amp; Spin</span>
                            <strong className="text-[#1D1D1F]">
                              Z₁={cand.target_core_fraction.toFixed(2)}, Z₂={cand.projectile_core_fraction.toFixed(2)} · ω={cand.target_spin_crit.toFixed(2)}
                            </strong>
                          </div>
                          <div className="rounded-xl bg-white px-3 py-2 border border-black/[0.04]">
                            <span className="text-[#6E6E73] block">Predicted Outcome</span>
                            <strong className="text-[#0071E3]">
                              {cand.predicted_remnant_mass.toFixed(3)} M⊕ · Z_lr {(cand.predicted_core_fraction * 100).toFixed(1)}%
                            </strong>
                          </div>
                        </div>

                        <button
                          type="button"
                          onClick={() => {
                            onLoadCandidate(
                              {
                                target_mass: cand.target_mass,
                                projectile_mass: cand.projectile_mass,
                                impact_velocity_kms: Math.min(60, Math.max(1, cand.impact_velocity_kms)),
                                impact_angle_deg: cand.impact_angle_deg,
                                orbital_inclination_deg: cand.orbital_inclination_deg,
                                target_obliquity_deg: cand.target_obliquity_deg,
                                projectile_obliquity_deg: cand.projectile_obliquity_deg,
                                target_spin_crit: cand.target_spin_crit,
                                target_core_fraction: cand.target_core_fraction,
                                projectile_core_fraction: cand.projectile_core_fraction,
                              },
                              `Inverse #${cand.rank}`
                            );
                            onClose();
                          }}
                          className="inline-flex w-full items-center justify-center gap-1.5 rounded-full bg-white hover:bg-[#FFFFFF] border border-black/[0.1] py-2 text-[12px] font-semibold text-[#0071E3] shadow-sm transition-colors"
                        >
                          <span>Load into Lab</span>
                          <ArrowRight className="h-3.5 w-3.5" />
                        </button>
                      </div>
                    );
                  })}
                </div>
              )}
            </div>
          </motion.div>
        </div>
      )}
    </AnimatePresence>
  );
}
