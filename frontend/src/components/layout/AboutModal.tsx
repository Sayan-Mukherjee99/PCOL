import { useEffect, useState } from "react";
import { AnimatePresence, motion } from "framer-motion";
import {
  Atom,
  BookOpen,
  Cpu,
  Database,
  ExternalLink,
  Layers,
  Sigma,
  Sparkles,
  X,
} from "lucide-react";

export type AboutSectionTab = "overview" | "datasets" | "physics" | "architecture";

interface AboutModalProps {
  open: boolean;
  initialTab?: AboutSectionTab;
  onClose: () => void;
}

const TABS: { id: AboutSectionTab; label: string; icon: typeof BookOpen }[] = [
  { id: "overview", label: "Overview", icon: Sparkles },
  { id: "datasets", label: "Datasets & Catalogs", icon: Database },
  { id: "physics", label: "Physics & Math", icon: Sigma },
  { id: "architecture", label: "ML & Architecture", icon: Cpu },
];

export function AboutModal({
  open,
  initialTab = "overview",
  onClose,
}: AboutModalProps) {
  const [activeTab, setActiveTab] = useState<AboutSectionTab>(initialTab);

  useEffect(() => {
    if (open) {
      setActiveTab(initialTab);
    }
  }, [open, initialTab]);

  useEffect(() => {
    if (!open) return;
    const onKeyDown = (event: KeyboardEvent) => {
      if (event.key === "Escape") {
        onClose();
      }
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [open, onClose]);

  const jumpTo = (tab: AboutSectionTab) => {
    setActiveTab(tab);
    const target = document.getElementById(`about-section-${tab}`);
    target?.scrollIntoView({ behavior: "smooth", block: "start" });
  };

  return (
    <AnimatePresence>
      {open && (
        <motion.div
          role="dialog"
          aria-modal="true"
          aria-labelledby="about-modal-title"
          initial={{ opacity: 0 }}
          animate={{ opacity: 1 }}
          exit={{ opacity: 0 }}
          transition={{ duration: 0.2 }}
          onClick={onClose}
          className="fixed inset-0 z-50 flex items-center justify-center bg-black/40 backdrop-blur-sm p-3 sm:p-6"
        >
          <motion.div
            initial={{ opacity: 0, y: 16, scale: 0.98 }}
            animate={{ opacity: 1, y: 0, scale: 1 }}
            exit={{ opacity: 0, y: 12, scale: 0.98 }}
            transition={{ duration: 0.25, ease: [0.22, 1, 0.36, 1] }}
            onClick={(e) => e.stopPropagation()}
            className="flex max-h-[90vh] w-full max-w-[920px] flex-col overflow-hidden rounded-3xl border border-black/[0.08] bg-white shadow-2xl"
          >
            {/* Sticky Frosted Header */}
            <div className="shrink-0 border-b border-black/[0.08] bg-white/90 backdrop-blur-xl px-5 sm:px-7 py-4">
              <div className="flex items-start justify-between gap-4">
                <div>
                  <div className="flex items-center gap-2">
                    <span className="inline-block h-2.5 w-2.5 rounded-full bg-gradient-to-tr from-[#0071E3] to-[#5AC8FA] ring-1 ring-black/10" />
                    <span className="text-[11px] font-semibold uppercase tracking-[0.06em] text-[#0071E3]">
                      About Orbital Impact (PCOL)
                    </span>
                  </div>
                  <h2
                    id="about-modal-title"
                    className="mt-1 text-[22px] sm:text-[26px] font-semibold tracking-[-0.03em] text-[#1D1D1F]"
                  >
                    Planetary Collision Surrogate &amp; 3D Spin-Orbit Lab
                  </h2>
                </div>

                <button
                  type="button"
                  onClick={onClose}
                  aria-label="Close About dialog"
                  className="inline-flex h-8 w-8 shrink-0 items-center justify-center rounded-full bg-[#F5F5F7] text-[#6E6E73] hover:bg-[#E5E5EA] hover:text-[#1D1D1F] transition-colors"
                >
                  <X className="h-4 w-4" />
                </button>
              </div>

              {/* Section Jump Bar */}
              <div className="mt-3.5 flex flex-wrap items-center gap-1.5 rounded-2xl bg-[#F5F5F7] p-1 border border-black/[0.05]">
                {TABS.map(({ id, label, icon: Icon }) => {
                  const active = activeTab === id;
                  return (
                    <button
                      key={id}
                      type="button"
                      onClick={() => jumpTo(id)}
                      className={`inline-flex items-center gap-1.5 rounded-xl px-3 py-1.5 text-[12px] font-medium transition-colors ${
                        active
                          ? "bg-white text-[#1D1D1F] shadow-sm border border-black/[0.05]"
                          : "text-[#6E6E73] hover:text-[#1D1D1F]"
                      }`}
                    >
                      <Icon className="h-3.5 w-3.5 text-[#0071E3]" />
                      <span>{label}</span>
                    </button>
                  );
                })}
              </div>
            </div>

            {/* Scrollable Detail Content */}
            <div className="flex-1 overflow-y-auto px-5 sm:px-7 py-6 space-y-8">
              {/* a. Project Overview & Mission */}
              <section id="about-section-overview" className="space-y-4">
                <div className="flex items-center gap-2">
                  <Sparkles className="h-4 w-4 text-[#0071E3]" />
                  <h3 className="text-[18px] font-semibold tracking-[-0.02em] text-[#1D1D1F]">
                    1. Project Overview &amp; Scientific Mission
                  </h3>
                </div>
                <p className="text-[14px] leading-[1.6] text-[#1D1D1F]">
                  <strong>Orbital Impact (PCOL)</strong> bridges the computational bottleneck between full
                  three-dimensional Smoothed-Particle Hydrodynamics (SPH) giant-impact simulations and
                  interactive planetary science. Instead of waiting hours on HPC clusters for a single impact run,
                  researchers, educators, and students can explore 3D spin-orbit collisions, mantle stripping,
                  volatile loss, and circumplanetary disk formation in milliseconds.
                </p>
                <div className="grid grid-cols-1 sm:grid-cols-3 gap-3">
                  <div className="rounded-2xl bg-[#F5F5F7] border border-black/[0.06] p-4">
                    <p className="text-[11px] font-medium text-[#6E6E73]">Training Corpus</p>
                    <p className="mt-1 tabular-nums text-[22px] font-semibold tracking-[-0.02em] text-[#1D1D1F]">
                      20,842
                    </p>
                    <p className="mt-0.5 text-[12px] text-[#6E6E73]">
                      Merged SPH giant-impact runs across mass, core &amp; spin sweeps
                    </p>
                  </div>
                  <div className="rounded-2xl bg-[#F5F5F7] border border-black/[0.06] p-4">
                    <p className="text-[11px] font-medium text-[#6E6E73]">Regime Accuracy</p>
                    <p className="mt-1 tabular-nums text-[22px] font-semibold tracking-[-0.02em] text-[#0071E3]">
                      96.74%
                    </p>
                    <p className="mt-0.5 text-[12px] text-[#6E6E73]">
                      Validation accuracy across 4 collision outcomes with TreeSHAP
                    </p>
                  </div>
                  <div className="rounded-2xl bg-[#F5F5F7] border border-black/[0.06] p-4">
                    <p className="text-[11px] font-medium text-[#6E6E73]">Phase &amp; Scaling Grid</p>
                    <p className="mt-1 tabular-nums text-[22px] font-semibold tracking-[-0.02em] text-[#1D1D1F]">
                      85,000+
                    </p>
                    <p className="mt-0.5 text-[12px] text-[#6E6E73]">
                      Precomputed analytical &amp; surrogate phase-space benchmark rows
                    </p>
                  </div>
                </div>
              </section>

              {/* b. Scientific Datasets & Catalogs */}
              <section id="about-section-datasets" className="space-y-4 pt-2 border-t border-black/[0.06]">
                <div className="flex items-center gap-2">
                  <Database className="h-4 w-4 text-[#0071E3]" />
                  <h3 className="text-[18px] font-semibold tracking-[-0.02em] text-[#1D1D1F]">
                    2. Scientific Datasets &amp; Observational Catalogs
                  </h3>
                </div>
                <div className="grid grid-cols-1 md:grid-cols-2 gap-3.5">
                  <div className="rounded-2xl bg-[#F5F5F7] border border-black/[0.06] p-4 space-y-1.5">
                    <div className="flex items-center justify-between gap-2">
                      <span className="text-[13px] font-semibold text-[#1D1D1F]">
                        Jingyao Dou et al. SPH Database
                      </span>
                      <span className="rounded-full bg-white px-2 py-0.5 text-[10px] font-medium text-[#0071E3] border border-black/[0.06]">
                        20,842 sims
                      </span>
                    </div>
                    <p className="text-[12px] leading-[1.5] text-[#6E6E73]">
                      Unifies <code className="text-[#1D1D1F]">datasetL.csv</code> (nominal 0.30 iron core, non-rotating),{" "}
                      <code className="text-[#1D1D1F]">datasetC.csv</code> (varying iron-core mass fractions), and{" "}
                      <code className="text-[#1D1D1F]">datasetS.csv</code> (prograde/retrograde planetary spin rates).
                    </p>
                  </div>

                  <div className="rounded-2xl bg-[#F5F5F7] border border-black/[0.06] p-4 space-y-1.5">
                    <div className="flex items-center justify-between gap-2">
                      <span className="text-[13px] font-semibold text-[#1D1D1F]">
                        Extended SPH &amp; L&amp;S Benchmark Grids
                      </span>
                      <span className="rounded-full bg-white px-2 py-0.5 text-[10px] font-medium text-[#0071E3] border border-black/[0.06]">
                        85,000+ rows
                      </span>
                    </div>
                    <p className="text-[12px] leading-[1.5] text-[#6E6E73]">
                      Precomputed <code className="text-[#1D1D1F]">sph_extended_phase_grid.csv</code> and{" "}
                      <code className="text-[#1D1D1F]">leinhardt_stewart_benchmark_grid.csv</code> calibrated across
                      mass ratios, velocities, impact angles, spin rates, and core fractions for fast phase lookup.
                    </p>
                  </div>

                  <div className="rounded-2xl bg-[#F5F5F7] border border-black/[0.06] p-4 space-y-1.5">
                    <div className="flex items-center justify-between gap-2">
                      <span className="text-[13px] font-semibold text-[#1D1D1F]">
                        Leinhardt &amp; Stewart (2012) Scaling Laws
                      </span>
                      <span className="rounded-full bg-white px-2 py-0.5 text-[10px] font-medium text-[#6E6E73] border border-black/[0.06]">
                        Analytical
                      </span>
                    </div>
                    <p className="text-[12px] leading-[1.5] text-[#6E6E73]">
                      Universal gravity-regime catastrophic disruption energy{" "}
                      <code className="text-[#1D1D1F]">Q*_RD</code>, oblique interacting mass fraction{" "}
                      <code className="text-[#1D1D1F]">α</code>, and hit-and-run grazing thresholds computed alongside ML predictions.
                    </p>
                  </div>

                  <div className="rounded-2xl bg-[#F5F5F7] border border-black/[0.06] p-4 space-y-1.5">
                    <div className="flex items-center justify-between gap-2">
                      <span className="text-[13px] font-semibold text-[#1D1D1F]">
                        Cambioni &amp; Emsenhuber Physics
                      </span>
                      <span className="rounded-full bg-white px-2 py-0.5 text-[10px] font-medium text-[#6E6E73] border border-black/[0.06]">
                        Disk &amp; Volatiles
                      </span>
                    </div>
                    <p className="text-[12px] leading-[1.5] text-[#6E6E73]">
                      Estimates circumplanetary debris disk mass (<code className="text-[#1D1D1F]">M_disk / M_tot</code>)
                      for moon-forming accretion and shock-vaporization volatile/water retention fractions.
                    </p>
                  </div>

                  <div className="rounded-2xl bg-[#F5F5F7] border border-black/[0.06] p-4 space-y-1.5">
                    <div className="flex items-center justify-between gap-2">
                      <span className="text-[13px] font-semibold text-[#1D1D1F]">
                        NASA Exoplanet Archive &amp; Kepler Catalog
                      </span>
                      <span className="rounded-full bg-white px-2 py-0.5 text-[10px] font-medium text-[#34C759] border border-black/[0.06]">
                        Live TAP API
                      </span>
                    </div>
                    <p className="text-[12px] leading-[1.5] text-[#6E6E73]">
                      Live <code className="text-[#1D1D1F]">pscomppars</code> TAP queries (with 1-hour cache) paired with
                      Kepler cumulative exoplanet data (<code className="text-[#1D1D1F]">cumulative.csv</code>) to import
                      confirmed terrestrial worlds and high-density Super-Mercury candidates.
                    </p>
                  </div>

                  <div className="rounded-2xl bg-[#F5F5F7] border border-black/[0.06] p-4 space-y-1.5">
                    <div className="flex items-center justify-between gap-2">
                      <span className="text-[13px] font-semibold text-[#1D1D1F]">
                        NASA/JPL SBDB &amp; Meteorite Landings
                      </span>
                      <span className="rounded-full bg-white px-2 py-0.5 text-[10px] font-medium text-[#5856D6] border border-black/[0.06]">
                        Solar System
                      </span>
                    </div>
                    <p className="text-[12px] leading-[1.5] text-[#6E6E73]">
                      Queries <code className="text-[#1D1D1F]">ssd-api.jpl.nasa.gov/sbdb.api</code> for Ceres, Vesta,
                      Pallas, Psyche, and Apophis alongside curated <code className="text-[#1D1D1F]">meteorite-landings.csv</code>{" "}
                      reference records.
                    </p>
                  </div>
                </div>
              </section>

              {/* c. Physics & Mathematical Formulation */}
              <section id="about-section-physics" className="space-y-4 pt-2 border-t border-black/[0.06]">
                <div className="flex items-center gap-2">
                  <Atom className="h-4 w-4 text-[#0071E3]" />
                  <h3 className="text-[18px] font-semibold tracking-[-0.02em] text-[#1D1D1F]">
                    3. Physics &amp; Mathematical Formulation
                  </h3>
                </div>
                <div className="grid grid-cols-1 md:grid-cols-2 gap-3.5 text-[12px]">
                  <div className="rounded-2xl bg-[#F5F5F7] border border-black/[0.06] p-4 space-y-2">
                    <p className="font-semibold text-[#1D1D1F]">Mutual Escape &amp; Dimensionless Geometry</p>
                    <p className="rounded-xl bg-white px-3 py-2 font-mono text-[11px] text-[#1D1D1F] border border-black/[0.05] tabular-nums">
                      v_esc = 11.186 · √((M_tar + M_imp) / (M_tar^(1/3) + M_imp^(1/3))) km/s
                    </p>
                    <ul className="space-y-1 text-[#6E6E73] leading-[1.45]">
                      <li>• <strong className="text-[#1D1D1F]">Normalized Velocity:</strong> v_mutual = v_imp / v_esc</li>
                      <li>• <strong className="text-[#1D1D1F]">Mass Ratio:</strong> γ = M_imp / M_tar</li>
                      <li>• <strong className="text-[#1D1D1F]">Impact Parameter:</strong> b = sin(θ), θ ∈ [0°, 90°]</li>
                      <li>• <strong className="text-[#1D1D1F]">3D Spin-Orbit:</strong> Orbital inclination i ∈ [-90°, 90°], target/projectile obliquities ∈ [0°, 180°], normalized spin ω/ω_crit ∈ [-1, 1]</li>
                    </ul>
                  </div>

                  <div className="rounded-2xl bg-[#F5F5F7] border border-black/[0.06] p-4 space-y-2">
                    <p className="font-semibold text-[#1D1D1F]">Core Enrichment &amp; Angular Momentum</p>
                    <p className="rounded-xl bg-white px-3 py-2 font-mono text-[11px] text-[#1D1D1F] border border-black/[0.05] tabular-nums">
                      L_net / L_crit = [γ/(1+γ)²]·b·(v/v_esc)·cos(i) + 0.35·(ω/ω_c)·cos(ψ_t - i)
                    </p>
                    <ul className="space-y-1 text-[#6E6E73] leading-[1.45]">
                      <li>• <strong className="text-[#1D1D1F]">Iron Core Fractions:</strong> Z_tar, Z_imp ∈ [0.05, 0.95] → predicted post-impact remnant core Z_lr</li>
                      <li>• <strong className="text-[#1D1D1F]">Super-Mercury Flag:</strong> Highlighted when Z_lr &gt; 0.55 due to silicate mantle stripping</li>
                      <li>• <strong className="text-[#1D1D1F]">OOD Guardrail:</strong> Extrapolation warning when γ &gt; 1.0 or v/v_esc &gt; 25</li>
                    </ul>
                  </div>

                  <div className="rounded-2xl bg-[#F5F5F7] border border-black/[0.06] p-4 space-y-2 md:col-span-2">
                    <p className="font-semibold text-[#1D1D1F]">Disruption Threshold, Debris Disk &amp; Volatile Scaling</p>
                    <div className="grid grid-cols-1 sm:grid-cols-3 gap-2.5">
                      <div className="rounded-xl bg-white p-3 border border-black/[0.05]">
                        <p className="font-medium text-[#1D1D1F]">Specific Energy (Q_R / Q*_RD)</p>
                        <p className="mt-1 font-mono text-[11px] text-[#0071E3]">
                          Q_R = 0.5 · μ · v_imp² / M_tot
                        </p>
                        <p className="mt-1 text-[11px] text-[#6E6E73]">
                          Q*_RD scales equal-mass c*·(4π/5)ρ₁GR_C1² by mass ratio γ and interacting fraction α(b).
                        </p>
                      </div>
                      <div className="rounded-xl bg-white p-3 border border-black/[0.05]">
                        <p className="font-medium text-[#1D1D1F]">Debris Disk Mass (M_disk / M_tot)</p>
                        <p className="mt-1 font-mono text-[11px] text-[#0071E3]">
                          ∝ [γ/(1+γ)²] · sin(2θ) · f(Q_R/Q*_RD)
                        </p>
                        <p className="mt-1 text-[11px] text-[#6E6E73]">
                          Peaks during oblique giant impacts capable of spawning bound protolunar rings.
                        </p>
                      </div>
                      <div className="rounded-xl bg-white p-3 border border-black/[0.05]">
                        <p className="font-medium text-[#1D1D1F]">Volatile Retention Fraction</p>
                        <p className="mt-1 font-mono text-[11px] text-[#0071E3]">
                          exp(-0.85·E_r) · (1 - 0.65·f_deb)
                        </p>
                        <p className="mt-1 text-[11px] text-[#6E6E73]">
                          Tracks water and atmophile survival against shock heating and mantle ejection.
                        </p>
                      </div>
                    </div>
                  </div>
                </div>
              </section>

              {/* d. Machine Learning & System Architecture */}
              <section id="about-section-architecture" className="space-y-4 pt-2 border-t border-black/[0.06]">
                <div className="flex items-center gap-2">
                  <Layers className="h-4 w-4 text-[#0071E3]" />
                  <h3 className="text-[18px] font-semibold tracking-[-0.02em] text-[#1D1D1F]">
                    4. Machine Learning &amp; Full-Stack System Architecture
                  </h3>
                </div>
                <div className="grid grid-cols-1 sm:grid-cols-2 gap-3.5 text-[12px]">
                  <div className="rounded-2xl bg-[#F5F5F7] border border-black/[0.06] p-4 space-y-1.5">
                    <p className="font-semibold text-[#1D1D1F]">XGBoost Surrogate &amp; Quantile Uncertainty</p>
                    <p className="text-[#6E6E73] leading-[1.5]">
                      Pairs a 4-class <code className="text-[#1D1D1F]">XGBClassifier</code> (96.74% accuracy) with a
                      4-output <code className="text-[#1D1D1F]">XGBRegressor</code> (R² 0.981 on M_lr, 0.994 on debris)
                      and 10th/90th percentile <code className="text-[#1D1D1F]">reg:quantileerror</code> models for
                      80% confidence intervals.
                    </p>
                  </div>

                  <div className="rounded-2xl bg-[#F5F5F7] border border-black/[0.06] p-4 space-y-1.5">
                    <p className="font-semibold text-[#1D1D1F]">TreeSHAP &amp; Inverse Collision Solver</p>
                    <p className="text-[#6E6E73] leading-[1.5]">
                      Every <code className="text-[#1D1D1F]">POST /api/predict</code> call computes exact local SHAP
                      attributions across all 8 engineered features, while{" "}
                      <code className="text-[#1D1D1F]">POST /api/inverse-solve</code> uses vectorized SciPy{" "}
                      <code className="text-[#1D1D1F]">differential_evolution</code> (&lt; 2s) to reconstruct top-3
                      ancestor impacts.
                    </p>
                  </div>

                  <div className="rounded-2xl bg-[#F5F5F7] border border-black/[0.06] p-4 space-y-1.5">
                    <p className="font-semibold text-[#1D1D1F]">FastAPI Vectorized Batch Inference</p>
                    <p className="text-[#6E6E73] leading-[1.5]">
                      <code className="text-[#1D1D1F]">POST /api/predict/batch</code> evaluates 400-point phase-space
                      grids in milliseconds alongside cached analytical/SPH grid benchmarks and NASA/JPL external proxies.
                    </p>
                  </div>

                  <div className="rounded-2xl bg-[#F5F5F7] border border-black/[0.06] p-4 space-y-1.5">
                    <p className="font-semibold text-[#1D1D1F]">React + Three.js 60 FPS Instanced Viewport</p>
                    <p className="text-[#6E6E73] leading-[1.5]">
                      Lazy-loaded <code className="text-[#1D1D1F]">@react-three/fiber</code> scenes render 220-particle{" "}
                      <code className="text-[#1D1D1F]">THREE.InstancedMesh</code> ejecta clouds, circumplanetary rings,
                      spin-orbit rods, and 3/4 metallic core cutaways inside an Apple Light Mode UI.
                    </p>
                  </div>
                </div>
              </section>
            </div>

            {/* Footer Bar inside Modal */}
            <div className="shrink-0 flex flex-wrap items-center justify-between gap-3 border-t border-black/[0.08] bg-[#F5F5F7] px-5 sm:px-7 py-3.5 text-[12px] text-[#6E6E73]">
              <span>
                Open-source astrophysics platform · Jingyao Dou et al. SPH Corpus + NASA/JPL Catalogs
              </span>
              <div className="flex items-center gap-3">
                <a
                  href="https://github.com/Sayan-Mukherjee99/PCOL"
                  target="_blank"
                  rel="noreferrer"
                  className="inline-flex items-center gap-1 font-medium text-[#0071E3] hover:underline"
                >
                  <span>GitHub Repository</span>
                  <ExternalLink className="h-3 w-3" />
                </a>
                <button
                  type="button"
                  onClick={onClose}
                  className="apple-pill-primary h-8 px-4 text-[12px] font-medium"
                >
                  Done
                </button>
              </div>
            </div>
          </motion.div>
        </motion.div>
      )}
    </AnimatePresence>
  );
}
