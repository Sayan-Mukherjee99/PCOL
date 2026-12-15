import { lazy, Suspense } from "react";
import { Link } from "react-router-dom";
import { motion } from "framer-motion";
import { ChevronRight, Cpu, Layers, Zap } from "lucide-react";
import { CollisionLab } from "../components/lab/CollisionLab";
import { PhaseSpacePlot } from "../components/physics/PhaseSpacePlot";
import { useCollisionSimulation } from "../hooks/useCollisionSimulation";

const HeroOrbShowcase = lazy(() =>
  import("../components/three/HeroOrbShowcase").then((m) => ({
    default: m.HeroOrbShowcase,
  }))
);

const APPLE_EASE = [0.22, 1, 0.36, 1] as const;

export function LandingPage() {
  const sim = useCollisionSimulation();

  const scrollToLab = () => {
    document
      .getElementById("collision-lab")
      ?.scrollIntoView({ behavior: "smooth" });
  };

  return (
    <main className="bg-white text-[#1D1D1F]">
      {/* Hero Section */}
      <section
        id="overview"
        className="mx-auto max-w-[980px] px-6 pt-16 pb-10 sm:pt-24 sm:pb-14 text-center"
      >
        <motion.div
          initial={{ opacity: 0, y: 14 }}
          animate={{ opacity: 1, y: 0 }}
          transition={{ duration: 0.6, ease: APPLE_EASE }}
        >
          <p className="mb-3 text-[13px] font-medium tracking-[-0.01em] text-[#6E6E73]">
            SPH-Trained Astrophysical Surrogate
          </p>

          <h1 className="mx-auto max-w-[820px] text-[42px] sm:text-[60px] md:text-[68px] font-semibold leading-[1.05] tracking-[-0.03em] text-[#1D1D1F]">
            Planetary Collisions.{" "}
            <span className="block">Predicted in Milliseconds.</span>
          </h1>

          <p className="mx-auto mt-5 max-w-[660px] text-[17px] sm:text-[20px] font-normal leading-[1.45] tracking-[-0.01em] text-[#6E6E73]">
            XGBoost surrogate models trained on 20,842 Smoothed-Particle
            Hydrodynamics (SPH) supercomputer simulations predict accretion,
            grazing hit-and-run trajectories, and catastrophic disruption
            instantly.
          </p>

          <div className="mt-8 flex flex-wrap items-center justify-center gap-5">
            <button
              type="button"
              onClick={scrollToLab}
              className="apple-pill-primary h-11 px-6 text-[15px]"
            >
              Try Collision Lab
            </button>

            <Link
              to="/dashboard"
              className="inline-flex items-center gap-0.5 text-[16px] font-normal text-[#0071E3] transition-colors hover:text-[#0077ED] hover:underline underline-offset-4"
            >
              <span>Launch Full Dashboard</span>
              <ChevronRight className="h-4 w-4 mt-0.5" strokeWidth={2} />
            </Link>
          </div>
        </motion.div>

        {/* Studio-lit 3D Planetary Orb Showcase */}
        <motion.div
          initial={{ opacity: 0, scale: 0.98 }}
          animate={{ opacity: 1, scale: 1 }}
          transition={{ duration: 0.8, delay: 0.12, ease: APPLE_EASE }}
          className="mt-6 sm:mt-10"
        >
          <Suspense
            fallback={
              <div className="mx-auto h-[320px] sm:h-[420px] max-w-[920px] rounded-3xl bg-[#F5F5F7]/60" />
            }
          >
            <HeroOrbShowcase />
          </Suspense>
        </motion.div>
      </section>

      {/* Embedded Interactive Collision Lab */}
      <section
        id="collision-lab"
        className="mx-auto max-w-[1160px] px-5 sm:px-8 py-8 sm:py-10"
      >
        <CollisionLab sim={sim} />
      </section>

      {/* Under-the-Hood Phase Physics Band (Full-Bleed #F5F5F7) */}
      <section
        id="phase-physics"
        className="w-full bg-[#F5F5F7] border-t border-black/[0.06] py-20 sm:py-24"
      >
        <div className="mx-auto max-w-[1160px] px-5 sm:px-8">
          <div className="text-center mb-12">
            <p className="text-[12px] font-semibold uppercase tracking-[0.06em] text-[#0071E3]">
              Under the Hood
            </p>
            <h2 className="mt-2 text-[34px] sm:text-[44px] font-semibold leading-[1.08] tracking-[-0.03em] text-[#1D1D1F]">
              The physics of planetary impact regimes.
            </h2>
            <p className="mx-auto mt-3 max-w-[640px] text-[16px] leading-[1.5] text-[#6E6E73]">
              Adjust any parameter in the Collision Lab above and watch the
              live phase-space crosshair move across merger, accretion,
              hit-and-run, and catastrophic disruption boundaries.
            </p>
          </div>

          {/* Responsive SVG Collision Regime Phase Plot */}
          <div className="rounded-3xl bg-white p-6 sm:p-8 shadow-sm border border-black/[0.05]">
            <PhaseSpacePlot
              params={sim.params}
              prediction={sim.prediction}
              onSelectPhasePoint={(angleDeg, velocityKms) =>
                sim.loadScenario(
                  {
                    ...sim.params,
                    impact_angle_deg: angleDeg,
                    impact_velocity_kms: velocityKms,
                  },
                  "Phase Map Point"
                )
              }
              onLoadPointInLab={(angleDeg, velocityKms) => {
                sim.reloadParamsAndSimulate(
                  {
                    ...sim.params,
                    impact_angle_deg: angleDeg,
                    impact_velocity_kms: velocityKms,
                  },
                  "Phase Map Sweep",
                  null
                );
                scrollToLab();
              }}
            />
          </div>

          {/* 3-Column White Bento Grid */}
          <div className="mt-8 grid grid-cols-1 md:grid-cols-3 gap-5">
            <div className="bg-white rounded-3xl p-8 shadow-sm border border-black/[0.04]">
              <div className="flex h-10 w-10 items-center justify-center rounded-2xl bg-[#F5F5F7] text-[#0071E3]">
                <Cpu className="h-5 w-5" />
              </div>
              <h3 className="mt-5 text-[20px] font-semibold tracking-[-0.03em] text-[#1D1D1F]">
                SPH Surrogate Modeling
              </h3>
              <p className="mt-2.5 text-[14px] leading-[1.55] text-[#6E6E73]">
                Trained on 20,842 three-dimensional Smoothed-Particle
                Hydrodynamics simulations from Jingyao Dou et al., capturing
                shock heating, mantle stripping, and gravitational re-accumulation
                at 96.7% regime classification accuracy.
              </p>
            </div>

            <div className="bg-white rounded-3xl p-8 shadow-sm border border-black/[0.04]">
              <div className="flex h-10 w-10 items-center justify-center rounded-2xl bg-[#F5F5F7] text-[#0071E3]">
                <Layers className="h-5 w-5" />
              </div>
              <h3 className="mt-5 text-[20px] font-semibold tracking-[-0.03em] text-[#1D1D1F]">
                Leinhardt–Stewart Scaling Laws
              </h3>
              <p className="mt-2.5 text-[14px] leading-[1.55] text-[#6E6E73]">
                Maps user-friendly Earth-mass and km/s inputs into mutual escape
                velocity v_esc, dimensionless mass ratio γ, and impact parameter
                b = sin θ to align directly with universal giant-impact scaling
                boundaries.
              </p>
            </div>

            <div className="bg-white rounded-3xl p-8 shadow-sm border border-black/[0.04]">
              <div className="flex h-10 w-10 items-center justify-center rounded-2xl bg-[#F5F5F7] text-[#0071E3]">
                <Zap className="h-5 w-5" />
              </div>
              <h3 className="mt-5 text-[20px] font-semibold tracking-[-0.03em] text-[#1D1D1F]">
                Real-Time Inference
              </h3>
              <p className="mt-2.5 text-[14px] leading-[1.55] text-[#6E6E73]">
                Replaces hours of supercomputer hydrodynamical integration with
                sub-5 ms multi-output XGBoost inference—simultaneously resolving
                regime probabilities, largest & second remnants, and debris mass
                fraction.
              </p>
            </div>
          </div>
        </div>
      </section>
    </main>
  );
}
