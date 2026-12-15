import { useEffect, useMemo, useState } from "react";
import { AnimatePresence, motion } from "framer-motion";
import { Globe, Loader2, Orbit, Search, Sparkles, Star, X } from "lucide-react";
import { fetchExoplanets, searchSbdbBodies } from "../lib/api";
import type { ExoplanetRecord, SbdbBodyRecord } from "../types/api";

interface ExoplanetModalProps {
  open: boolean;
  onClose: () => void;
  onSelectPlanet: (planet: ExoplanetRecord) => void;
  onSelectSmallBody?: (body: SbdbBodyRecord, role: "target" | "projectile") => void;
}

type ModalTab = "exoplanets" | "solar";

const FEATURED_EXO_QUERIES = ["Kepler-10", "GJ 367", "TRAPPIST-1", "LHS 1140"];
const FEATURED_SBDB_QUERIES = ["Ceres", "Vesta", "Pallas", "Psyche", "Apophis"];

export function ExoplanetModal({
  open,
  onClose,
  onSelectPlanet,
  onSelectSmallBody,
}: ExoplanetModalProps) {
  const [activeTab, setActiveTab] = useState<ModalTab>("exoplanets");

  // Exoplanets state
  const [planets, setPlanets] = useState<ExoplanetRecord[]>([]);
  const [exoSource, setExoSource] = useState<string>("NASA Exoplanet Archive");
  const [exoQuery, setExoQuery] = useState<string>("");
  const [onlySuperMercury, setOnlySuperMercury] = useState<boolean>(false);
  const [exoLoading, setExoLoading] = useState<boolean>(false);
  const [exoError, setExoError] = useState<string | null>(null);

  // Solar System SBDB state
  const [sbdbBodies, setSbdbBodies] = useState<SbdbBodyRecord[]>([]);
  const [sbdbSource, setSbdbSource] = useState<string>("NASA/JPL SBDB");
  const [sbdbQuery, setSbdbQuery] = useState<string>("");
  const [sbdbLoading, setSbdbLoading] = useState<boolean>(false);
  const [sbdbError, setSbdbError] = useState<string | null>(null);

  useEffect(() => {
    if (!open || activeTab !== "exoplanets") return;
    const controller = new AbortController();
    setExoLoading(true);
    setExoError(null);

    fetchExoplanets(undefined, controller.signal)
      .then((res) => {
        setPlanets(res.exoplanets);
        setExoSource(res.source);
      })
      .catch((err) => {
        if ((err as Error).name !== "AbortError") {
          setExoError(
            err instanceof Error
              ? err.message
              : "Unable to load NASA Exoplanet Archive catalog."
          );
        }
      })
      .finally(() => {
        if (!controller.signal.aborted) setExoLoading(false);
      });

    return () => controller.abort();
  }, [open, activeTab]);

  useEffect(() => {
    if (!open || activeTab !== "solar") return;
    const controller = new AbortController();
    const timer = window.setTimeout(() => {
      setSbdbLoading(true);
      setSbdbError(null);

      searchSbdbBodies(sbdbQuery, controller.signal)
        .then((res) => {
          setSbdbBodies(res.bodies);
          setSbdbSource(res.source);
        })
        .catch((err) => {
          if ((err as Error).name !== "AbortError") {
            setSbdbError(
              err instanceof Error
                ? err.message
                : "Unable to query JPL Small-Body Database."
            );
          }
        })
        .finally(() => {
          if (!controller.signal.aborted) setSbdbLoading(false);
        });
    }, sbdbQuery.trim() ? 240 : 0);

    return () => {
      window.clearTimeout(timer);
      controller.abort();
    };
  }, [open, activeTab, sbdbQuery]);

  useEffect(() => {
    if (!open) return;
    const handleKey = (e: KeyboardEvent) => {
      if (e.key === "Escape") onClose();
    };
    window.addEventListener("keydown", handleKey);
    return () => window.removeEventListener("keydown", handleKey);
  }, [open, onClose]);

  const filteredExo = useMemo(() => {
    const q = exoQuery.trim().toLowerCase();
    return planets.filter((planet) => {
      if (onlySuperMercury && !planet.is_super_mercury_candidate) return false;
      if (!q) return true;
      return (
        planet.pl_name.toLowerCase().includes(q) ||
        planet.hostname.toLowerCase().includes(q) ||
        (planet.discoverymethod?.toLowerCase().includes(q) ?? false)
      );
    });
  }, [planets, exoQuery, onlySuperMercury]);

  return (
    <AnimatePresence>
      {open && (
        <div
          role="dialog"
          aria-modal="true"
          aria-labelledby="nasa-exoplanet-modal-title"
          className="fixed inset-0 z-50 flex items-center justify-center p-4"
        >
          <motion.div
            initial={{ opacity: 0 }}
            animate={{ opacity: 1 }}
            exit={{ opacity: 0 }}
            onClick={onClose}
            className="fixed inset-0 bg-black/30 backdrop-blur-sm"
          />

          <motion.div
            initial={{ opacity: 0, scale: 0.97, y: 10 }}
            animate={{ opacity: 1, scale: 1, y: 0 }}
            exit={{ opacity: 0, scale: 0.97, y: 10 }}
            transition={{ type: "spring", stiffness: 420, damping: 34 }}
            className="relative z-10 w-full max-w-2xl overflow-hidden rounded-3xl bg-white border border-black/[0.08] shadow-2xl"
          >
            {/* Header + Segmented Tab Bar */}
            <div className="border-b border-black/[0.06] bg-[#F5F5F7] px-6 py-4 space-y-3">
              <div className="flex items-start justify-between gap-4">
                <div>
                  <div className="flex items-center gap-2">
                    <Globe className="h-4 w-4 text-[#0071E3]" />
                    <h2
                      id="nasa-exoplanet-modal-title"
                      className="text-[17px] font-semibold tracking-[-0.02em] text-[#1D1D1F]"
                    >
                      Import Astronomical Body
                    </h2>
                  </div>
                  <p className="mt-0.5 text-[12px] text-[#6E6E73]">
                    {activeTab === "exoplanets"
                      ? `Confirmed exoplanets ≤ 20 M⊕ from ${exoSource}`
                      : `Asteroids & dwarf planets from ${sbdbSource}`}
                  </p>
                </div>
                <button
                  type="button"
                  onClick={onClose}
                  aria-label="Close modal"
                  className="rounded-full bg-white p-1.5 text-[#6E6E73] hover:text-[#1D1D1F] border border-black/[0.08]"
                >
                  <X className="h-4 w-4" />
                </button>
              </div>

              <div
                role="tablist"
                aria-label="Astronomical Catalog Source"
                className="inline-flex rounded-full bg-black/[0.06] p-1"
              >
                <button
                  role="tab"
                  type="button"
                  aria-selected={activeTab === "exoplanets"}
                  onClick={() => setActiveTab("exoplanets")}
                  className={`inline-flex items-center gap-1.5 rounded-full px-3.5 py-1 text-[12px] font-medium transition-all ${
                    activeTab === "exoplanets"
                      ? "bg-white text-[#1D1D1F] shadow-sm"
                      : "text-[#6E6E73] hover:text-[#1D1D1F]"
                  }`}
                >
                  <Globe className="h-3.5 w-3.5 text-[#0071E3]" />
                  <span>Confirmed Exoplanets</span>
                </button>
                <button
                  role="tab"
                  type="button"
                  aria-selected={activeTab === "solar"}
                  onClick={() => setActiveTab("solar")}
                  className={`inline-flex items-center gap-1.5 rounded-full px-3.5 py-1 text-[12px] font-medium transition-all ${
                    activeTab === "solar"
                      ? "bg-white text-[#1D1D1F] shadow-sm"
                      : "text-[#6E6E73] hover:text-[#1D1D1F]"
                  }`}
                >
                  <Orbit className="h-3.5 w-3.5 text-[#FF9F0A]" />
                  <span>Solar System Bodies</span>
                </button>
              </div>
            </div>

            {activeTab === "exoplanets" ? (
              <>
                <div className="px-6 pt-4 pb-3 space-y-3 border-b border-black/[0.06]">
                  <div className="flex flex-col sm:flex-row gap-2.5">
                    <div className="relative flex-1">
                      <Search className="pointer-events-none absolute left-3.5 top-1/2 -translate-y-1/2 h-4 w-4 text-[#6E6E73]" />
                      <input
                        type="text"
                        value={exoQuery}
                        onChange={(e) => setExoQuery(e.target.value)}
                        placeholder="Search planet or host star (e.g., Kepler-10b, GJ 367b)..."
                        className="w-full rounded-full bg-[#F5F5F7] border border-black/[0.08] pl-9 pr-4 py-2 text-[13px] text-[#1D1D1F] placeholder:text-[#6E6E73] focus:bg-white focus:outline-none focus:ring-2 focus:ring-[#0071E3]/30"
                        autoFocus
                      />
                    </div>
                    <button
                      type="button"
                      onClick={() => setOnlySuperMercury((prev) => !prev)}
                      className={`inline-flex items-center justify-center gap-1.5 rounded-full px-3.5 py-2 text-[12px] font-medium border transition-colors ${
                        onlySuperMercury
                          ? "bg-[#0071E3] text-white border-[#0071E3]"
                          : "bg-[#F5F5F7] text-[#1D1D1F] border-black/[0.08] hover:bg-[#EAEAEF]"
                      }`}
                    >
                      <Sparkles className="h-3.5 w-3.5" />
                      <span>High-Density Candidates</span>
                    </button>
                  </div>

                  <div className="flex flex-wrap items-center gap-1.5 text-[11px]">
                    <span className="text-[#6E6E73] mr-1">Quick lookup:</span>
                    {FEATURED_EXO_QUERIES.map((tag) => (
                      <button
                        key={tag}
                        type="button"
                        onClick={() => setExoQuery(tag)}
                        className="rounded-full bg-[#F5F5F7] hover:bg-[#E8E8ED] px-2.5 py-0.5 font-medium text-[#1D1D1F]"
                      >
                        {tag}
                      </button>
                    ))}
                    {exoQuery && (
                      <button
                        type="button"
                        onClick={() => setExoQuery("")}
                        className="ml-auto text-[#0071E3] hover:underline font-medium"
                      >
                        Clear filter
                      </button>
                    )}
                  </div>
                </div>

                <div className="max-h-[340px] overflow-y-auto divide-y divide-black/[0.05]">
                  {exoLoading ? (
                    <div className="flex flex-col items-center justify-center py-14 text-[#6E6E73] gap-2">
                      <Loader2 className="h-5 w-5 animate-spin text-[#0071E3]" />
                      <p className="text-[13px]">
                        Querying NASA Exoplanet Archive TAP service...
                      </p>
                    </div>
                  ) : exoError ? (
                    <div className="p-6 text-center text-[13px] text-[#FF3B30]">
                      {exoError}
                    </div>
                  ) : filteredExo.length === 0 ? (
                    <div className="py-12 text-center text-[13px] text-[#6E6E73]">
                      No confirmed exoplanets match &ldquo;{exoQuery}&rdquo;.
                    </div>
                  ) : (
                    filteredExo.slice(0, 100).map((planet) => (
                      <button
                        key={planet.pl_name}
                        type="button"
                        onClick={() => {
                          onSelectPlanet(planet);
                          onClose();
                        }}
                        className="w-full text-left px-6 py-3.5 hover:bg-[#F5F5F7] transition-colors flex items-center justify-between gap-4 group"
                      >
                        <div className="min-w-0">
                          <div className="flex items-center gap-2">
                            <span className="text-[14px] font-semibold text-[#1D1D1F] group-hover:text-[#0071E3]">
                              {planet.pl_name}
                            </span>
                            {planet.is_super_mercury_candidate && (
                              <span className="rounded-full bg-[#FF9F0A]/14 text-[#A85A00] border border-[#FF9F0A]/30 px-2 py-0.5 text-[10px] font-semibold">
                                Iron-Rich Candidate
                              </span>
                            )}
                          </div>
                          <div className="mt-1 flex flex-wrap items-center gap-x-3 gap-y-0.5 text-[11px] text-[#6E6E73]">
                            <span className="inline-flex items-center gap-1">
                              <Star className="h-3 w-3 text-[#6E6E73]" />
                              Host:{" "}
                              <strong className="font-medium text-[#1D1D1F]">
                                {planet.hostname}
                              </strong>
                            </span>
                            {planet.pl_rade !== null && (
                              <span>Radius: {planet.pl_rade.toFixed(2)} R⊕</span>
                            )}
                            {planet.pl_orbper !== null && (
                              <span>Period: {planet.pl_orbper.toFixed(2)} d</span>
                            )}
                            {planet.sy_dist !== null && (
                              <span>Dist: {planet.sy_dist.toFixed(1)} pc</span>
                            )}
                            {planet.discoverymethod && (
                              <span>{planet.discoverymethod}</span>
                            )}
                          </div>
                        </div>

                        <div className="shrink-0 text-right">
                          <p className="tabular-nums text-[15px] font-semibold text-[#1D1D1F]">
                            {planet.pl_bmasse.toFixed(2)}{" "}
                            <span className="text-[11px] font-normal text-[#6E6E73]">
                              M⊕
                            </span>
                          </p>
                          <span className="text-[11px] font-medium text-[#0071E3]">
                            Import Target →
                          </span>
                        </div>
                      </button>
                    ))
                  )}
                </div>

                <div className="flex items-center justify-between bg-[#F5F5F7] border-t border-black/[0.06] px-6 py-2.5 text-[11px] text-[#6E6E73]">
                  <span>
                    Showing {Math.min(filteredExo.length, 100)} of{" "}
                    {filteredExo.length} confirmed planets
                  </span>
                  <span>Target slider range: 0.001 – 10.00 M⊕</span>
                </div>
              </>
            ) : (
              <>
                <div className="px-6 pt-4 pb-3 space-y-3 border-b border-black/[0.06]">
                  <div className="relative">
                    <Search className="pointer-events-none absolute left-3.5 top-1/2 -translate-y-1/2 h-4 w-4 text-[#6E6E73]" />
                    <input
                      type="text"
                      value={sbdbQuery}
                      onChange={(e) => setSbdbQuery(e.target.value)}
                      placeholder="Search JPL Small-Body Database (e.g., Ceres, Vesta, Psyche, Bennu)..."
                      className="w-full rounded-full bg-[#F5F5F7] border border-black/[0.08] pl-9 pr-4 py-2 text-[13px] text-[#1D1D1F] placeholder:text-[#6E6E73] focus:bg-white focus:outline-none focus:ring-2 focus:ring-[#0071E3]/30"
                      autoFocus
                    />
                  </div>

                  <div className="flex flex-wrap items-center gap-1.5 text-[11px]">
                    <span className="text-[#6E6E73] mr-1">Featured:</span>
                    {FEATURED_SBDB_QUERIES.map((tag) => (
                      <button
                        key={tag}
                        type="button"
                        onClick={() => setSbdbQuery(tag)}
                        className="rounded-full bg-[#F5F5F7] hover:bg-[#E8E8ED] px-2.5 py-0.5 font-medium text-[#1D1D1F]"
                      >
                        {tag}
                      </button>
                    ))}
                    {sbdbQuery && (
                      <button
                        type="button"
                        onClick={() => setSbdbQuery("")}
                        className="ml-auto text-[#0071E3] hover:underline font-medium"
                      >
                        Show all featured
                      </button>
                    )}
                  </div>
                </div>

                <div className="max-h-[340px] overflow-y-auto divide-y divide-black/[0.05]">
                  {sbdbLoading ? (
                    <div className="flex flex-col items-center justify-center py-14 text-[#6E6E73] gap-2">
                      <Loader2 className="h-5 w-5 animate-spin text-[#0071E3]" />
                      <p className="text-[13px]">
                        Querying NASA/JPL Small-Body Database...
                      </p>
                    </div>
                  ) : sbdbError ? (
                    <div className="p-6 text-center text-[13px] text-[#FF3B30]">
                      {sbdbError}
                    </div>
                  ) : sbdbBodies.length === 0 ? (
                    <div className="py-12 text-center text-[13px] text-[#6E6E73]">
                      No small bodies found matching &ldquo;{sbdbQuery}&rdquo;.
                    </div>
                  ) : (
                    sbdbBodies.map((body) => (
                      <div
                        key={body.full_name}
                        className="px-6 py-3.5 hover:bg-[#F5F5F7]/70 transition-colors flex flex-col sm:flex-row sm:items-center justify-between gap-3"
                      >
                        <div className="min-w-0">
                          <div className="flex flex-wrap items-center gap-2">
                            <span className="text-[14px] font-semibold text-[#1D1D1F]">
                              {body.full_name}
                            </span>
                            <span className="rounded-full bg-[#F5F5F7] border border-black/[0.06] px-2 py-0.5 text-[10px] font-medium text-[#6E6E73]">
                              {body.orbit_class ?? body.kind}
                            </span>
                          </div>
                          <div className="mt-1 flex flex-wrap items-center gap-x-3 gap-y-0.5 text-[11px] text-[#6E6E73] tabular-nums">
                            {body.diameter_km !== null && (
                              <span>Diameter: {body.diameter_km} km</span>
                            )}
                            {body.density_g_cm3 !== null && (
                              <span>Density: {body.density_g_cm3} g/cm³</span>
                            )}
                            <span>
                              Mass: {body.mass_earth.toExponential(2)} M⊕
                            </span>
                          </div>
                        </div>

                        <div className="flex items-center gap-2 shrink-0">
                          <button
                            type="button"
                            onClick={() => {
                              onSelectSmallBody?.(body, "target");
                              onClose();
                            }}
                            className="rounded-full bg-white hover:bg-[#F5F5F7] border border-black/[0.1] px-3 py-1.5 text-[11px] font-medium text-[#1D1D1F]"
                          >
                            Set Target
                          </button>
                          <button
                            type="button"
                            onClick={() => {
                              onSelectSmallBody?.(body, "projectile");
                              onClose();
                            }}
                            className="rounded-full bg-[#0071E3] hover:bg-[#0077ED] px-3 py-1.5 text-[11px] font-medium text-white"
                          >
                            Set Impactor
                          </button>
                        </div>
                      </div>
                    ))
                  )}
                </div>

                <div className="flex items-center justify-between bg-[#F5F5F7] border-t border-black/[0.06] px-6 py-2.5 text-[11px] text-[#6E6E73]">
                  <span>{sbdbBodies.length} Solar System body result(s)</span>
                  <span>Sub-millimass bodies clamp cleanly to slider minimum</span>
                </div>
              </>
            )}
          </motion.div>
        </div>
      )}
    </AnimatePresence>
  );
}
