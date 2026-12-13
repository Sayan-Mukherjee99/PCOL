import { useEffect, useMemo, useState } from "react";
import { AnimatePresence, motion } from "framer-motion";
import { Globe, Loader2, Search, Sparkles, Star, X } from "lucide-react";
import { fetchExoplanets } from "../lib/api";
import type { ExoplanetRecord } from "../types/api";

interface ExoplanetModalProps {
  open: boolean;
  onClose: () => void;
  onSelectPlanet: (planet: ExoplanetRecord) => void;
}

const FEATURED_QUERIES = ["Kepler-10", "GJ 367", "TRAPPIST-1", "LHS 1140"];

export function ExoplanetModal({
  open,
  onClose,
  onSelectPlanet,
}: ExoplanetModalProps) {
  const [planets, setPlanets] = useState<ExoplanetRecord[]>([]);
  const [source, setSource] = useState<string>("NASA Exoplanet Archive");
  const [query, setQuery] = useState<string>("");
  const [onlySuperMercury, setOnlySuperMercury] = useState<boolean>(false);
  const [loading, setLoading] = useState<boolean>(false);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    if (!open) return;
    const controller = new AbortController();
    setLoading(true);
    setError(null);

    fetchExoplanets(undefined, controller.signal)
      .then((res) => {
        setPlanets(res.exoplanets);
        setSource(res.source);
      })
      .catch((err) => {
        if ((err as Error).name !== "AbortError") {
          setError(
            err instanceof Error
              ? err.message
              : "Unable to load NASA Exoplanet Archive catalog."
          );
        }
      })
      .finally(() => {
        if (!controller.signal.aborted) setLoading(false);
      });

    return () => controller.abort();
  }, [open]);

  useEffect(() => {
    if (!open) return;
    const handleKey = (e: KeyboardEvent) => {
      if (e.key === "Escape") onClose();
    };
    window.addEventListener("keydown", handleKey);
    return () => window.removeEventListener("keydown", handleKey);
  }, [open, onClose]);

  const filtered = useMemo(() => {
    const q = query.trim().toLowerCase();
    return planets.filter((planet) => {
      if (onlySuperMercury && !planet.is_super_mercury_candidate) return false;
      if (!q) return true;
      return (
        planet.pl_name.toLowerCase().includes(q) ||
        planet.hostname.toLowerCase().includes(q) ||
        (planet.discoverymethod?.toLowerCase().includes(q) ?? false)
      );
    });
  }, [planets, query, onlySuperMercury]);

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
            <div className="flex items-start justify-between gap-4 border-b border-black/[0.06] bg-[#F5F5F7] px-6 py-4">
              <div>
                <div className="flex items-center gap-2">
                  <Globe className="h-4 w-4 text-[#0071E3]" />
                  <h2
                    id="nasa-exoplanet-modal-title"
                    className="text-[17px] font-semibold tracking-[-0.02em] text-[#1D1D1F]"
                  >
                    Import NASA Exoplanet Target
                  </h2>
                </div>
                <p className="mt-0.5 text-[12px] text-[#6E6E73]">
                  Confirmed planets ≤ 20 M⊕ from {source}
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

            <div className="px-6 pt-4 pb-3 space-y-3 border-b border-black/[0.06]">
              <div className="flex flex-col sm:flex-row gap-2.5">
                <div className="relative flex-1">
                  <Search className="pointer-events-none absolute left-3.5 top-1/2 -translate-y-1/2 h-4 w-4 text-[#6E6E73]" />
                  <input
                    type="text"
                    value={query}
                    onChange={(e) => setQuery(e.target.value)}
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
                {FEATURED_QUERIES.map((tag) => (
                  <button
                    key={tag}
                    type="button"
                    onClick={() => setQuery(tag)}
                    className="rounded-full bg-[#F5F5F7] hover:bg-[#E8E8ED] px-2.5 py-0.5 font-medium text-[#1D1D1F]"
                  >
                    {tag}
                  </button>
                ))}
                {query && (
                  <button
                    type="button"
                    onClick={() => setQuery("")}
                    className="ml-auto text-[#0071E3] hover:underline font-medium"
                  >
                    Clear filter
                  </button>
                )}
              </div>
            </div>

            <div className="max-h-[360px] overflow-y-auto divide-y divide-black/[0.05]">
              {loading ? (
                <div className="flex flex-col items-center justify-center py-14 text-[#6E6E73] gap-2">
                  <Loader2 className="h-5 w-5 animate-spin text-[#0071E3]" />
                  <p className="text-[13px]">Querying NASA Exoplanet Archive TAP service...</p>
                </div>
              ) : error ? (
                <div className="p-6 text-center text-[13px] text-[#FF3B30]">{error}</div>
              ) : filtered.length === 0 ? (
                <div className="py-12 text-center text-[13px] text-[#6E6E73]">
                  No confirmed exoplanets match &ldquo;{query}&rdquo;.
                </div>
              ) : (
                filtered.slice(0, 100).map((planet) => (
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
                          Host: <strong className="font-medium text-[#1D1D1F]">{planet.hostname}</strong>
                        </span>
                        {planet.pl_rade !== null && <span>Radius: {planet.pl_rade.toFixed(2)} R⊕</span>}
                        {planet.pl_orbper !== null && <span>Period: {planet.pl_orbper.toFixed(2)} d</span>}
                        {planet.sy_dist !== null && <span>Dist: {planet.sy_dist.toFixed(1)} pc</span>}
                        {planet.discoverymethod && <span>{planet.discoverymethod}</span>}
                      </div>
                    </div>

                    <div className="shrink-0 text-right">
                      <p className="tabular-nums text-[15px] font-semibold text-[#1D1D1F]">
                        {planet.pl_bmasse.toFixed(2)}{" "}
                        <span className="text-[11px] font-normal text-[#6E6E73]">M⊕</span>
                      </p>
                      <span className="text-[11px] font-medium text-[#0071E3]">Import Target →</span>
                    </div>
                  </button>
                ))
              )}
            </div>

            <div className="flex items-center justify-between bg-[#F5F5F7] border-t border-black/[0.06] px-6 py-2.5 text-[11px] text-[#6E6E73]">
              <span>Showing {Math.min(filtered.length, 100)} of {filtered.length} confirmed planets</span>
              <span>Target slider range: 0.10 – 10.00 M⊕</span>
            </div>
          </motion.div>
        </div>
      )}
    </AnimatePresence>
  );
}
