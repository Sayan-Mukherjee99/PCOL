import { useEffect, useRef, useState } from "react";
import { Loader2, Search, Sparkles, X } from "lucide-react";
import { fetchExoplanets } from "../../lib/api";
import type { ExoplanetRecord } from "../../types/api";

interface ExoplanetImportModalProps {
  isOpen: boolean;
  onClose: () => void;
  onSelect: (planet: ExoplanetRecord) => void;
}

const QUICK_SUGGESTIONS = [
  "Kepler-10b",
  "GJ 367b",
  "TRAPPIST-1",
  "55 Cnc e",
] as const;

export function ExoplanetImportModal({
  isOpen,
  onClose,
  onSelect,
}: ExoplanetImportModalProps) {
  const [query, setQuery] = useState("");
  const [results, setResults] = useState<ExoplanetRecord[]>([]);
  const [source, setSource] = useState<string>("nasa_tap");
  const [isLoading, setIsLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const inputRef = useRef<HTMLInputElement>(null);

  useEffect(() => {
    if (!isOpen) return;
    const handleKeyDown = (event: KeyboardEvent) => {
      if (event.key === "Escape") {
        onClose();
      }
    };
    window.addEventListener("keydown", handleKeyDown);
    const focusTimer = window.setTimeout(() => inputRef.current?.focus(), 40);
    return () => {
      window.removeEventListener("keydown", handleKeyDown);
      window.clearTimeout(focusTimer);
    };
  }, [isOpen, onClose]);

  useEffect(() => {
    if (!isOpen) return;

    const controller = new AbortController();
    const timer = window.setTimeout(() => {
      setIsLoading(true);
      setError(null);
      fetchExoplanets(query, 25, controller.signal)
        .then((res) => {
          setResults(res.exoplanets);
          setSource(res.source);
        })
        .catch((err) => {
          if ((err as Error).name !== "AbortError") {
            setError(
              err instanceof Error
                ? err.message
                : "Failed to load NASA Exoplanet Archive catalog."
            );
          }
        })
        .finally(() => {
          if (!controller.signal.aborted) {
            setIsLoading(false);
          }
        });
    }, query ? 260 : 0);

    return () => {
      window.clearTimeout(timer);
      controller.abort();
    };
  }, [isOpen, query]);

  if (!isOpen) return null;

  return (
    <div
      role="dialog"
      aria-modal="true"
      aria-labelledby="exoplanet-modal-title"
      className="fixed inset-0 z-50 flex items-center justify-center p-4 bg-black/30 backdrop-blur-sm"
      onClick={(e) => {
        if (e.target === e.currentTarget) onClose();
      }}
    >
      <div className="w-full max-w-xl overflow-hidden rounded-3xl bg-white border border-black/[0.08] shadow-2xl">
        {/* Modal Header */}
        <div className="flex items-start justify-between gap-3 border-b border-black/[0.06] px-6 py-4">
          <div>
            <div className="flex items-center gap-2">
              <Sparkles className="h-4 w-4 text-[#0071E3]" />
              <h2
                id="exoplanet-modal-title"
                className="text-[17px] font-semibold tracking-[-0.02em] text-[#1D1D1F]"
              >
                Import NASA Exoplanet
              </h2>
            </div>
            <p className="mt-0.5 text-[12px] text-[#6E6E73]">
              Confirmed rocky &amp; low-mass worlds (pl_bmasse ≤ 20 M⊕) from{" "}
              {source === "fallback_catalog"
                ? "Offline Reference Catalog"
                : "NASA Exoplanet Archive"}
            </p>
          </div>

          <button
            type="button"
            onClick={onClose}
            aria-label="Close modal"
            className="rounded-full p-1.5 text-[#6E6E73] hover:bg-[#F5F5F7] hover:text-[#1D1D1F] transition-colors"
          >
            <X className="h-4 w-4" />
          </button>
        </div>

        {/* Search Input & Quick Chips */}
        <div className="space-y-2.5 border-b border-black/[0.06] bg-[#F5F5F7]/70 px-6 py-3.5">
          <div className="relative">
            <Search className="pointer-events-none absolute left-3.5 top-1/2 -translate-y-1/2 h-4 w-4 text-[#6E6E73]" />
            <input
              ref={inputRef}
              type="text"
              value={query}
              onChange={(e) => setQuery(e.target.value)}
              placeholder="Search planet or host star (e.g., Kepler-10b, GJ 367b)..."
              className="w-full rounded-xl bg-white border border-black/[0.08] pl-9 pr-9 py-2 text-[13px] text-[#1D1D1F] placeholder:text-[#6E6E73] focus:outline-none focus:ring-2 focus:ring-[#0071E3]/30"
            />
            {query && (
              <button
                type="button"
                onClick={() => setQuery("")}
                aria-label="Clear search"
                className="absolute right-2.5 top-1/2 -translate-y-1/2 rounded-full p-1 text-[#6E6E73] hover:text-[#1D1D1F]"
              >
                <X className="h-3.5 w-3.5" />
              </button>
            )}
          </div>

          <div className="flex flex-wrap items-center gap-1.5">
            <span className="text-[11px] text-[#6E6E73]">Quick search:</span>
            {QUICK_SUGGESTIONS.map((label) => (
              <button
                key={label}
                type="button"
                onClick={() => setQuery(label)}
                className="rounded-full bg-white border border-black/[0.08] px-2.5 py-0.5 text-[11px] font-medium text-[#1D1D1F] hover:border-[#0071E3]/40 hover:text-[#0071E3] transition-colors"
              >
                {label}
              </button>
            ))}
          </div>
        </div>

        {/* Results List */}
        <div className="max-h-[340px] overflow-y-auto divide-y divide-black/[0.05]">
          {isLoading ? (
            <div className="flex items-center justify-center gap-2 py-12 text-[13px] text-[#6E6E73]">
              <Loader2 className="h-4 w-4 animate-spin text-[#0071E3]" />
              <span>Querying NASA Exoplanet Archive...</span>
            </div>
          ) : error ? (
            <div className="px-6 py-10 text-center text-[13px] text-[#C41E16]">
              {error}
            </div>
          ) : results.length === 0 ? (
            <div className="px-6 py-10 text-center text-[13px] text-[#6E6E73]">
              No confirmed exoplanets matched &ldquo;{query}&rdquo;.
            </div>
          ) : (
            results.map((planet) => {
              const isClamped =
                planet.pl_bmasse > 10.0 || planet.pl_bmasse < 0.1;
              const clampedMass = Math.min(10.0, Math.max(0.1, planet.pl_bmasse));

              return (
                <button
                  key={`${planet.pl_name}-${planet.hostname}`}
                  type="button"
                  onClick={() => {
                    onSelect(planet);
                    onClose();
                  }}
                  className="w-full text-left px-6 py-3.5 hover:bg-[#F5F5F7] transition-colors flex items-center justify-between gap-4"
                >
                  <div className="min-w-0">
                    <div className="flex flex-wrap items-center gap-2">
                      <span className="text-[14px] font-semibold text-[#1D1D1F]">
                        {planet.pl_name}
                      </span>
                      <span className="rounded-full bg-[#F5F5F7] border border-black/[0.06] px-2 py-0.5 text-[10px] font-medium text-[#6E6E73]">
                        Host: {planet.hostname}
                      </span>
                      {planet.st_spectype && (
                        <span className="text-[11px] text-[#6E6E73]">
                          {planet.st_spectype}
                        </span>
                      )}
                    </div>

                    <p className="mt-1 text-[11px] tabular-nums text-[#6E6E73]">
                      {planet.pl_rade !== null &&
                        `R = ${planet.pl_rade.toFixed(2)} R⊕ · `}
                      {planet.pl_orbper !== null &&
                        `P = ${planet.pl_orbper.toFixed(2)} d · `}
                      {planet.st_teff !== null &&
                        `T_eff = ${Math.round(planet.st_teff)} K · `}
                      {planet.sy_dist !== null &&
                        `d = ${planet.sy_dist.toFixed(1)} pc`}
                      {planet.disc_year !== null && ` · ${planet.disc_year}`}
                    </p>
                  </div>

                  <div className="shrink-0 text-right">
                    <span className="inline-block tabular-nums rounded-full bg-[#0071E3]/10 text-[#0071E3] px-2.5 py-1 text-[12px] font-semibold">
                      {planet.pl_bmasse.toFixed(2)} M⊕
                    </span>
                    {isClamped && (
                      <p className="mt-0.5 text-[10px] tabular-nums text-[#6E6E73]">
                        Target: {clampedMass.toFixed(2)} M⊕
                      </p>
                    )}
                  </div>
                </button>
              );
            })
          )}
        </div>
      </div>
    </div>
  );
}
