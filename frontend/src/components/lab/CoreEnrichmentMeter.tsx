import { motion } from "framer-motion";

interface CoreEnrichmentMeterProps {
  ironFraction: number | null;
  initialCoreFraction?: number;
  ciLow?: number | null;
  ciHigh?: number | null;
  isSuperMercury: boolean;
  compact?: boolean;
}

export function CoreEnrichmentMeter({
  ironFraction,
  initialCoreFraction = 0.3,
  ciLow = null,
  ciHigh = null,
  isSuperMercury,
  compact = false,
}: CoreEnrichmentMeterProps) {
  const pct =
    ironFraction !== null ? Math.min(100, Math.max(0, ironFraction * 100)) : 0;
  const lowPct =
    ciLow !== null ? Math.min(100, Math.max(0, ciLow * 100)) : null;
  const highPct =
    ciHigh !== null ? Math.min(100, Math.max(0, ciHigh * 100)) : null;
  const deltaPct =
    ironFraction !== null ? (ironFraction - initialCoreFraction) * 100 : null;
  const deltaLabel =
    deltaPct !== null
      ? `${deltaPct >= 0 ? "+" : ""}${deltaPct.toFixed(1)}% Δ`
      : "";

  return (
    <div className={compact ? "space-y-2" : "space-y-2"}>
      <div className="flex flex-wrap items-center justify-between gap-2 text-[12px]">
        <div className="flex items-center gap-2">
          <span className="font-medium text-[#1D1D1F]">Core Enrichment</span>
          {ironFraction !== null && (
            <span
              className={`inline-flex items-center gap-1 rounded-full border px-2 py-0.5 text-[10px] font-semibold ${
                isSuperMercury
                  ? "border-[#FF9F0A]/35 bg-[#FF9F0A]/14 text-[#A85A00]"
                  : "border-black/[0.06] bg-white text-[#6E6E73]"
              }`}
            >
              {isSuperMercury && (
                <span className="h-1.5 w-1.5 rounded-full bg-[#FF9500]" />
              )}
              <span>
                {isSuperMercury ? "Super-Mercury Candidate" : "Standard Core"}
              </span>
            </span>
          )}
        </div>

        <span className="tabular-nums font-semibold text-[#1D1D1F]">
          {ironFraction !== null ? `${pct.toFixed(1)}% Fe` : "—"}{" "}
          {deltaLabel && (
            <span className="font-normal text-[#6E6E73]">({deltaLabel})</span>
          )}
        </span>
      </div>

      <div className="relative h-2 w-full overflow-hidden rounded-full bg-[#E5E5EA]">
        {/* 80% Quantile Confidence Band */}
        {lowPct !== null && highPct !== null && highPct > lowPct && (
          <div
            title={`80% CI: ${lowPct.toFixed(1)}% – ${highPct.toFixed(1)}%`}
            style={{ left: `${lowPct}%`, width: `${highPct - lowPct}%` }}
            className="absolute inset-y-0 rounded-full bg-[#30B0C7]/30"
          />
        )}
        <motion.div
          initial={{ width: 0 }}
          animate={{ width: `${pct}%` }}
          transition={{ duration: 0.45, ease: [0.22, 1, 0.36, 1] }}
          className={`relative z-10 h-full rounded-full ${
            isSuperMercury
              ? "bg-gradient-to-r from-[#FF9F0A] to-[#FF6B2B]"
              : "bg-[#30B0C7]"
          }`}
        />
        <span
          aria-hidden="true"
          title="Super-Mercury threshold (55% Z_lr)"
          style={{ left: "55%" }}
          className="absolute top-0 bottom-0 z-20 w-px bg-black/25"
        />
      </div>

      <div className="flex flex-wrap justify-between gap-2 text-[10px] tabular-nums text-[#6E6E73]">
        <span>0% Fe</span>
        {lowPct !== null && highPct !== null ? (
          <span>
            80% CI: {lowPct.toFixed(1)}%–{highPct.toFixed(1)}%
          </span>
        ) : (
          <span>55% Super-Mercury</span>
        )}
        <span>100% Core</span>
      </div>
    </div>
  );
}
