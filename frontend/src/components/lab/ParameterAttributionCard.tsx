import { Sparkles } from "lucide-react";
import type { FeatureAttribution } from "../../types/api";

interface ParameterAttributionCardProps {
  attributions: FeatureAttribution[] | undefined;
  regime: string | undefined;
}

export function ParameterAttributionCard({
  attributions,
  regime,
}: ParameterAttributionCardProps) {
  const items = attributions?.slice(0, 5) ?? [];
  const maxAbs = items.reduce(
    (acc, item) => Math.max(acc, Math.abs(item.contribution_pct)),
    1
  );

  return (
    <div className="rounded-2xl bg-white border border-black/[0.06] p-3.5">
      <div className="flex items-center justify-between gap-2 mb-2.5">
        <div className="flex items-center gap-1.5">
          <Sparkles className="h-3.5 w-3.5 text-[#0071E3]" />
          <h3 className="text-[12px] font-semibold tracking-[-0.01em] text-[#1D1D1F]">
            Parameter Attribution
          </h3>
        </div>
        <span className="text-[10px] font-medium text-[#6E6E73]">
          {regime ? `SHAP · ${regime}` : "TreeSHAP"}
        </span>
      </div>

      {items.length === 0 ? (
        <p className="text-[11px] text-[#6E6E73]">
          Run a simulation to inspect per-parameter SHAP impact.
        </p>
      ) : (
        <div className="space-y-2">
          {items.map((item) => {
            const isPositive = item.contribution_pct >= 0;
            const widthPct = Math.min(
              100,
              Math.max(4, (Math.abs(item.contribution_pct) / maxAbs) * 100)
            );
            const sign = isPositive ? "+" : "";
            return (
              <div key={item.feature} className="space-y-1">
                <div className="flex items-center justify-between text-[11px]">
                  <span className="font-medium text-[#1D1D1F] truncate">
                    {item.label}
                  </span>
                  <span
                    className={`tabular-nums font-semibold ${
                      isPositive ? "text-[#0071E3]" : "text-[#6E6E73]"
                    }`}
                  >
                    {sign}
                    {item.contribution_pct.toFixed(1)}%
                  </span>
                </div>
                <div className="h-1.5 w-full rounded-full bg-[#F5F5F7] overflow-hidden">
                  <div
                    className={`h-full rounded-full transition-all duration-300 ${
                      isPositive ? "bg-[#0071E3]" : "bg-[#AEAEB2]"
                    }`}
                    style={{ width: `${widthPct}%` }}
                  />
                </div>
              </div>
            );
          })}
        </div>
      )}
    </div>
  );
}
