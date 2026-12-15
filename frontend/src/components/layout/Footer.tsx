import { ExternalLink, Info } from "lucide-react";
import { useLocation, useNavigate } from "react-router-dom";
import type { AboutSectionTab } from "./AboutModal";

interface FooterProps {
  onOpenAbout: (tab?: AboutSectionTab) => void;
}

export function Footer({ onOpenAbout }: FooterProps) {
  const location = useLocation();
  const navigate = useNavigate();

  const handlePhasePhysicsClick = () => {
    if (location.pathname !== "/") {
      navigate("/#phase-physics");
      setTimeout(() => {
        document.getElementById("phase-physics")?.scrollIntoView({ behavior: "smooth" });
      }, 80);
      return;
    }
    document.getElementById("phase-physics")?.scrollIntoView({ behavior: "smooth" });
  };

  return (
    <footer className="border-t border-black/[0.08] bg-[#F5F5F7] text-[#6E6E73]">
      <div className="mx-auto flex max-w-[1160px] flex-col sm:flex-row items-center justify-between gap-4 px-5 sm:px-8 py-6 text-[12px]">
        <div className="flex flex-wrap items-center justify-center sm:justify-start gap-2.5">
          <span className="inline-flex items-center gap-2 font-semibold tracking-[-0.01em] text-[#1D1D1F]">
            <span
              aria-hidden="true"
              className="inline-block h-2 w-2 rounded-full bg-gradient-to-tr from-[#0071E3] to-[#5AC8FA]"
            />
            Orbital Impact (PCOL)
          </span>
          <span className="text-[#D2D2D7]">|</span>
          <span>
            20,842 SPH Simulations · Leinhardt &amp; Stewart (2012) · NASA/JPL APIs
          </span>
        </div>

        <div className="flex flex-wrap items-center justify-center gap-4">
          <button
            type="button"
            onClick={handlePhasePhysicsClick}
            className="font-medium text-[#6E6E73] hover:text-[#1D1D1F] transition-colors"
          >
            Phase Physics
          </button>

          <button
            type="button"
            onClick={() => onOpenAbout("datasets")}
            className="font-medium text-[#6E6E73] hover:text-[#1D1D1F] transition-colors"
          >
            Data Sources
          </button>

          <a
            href="https://github.com/Sayan-Mukherjee99/PCOL"
            target="_blank"
            rel="noreferrer"
            className="inline-flex items-center gap-1 font-medium text-[#6E6E73] hover:text-[#1D1D1F] transition-colors"
          >
            <span>GitHub</span>
            <ExternalLink className="h-3 w-3" />
          </a>

          <button
            type="button"
            onClick={() => onOpenAbout("overview")}
            className="inline-flex items-center gap-1.5 rounded-full bg-white hover:bg-white/90 border border-black/[0.08] px-3.5 py-1.5 text-[12px] font-semibold text-[#1D1D1F] shadow-sm transition-colors"
          >
            <Info className="h-3.5 w-3.5 text-[#0071E3]" />
            <span>About</span>
          </button>
        </div>
      </div>
    </footer>
  );
}
