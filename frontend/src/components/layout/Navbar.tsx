import { Link, useLocation, useNavigate } from "react-router-dom";

interface NavSectionLink {
  label: string;
  sectionId?: string;
  to?: string;
}

const CENTER_LINKS: NavSectionLink[] = [
  { label: "Overview", sectionId: "overview" },
  { label: "Collision Lab", sectionId: "collision-lab" },
  { label: "Phase Physics", sectionId: "phase-physics" },
  { label: "Dashboard", to: "/dashboard" },
];

export function Navbar() {
  const location = useLocation();
  const navigate = useNavigate();

  const handleSectionClick = (sectionId: string) => {
    if (location.pathname !== "/") {
      navigate(`/#${sectionId}`);
      setTimeout(() => {
        document.getElementById(sectionId)?.scrollIntoView({ behavior: "smooth" });
      }, 60);
      return;
    }

    document.getElementById(sectionId)?.scrollIntoView({ behavior: "smooth" });
  };

  return (
    <header className="sticky top-0 z-50 h-12 w-full bg-white/75 backdrop-blur-xl border-b border-black/[0.08]">
      <div className="mx-auto flex h-full max-w-[1120px] items-center justify-between px-5 sm:px-8">
        <Link
          to="/"
          onClick={() => handleSectionClick("overview")}
          className="flex items-center gap-2 text-[15px] font-semibold tracking-[-0.02em] text-[#1D1D1F] transition-opacity hover:opacity-80"
        >
          <span
            aria-hidden="true"
            className="inline-block h-2.5 w-2.5 rounded-full bg-gradient-to-tr from-[#0071E3] to-[#5AC8FA] ring-1 ring-black/10"
          />
          <span>Orbital Impact</span>
        </Link>

        <nav
          aria-label="Primary navigation"
          className="hidden md:flex items-center gap-7"
        >
          {CENTER_LINKS.map((item) =>
            item.to ? (
              <Link
                key={item.label}
                to={item.to}
                className={`text-[12px] font-normal tracking-[-0.01em] transition-colors ${
                  location.pathname === item.to
                    ? "text-[#1D1D1F] font-medium"
                    : "text-[#6E6E73] hover:text-[#1D1D1F]"
                }`}
              >
                {item.label}
              </Link>
            ) : (
              <button
                key={item.label}
                type="button"
                onClick={() => item.sectionId && handleSectionClick(item.sectionId)}
                className="text-[12px] font-normal tracking-[-0.01em] text-[#6E6E73] transition-colors hover:text-[#1D1D1F]"
              >
                {item.label}
              </button>
            )
          )}
        </nav>

        <Link
          to="/dashboard"
          className="apple-pill-primary h-7 px-3.5 text-[12px] font-medium tracking-[-0.01em]"
        >
          Open Dashboard
        </Link>
      </div>
    </header>
  );
}
