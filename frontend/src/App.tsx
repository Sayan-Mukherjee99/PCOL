import { lazy, Suspense, useState } from "react";
import { BrowserRouter, Route, Routes } from "react-router-dom";
import { AboutModal, type AboutSectionTab } from "./components/layout/AboutModal";
import { Footer } from "./components/layout/Footer";
import { Navbar } from "./components/layout/Navbar";
import { LandingPage } from "./pages/LandingPage";

const DashboardPage = lazy(() =>
  import("./pages/DashboardPage").then((m) => ({ default: m.DashboardPage }))
);

export default function App() {
  const [aboutOpen, setAboutOpen] = useState(false);
  const [aboutTab, setAboutTab] = useState<AboutSectionTab>("overview");

  const openAbout = (tab: AboutSectionTab = "overview") => {
    setAboutTab(tab);
    setAboutOpen(true);
  };

  return (
    <BrowserRouter>
      <div className="flex min-h-screen flex-col bg-white text-[#1D1D1F]">
        <Navbar />
        <div className="flex-1">
          <Suspense
            fallback={
              <div className="flex min-h-[60vh] items-center justify-center text-[14px] text-[#6E6E73]">
                Loading workspace...
              </div>
            }
          >
            <Routes>
              <Route path="/" element={<LandingPage />} />
              <Route path="/dashboard" element={<DashboardPage />} />
            </Routes>
          </Suspense>
        </div>
        <Footer onOpenAbout={openAbout} />
        <AboutModal
          open={aboutOpen}
          initialTab={aboutTab}
          onClose={() => setAboutOpen(false)}
        />
      </div>
    </BrowserRouter>
  );
}
