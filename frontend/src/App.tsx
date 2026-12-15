import { lazy, Suspense } from "react";
import { BrowserRouter, Route, Routes } from "react-router-dom";
import { Navbar } from "./components/layout/Navbar";
import { LandingPage } from "./pages/LandingPage";

const DashboardPage = lazy(() =>
  import("./pages/DashboardPage").then((m) => ({ default: m.DashboardPage }))
);

export default function App() {
  return (
    <BrowserRouter>
      <div className="min-h-screen bg-white text-[#1D1D1F]">
        <Navbar />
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
    </BrowserRouter>
  );
}
