# Product Requirements Document (PRD): Orbital Impact

**Product Name:** Orbital Impact — Prediction of Planetary Collisions (`PCOL`)  
**Document Status:** Living Specification (Aligned with `main` @ `afab340`)  
**Repository:** `https://github.com/Sayan-Mukherjee99/PCOL.git`  

---

## 1. Executive Summary & Vision

**Orbital Impact** is a full-stack astrophysical machine-learning web application that predicts the outcomes of giant planetary collisions in milliseconds—replacing hours or days of Smoothed-Particle Hydrodynamics (SPH) supercomputer integration with an interactive surrogate modeling workbench.

By combining multi-output **XGBoost** surrogate models (trained on **20,842** 3D SPH simulations from Jingyao Dou et al.), **TreeSHAP** parameter explainability, live **NASA Exoplanet Archive** target importing, and a real-time **Three.js / React Three Fiber** 3D orbital simulator framed inside an **Apple.com Light Mode** interface, Orbital Impact empowers researchers, educators, and space enthusiasts to explore planetary formation, mantle stripping, and Super-Mercury creation interactively.

---

## 2. Problem Statement

1. **Compute Bottleneck of SPH Simulations:** High-resolution 3D hydrodynamical giant-impact simulations require supercomputer clusters and hours-to-days of wall-clock time per parameter tuple, preventing real-time exploration or classroom demonstrations.
2. **Opaque Scaling Laws:** Published Leinhardt–Stewart and SPH scaling fits are scattered across academic papers as dimensionless equations ($\gamma$, $b$, $v / v_{\text{esc}}$) rather than intuitive physical inputs ($M_{\oplus}$, km/s, degrees) with immediate visual feedback.
3. **Lack of Compositional & Spin-Orbit Interactivity:** Existing toy calculators ignore 3D orbital inclination, planetary obliquities, pre-impact spin rate, iron-core enrichment, and multi-stage collision chains.

---

## 3. Target Users & Personas

| Persona | Primary Goal | Key Workflows |
|---|---|---|
| **Planetary Scientist / Astrophysicist** | Rapidly screen impact parameter spaces, inspect TreeSHAP attributions, test Super-Mercury formation hypotheses, and chain sequential impacts. | `/dashboard` Mission Control, NASA Exoplanet Import, Chain Remnant $\rightarrow$ Next Target, Cutaway Core View, CSV Export. |
| **Astrophysics Educator & Student** | Demonstrate collision regimes (Perfect Merger, Partial Accretion, Hit-and-Run, Catastrophic Disruption) and phase-space boundaries visually. | `/` Landing Showcase, Segmented Canonical Presets, Live SVG Phase-Space Plot, URL Share Links. |
| **Curious Web Explorer** | Experiment with Earth–Theia or Super-Earth collisions in an approachable 3D interactive sandbox. | `/` Hero Orb Showcase & Embedded Collision Lab. |

---

## 4. Product Scope & Functional Requirements

### 4.1 Landing & Storytelling Experience (`/` — `LandingPage.tsx`)
- **FR-1.1 Editorial Hero & 3D Orb:** Present a minimalist Apple-inspired editorial hero paired with an interactive studio-lit 3D planetary orb (`HeroOrbShowcase.tsx`) and direct CTAs to scroll to the embedded lab (`#collision-lab`) or open `/dashboard`.
- **FR-1.2 Embedded Interactive Collision Lab (`CollisionLab.tsx`):**
  - Segmented pill selector for 4 canonical astrophysical presets (`Theia Impact`, `Mercury Strip`, `Super-Earth`, `Gentle Merger`) with smooth `requestAnimationFrame` cubic-ease slider interpolation (`420 ms`).
  - Core parameter sliders (`Target Mass`, `Projectile Mass`, `Impact Velocity`, `Impact Angle`) plus an expandable **Advanced Angles & Composition** drawer (`AdvancedAnglesSection.tsx`).
  - Sticky `#0B0D14` 3D orbital viewport (`CollisionViewport3D.tsx`) paired with a compact **Start Simulation** / **Reset** control bar that stays above the fold when the advanced drawer expands.
  - Three bottom Bento telemetry cards:
    1. **Predicted Regime** with animated probability bars for all 4 regimes.
    2. **Remnant Mass Breakdown** (`Largest Remnant`, `Second Remnant`, `Ejected Debris`, and `CoreEnrichmentMeter` with 55% Super-Mercury threshold marker).
    3. **Physics Diagnostics** (`v_esc`, `v / v_esc`, `b = sin θ`, `L_net / L_crit`, and live `/health` accuracy badge).
- **FR-1.3 Under-the-Hood Phase Physics (`#phase-physics`):** Full-bleed `#F5F5F7` band featuring a live responsive SVG Collision Regime Phase Plot (`PhaseSpacePlot.tsx`) mapping `(impact_angle_deg, v / v_esc)` against Leinhardt–Stewart regime regions in real time at 60 fps, followed by a 3-column scientific summary Bento grid.

### 4.2 Mission Control Dashboard (`/dashboard` — `DashboardPage.tsx`)
- **FR-2.1 Fixed Inspector Sidebar (`280px`):**
  - Preset dropdown + 2×2 quick-select grid + **Import NASA Exoplanet** button.
  - All 4 core sliders + expandable **Advanced Angles & Composition** sliders.
  - **Run Simulation** CTA, **Copy Share Link** button, active chain badge (`Chain #N` or `XGBoost`), and live API connection/accuracy footer.
- **FR-2.2 Top KPI Strip (4 Cards):**
  1. `Predicted Outcome` (regime + top probability + `Extrapolated Bounds` warning pill when $\gamma > 1.0$ or $v / v_{\text{esc}} > 25.0$).
  2. `Largest Remnant Mass` (value in $M_{\oplus}$, `% M_tot`, and conditional **Chain Remnant $\rightarrow$ Next Target** action).
  3. `Ejected Debris %` (percentage + mass in $M_{\oplus}$).
  4. `Energy Ratio v / v_esc` (dimensionless ratio + $v_{\text{esc}}$ in km/s).
- **FR-2.3 Split Workspace (60/40):**
  - **Left (60%):** 3D Orbital Collision Viewport (`CollisionViewport3D.tsx`).
  - **Right (40%):** Compact `PhaseSpacePlot`, `CoreEnrichmentMeter` + `L_net / L_crit` readout, and `ParameterAttributionCard` displaying top 5 TreeSHAP feature contributions.
- **FR-2.4 Session Run History & CSV Export:**
  - Automatically logs every triggered simulation run (`Time`, `Scenario` with chain badge, `Inputs`, `Regime` pill, `Remnant M_lr`, `Debris %`, and one-click `Reload` to re-run).
  - **Export CSV** downloads all session runs with 22 columns covering inputs, 3D angles, composition, predicted remnants, core fraction, angular momentum ratio, Super-Mercury flag, and dimensionless diagnostics.

### 4.3 Real-Time 3D WebGL Viewport (`CollisionViewport3D.tsx`)
- **FR-3.1 Physical Geometry & Textures:** Cube-root radius scaling ($R \propto M^{1/3}$), procedural basaltic/magma-vein canvas textures, starfield, and orbit/zoom camera controls (`OrbitControls`).
- **FR-3.2 3D Spin-Orbit Visualization:** Tilts incoming trajectory plane by `orbital_inclination_deg`, tilts planetary spin axes by `target_obliquity_deg` and `projectile_obliquity_deg`, and offsets vertical contact position by $b = \sin\theta$.
- **FR-3.3 Regime-Driven Contact Animations:** Distinct post-impact animations across `idle` ("Orbital Ready"), `approaching` ("Impact Approach"), and `post_impact` ("Post-Impact") states with shockwave ring, partial-accretion torus disk, and a 160-instance 3D debris cloud (`DEBRIS_COUNT = 160`), plus a **Replay** button.
- **FR-3.4 Cutaway View Toggle:** Interactive **Cutaway View** HUD button switching planetary meshes to cross-section mode revealing inner iron core vs. silicate mantle proportions (`target_core_fraction`, `projectile_core_fraction`, and post-impact core enrichment), accompanied by an Iron Core / Silicate Mantle legend pill.

### 4.4 Multi-Collision Chaining (`useCollisionSimulation.ts`)
- **FR-4.1 Remnant-to-Target Promotion:** After a non-catastrophic simulation (`simPhase === "post_impact"`, `regime !== "Catastrophic Disruption"`, `largest_remnant_mass >= 0.05 M_earth`), users can click **Chain Remnant $\rightarrow$ Next Target** to feed `largest_remnant_mass` (clamped to `[0.1, 10.0]`) and `post_impact_core_fraction` (clamped to `[0.05, 0.95]`) into the next impact stage, incrementing `Chain #N` and logging subsequent runs in history.

### 4.5 NASA Exoplanet Archive Integration (`backend/exoplanets.py`, `ExoplanetModal.tsx`)
- **FR-5.1 Live TAP Query & Caching:** `GET /exoplanets` queries the NASA Exoplanet Archive (`pscomppars` table via TAP sync ADQL) for up to 1,000 confirmed planets with $0 < M \le 20\,M_{\oplus}$, caching results in memory for 1 hour (`EXOPLANET_CACHE_TTL_SEC = 3600`) with a curated 6-planet offline fallback (`FALLBACK_EXOPLANETS`).
- **FR-5.2 Search, Filter & Import:** Modal supports instant search by planet name, host star, or discovery method, quick-lookup pills (`Kepler-10`, `GJ 367`, `TRAPPIST-1`, `LHS 1140`), and a **High-Density Candidates** toggle (`density_ratio >= 1.35` and `mass <= 5.0 M_earth`). Selecting a planet sets `target_mass` (clamped to `[0.10, 10.00] M_earth`) and presets `target_core_fraction = 0.55` for Super-Mercury candidates.

### 4.6 URL State Synchronization & Sharing (`presets.ts`, `CopyShareLinkButton.tsx`)
- **FR-6.1 Deep-Linkable Parameters:** All 10 simulation parameters synchronize to URL query parameters (`m1`, `m2`, `v`, `angle`, `inc`, `tobl`, `pobl`, `spin`, `z1`, `z2`) via `window.history.replaceState` with bounded validation on load, enabling one-click **Copy Share Link** reproduction of exact collision configurations.

---

## 5. Physics, Data & Machine Learning Specification

### 5.1 Input Parameter Space & Bounds

| Parameter | API Field | URL Key | UI Bounds | API Bounds | Default |
|---|---|---|---|---|---|
| Target Mass | `target_mass` | `m1` | `0.10 – 10.0 M⊕` | `> 0.0, ≤ 50.0` | `0.90` |
| Projectile Mass | `projectile_mass` | `m2` | `0.01 – 5.0 M⊕` | `> 0.0, ≤ 50.0` | `0.13` |
| Impact Velocity | `impact_velocity_kms` | `v` | `5.0 – 60.0 km/s` | `> 0.0, ≤ 200.0` | `11.5` |
| Impact Angle | `impact_angle_deg` | `angle` | `0 – 90 deg` | `0.0 – 90.0` | `45` |
| Orbital Inclination | `orbital_inclination_deg` | `inc` | `-90 – +90 deg` | `-90.0 – 90.0` | `0` |
| Target Spin Tilt | `target_obliquity_deg` | `tobl` | `0 – 180 deg` | `0.0 – 180.0` | `0` |
| Projectile Spin Tilt | `projectile_obliquity_deg` | `pobl` | `0 – 180 deg` | `0.0 – 180.0` | `0` |
| Target Spin Rate | `target_spin_crit` | `spin` | `-1.00 – +1.00 ω/ω_c` | `-1.0 – 1.0` | `0.00` |
| Target Iron Core | `target_core_fraction` | `z1` | `0.05 – 0.95` | `0.05 – 0.95` | `0.30` |
| Projectile Iron Core | `projectile_core_fraction` | `z2` | `0.05 – 0.95` | `0.05 – 0.95` | `0.30` |

### 5.2 Physics Feature Engineering (`backend/main.py`)
- **Mutual Escape Velocity:**
  $$v_{\text{esc}} = 11.186 \sqrt{\frac{M_{\text{tar}} + M_{\text{imp}}}{M_{\text{tar}}^{1/3} + M_{\text{imp}}^{1/3}}}$$
- **Derived Dimensionless Features (8-Feature Vector):**
  1. `M_tar`: Target mass ($M_{\oplus}$)
  2. `gamma`: $M_{\text{imp}} / M_{\text{tar}}$
  3. `b`: $\sin(\theta_{\text{impact}})$
  4. `v_mutual`: $v_{\text{imp}} / v_{\text{esc}}$
  5. `target_core_fraction` ($Z_{\text{tar}}$)
  6. `projectile_core_fraction` ($Z_{\text{imp}}$)
  7. `effective_spin`: $\text{clip}(\Omega_{\text{tar}} \cdot \text{alignment}, -1, 1)$
  8. `spin_orbit_alignment`: $\text{clip}(\cos(\text{obl}_{\text{tar}} - i) \cdot (0.85 + 0.15\cos(\text{obl}_{\text{imp}} - i)), -1, 1)$
- **Post-Impact Diagnostics:**
  - `post_impact_core_fraction`: Blends predicted core fraction with mass-weighted impactor core shift, flagging `super_mercury_candidate = True` when `post_impact_core_fraction > 0.55`.
  - `net_angular_momentum_ratio`: Combines orbital angular momentum term $\frac{\gamma}{(1+\gamma)^2} b \, v_{\text{mutual}} \cos(i)$ and spin term $0.35 \, \Omega_{\text{tar}} \cos(\text{obl}_{\text{tar}} - i)$.

### 5.3 Offline Training Pipeline & Validation Benchmarks (`backend/train.py`, `backend/models/metrics.json`)
- **Dataset Sources:** Merged `datasetL.csv`, `datasetC.csv`, and `datasetS.csv` from `JingyaoDOU/PlanetCollisionDataset` (`20,842` total rows; `16,673` train / `4,169` stratified 80/20 validation rows).
- **Regime Classification (`XGBClassifier`, `n_estimators=300`, `max_depth=6`, `lr=0.06`):**
  - **Perfect Merger:** `targ_ratio_lr > 1.0 + 0.5 * gamma` and `imp_ratio_slr < 0.1`
  - **Hit-and-Run:** `imp_ratio_slr >= 0.5` and `targ_ratio_lr >= 0.8`
  - **Catastrophic Disruption:** `targ_ratio_lr < 0.5`
  - **Partial Accretion:** All remaining cases
  - **Validation Accuracy:** **`96.74%`** (`0.967378`)
- **Continuous Remnant & Composition Regression (`XGBRegressor`, `multi_strategy="one_output_per_tree"`, `n_estimators=350`, `max_depth=6`, `lr=0.05`):**
  - `largest_remnant_mass`: $R^2 = \mathbf{0.9800}$
  - `second_remnant_mass`: $R^2 = \mathbf{0.8347}$
  - `debris_mass_fraction`: $R^2 = \mathbf{0.9940}$
  - `post_impact_core_fraction`: $R^2 = \mathbf{0.7757}$
  - **Overall Mean $R^2$:** **`0.8961`**
- **Explainability:** `shap.TreeExplainer(classifier)` saved as `explainer.joblib` and served per prediction as `feature_attributions`.

---

## 6. System Architecture & API Contract

### 6.1 Backend Endpoints (`backend/main.py` — FastAPI + Uvicorn)
| Method & Path | Purpose | Key Request / Response Fields |
|---|---|---|
| `GET /health` | Service readiness & model metrics | Returns `status`, `dataset_source`, `row_count` (`20842`), and `validation_metrics` (`validation_accuracy`, `r2_scores`, `regime_classes`, `dataset_files`, `trained_at_utc`). Returns `503` if artifacts are not loaded. |
| `GET /presets` | Curated astrophysical scenarios | Returns 4 `PresetScenario` items (`theia-impact`, `mercury-mantle-stripping`, `super-earth-disruption`, `gentle-accretion`). |
| `GET /exoplanets` | Confirmed exoplanets catalog | Query params: `search` (optional), `limit` (default `250`, clamped `1–1000`). Returns `source`, `cached`, `count`, `exoplanets[]`. |
| `POST /predict` | Surrogate inference + SHAP | Accepts `PredictRequest`; returns `regime`, `regime_probabilities`, `largest_remnant_mass`, `second_remnant_mass`, `debris_mass_fraction`, `post_impact_core_fraction`, `largest_remnant_iron_fraction`, `super_mercury_candidate`, `net_angular_momentum_ratio`, `escape_velocity_kms`, `v_mutual`, `impact_parameter_b`, `gamma`, `is_extrapolated`, and `feature_attributions[]`. |

### 6.2 Frontend Tech Stack & Architecture (`/frontend`)
- **Core:** React 18, TypeScript, Vite 5, Tailwind CSS 3, React Router v6, Framer Motion, Lucide React.
- **3D Rendering:** Three.js (`0.169.0`), `@react-three/fiber`, `@react-three/drei`, wrapped in a `ViewportErrorBoundary` for WebGL resilience.
- **State & Networking:** `useCollisionSimulation` hook manages `AbortController` request cancellation, preset cubic interpolation, URL synchronization, and simulation lifecycle (`idle` $\rightarrow$ `approaching` $\rightarrow$ `post_impact`). Configured via `VITE_API_URL` (default `http://localhost:8000`).

---

## 7. Non-Functional Requirements & Design System

1. **Design System (Apple.com Light Mode):**
   - Pure `#FFFFFF` canvas, `#F5F5F7` elevated Bento surfaces, `#D2D2D7` / `rgba(0,0,0,0.06)` hairlines.
   - Translucent frosted glass header (`bg-white/75 backdrop-blur-xl`), `#1D1D1F` primary ink, `#6E6E73` secondary ink, `#0071E3` pill CTAs.
   - SF Pro system typography with `-0.03em` display tracking and `tabular-nums` on all numeric telemetry readouts.
   - Deep-obsidian `#0B0D14` 3D orbital viewport framed in `rounded-3xl` Bento cards.
2. **Performance & Responsiveness:**
   - Pre-trained `.joblib` artifacts loaded once during FastAPI `lifespan` startup for sub-10 ms inference without startup retraining.
   - External NASA TAP queries protected by 12 s timeout, 1-hour in-memory TTL cache, and offline fallback dataset.
3. **Deployment & CI/CD:**
   - **CI (`.github/workflows/ci.yml`):** Runs `python -c "import backend.main"` on Python 3.11 and `npx tsc --noEmit && npm run build` on Node 20 for every push to `main` and every pull request.
   - **Containerization (`backend/Dockerfile`):** `python:3.11-slim` + `libgomp1` (OpenMP for XGBoost) exposing port `7860`, CORS configured via `ALLOWED_ORIGINS`.

---

## 8. Known Gaps & Roadmap Considerations

The following items were observed in the current repository and represent immediate cleanup or vNext opportunities:
1. **Docker Packaging (`backend/Dockerfile`):** Currently copies `main.py` and `models/`, but does not yet include `exoplanets.py`, which `main.py` imports at startup. Adding `COPY exoplanets.py .` is required for container builds.
2. **SHAP Attribution Coverage (`backend/main.py`):** The classifier consumes 8 features, while `FEATURE_META` in `compute_attributions()` currently defines 6 labels (mapping `target_core_fraction` and `target_spin_crit` positions only up to index 5 and omitting `projectile_core_fraction` and `spin_orbit_alignment`). Aligning `FEATURE_META` with all 8 `FEATURE_COLUMNS` will surface complete 3D spin-orbit and projectile-core attributions.
3. **Marketing Copy Sync (`LandingPage.tsx` & `README.md`):** UI copy and README badges still reference the earlier single-dataset numbers (`13,794` simulations, `96.2%` accuracy) instead of the current multi-dataset benchmark (`20,842` simulations, `96.7%` accuracy).
4. **Session Persistence:** Simulation run history on `/dashboard` is currently stored in React component state and clears on reload; optional `localStorage` persistence could preserve research sessions across refreshes.
