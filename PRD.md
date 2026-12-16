# Product Requirements Document (PRD): Orbital Impact (`PCOL`)

**Product Name:** Orbital Impact — Prediction of Planetary Collisions (`PCOL`)  
**Repository:** `https://github.com/Sayan-Mukherjee99/PCOL`  
**Document Scope:** Current implemented system (`main`, verified against `backend/` and `frontend/` sources)

---

## 1. Product Overview, Problem Statement, and Target Users

### 1.1 Product Overview
**Orbital Impact (`PCOL`)** is a full-stack astrophysical machine-learning web application that predicts planetary collision outcomes in milliseconds. It unifies:
- **XGBoost surrogate and quantile uncertainty models** trained on **20,842** 3D Smoothed-Particle Hydrodynamics (SPH) simulations (`datasetL.csv`, `datasetC.csv`, `datasetS.csv`).
- **Leinhardt & Stewart (2012)** analytical catastrophic disruption scaling laws and Cambioni/Emsenhuber circumplanetary disk and volatile retention estimators.
- **TreeSHAP** (`shap.TreeExplainer`) local feature attribution across 8 normalized physical features.
- **SciPy `differential_evolution` inverse solver** reconstructing pre-impact ancestor trajectories from target post-impact mass and core fraction ($Z_{lr}$).
- **105,840-row precomputed benchmark grids** indexed with `scipy.spatial.cKDTree` for rapid analytical cross-checks.
- **Live NASA Exoplanet Archive & NASA/JPL Small-Body Database (SBDB)** proxy APIs with TTL caching and offline fallbacks.
- **Interactive React 18 + Three.js (`@react-three/fiber`) WebGL UI** built in an Apple.com Light Mode Bento layout with an embedded Collision Lab (`/`) and a full-screen Mission Control workspace (`/dashboard`).

### 1.2 Problem Statement
1. **SPH Compute Bottleneck:** Direct 3D Smoothed-Particle Hydrodynamics giant-impact simulations require high-performance computing clusters and hours to days per run, making parameter sweeps, classroom demonstrations, and exploratory hypothesis screening impractical.
2. **Dimensional & Geometric Friction:** Analytical scaling papers formulate collisions in dimensionless variables ($\gamma, b, v/v_{\text{esc}}$), creating translation overhead when testing real Solar System bodies or observed exoplanets specified in $M_\oplus$, km/s, and degrees, and static 2D fits omit coupled 3D spin-orbit alignment and target/impactor iron-core differentiation effects.
3. **Lack of Uncertainty & Inverse Reconstruction:** Standard lookup tables provide point estimates without empirical prediction intervals, per-prediction feature attribution, or reverse-engineering from observed post-impact planetary remnants back to plausible ancestor collisions.

### 1.3 Target Users & Jobs-to-be-Done

| Persona | Profile | Primary Workflows & Features Used |
|---|---|---|
| **Planetary Scientist / Exoplanet Researcher** | Studies terrestrial accretion, mantle stripping, and high-density Super-Mercury exoplanets ($Z_{lr} > 0.55$). | Import NASA exoplanets or JPL small bodies (`ExoplanetModal`), inspect 80% quantile CIs and L&S $Q_R / Q^*_{RD}$ ratios, audit SHAP bars (`ParameterAttributionCard`), chain surviving remnants (`Chain Remnant -> Next Target`), run `Inverse Collision Solver`, export 30-column CSV run history. |
| **Astrophysics Educator** | Teaches planetary formation, giant impacts, and disruption thresholds. | Switch curated presets (`ScenarioSelectorBar`), demonstrate live crosshair motion on the 2D `PhaseSpacePlot`, toggle 3D core/mantle `Cutaway View` (`CollisionViewport3D`), share exact 10-parameter URLs (`CopyShareLinkButton`). |
| **STEM Student / Technical Explorer** | Explores planetary collision dynamics visually without configuring HPC tools. | Interact with `HeroOrbShowcase`, run Collision Lab presets on `/`, trigger 3D animations and 220-particle `InstancedMesh` debris disks, inspect technical references in `AboutModal`. |

---

## 2. Functional Requirements & Implemented User Flows

### 2.1 Application Routes & Global Chrome

| Requirement ID | Component / Route | Implemented Behavior |
|---|---|---|
| **FR-NAV-01** | `App.tsx`, `Navbar.tsx` | Sticky frosted-glass header (`h-12`, `bg-white/75 backdrop-blur-xl`) with brand link to `/#overview`, center navigation (`Overview`, `Collision Lab`, `Phase Physics`, `Dashboard`), and right `Open Dashboard` pill CTA linking to `/dashboard`. |
| **FR-NAV-02** | `Footer.tsx`, `AboutModal.tsx` | Persistent footer (`#F5F5F7`) with quick links (`Phase Physics`, `Data Sources`, `GitHub`) and an **About** button opening `AboutModal` (4 tabs: `Overview`, `Datasets & Catalogs`, `Physics & Math`, `ML & Architecture`; dismissible via backdrop click or `Escape`). |
| **FR-ROUTE-01** | `/` (`LandingPage.tsx`) | Multi-section editorial landing page (`#overview` hero + lazy `HeroOrbShowcase`, `#collision-lab` embedded `CollisionLab`, `#phase-physics` interactive `PhaseSpacePlot` + 3 summary Bento cards). |
| **FR-ROUTE-02** | `/dashboard` (`DashboardPage.tsx`) | Lazy-loaded Mission Control workspace (`lg:h-[calc(100vh-3rem)]`) with a fixed `280px` left sidebar and scrollable main workspace containing 4 KPI cards, 60/40 3D + Telemetry split, full-width `PhaseSpacePlot`, and Simulation Run History table. |

### 2.2 Landing Hero & 3D Orb Showcase (`FR-HERO`)
- **FR-HERO-01:** Hero displays headline *"Planetary Collisions. Predicted in Milliseconds."*, **Try Collision Lab** scroll button, and **Launch Full Dashboard** link to `/dashboard`.
- **FR-HERO-02:** `HeroOrbShowcase.tsx` (lazy-loaded) renders a `1024x512` procedural `CanvasTexture` terrestrial sphere (`meshPhysicalMaterial`), translucent `#66B2FF` atmospheric rim, inclined orbital torus (`radius: 1.85`), and orbiting companion moonlet via `useFrame`, with `OrbitControls` (`enableZoom={false}`, `enablePan={false}`). Wrapped in `CanvasErrorBoundary` rendering `OrbFallback` if WebGL fails.

### 2.3 Interactive Collision Lab & Parameter Controls (`FR-LAB`)
- **FR-LAB-01 (Curated Presets):** Hydrates 4 canonical scenarios from `GET /api/presets` (`theia-impact`, `mercury-mantle-stripping`, `pluto-charon-capture`, `super-earth-merger`). Selecting a preset smoothly interpolates all 10 slider values over `420 ms` (cubic ease-out) and invokes a preview `POST /api/predict` (`triggerAnimation = false`).
- **FR-LAB-02 (Core & Advanced Inputs):**
  - Core sliders (`SliderRow` with direct click-to-edit numeric input): `target_mass`, `projectile_mass`, `impact_velocity_kms`, `impact_angle_deg`.
  - Collapsible `AdvancedAnglesSection`: `orbital_inclination_deg` (`-90` to `+90`), `target_obliquity_deg` (`0` to `180`), `projectile_obliquity_deg` (`0` to `180`), `target_spin_crit` (`-1.00` to `+1.00`), `target_core_fraction` (`5%` to `95%`), and `projectile_core_fraction` (`5%` to `95%`).
- **FR-LAB-03 (Sticky Viewport Constraint on `/`):** `CollisionLab` pins the right column (`lg:col-span-8 lg:sticky lg:top-20 lg:h-[calc(100vh-110px)] max-h-[680px]`) so expanding `AdvancedAnglesSection` never pushes the 3D viewport or **Start Simulation** / **Reset** bar off-screen.
- **FR-LAB-04 (Telemetry Bento Row on `/`):** Renders 3 cards beneath the lab:
  1. **Predicted Regime:** Winning regime and animated class probability bars (`Perfect Merger`, `Partial Accretion`, `Hit-and-Run`, `Catastrophic Disruption`).
  2. **Remnant Mass Breakdown:** `largest_remnant_mass` (with 80% CI), `second_remnant_mass`, `debris_mass_fraction`, and `CoreEnrichmentMeter` (showing 80% CI band and `55%` Super-Mercury threshold).
  3. **Physics Diagnostics:** $v_{\text{esc}}$, $v/v_{\text{esc}}$, $b$, $L_{\text{net}}/L_{\text{crit}}$, $Q_R/Q^*_{RD}$, circumplanetary disk mass, volatile retention, and `GET /api/health` validation accuracy badge.

### 2.4 3D Spin-Orbit Viewport (`FR-3D`)
- **FR-3D-01 (Normalized Timeline & Playback):** `CollisionViewport3D.tsx` (lazy-loaded, `#0B0D14` background, wrapped in `ViewportErrorBoundary`) runs a 3-stage normalized animation: Approach (`0.00–0.45`), Impact Flash (`0.45–0.55`), and Outcome (`0.55–1.00`), with Play/Pause, Replay, and 4 camera presets (`Free Orbit`, `Top-Down Orbital`, `Edge-On Inclination`, `Close-Up Impact`).
- **FR-3D-02 (Spin-Orbit Geometry & Cutaway):** Renders orbital inclination and target/projectile obliquity spin rods (`showGrid` toggle available), plus a **Cutaway View** toggle revealing differentiated metallic iron cores scaled by `target_core_fraction`, `projectile_core_fraction`, and `post_impact_core_fraction`.
- **FR-3D-03 (Instanced Debris & Circumplanetary Disk):** Uses a single `THREE.InstancedMesh` (`DEBRIS_COUNT = 220`) to render regime-dependent post-impact ejecta and Keplerian circumplanetary disks without per-particle React overhead.

### 2.5 2D Phase-Space Map (`FR-PHASE`)
- **FR-PHASE-01 (Vectorized 400-Point Sweep):** `PhaseSpacePlot.tsx` debounces (`180 ms`) calls to `POST /api/predict/batch` over a `20 x 20` lattice (`angles_deg` `0–89`, `v_mutual_values` `0.8–7.2`) whenever non-angle/non-velocity parameters change, upscaling via bilinear canvas filtering (`240 x 240`).
- **FR-PHASE-02 (Visualization Modes & Interaction):** Supports 3 heatmap modes (`regime`, `remnant`, `uncertainty`), a toggleable Leinhardt & Stewart (2012) $Q_R = Q^*_{RD}$ analytical disruption curve, real-time crosshair tracking (`60 fps` client fallback via `computeNormalizedVelocity` while dragging sliders), hover tooltips, and click-to-select/load `(angle, velocity)` points back into the lab.

### 2.6 Mission Control Dashboard, Chaining, Inverse Solver & Catalogs (`FR-DASH`)
- **FR-DASH-01 (KPI Strip & 60/40 Workspace):** Displays 4 KPI cards (`Predicted Outcome` with extrapolation badge, `Largest Remnant Mass` with 80% CI and chaining CTA, `Ejected Debris %`, `Energy Ratio v / v_esc`), the 3D viewport, `ParameterAttributionCard` (top-5 TreeSHAP features), `CoreEnrichmentMeter`, analytical/disk/volatile readouts, and full-width `PhaseSpacePlot`.
- **FR-DASH-02 (Sequential Remnant Chaining):** When `simPhase === "post_impact"`, `!isPredicting`, `regime !== "Catastrophic Disruption"`, and `largest_remnant_mass >= 0.05`, users can click **Chain Remnant -> Next Target**. `chainRemnantToNextTarget` increments `chainIndex`, sets `target_mass` and `target_core_fraction` (clamped to slider bounds) from the prior remnant, resets `simPhase = "idle"`, and runs a preview prediction labeled `Chain #N`.
- **FR-DASH-03 (Run History & CSV Export):** Every simulated run (`triggerAnimation = true`) appends a `SimulationRunEntry` row to the dashboard history table with one-click **Reload** (`reloadParamsAndSimulate`) and **Export CSV** (`orbital-impact-runs-YYYY-MM-DD.csv`, 30 columns with quote escaping).
- **FR-DASH-04 (NASA Exoplanet & JPL SBDB Import):** `ExoplanetModal.tsx` offers two tabs:
  - *Confirmed Exoplanets* (`GET /api/exoplanets`): Search by planet/host/method, filter `Super-Mercury Candidates` (`density_ratio >= 1.35 && mass <= 5.0`), and assign `pl_bmasse` to `target_mass` (initializing `target_core_fraction` to `0.55` if flagged as Super-Mercury).
  - *Solar System Bodies* (`GET /api/sbdb/search`): Browse featured bodies (`Ceres`, `Vesta`, `Pallas`, `Psyche`, `Apophis`) or query live JPL SBDB by name/SPK-ID, and assign as `target` or `projectile`.
- **FR-DASH-05 (Inverse Collision Solver):** `InverseSolverDrawer.tsx` provides quick astrophysical targets (`Mercury`, `Earth`, `GJ 367 b`) and custom target remnant mass / core fraction / preferred regime inputs, calling `POST /api/inverse-solve` and allowing one-click **Load into Lab** for any of the top-3 reconstructed candidates.
- **FR-DASH-06 (URL Deep-Linking):** `CopyShareLinkButton.tsx` and `useCollisionSimulation.ts` serialize and hydrate all 10 parameters via URL query keys (`m1`, `m2`, `v`, `angle`, `inc`, `tobl`, `pobl`, `spin`, `z1`, `z2`).

---

## 3. System Architecture, Physics, ML Pipeline, and Schemas

### 3.1 Architecture Diagram

```mermaid
flowchart TB
    subgraph FE["Frontend (React 18 + TypeScript + Vite + Three.js)"]
        Router["App.tsx ('/' LandingPage, '/dashboard' DashboardPage, Footer, AboutModal)"]
        Hook["useCollisionSimulation (Presets, 420ms rAF, AbortController, URL Sync, Chaining)"]
        LabUI["CollisionLab / DashboardPage / PhaseSpacePlot / ExoplanetModal / InverseSolverDrawer"]
        Three["Lazy 3D: HeroOrbShowcase & CollisionViewport3D (220-particle InstancedMesh)"]
        ApiLib["lib/api.ts (VITE_API_URL -> /api/*)"]
        Router --> Hook
        LabUI --> Hook
        LabUI --> Three
        Hook --> ApiLib
        LabUI --> ApiLib
    end

    subgraph BE["Backend (FastAPI + Uvicorn — Root & /api Router)"]
        Predict["POST /api/predict"]
        Batch["POST /api/predict/batch (<= 400 pts)"]
        Inverse["POST /api/inverse-solve (differential_evolution)"]
        Meta["GET /api/health, /api/presets, /api/benchmarks"]
        Proxies["GET /api/exoplanets, /api/sbdb/search"]
        State["app.state: XGBClassifier, XGBRegressor, Quantile Regressors, LabelEncoder, TreeExplainer, BenchmarkStore (cKDTree)"]
        Predict --> State
        Batch --> State
        Inverse --> State
        Meta --> State
    end

    subgraph Ext["External NASA / JPL Services"]
        TAP["NASA Exoplanet Archive TAP (pscomppars)"]
        SBDB["NASA/JPL SBDB API (sbdb.api)"]
    end

    ApiLib -- "JSON / HTTPS (CORS: ALLOWED_ORIGINS)" --> BE
    Proxies -- "Cached 3600s + Fallbacks" --> Ext
```

### 3.2 Physics & ML Specifications

#### Feature Engineering & Training Pipeline (`backend/train.py`)
- **Dataset Corpus:** Merges `datasetL.csv`, `datasetC.csv`, and `datasetS.csv` from `JingyaoDOU/PlanetCollisionDataset` into **20,842** cleaned rows (80/20 stratified split: `16,673` train / `4,169` validation).
- **8 Ordered Input Features (`FEATURE_COLUMNS` / `FEATURE_META`):**
  1. `M_tar` — Target mass ($M_\oplus$)
  2. `gamma` — Mass ratio ($\gamma = M_{\text{imp}} / M_{\text{tar}}$)
  3. `b` — Impact parameter ($b = \sin\theta$)
  4. `v_mutual` — Normalized impact velocity ($v_{\text{imp}} / v_{\text{esc}}$)
  5. `target_core_fraction` ($Z_{\text{tar}} \in [0.05, 0.95]$)
  6. `projectile_core_fraction` ($Z_{\text{imp}} \in [0.05, 0.95]$)
  7. `target_spin_crit` (effective spin scaled by spin-orbit alignment, $[-1.0, 1.0]$)
  8. `spin_orbit_alignment` ($\text{clip}(\cos(\psi_t - i)\,[0.85 + 0.15\cos(\psi_p - i)], -1, 1)$)
- **4 Regression Targets (`TARGET_COLUMNS`):** `largest_remnant_mass`, `second_remnant_mass`, `debris_mass_fraction`, `post_impact_core_fraction`.
- **4 Regime Classes (`classify_collision_regime`):** `Perfect Merger`, `Partial Accretion`, `Hit-and-Run`, `Catastrophic Disruption`.
- **Persisted Artifacts (`backend/models/`):**
  - `regime_classifier.joblib`: `XGBClassifier` (`300` trees, `max_depth=6`, `lr=0.06`, `96.74%` validation accuracy).
  - `remnant_regressor.joblib`: Multi-output `XGBRegressor` (`350` trees, `max_depth=6`, `lr=0.05`, `multi_strategy="one_output_per_tree"`, mean $R^2 = 0.8989$).
  - `quantile_regressors.joblib`: Four `reg:quantileerror` `XGBRegressor` models ($\alpha = 0.10, 0.90$) for `largest_remnant_mass` (`91.08%` empirical coverage) and `post_impact_core_fraction` (`87.10%` empirical coverage).
  - `label_encoder.joblib`, `explainer.joblib` (`shap.TreeExplainer`), and `metrics.json`.

#### Analytical Physics (`backend/physics.py` & `frontend/src/lib/physics.ts`)
- **Mutual Escape Velocity:** $v_{\text{esc}} = 11.186 \sqrt{(M_1 + M_2) / (M_1^{1/3} + M_2^{1/3})}$ km/s.
- **Leinhardt & Stewart (2012) Disruption:** Evaluates specific impact energy $Q_R = \frac{1}{2}\mu v_{\text{imp}}^2 / M_{\text{tot}}$, gravity-regime disruption threshold $Q^*_{RD}$ (with $c^* = 1.9$, $\bar{\mu} = 0.37$, $\rho_1 = 5514\text{ kg/m}^3$, oblique interacting mass fraction $\alpha(b)$), analytical remnant mass ratio across grazing hit-and-run, linear disruption, and super-catastrophic ($-1.5$ power law) regimes, and the $Q_R = Q^*_{RD}$ boundary curve.
- **Disk & Volatile Estimators:** Computes bounded circumplanetary debris disk mass ratio ($M_{\text{disk}}/M_{\text{tot}} \in [0, 0.25]$) and volatile retention fraction ($\in [0, 1]$).

#### Precomputed Reference Grids (`backend/benchmarks.py`, `backend/generate_grids.py`)
- `sph_extended_phase_grid.csv`: `51,840` multi-dimensional XGBoost surrogate rows.
- `leinhardt_stewart_benchmark_grid.csv`: `54,000` analytical L&S (2012) rows.
- Loaded at startup into `BenchmarkStore` (`105,840` total rows) and indexed via normalized 5D `scipy.spatial.cKDTree`.

### 3.3 Backend API Contract (`backend/main.py`)
All routes are mounted at both `/` and `/api`.

| Endpoint | Method | Request / Query Schema | Response Schema |
|---|---|---|---|
| `/api/health` | `GET` | None | `HealthResponse`: `status`, `dataset_source`, `row_count`, `benchmark_grid_rows`, `validation_metrics` |
| `/api/presets` | `GET` | None | `PresetsResponse`: `presets: PresetScenario[]` (4 scenarios) |
| `/api/benchmarks` | `GET` | Optional query: `target_mass`, `projectile_mass`, `impact_angle_deg`, `v_mutual`, `target_core_fraction` | `BenchmarkGridSummary`: counts, `regime_distribution`, `parameter_bounds`, optional `nearest_sph_match` & `nearest_ls_match` |
| `/api/exoplanets` | `GET` | `search?: string`, `limit: int = 250` | `ExoplanetsResponse`: `source`, `cached`, `count`, `exoplanets: ExoplanetRecord[]` |
| `/api/sbdb/search` | `GET` | `q?: string` (`max_length=64`) | `SbdbSearchResponse`: `source`, `cached`, `count`, `bodies: SbdbBodyRecord[]` |
| `/api/predict` | `POST` | `PredictRequest` (10 parameters + optional legacy `initial_core_fraction`, `spin_rate`) | `PredictResponse` (regime, probabilities, remnant masses, 80% CIs, L&S metrics, disk/volatile estimates, 8 SHAP attributions, `is_extrapolated`) |
| `/api/predict/batch` | `POST` | `BatchSweepRequest` (`angles_deg` <= 40, `v_mutual_values` <= 40, total <= 400; `422` if > 400) | `BatchSweepResponse`: `total_points`, `elapsed_ms`, `points: BatchSweepPoint[]`, `analytical_disruption_curve` |
| `/api/inverse-solve` | `POST` | `InverseSolveRequest`: `target_remnant_mass` (`(0.01, 20.0]`), `target_core_fraction` (`[0.05, 0.95]`), `preferred_regime?`, `max_time_sec` (`[0.3, 1.9]`, default `1.5`) | `InverseSolveResponse`: `elapsed_ms`, target inputs, `candidates: InverseCandidate[]` (top 3 deduplicated trajectories) |

#### Input Parameter Bounds Comparison

| Parameter | Backend `PredictRequest` Bounds | Frontend `PARAM_BOUNDS` (`presets.ts`) | URL Query Key |
|---|---|---|---|
| `target_mass` | `> 0.0` to `<= 50.0` | `0.001` to `10.0` | `m1` |
| `projectile_mass` | `> 0.0` to `<= 50.0` | `0.0001` to `5.0` | `m2` |
| `impact_velocity_kms` | `> 0.0` to `<= 200.0` | `1.0` to `60.0` | `v` |
| `impact_angle_deg` | `0.0` to `90.0` | `0` to `90` | `angle` |
| `orbital_inclination_deg` | `-90.0` to `90.0` | `-90` to `90` | `inc` |
| `target_obliquity_deg` | `0.0` to `180.0` | `0` to `180` | `tobl` |
| `projectile_obliquity_deg` | `0.0` to `180.0` | `0` to `180` | `pobl` |
| `target_spin_crit` | `-1.0` to `1.0` | `-1.0` to `1.0` | `spin` |
| `target_core_fraction` | `0.05` to `0.95` | `0.05` to `0.95` | `z1` |
| `projectile_core_fraction` | `0.05` to `0.95` | `0.05` to `0.95` | `z2` |

### 3.4 Frontend State Management (`useCollisionSimulation.ts`)
- **Simulation Phases:** `simPhase` transitions between `"idle"`, `"approaching"`, and `"post_impact"`.
- **Animation & Concurrency Safety:**
  - `runPrediction` aborts any in-flight `/api/predict` request via `AbortController` before issuing a new one.
  - Manual slider edits (`updateParam`) cancel any active `requestAnimationFrame` preset interpolation (`animFrameRef`) and set `activePresetId = "custom"`, `simPhase = "idle"`.
  - Preview calls (`triggerAnimation = false` on initial mount, preset switch, chaining, or scenario load) update telemetry without incrementing `simRunId` or appending to the dashboard Run History table.

---

## 4. Non-Functional Requirements

### 4.1 Performance & Resource Efficiency
- **Bundle Splitting:** `DashboardPage`, `HeroOrbShowcase`, and `CollisionViewport3D` are loaded lazily via `React.lazy()` + `<Suspense>`.
- **3D Rendering:** Post-impact debris uses a single `THREE.InstancedMesh` (`220` instances) to sustain smooth frame rates.
- **Inference Latency:** Single-point `/api/predict`, vectorized 400-point `/api/predict/batch`, and `cKDTree` `/api/benchmarks` operate in-memory; `/api/inverse-solve` enforces a hard `min(1.85, max_time_sec)` callback deadline inside `differential_evolution`.
- **External Caching:** `exoplanets.py` and `sbdb.py` maintain 1-hour (`3600s`) in-memory TTL caches to avoid repeated upstream NASA/JPL requests.

### 4.2 Security & Input Validation
- **Strict Schema Validation:** All API payloads use Pydantic v2 `Field` bounds and `@field_validator` coercions; oversized batch grids (`> 400` points) return `HTTP 422`.
- **Upstream Query Sanitization:** `sbdb.py` validates `q` against `SAFE_QUERY_RE = ^[A-Za-z0-9\s\-\._/()]{1,64}$` before issuing upstream requests to JPL SBDB.
- **CORS Configuration:** `backend/main.py` reads `ALLOWED_ORIGINS` (default `*`); `allow_credentials` is disabled automatically when wildcard `*` is active.
- **CSV Export Safety:** `DashboardPage.tsx` escapes double quotes in scenario source strings when generating downloadable CSVs.

### 4.3 UI/UX & Design System Constraints (`AGENTS.md` & `CONTRIBUTING.md`)
- **Apple.com Light Mode Palette:** `#FFFFFF` canvas, `#F5F5F7` Bento cards, `#D2D2D7` / `rgba(0,0,0,0.06)` hairlines, frosted `bg-white/75 backdrop-blur-xl` header, `#1D1D1F` primary ink, `#6E6E73` secondary ink, and `#0071E3` pill CTAs.
- **Typography:** System SF Pro font stack, `-0.03em` display tracking on headings, and `.tabular-nums` on all numeric telemetry readouts.
- **3D Viewport Framing:** `#0B0D14` WebGL viewport contained in rounded Bento cards with zoom disabled on `HeroOrbShowcase` so page scrolling is uninterrupted.

### 4.4 Compatibility, Verification & CI/CD
- **Runtime Targets:** Python `3.11+` (`libomp` on macOS, `libgomp1` on Debian slim Docker), Node.js `20+`.
- **Dual-Import Compatibility:** Backend modules (`main.py`, `generate_grids.py`) use `try/except ImportError` so both `python -c "import backend.main"` (from repo root) and `uvicorn main:app` (from `/backend`) succeed.
- **Automated Checks:** `.github/workflows/ci.yml` enforces `python -c "import backend.main"` and `cd frontend && npx tsc --noEmit && npm run build`. Local verification additionally includes `pytest` across `backend/tests/test_api_endpoints.py`, `test_inverse_solver.py`, and `test_physics_scaling.py`.

---

## 5. Edge Cases, Error Handling, and Scope Boundaries

### 5.1 Edge Cases & Graceful Degradation

| Scenario | Implemented Handling |
|---|---|
| **Out-of-Distribution Inputs** | If `gamma > 1.0` or `v_mutual > 25.0`, `/api/predict` sets `is_extrapolated = true`, surfacing an **Extrapolated Bounds** badge in the UI. |
| **Unbound / High-Velocity Inverse Targets** | `inverse_solve` penalizes candidate solutions where $v_{\text{imp}} > 60\text{ km/s}$ to keep reconstructed parameters within frontend slider limits, and deduplicates the archive so returned candidates represent distinct trajectories. |
| **NASA / JPL Network Timeout or Failure** | `fetch_nasa_exoplanets` (`12s` timeout) falls back to 6 curated `FALLBACK_EXOPLANETS` (or stale cache); `search_sbdb_bodies` (`8s` timeout) falls back to 5 `FEATURED_SOLAR_BODIES` (`Ceres`, `Vesta`, `Pallas`, `Psyche`, `Apophis`). |
| **Invalid SBDB Query Characters** | Non-matching strings fail `SAFE_QUERY_RE`, skip external HTTP calls, and fall back to local curated filtering. |
| **WebGL Unavailable / Context Loss** | `ViewportErrorBoundary` (`CollisionViewport3D`) and `CanvasErrorBoundary` (`HeroOrbShowcase`) catch render errors and render static fallback UIs without crashing the app. |
| **Missing Startup Artifacts** | `load_artifacts` raises `RuntimeError` if required `.joblib` / `metrics.json` files are absent; endpoints return `HTTP 503` if state is uninitialized. If `quantile_regressors.joblib` is absent, `/api/predict` falls back to heuristic intervals (`±12%` mass, `±0.06` core fraction). |
| **Docker Build Context Caveat** | `backend/Dockerfile` currently copies only `main.py` and `models/` into `/app`, while `main.py` imports sibling modules (`benchmarks`, `exoplanets`, `physics`, `sbdb`) and reads `data/`. Container builds must include those files to run standalone. |
| **Chaining Eligibility** | Chaining is blocked for `Catastrophic Disruption` outcomes or remnants `< 0.05` $M_\oplus$, and resulting `target_mass` / `target_core_fraction` are clamped to frontend `PARAM_BOUNDS`. |

### 5.2 Current Scope Boundaries (Implemented vs. Future Phases)

| Domain | Implemented in Current Codebase | Out of Scope / Future Phases |
|---|---|---|
| **Physics & Simulation** | XGBoost surrogate + 10th/90th quantile models, Leinhardt & Stewart (2012) analytical scaling, Cambioni/Emsenhuber disk & volatile estimators, `cKDTree` benchmark lookup. | Live server-side SPH hydrodynamical particle integration, N-body orbital propagation, thermal/atmosphere evolution models. |
| **Inverse Design** | `POST /api/inverse-solve` optimizing `target_remnant_mass`, `target_core_fraction`, and optional `preferred_regime`. | Multi-body chain inverse reconstruction or Bayesian MCMC posterior sampling. |
| **Data & Catalogs** | Live cached proxies for NASA Exoplanet Archive (`pscomppars`) and JPL SBDB (`sbdb.api`), plus static CSVs in `backend/data/`. | Authenticated user workspaces, persistent database storage for simulation runs, user-uploaded SPH training CSVs via UI. |
| **Frontend & Packaging** | Apple Light Mode `/` and `/dashboard`, 3D WebGL viewport, SVG phase-space plot, URL query sync, client-side CSV export. | Server-side video/GIF rendering, dark mode toggle for page chrome, updating `backend/Dockerfile` to copy all backend modules and `data/` CSVs. |
