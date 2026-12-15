# Product Requirements Document (PRD): Orbital Impact (`PCOL`)

**Product Name:** Orbital Impact — Prediction of Planetary Collisions  
**Repository:** `https://github.com/Sayan-Mukherjee99/PCOL.git`  
**Document Version:** 3.0 (Physics Scaling Laws, Quantile Uncertainty, JPL SBDB, Inverse Solver, 105k Reference Grids & About Suite)  
**Baseline Commit:** `cc3cf15` (`main`)  
**Document Owner:** Product & Engineering Contributors  
**Target Release:** Production Web Platform (FastAPI + XGBoost Surrogate + React Three Fiber)  

---

## Table of Contents

1. [Document Control & Executive Summary](#1-document-control--executive-summary)
2. [Problem Statement & Scientific Motivation](#2-problem-statement--scientific-motivation)
3. [Target Personas, Jobs-to-be-Done & User Journeys](#3-target-personas-jobs-to-be-done--user-journeys)
4. [Information Architecture & Application Routing](#4-information-architecture--application-routing)
5. [Detailed Functional Requirements & Acceptance Criteria](#5-detailed-functional-requirements--acceptance-criteria)
6. [Astrophysical Physics, Data Pipeline & ML Specification](#6-astrophysical-physics-data-pipeline--ml-specification)
7. [Backend API Contract & Schema Reference](#7-backend-api-contract--schema-reference)
8. [Frontend Architecture, State Machine & Component Specifications](#8-frontend-architecture-state-machine--component-specifications)
9. [Visual Design System & Accessibility Requirements](#9-visual-design-system--accessibility-requirements)
10. [Non-Functional Requirements, Deployment & CI/CD](#10-non-functional-requirements-deployment--cicd)
11. [End-to-End Verification Matrix & QA Test Plan](#11-end-to-end-verification-matrix--qa-test-plan)
12. [Known Gaps, Codebase Discrepancies & vNext Roadmap](#12-known-gaps-codebase-discrepancies--vnext-roadmap)

---

## 1. Document Control & Executive Summary

### 1.1 Purpose of This Document
This Product Requirements Document (PRD) defines the complete functional, scientific, architectural, visual, and operational requirements for **Orbital Impact (`PCOL`)**, a full-stack astrophysical machine-learning web application for predicting giant planetary collision outcomes in real time.

This specification serves as the single source of truth for:
- Product managers and contributors defining new features and GitHub issues.
- Frontend engineers maintaining the React, TypeScript, Tailwind CSS, and Three.js (`@react-three/fiber`) experience.
- Backend and ML engineers maintaining the FastAPI inference service, TreeSHAP explainability pipeline, NASA Exoplanet Archive integration, and XGBoost training scripts.
- QA reviewers verifying pull requests against the repository standards defined in `AGENTS.md` and `CONTRIBUTING.md`.

### 1.2 Executive Summary
Giant impacts between planetary embryos and proto-planets govern the final architecture, spin state, and bulk iron-to-silicate composition of terrestrial worlds—including the Moon-forming Earth–Theia impact and Mercury's anomalously large metallic core. Traditionally, simulating a single three-dimensional Smoothed-Particle Hydrodynamics (SPH) collision requires high-performance computing (HPC) clusters and hours to days of integration.

**Orbital Impact** bridges this compute bottleneck by serving physics-informed **XGBoost** surrogate models trained on **20,842** three-dimensional SPH simulations across three merged datasets (`datasetL.csv`, `datasetC.csv`, and `datasetS.csv`) from Jingyao Dou et al. Given planetary masses, relative impact velocity, impact angle, 3D orbital inclination, target/projectile obliquities, spin rate, and initial iron-core mass fractions, the platform predicts:
1. **Collision Regime Classification** across four physical outcomes (`Perfect Merger`, `Partial Accretion`, `Hit-and-Run`, `Catastrophic Disruption`) at **`96.74%`** (`0.967378`) validation accuracy, with full class probability distributions.
2. **Continuous Remnant & Composition Regression** for `largest_remnant_mass` ($R^2 = 0.9800$), `second_remnant_mass` ($R^2 = 0.8347$), `debris_mass_fraction` ($R^2 = 0.9940$), and `post_impact_core_fraction` ($R^2 = 0.7757$), achieving an overall mean $R^2$ of **`0.8961`**.
3. **Per-Prediction Interpretability** via **TreeSHAP** (`shap.TreeExplainer`), surfacing signed percentage contributions and raw SHAP values for the predicted regime.
4. **Astrophysical Derived Diagnostics** including mutual escape velocity ($v_{\text{esc}}$), normalized impact velocity ($v / v_{\text{esc}}$), dimensionless mass ratio ($\gamma$), impact parameter ($b = \sin\theta$), net angular momentum ratio ($L_{\text{net}} / L_{\text{crit}}$), Super-Mercury candidacy (`post_impact_core_fraction > 0.55`), and out-of-distribution extrapolation flags ($\gamma > 1.0$ or $v / v_{\text{esc}} > 25.0$).
5. **Real-Time 3D WebGL Simulation & Phase Diagnostics** rendered inside an **Apple.com Light Mode** Bento interface paired with a `#0B0D14` deep-obsidian Three.js orbital canvas supporting interactive 3/4 interior cutaway core visualization, 160-particle debris clouds, NASA Exoplanet Archive target importing, multi-stage remnant chaining, URL deep-linking, and 22-column CSV run-history export.

### 1.3 Product Scope Summary
| Capability Area | In Scope (Current Release) | Out of Scope (Current Release) |
|---|---|---|
| **ML Surrogate Inference** | Multi-class `XGBClassifier` + multi-output `XGBRegressor` + `TreeExplainer` over 8 engineered physics features | On-demand live SPH hydrodynamical particle solver on the server |
| **3D Visualization** | Client-side Three.js / React Three Fiber orbital approach, regime contact animations, 3/4 cutaway core view, procedural textures | Server-side ray-traced video rendering or volumetric SPH gas hydrodynamics |
| **External Data** | Live NASA Exoplanet Archive (`pscomppars`) TAP sync query with 1-hour in-memory cache and 6-planet offline fallback | User authentication, persistent cloud database accounts, or custom user CSV uploads |
| **Workflow & Export** | Multi-collision remnant chaining, 10-parameter URL query state sync, session run history table, 22-column CSV export | Persistent server-side experiment notebooks or multi-user collaborative sessions |
| **Design System** | Responsive desktop/tablet/mobile Apple Light Mode UI (`/` Showcase + `/dashboard` Mission Control) | Dark mode theme switcher (canvas remains `#FFFFFF` outside 3D viewport) |

---

## 2. Problem Statement & Scientific Motivation

### 2.1 The Astrophysics Compute Bottleneck
Modern planet formation theory relies heavily on N-body orbital integrators coupled with Smoothed-Particle Hydrodynamics (SPH) collision lookup tables. During late-stage terrestrial accretion, proto-planets experience dozens of stochastic giant impacts. Running full 3D SPH simulations ($10^5$–$10^7$ particles per impact) to explore parameter sweeps over mass ratio ($\gamma$), impact velocity ($v_{\text{imp}}$), impact angle ($\theta$), pre-impact spin ($\Omega$), obliquity, and iron-core mass fraction ($Z$) is computationally prohibitive for interactive exploration, hypothesis screening, and educational settings.

### 2.2 Limitations of Static Lookup Tables and Simple Scaling Laws
While analytical scaling laws such as Leinhardt & Stewart (2012) establish universal boundaries between merging, hit-and-run, and catastrophic disruption regimes:
- **High Dimensionality:** Real giant impacts depend simultaneously on spin-orbit alignment, target/impactor differentiation (core-to-mantle ratio), and oblique 3D geometry—interactions that simple 2D power-law fits struggle to capture simultaneously across all four regimes.
- **Usability Gap:** Academic scaling papers express inputs in normalized dimensionless units ($\gamma$, $b$, $v / v_{\text{esc}}$) rather than tangible physical quantities ($M_{\oplus}$, km/s, degrees), creating friction when comparing against real observed exoplanets from catalogs like the NASA Exoplanet Archive.
- **Opacity:** Black-box ML surrogates without local feature attribution fail to tell planetary scientists *which* input parameter (e.g., velocity ratio vs. impact parameter vs. mass ratio) drove a given regime transition.

### 2.3 Solution Thesis
Orbital Impact resolves these barriers by:
1. **Automating Physics Translation:** Accepting intuitive astrophysical units (`target_mass` in $M_{\oplus}$, `projectile_mass` in $M_{\oplus}$, `impact_velocity_kms` in km/s, angles in degrees) and automatically computing mutual escape velocity $v_{\text{esc}}$, $\gamma$, $b$, $v_{\text{mutual}}$, and spin-orbit alignment.
2. **Unifying 3D SPH Datasets:** Merging 20,842 SPH outcomes across standard, core-varied, and spin-varied datasets into a single deterministic inference engine.
3. **Providing Real-Time Visual & Explainable Feedback:** Pairing sub-second inference with a 60 fps SVG phase-space plot, a 3D WebGL cutaway viewport, TreeSHAP feature attribution bars, and direct NASA Exoplanet Archive target importing.

---

## 3. Target Personas, Jobs-to-be-Done & User Journeys

### 3.1 Primary Personas

#### Persona A: Dr. Elena Vance — Planetary Scientist / Exoplanet Researcher
- **Profile:** Postdoc or research scientist studying terrestrial planet formation, mantle-stripping collisions, and high-density Super-Mercury exoplanets (e.g., GJ 367 b, Kepler-10 b).
- **Pain Points:** Wants to test whether a known confirmed exoplanet could result from one or a chain of mantle-stripping giant impacts without submitting SLURM jobs to an HPC cluster.
- **Key Features Used:**
  - `Import NASA Exoplanet` modal with `High-Density Candidates` filter.
  - `/dashboard` Mission Control with `Advanced Angles & Composition` drawer.
  - `Chain Remnant → Next Target` for sequential multi-impact modeling.
  - `Parameter Attribution` (TreeSHAP) and `Core Enrichment` meter (`> 55%` Super-Mercury indicator).
  - `Export CSV` for offline plotting in Python/R notebooks.

#### Persona B: Prof. Marcus Chen — Astrophysics Educator & Teaching Assistant
- **Profile:** University lecturer teaching undergraduate or graduate planetary science courses.
- **Pain Points:** Students struggle to visualize how changing impact angle $\theta$ shifts a collision from head-on `Catastrophic Disruption` to oblique `Hit-and-Run`, or how core-to-mantle stripping works in 3D.
- **Key Features Used:**
  - `/` Landing Page editorial showcase and embedded `Collision Lab`.
  - Segmented canonical preset pills (`Theia Impact`, `Mercury Strip`, `Super-Earth`, `Gentle Merger`).
  - Live `Collision Regime Phase Space` SVG plot showing the pulsing crosshair moving across regime boundaries as sliders move.
  - `Cutaway View` toggle in the 3D viewport showing metallic iron cores inside silicate mantles.
  - `Copy Share Link` to embed exact parameter URLs in lecture slides and homework assignments.

#### Persona C: Aisha Patel — STEM Student & Space Enthusiast
- **Profile:** Technically curious visitor discovering the project via GitHub or web demo.
- **Pain Points:** Intimidated by dense scientific dashboards; needs immediate tactile delight and clean storytelling before diving into technical telemetry.
- **Key Features Used:**
  - Interactive `HeroOrbShowcase` 3D terrestrial planet on `/` with drag-to-orbit inspection.
  - One-click preset switching with smooth 420 ms slider interpolation.
  - Dramatic 3D contact animations (molten coalescence, grazing wake, or 160-particle shattering explosion) with `Replay`.

### 3.2 Jobs-to-be-Done (JTBD) Matrix
| Job ID | When I am... | I want to... | So that I can... |
|---|---|---|---|
| **JTBD-01** | Screening a giant-impact scenario | Adjust physical mass, velocity, angle, spin, and core sliders and get ML predictions in milliseconds | Rapidly map parameter boundaries before running expensive SPH integrations |
| **JTBD-02** | Investigating a high-density exoplanet | Import real mass/density properties from the NASA Exoplanet Archive | Use confirmed astronomical measurements as my simulation target |
| **JTBD-03** | Modeling sequential planetary growth | Feed a surviving post-impact remnant directly into the next collision as the new target | Simulate multi-stage accretion or repeated mantle stripping without manual re-entry |
| **JTBD-04** | Auditing an ML prediction | Inspect TreeSHAP contributions and extrapolation warnings | Understand why the model chose a regime and whether inputs exceed SPH training bounds |
| **JTBD-05** | Collaborating or teaching | Copy a deterministic share URL or export a session CSV | Reproduce exact experiments across browsers or analyze batch runs externally |

### 3.3 Core End-to-End User Journeys

#### Journey 1: First-Time Exploration on `/` (Landing Showcase)
1. User lands on `/` (`LandingPage.tsx`).
2. `Navbar` displays frosted glass navigation (`Overview`, `Collision Lab`, `Phase Physics`, `Dashboard`, and `Open Dashboard` CTA).
3. Hero section animates in (`APPLE_EASE = [0.22, 1, 0.36, 1]`) with `HeroOrbShowcase` rendering a rotating, studio-lit terrestrial planet and orbiting companion moonlet.
4. User clicks **Try Collision Lab**, smoothly scrolling to `#collision-lab`.
5. `useCollisionSimulation` has already hydrated `/presets`, `/health`, and initial `/predict` for `theia-impact` (unless URL query parameters were present).
6. User clicks `Mercury Strip` in the segmented preset pill bar; sliders smoothly interpolate over `420 ms` while `/predict` updates telemetry cards and URL query parameters sync.
7. User clicks **Start Simulation**; the sticky `#0B0D14` 3D viewport animates the projectile along a glowing blue Bezier curve, triggers shockwave and regime-specific debris/wake/coalescence effects, and reveals the **Replay** button.
8. User scrolls to `#phase-physics` to inspect the live `PhaseSpacePlot` SVG and 3-column scientific summary Bento cards.

#### Journey 2: Research & Chaining Workflow on `/dashboard` (Mission Control)
1. User navigates to `/dashboard` (`DashboardPage.tsx`).
2. User clicks **Import NASA Exoplanet** in the `280px` left sidebar, opening `ExoplanetModal`.
3. Modal fetches `/exoplanets`, user toggles **High-Density Candidates**, searches `GJ 367`, and selects `GJ 367 b` (`0.63 M⊕`, flagged `Iron-Rich Candidate`).
4. Target mass updates to `0.63 M⊕` and `target_core_fraction` initializes to `0.55`; modal closes and displays an imported exoplanet summary card in the sidebar.
5. User expands **Advanced Angles & Composition**, sets `Orbital Inclination` to `+15°` and `Target Spin Rate` to `+0.50 ω/ω_c`, and clicks **Run Simulation**.
6. Prediction returns `Partial Accretion` or `Hit-and-Run` (depending on velocity/angle), logs Row #1 in **Simulation Run History**, updates all 4 KPI cards, updates `CoreEnrichmentMeter`, and populates top-5 TreeSHAP bars in `ParameterAttributionCard`.
7. User toggles **Cutaway View** inside the 3D viewport to inspect the iron core vs. silicate mantle cross-section.
8. Because `simPhase === "post_impact"` and `regime !== "Catastrophic Disruption"` with `largest_remnant_mass >= 0.05`, the **Chain Remnant → Next Target** button appears in the `Largest Remnant Mass` KPI card.
9. User clicks **Chain Remnant → Next Target**; `Chain #2` activates in the sidebar badge, `target_mass` and `target_core_fraction` update to the prior remnant's mass and enriched core fraction, and the user runs a second impact.
10. User clicks **Export CSV** to download `orbital-impact-runs-YYYY-MM-DD.csv` containing both runs and **Copy Share Link** to copy the deep-linked URL.

---

## 4. Information Architecture & Application Routing

### 4.1 Sitemap & Route Table
| Route | Page Component | Layout Paradigm | Primary Purpose |
|---|---|---|---|
| `/` | `LandingPage.tsx` | Vertical multi-band editorial scroll (`max-w-[980px]` hero, `max-w-[1160px]` lab & physics sections) | Storytelling, interactive showcase, embedded Collision Lab, phase-space educational band |
| `/dashboard` | `DashboardPage.tsx` | Full-height (`lg:h-[calc(100vh-3rem)]`) Mission Control split (`280px` fixed sidebar + scrollable main workspace) | Deep scientific analysis, NASA exoplanet import, SHAP explainability, remnant chaining, run history & CSV export |

### 4.2 Persistent Global Navigation (`Navbar.tsx`)
- **Height & Surface:** `h-12` (`48px`), `sticky top-0 z-50`, frosted glass `bg-white/75 backdrop-blur-xl`, bottom hairline `border-b border-black/[0.08]`.
- **Brand Mark (Left):** Blue gradient dot (`from-[#0071E3] to-[#5AC8FA]`) + `Orbital Impact` link returning to `/` and scrolling to `#overview`.
- **Center Links (`hidden md:flex`):**
  - `Overview` (scrolls to `#overview`, or navigates `/#overview` from `/dashboard`)
  - `Collision Lab` (scrolls to `#collision-lab`, or navigates `/#collision-lab`)
  - `Phase Physics` (scrolls to `#phase-physics`, or navigates `/#phase-physics`)
  - `Dashboard` (`<Link to="/dashboard">`, highlighted in `#1D1D1F font-medium` when active)
- **Primary Action Pill (Right):** `Open Dashboard` (`apple-pill-primary h-7 px-3.5 text-[12px]`) linking to `/dashboard`.

---
## 5. Detailed Functional Requirements & Acceptance Criteria

### 5.1 FR-1: Landing Hero & 3D Showcase (`LandingPage.tsx`, `HeroOrbShowcase.tsx`)
- **FR-1.1 Hero Messaging & CTAs:**
  - Display subtitle badge: `SPH-Trained Astrophysical Surrogate`.
  - Display H1 headline: `Planetary Collisions. Predicted in Milliseconds.`
  - Provide primary pill CTA **Try Collision Lab** (smooth-scrolls to `#collision-lab`) and secondary link **Launch Full Dashboard** (navigates to `/dashboard`).
- **FR-1.2 Studio-Lit 3D Orb (`HeroOrbShowcase.tsx`):**
  - Render a `1024 × 512` procedural `CanvasTexture` terrestrial planet (`sphereGeometry` radius `1.08`, `64 × 64` segments) with `meshPhysicalMaterial` (`roughness: 0.48`, `metalness: 0.06`, `clearcoat: 0.28`, `clearcoatRoughness: 0.42`) and a translucent `#66B2FF` `BackSide` atmospheric rim (`scale: 1.035`, `opacity: 0.14`).
  - Render an inclined orbital torus (`radius: 1.85`, `tube: 0.0055`) with an orbiting companion impactor moonlet (`radius: 0.19`) advancing smoothly per frame via `useFrame`.
  - Include `ContactShadows` at `y = -1.6` and `OrbitControls` with zoom and pan disabled (`enableZoom={false}`, `enablePan={false}`, polar angle clamped `[0.28π, 0.68π]`).
  - Wrap `<Canvas>` in `CanvasErrorBoundary` rendering `OrbFallback` (a styled CSS gradient orb) if WebGL initialization fails.

**Acceptance Criteria (FR-1):**
- [ ] Hero renders smoothly on desktop and mobile viewports without horizontal overflow.
- [ ] Dragging on the hero orb orbits the camera smoothly without hijacking vertical page scroll (`enableZoom={false}`).
- [ ] Disabling WebGL in browser context gracefully triggers `OrbFallback` without crashing the page.

---

### 5.2 FR-2: Embedded Interactive Collision Lab (`CollisionLab.tsx`)
- **FR-2.1 Segmented Canonical Presets:**
  - Render a `role="tablist"` segmented control hydrated from `GET /presets`:
    1. `theia-impact` → short label `Theia Impact`
    2. `mercury-mantle-stripping` → short label `Mercury Strip`
    3. `super-earth-disruption` → short label `Super-Earth`
    4. `gentle-accretion` → short label `Gentle Merger`
  - Active preset pill animates smoothly across tabs using Framer Motion `layoutId="collisionLabPresetPill"`.
  - Display the selected preset's astrophysical description below the segmented bar; when parameters are manually modified (`activePresetId === "custom"`), display: `Custom parameter configuration — click Simulate Impact to compute outcome.`
- **FR-2.2 Core & Advanced Parameter Controls:**
  - Core sliders (`SliderRow`):
    - `Target Mass`: `0.1` to `10.0 M⊕`, step `0.05`, 2 decimals.
    - `Projectile Mass`: `0.01` to `5.0 M⊕`, step `0.01`, 2 decimals.
    - `Impact Velocity`: `5.0` to `60.0 km/s`, step `0.5`, 1 decimal.
    - `Impact Angle`: `0` to `90 deg`, step `1`, 0 decimals.
  - Collapsible drawer (`AdvancedAnglesSection`):
    - Toggle button labeled `Advanced Angles & Composition` (`aria-expanded`).
    - Contains 6 compact sliders: `Orbital Inclination` (`-90°` to `+90°`, step `1°`), `Target Spin Tilt` (`0°` to `180°`, step `1°`), `Projectile Spin Tilt` (`0°` to `180°`, step `1°`), `Target Spin Rate` (`-1.00` to `+1.00 ω/ω_c`, step `0.05`), `Target Iron Core` (`5%` to `95%`, step `5%`), and `Projectile Iron Core` (`5%` to `95%`, step `5%`).
- **FR-2.3 Sticky Viewport & Above-the-Fold Action Bar:**
  - Right column (`lg:col-span-8 lg:sticky lg:top-20 lg:h-[calc(100vh-110px)] max-h-[680px]`) houses the 3D viewport and a compact bottom control bar (`flex-1 min-h-0` viewport + `shrink-0` bar) so expanding `Advanced Angles & Composition` in the left column never pushes the 3D viewport or **Start Simulation** / **Reset** buttons out of view.
  - Control bar summarizes current `prediction.regime`, masses, and velocity, and provides **Reset** and **Start Simulation** (shows `Computing Surrogate...` spinner while `isPredicting` is true).
- **FR-2.4 Three-Card Bento Telemetry Row:**
  - **Card A — Predicted Regime:** Displays winning regime name in semantic regime color plus animated probability bars (`0%` to `100%`) ordered `Perfect Merger`, `Partial Accretion`, `Hit-and-Run`, `Catastrophic Disruption`.
  - **Card B — Remnant Mass Breakdown:** Displays total input mass (`M_tar + M_imp`), horizontal progress bars for `Largest Remnant` (`M⊕`), `Second Remnant` (`M⊕`), and `Ejected Debris` (`%` and `M⊕`), plus `CoreEnrichmentMeter`.
  - **Card C — Physics Diagnostics:** Displays key-value cards for `Escape Velocity (v_esc)`, `Normalized Velocity (v / v_esc)`, `Impact Parameter (b = sin θ)`, `Net Angular Momentum (L_net / L_crit)`, and the live **SPH Model Accuracy** pill hydrated from `GET /health`.

**Acceptance Criteria (FR-2):**
- [ ] Selecting any preset animates all 10 slider values smoothly over `420 ms` using cubic ease-out (`1 - (1 - t)^3`) and runs `POST /predict` without triggering the collision flight animation (`triggerAnimation = false`).
- [ ] Expanding `Advanced Angles & Composition` keeps the right-hand 3D viewport and **Start Simulation** button pinned cleanly above the fold on desktop (`lg`).
- [ ] Clicking **Start Simulation** calls `POST /predict` with normalized inputs and triggers `simPhase = "approaching"` and increments `simRunId`.

---

### 5.3 FR-3: Live Collision Regime Phase-Space Plot (`PhaseSpacePlot.tsx`)
- **FR-3.1 Coordinate Axes & Live Crosshair:**
  - X-axis: `Impact Angle θ (deg)` spanning `0°` to `90°` (`xTicks = [0, 15, 30, 45, 60, 75, 90]`).
  - Y-axis: `Normalized Velocity (v / v_esc)` spanning `0.5×` to `7.5×` (`yTicks = [1, 2, 3, 4, 5, 6, 7]`).
  - Live `v_mutual` readout: Uses `prediction.v_mutual` when `prediction.impact_parameter_b` matches the current slider `sin(θ)` within `0.005`; otherwise computes `computeNormalizedVelocity(mTar, mImp, vKms)` client-side at 60 fps as sliders are dragged.
- **FR-3.2 Leinhardt–Stewart Regime Boundary Polygons:**
  - `Perfect Merger` (`rgba(52, 199, 89, 0.12)`): Low `v / v_esc` (`0.5` up to `1.38` at `0°`, tapering to `1.02` at `55°`).
  - `Partial Accretion` (`rgba(0, 113, 227, 0.12)`): Intermediate energies below critical disruption and below grazing boundary (`θ ≤ 55°`).
  - `Hit-and-Run` (`rgba(255, 159, 10, 0.12)`): Oblique angles (`θ ≥ 34°` up to `90°`) between `1.02–1.55×` and disruption boundary (`6.4×` at `90°`).
  - `Catastrophic Disruption` (`rgba(255, 59, 48, 0.12)`): Above critical specific energy curve (`2.25×` at `0°` rising to `6.4×` at `90°`).
- **FR-3.3 Compact Mode & Legend:**
  - Supports `compact?: boolean` prop (`text-[16px]` heading on `/dashboard` vs `text-[20px]` on `/`), pulsing `#0071E3` SVG crosshair dot with dashed guide lines, live badge (`θ = ...° · v/v_esc = ...×`), and 4-regime legend pills.

**Acceptance Criteria (FR-3):**
- [ ] Dragging any mass, velocity, or angle slider updates the crosshair dot position immediately without waiting for network round-trips.
- [ ] Values outside `[0, 90]` or `[0.5, 7.5]` clamp safely to the SVG plot frame without overflowing.

---

### 5.4 FR-4: Mission Control Dashboard (`/dashboard` — `DashboardPage.tsx`)
- **FR-4.1 Fixed Inspector Sidebar (`280px`):**
  - Header showing `Mission Control` and status pill (`Chain #N` in `#0071E3` when chaining is active, otherwise `XGBoost`).
  - Preset `<select>` dropdown (includes `Custom Configuration` option when modified) + 2×2 preset quick-button grid (clearing `importedExoplanet` on preset selection).
  - **Import NASA Exoplanet** button and conditional summary card showing `pl_name`, `pl_bmasse`, `hostname`, `pl_rade`, and `sy_dist` when an exoplanet is imported.
  - Core orbital sliders + `AdvancedAnglesSection` (`idPrefix="dash"`).
  - Bottom action group: Error alert banner (if `error` is set), **Run Simulation** button, **Copy Share Link** button, and live `API Connected` + validation accuracy badge.
- **FR-4.2 Four Top KPI Cards:**
  1. `Predicted Outcome`: Regime name, top class probability %, and conditional **Extrapolated Bounds** amber badge (`gamma > 1.0 || v_mutual > 25.0`).
  2. `Largest Remnant Mass`: Value in `M⊕`, `% M_tot`, and conditional **Chain Remnant → Next Target** CTA.
  3. `Ejected Debris %`: Percentage and equivalent mass in `M⊕`.
  4. `Energy Ratio v / v_esc`: Normalized velocity (`×`) and `v_esc` in `km/s`.
- **FR-4.3 60/40 Split Workspace:**
  - Left (`lg:col-span-6`): `CollisionViewport3D` (`min-h-[300px] sm:min-h-[380px]`).
  - Right (`lg:col-span-4`): Stacked `PhaseSpacePlot` (`compact`), composition card (`CoreEnrichmentMeter` `compact` + `Net Angular Momentum (L_net / L_crit)`), and `ParameterAttributionCard`.
- **FR-4.4 Session Run History Table:**
  - Prepends each user-triggered simulation (`isSimulatedRun === true`) to `history`.
  - Columns: `Time`, `Scenario` (with optional `Chain #N` badge), `Inputs (M_tar / M_imp / v / θ)`, `Regime` pill, `Remnant (M_lr)`, `Debris`, and **Reload** button.
  - Clicking **Reload** cancels any active interpolation, sets `activePresetId = "custom"`, restores `chainIndex` and `inputs`, and executes `runPrediction(input, true, label, reloadedChainIndex)`.

**Acceptance Criteria (FR-4):**
- [ ] Initial hydration predictions on mount and preset preview predictions do **not** pollute the Simulation Run History table (`isSimulatedRun === false`).
- [ ] Every manual **Run Simulation** or **Reload** appends a timestamped row at the top of the history table.
- [ ] Selecting an exoplanet updates `target_mass` and switches `activePresetId` to `"custom"`.

---

### 5.5 FR-5: 3D WebGL Collision Viewport & Cutaway Engine (`CollisionViewport3D.tsx`)
- **FR-5.1 Scene Environment & Procedural Materials:**
  - Background `#0B0D14`, `Stars` (`radius=45`, `depth=25`, `count=1200`, `factor=2.2`), ambient + dual directional lights + warm `#FF7A2F` point light.
  - Procedural `512 × 256` rocky/molten canvas textures (`createRockyMoltenTexture`) with basaltic patches and glowing tectonic magma veins for both target (`#3B4254` / `#FF6B2B`) and projectile (`#6E5A4F` / `#FF9F0A`).
  - Cube-root physical radius scaling: `rTarget = clamp(0.56 * cbrt(target_mass), 0.3, 1.2)`, `rProjectile = clamp(0.56 * cbrt(projectile_mass), 0.16, 0.94)`.
- **FR-5.2 3D Spin-Orbit Geometry & Approach Trajectory:**
  - Vertical impact offset `contactY = sin(impactAngleRad) * (rTarget + rProjectile) * 0.9`.
  - Tilts incoming trajectory `QuadraticBezierCurve3` around the X-axis by `orbital_inclination_deg` and renders the approach path as a glowing `#38BDF8` `<Line>` (`48` sample points).
  - Tilts target and projectile spin groups by `target_obliquity_deg` and `projectile_obliquity_deg`, rendering glowing polar spin-axis rods with directional cones (`#38BDF8` for target, `#F59E0B` for projectile).
  - Rotates target mesh around its polar axis at `0.15 + target_spin_crit * 2.5` rad/s (paused at `rotation.y = 0` when `cutaway` is active so the interior slice remains facing the camera).
- **FR-5.3 Speed-Scaled Contact & Regime Animations:**
  - Approach duration scales inversely with velocity: `clamp(1.35 - (impact_velocity_kms - 5) * 0.011, 0.65, 1.35)` seconds.
  - On contact (`elapsed >= approachDuration`), invokes `onPhaseChange("post_impact")` and plays an expanding `#FFD166` shockwave ring for `0.85 s`.
  - **Perfect Merger:** Target and projectile coalesce over `0.55 s` into a single cooling molten sphere (`mergedRadius = cbrt(rTarget^3 + rProjectile^3)`), emissive intensity decaying exponentially from `2.4` toward `0.45`.
  - **Partial Accretion:** Target coalesces with `0.72` projectile volume contribution, opens a tilted `#FF9F0A` accretion torus ring, and orbits `160` debris particles (`DEBRIS_COUNT = 160`) for `4.5 s`.
  - **Hit-and-Run:** Both bodies continue along deflected 3D trajectories (`target` scaled `0.97`, `projectile` scaled `0.92`) with an expanding `160`-particle trailing debris wake.
  - **Catastrophic Disruption:** Target shrinks rapidly toward `0.24 * rTarget`, projectile disappears after `0.18 s`, and all `160` dodecahedron debris particles expand outward radially at speed scaled by `impact_velocity_kms`.
- **FR-5.4 Cutaway View Mode & Core Scaling:**
  - **Cutaway View** HUD button (`aria-pressed={cutaway}`) replaces solid planetary spheres with a 3/4 `sphereGeometry` shell (`phiStart = π/2`, `phiLength = 1.5π`, `DoubleSide`) + two cross-section `circleGeometry` mantle caps + inner metallic iron core (`metalness: 0.88`, `roughness: 0.22`, `color: #D8DEE9` / `#E2E8F0`).
  - Core radius ratio scales smoothly as `cbrt(coreFraction)` clamped `[0.28, 0.95]` and interpolates post-impact to `post_impact_core_fraction` via exponential smoothing (`1 - exp(-dt * 4.5)`).
  - Displays an **Iron Core / Silicate Mantle** legend pill whenever `cutaway` is enabled.
- **FR-5.5 Viewport HUD & Controls:**
  - Top-left status pill displays regime dot color, regime name, and phase label (`Orbital Ready`, `Impact Approach`, `Post-Impact`).
  - Bottom-left hint (`Drag to orbit · Scroll to zoom`); bottom-right **Replay** button visible when `simRunId > 0`.

**Acceptance Criteria (FR-5):**
- [ ] Toggling **Cutaway View** reveals inner metallic core and mantle cross-section caps for both bodies and freezes planetary Y-spin so the cut quadrant stays visible.
- [ ] Changing `orbital_inclination_deg`, `target_obliquity_deg`, or `projectile_obliquity_deg` updates the 3D trajectory arc and polar axis rods immediately.
- [ ] Clicking **Replay** restarts the approach and post-impact animation without re-calling `/predict`.

---

### 5.6 FR-6: Multi-Collision Remnant Chaining (`useCollisionSimulation.ts`)
- **FR-6.1 Eligibility Guard:**
  - `canChainRemnant` is `true` only on `/dashboard` when:
    - `simPhase === "post_impact"`
    - `!isPredicting`
    - `prediction !== null`
    - `prediction.regime !== "Catastrophic Disruption"`
    - `prediction.largest_remnant_mass >= 0.05`
- **FR-6.2 State Transition (`chainRemnantToNextTarget`):**
  - Clamps `prediction.largest_remnant_mass` to `[0.1, 10.0]` (2 decimals) and assigns it to `target_mass`.
  - Clamps `post_impact_core_fraction` (fallback `largest_remnant_iron_fraction`) to `[0.05, 0.95]` (2 decimals) and assigns it to `target_core_fraction`.
  - Increments `chainIndex`: `(chainIndexRef.current ?? 1) + 1` (first chained stage becomes `Chain #2`).
  - Resets `simPhase = "idle"`, `simRunId = 0`, sets `activePresetId = "custom"`, syncs URL parameters, and calls `runPrediction(nextInput, false, "Chain #N", nextChainNumber)`.

**Acceptance Criteria (FR-6):**
- [ ] `Chain Remnant → Next Target` never appears during `Catastrophic Disruption` or when `largest_remnant_mass < 0.05 M⊕`.
- [ ] Selecting a canonical preset or clicking `Reset` clears `chainIndex` back to `null`.

---

### 5.7 FR-7: NASA Exoplanet Archive Integration (`backend/exoplanets.py`, `ExoplanetModal.tsx`)
- **FR-7.1 Backend TAP Query & Caching:**
  - Queries `https://exoplanetarchive.ipac.caltech.edu/TAP/sync` with ADQL:
    `select top 1000 pl_name,hostname,pl_bmasse,pl_rade,pl_orbper,sy_dist,discoverymethod,disc_year from pscomppars where default_flag=1 and pl_bmasse is not null and pl_bmasse > 0 and pl_bmasse <= 20 order by pl_bmasse asc`
  - Timeout: `12 s`; in-memory TTL cache: `3600 s` (`EXOPLANET_CACHE_TTL_SEC`).
  - On upstream failure with empty cache, returns `FALLBACK_EXOPLANETS` (6 confirmed planets: `GJ 367 b`, `Kepler-10 b`, `TRAPPIST-1 e`, `Kepler-78 b`, `LHS 1140 b`, `TOI-561 b`) with `source = "Curated NASA Exoplanet Fallback"`.
  - Computes `is_super_mercury_candidate = (density_ratio >= 1.35 and mass <= 5.0)` where `density_ratio = mass / rad^3` for `rad > 0.2`.
- **FR-7.2 Exoplanet Modal UX (`ExoplanetModal.tsx`):**
  - Accessible modal dialog (`role="dialog"`, `aria-modal="true"`, Escape-to-close, backdrop click-to-close).
  - Search input matching `pl_name`, `hostname`, or `discoverymethod` (case-insensitive).
  - Quick-lookup buttons (`Kepler-10`, `GJ 367`, `TRAPPIST-1`, `LHS 1140`), **High-Density Candidates** filter toggle, and **Clear filter** action.
  - Displays up to 100 matching rows with `Iron-Rich Candidate` pill when flagged, host star, radius (`R⊕`), period (`d`), distance (`pc`), discovery method, and planetary mass (`M⊕`).
  - Clicking a planet clamps `pl_bmasse` to `[0.1, 10.0]` for `target_mass` and sets `target_core_fraction = 0.55` if `is_super_mercury_candidate` is `true`.

**Acceptance Criteria (FR-7):**
- [ ] If NASA TAP API is unreachable or times out, `/exoplanets` still returns HTTP `200` with the 6-planet fallback list rather than failing with HTTP `500`.
- [ ] Selecting `GJ 367 b` sets `target_mass = 0.63` and `target_core_fraction = 0.55`.

---

### 5.8 FR-8: TreeSHAP Explainability & Core Enrichment (`ParameterAttributionCard.tsx`, `CoreEnrichmentMeter.tsx`)
- **FR-8.1 TreeSHAP Attribution Card:**
  - Displays top 5 entries from `prediction.feature_attributions` sorted by `abs(contribution_pct)` descending.
  - Positive contributions render `#0071E3` bars with `+` prefix; negative contributions render `#AEAEB2` bars.
  - Bar width scales relative to `maxAbs` contribution (`clamp(4%, 100%)`).
- **FR-8.2 Core Enrichment Meter:**
  - Displays `post_impact_core_fraction` as `% Fe` alongside delta vs. `initialCoreFraction` (`+X.X% Δ` or `-X.X% Δ`).
  - Renders a vertical tick marker at `55%` (`Super-Mercury threshold (55% Z_lr)`).
  - Switches progress bar fill to amber/orange gradient (`from-[#FF9F0A] to-[#FF6B2B]`) and badge to **Super-Mercury Candidate** when `super_mercury_candidate === true`; otherwise renders `#30B0C7` and **Standard Core**.

---

### 5.9 FR-9: URL State Synchronization & Sharing (`presets.ts`, `CopyShareLinkButton.tsx`)
- **FR-9.1 Query Parameter Parsing & Sync:**
  - On mount, `useCollisionSimulation` parses `window.location.search` via `parseParamsFromSearch`, clamping each present key (`m1`, `m2`, `v`, `angle`, `inc`, `tobl`, `pobl`, `spin`, `z1`, `z2`) to `PARAM_BOUNDS`.
  - If query parameters exist on load, matches against fetched presets via `findMatchingPresetId` (`eps = 1e-4`) or sets `activePresetId = "custom"`, and immediately runs initial `/predict`.
  - Whenever slider state settles (no active `requestAnimationFrame` interpolation), `syncUrlWithParams` updates the browser URL via `window.history.replaceState`.
- **FR-9.2 Share Link Clipboard Copy:**
  - `CopyShareLinkButton` writes the full URL via `navigator.clipboard.writeText` with a `document.execCommand("copy")` textarea fallback, showing `Link Copied!` confirmation for `2000 ms`.

---

### 5.10 FR-10: CSV Export (`DashboardPage.tsx`)
- **FR-10.1 Client-Side CSV Generation:**
  - Disabled when `history.length === 0`.
  - Generates UTF-8 CSV named `orbital-impact-runs-YYYY-MM-DD.csv` with 22 columns:
    `Timestamp`, `Scenario`, `Target_Mass_M_earth`, `Projectile_Mass_M_earth`, `Impact_Velocity_kms`, `Impact_Angle_deg`, `Orbital_Inclination_deg`, `Target_Obliquity_deg`, `Projectile_Obliquity_deg`, `Target_Spin_Crit`, `Target_Core_Fraction`, `Projectile_Core_Fraction`, `Regime`, `Largest_Remnant_M_earth`, `Second_Remnant_M_earth`, `Debris_Fraction`, `Post_Impact_Core_Fraction`, `Net_Angular_Momentum_Ratio`, `Super_Mercury_Candidate`, `Escape_Velocity_kms`, `Normalized_Velocity_v_vesc`, `Impact_Parameter_b`.
  - Properly escapes double quotes inside `Scenario` (`""`) and revokes the created object URL immediately after triggering download.

---

## 6. Astrophysical Physics, Data Pipeline & ML Specification

### 6.1 SPH Training Datasets (`backend/train.py`)
The offline pipeline downloads and merges three datasets from `https://raw.githubusercontent.com/JingyaoDOU/PlanetCollisionDataset`:
1. `datasetL.csv` (canonical giant-impact suite)
2. `datasetC.csv` (composition / core-varied suite)
3. `datasetS.csv` (spin-varied suite)

- **Fallback Branch Resolution:** Checks `master` then `main` branches; skips individual fetch failures only if at least one dataset is available locally in `backend/data/`.
- **Required Columns:** `M_tar`, `gamma`, `b`, `v_mutual`, `targ_ratio_lr`, `imp_ratio_slr`. Rows with missing or non-numeric required columns are dropped.
- **Optional Column Normalization & Defaults:**
  - `target_core_fraction`: Resolved from `("target_core_fraction", "ztarg", ...)` → clipped `[0.05, 0.95]`, default `0.3`.
  - `projectile_core_fraction`: Resolved from `("projectile_core_fraction", "zimp", "ztarg")` → clipped `[0.05, 0.95]`, default `0.3`.
  - `target_spin_crit`: Resolved from `("target_spin_crit", "spin_speed", ...)` → clipped `[-1.0, 1.0]`, default `0.0`.
  - `spin_orbit_alignment`: Resolved from `("spin_orbit_alignment",)` → clipped `[-1.0, 1.0]`, default `1.0`.
  - `post_impact_core_fraction`: Resolved from `post_impact_core_fraction` or `Z_lr`, falling back to `target_core_fraction`, clipped `[0.0, 1.0]`.

### 6.2 Ground-Truth Target Derivation (`backend/train.py`)

#### Collision Regime Labeling (`classify_collision_regime`)
Evaluated in strict priority order:
1. **Perfect Merger:** `targ_ratio_lr > 1.0 + 0.5 * gamma` AND `imp_ratio_slr < 0.1`
2. **Hit-and-Run:** `imp_ratio_slr >= 0.5` AND `targ_ratio_lr >= 0.8`
3. **Catastrophic Disruption:** `targ_ratio_lr < 0.5`
4. **Partial Accretion:** All remaining cases

#### Continuous Regression Targets (`TARGET_COLUMNS`)
1. `largest_remnant_mass = targ_ratio_lr * M_tar`
2. `second_remnant_mass = imp_ratio_slr * (gamma * M_tar)`
3. `debris_mass_fraction = clip(1.0 - ((largest_remnant_mass + second_remnant_mass) / (M_tar * (1.0 + gamma))), 0.0, 1.0)`
4. `post_impact_core_fraction = clip(Z_lr_or_fallback, 0.0, 1.0)`

### 6.3 Model Architectures & Hyperparameters
- **Data Split:** 80% train / 20% validation stratified by `collision_regime` (`RANDOM_STATE = 42`).
- **Regime Classifier (`XGBClassifier`):**
  - `n_estimators = 300`
  - `max_depth = 6`
  - `learning_rate = 0.06`
  - `subsample = 0.9`
  - `colsample_bytree = 0.9`
  - `objective = "multi:softprob"`
  - `eval_metric = "mlogloss"`
- **Remnant & Core Regressor (`XGBRegressor`):**
  - `n_estimators = 350`
  - `max_depth = 6`
  - `learning_rate = 0.05`
  - `subsample = 0.9`
  - `colsample_bytree = 0.9`
  - `tree_method = "hist"`
  - `multi_strategy = "one_output_per_tree"`
- **Explainability:** `shap.TreeExplainer(classifier)` serialized to `backend/models/explainer.joblib`.

### 6.4 Persisted Validation Benchmarks (`backend/models/metrics.json`)
Trained timestamp: `2026-12-13T17:57:42.321572+00:00`

| Metric | Value | Scope |
|---|---|---|
| **Total Merged Dataset Rows** | `20,842` | `datasetC.csv`, `datasetL.csv`, `datasetS.csv` |
| **Training Rows** | `16,673` | 80% stratified split |
| **Validation Rows** | `4,169` | 20% stratified split |
| **Regime Classification Accuracy** | **`0.967378` (`96.74%`)** | 4 classes (`Catastrophic Disruption`, `Hit-and-Run`, `Partial Accretion`, `Perfect Merger`) |
| **Mean Regression $R^2$** | **`0.896107`** | Uniform average across 4 targets |
| **$R^2$ — `largest_remnant_mass`** | `0.979989` | Earth masses ($M_{\oplus}$) |
| **$R^2$ — `second_remnant_mass`** | `0.834700` | Earth masses ($M_{\oplus}$) |
| **$R^2$ — `debris_mass_fraction`** | `0.994015` | Dimensionless `[0, 1]` |
| **$R^2$ — `post_impact_core_fraction`** | `0.775726` | Dimensionless `[0, 1]` |

### 6.5 Runtime Physics Transformations (`backend/main.py`)
At inference time (`POST /predict`), user inputs are transformed into the 8-element `float32` feature vector `[m_tar, gamma, b, v_mutual, z_targ, z_imp, effective_spin, spin_orbit_alignment]`:

1. **Mutual Escape Velocity (`EARTH_ESCAPE_VELOCITY_KMS = 11.186`):**
   $$v_{\text{esc}} = 11.186 \sqrt{\frac{M_{\text{tar}} + M_{\text{imp}}}{M_{\text{tar}}^{1/3} + M_{\text{imp}}^{1/3}}}$$
2. **Dimensionless Impact Kinematics:**
   $$\gamma = \frac{M_{\text{imp}}}{M_{\text{tar}}}, \quad b = \sin(\text{radians}(\theta)), \quad v_{\text{mutual}} = \frac{v_{\text{imp}}}{v_{\text{esc}}}$$
3. **3D Spin-Orbit Coupling:**
   $$\text{alignment} = \text{clip}\Big(\cos(\text{obl}_{\text{tar}} - i) \cdot \big(0.85 + 0.15\cos(\text{obl}_{\text{imp}} - i)\big), -1.0, 1.0\Big)$$
   $$\text{effective\_spin} = \text{clip}(\Omega_{\text{tar}} \cdot \text{alignment}, -1.0, 1.0)$$
4. **Post-Impact Core Fraction & Super-Mercury Detection:**
   $$\Delta Z_{\text{shift}} = (Z_{\text{imp}} - Z_{\text{tar}}) \cdot \frac{\gamma}{1 + \gamma} \cdot (1 - 0.5 b)$$
   $$Z_{\text{post}} = \text{clip}(\text{base\_}Z_{\text{lr}} + \Delta Z_{\text{shift}}, 0.0, 1.0)$$
   - `super_mercury_candidate = round(Z_post, 6) > 0.55`
5. **Net Angular Momentum Ratio:**
   $$\frac{L_{\text{net}}}{L_{\text{crit}}} = \frac{\gamma}{(1 + \gamma)^2} b \, v_{\text{mutual}} \cos(i) + 0.35 \, \Omega_{\text{tar}} \cos(\text{obl}_{\text{tar}} - i)$$
6. **Extrapolation Flag:**
   - `is_extrapolated = (gamma > 1.0) or (v_mutual > 25.0)`

---
## 7. Backend API Contract & Schema Reference

### 7.1 Service Initialization & Middleware (`backend/main.py`)
- **Framework:** FastAPI (`title="Orbital Impact API"`, `version="1.0.0"`).
- **Lifespan Hook:** `load_artifacts(app)` loads `regime_classifier.joblib`, `remnant_regressor.joblib`, `label_encoder.joblib`, `explainer.joblib` (with runtime `shap.TreeExplainer` fallback if absent), and `metrics.json` into `app.state`.
- **CORS Configuration:** Reads `ALLOWED_ORIGINS` env var (comma-separated, defaulting to `*`). Sets `allow_credentials = ("*" not in allowed_origins)`, `allow_methods=["*"]`, `allow_headers=["*"]`.

### 7.2 `GET /health`
Returns service readiness, dataset provenance, row count, and validation metrics.

- **Success Response (`200 OK`):**
```json
{
  "status": "ok",
  "dataset_source": "Jingyao Dou et al. SPH Planetary Collision Dataset",
  "row_count": 20842,
  "validation_metrics": {
    "validation_accuracy": 0.967378,
    "r2_scores": {
      "overall_mean": 0.896107,
      "largest_remnant_mass": 0.979989,
      "second_remnant_mass": 0.8347,
      "debris_mass_fraction": 0.994015,
      "post_impact_core_fraction": 0.775726
    },
    "train_row_count": 16673,
    "validation_row_count": 4169,
    "regime_classes": [
      "Catastrophic Disruption",
      "Hit-and-Run",
      "Partial Accretion",
      "Perfect Merger"
    ],
    "dataset_files": ["datasetC.csv", "datasetL.csv", "datasetS.csv"],
    "trained_at_utc": "2026-12-13T17:57:42.321572+00:00"
  }
}
```
- **Error Response (`503 Service Unavailable`):** Returned if `app.state.metrics` is not initialized.

### 7.3 `GET /presets`
Returns the 4 canonical collision scenarios defined in `CURATED_PRESETS`.

| Preset ID | Name | `target_mass` | `projectile_mass` | `impact_velocity_kms` | `impact_angle_deg` |
|---|---|---|---|---|---|
| `theia-impact` | Theia Impact (Moon Formation) | `0.9` | `0.13` | `11.5` | `45.0` |
| `mercury-mantle-stripping` | Mercury Mantle Stripping | `0.11` | `0.04` | `32.0` | `34.0` |
| `super-earth-disruption` | Super-Earth Catastrophic Disruption | `4.5` | `2.2` | `48.0` | `12.0` |
| `gentle-accretion` | Gentle Protoplanetary Accretion | `0.4` | `0.15` | `7.5` | `22.0` |

All presets default advanced fields to `orbital_inclination_deg=0.0`, `target_obliquity_deg=0.0`, `projectile_obliquity_deg=0.0`, `target_spin_crit=0.0`, `target_core_fraction=0.3`, `projectile_core_fraction=0.3`.

### 7.4 `GET /exoplanets`
Fetches confirmed low-mass exoplanets ($\le 20\,M_{\oplus}$) from the NASA Exoplanet Archive (`pscomppars`) or the 6-planet offline fallback.

- **Query Parameters:**
  - `search: str | None` — optional case-insensitive substring filter across `pl_name`, `hostname`, and `discoverymethod`.
  - `limit: int = 250` — clamped server-side to `[1, 1000]`.
- **Response Model (`ExoplanetsResponse`):**
  - `source: str` (`"NASA Exoplanet Archive (pscomppars)"` or `"Curated NASA Exoplanet Fallback"`)
  - `cached: bool`
  - `count: int`
  - `exoplanets: list[ExoplanetRecord]` (`pl_name`, `hostname`, `pl_bmasse`, `pl_rade`, `pl_orbper`, `sy_dist`, `discoverymethod`, `disc_year`, `is_super_mercury_candidate`)

### 7.5 `POST /predict`
Transforms physical, compositional, and 3D spin-orbit parameters into SPH features, executes XGBoost inference + TreeSHAP attribution, and returns full diagnostics.

- **Request Schema (`PredictRequest`):**
```json
{
  "target_mass": 0.9,
  "projectile_mass": 0.13,
  "impact_velocity_kms": 11.5,
  "impact_angle_deg": 45.0,
  "orbital_inclination_deg": 0.0,
  "target_obliquity_deg": 0.0,
  "projectile_obliquity_deg": 0.0,
  "target_spin_crit": 0.0,
  "target_core_fraction": 0.3,
  "projectile_core_fraction": 0.3
}
```
- **Validation Rules (Pydantic v2):**
  - `target_mass`: `> 0.0` and `<= 50.0`
  - `projectile_mass`: `> 0.0` and `<= 50.0`
  - `impact_velocity_kms`: `> 0.0` and `<= 200.0`
  - `impact_angle_deg`: `>= 0.0` and `<= 90.0`
  - `orbital_inclination_deg`: `>= -90.0` and `<= 90.0` (nullable → `0.0`)
  - `target_obliquity_deg`, `projectile_obliquity_deg`: `>= 0.0` and `<= 180.0` (nullable → `0.0`)
  - `target_spin_crit`: `>= -1.0` and `<= 1.0` (nullable → `0.0`), with optional legacy alias `spin_rate`
  - `target_core_fraction`, `projectile_core_fraction`: `>= 0.05` and `<= 0.95` (nullable → `0.3`), with optional legacy alias `initial_core_fraction`
- **Response Schema (`PredictResponse`):**
  - `regime: str`
  - `regime_probabilities: dict[str, float]` (rounded to 6 decimals)
  - `largest_remnant_mass: float` ($\ge 0$, rounded to 6 decimals)
  - `second_remnant_mass: float` ($\ge 0$, rounded to 6 decimals)
  - `debris_mass_fraction: float` (`[0, 1]`, rounded to 6 decimals)
  - `post_impact_core_fraction: float` (`[0, 1]`, rounded to 6 decimals)
  - `largest_remnant_iron_fraction: float` (backward-compatible alias matching `post_impact_core_fraction`)
  - `super_mercury_candidate: bool`
  - `net_angular_momentum_ratio: float`
  - `escape_velocity_kms: float`
  - `v_mutual: float`
  - `impact_parameter_b: float`
  - `gamma: float`
  - `is_extrapolated: bool`
  - `feature_attributions: list[FeatureAttribution]` (`feature`, `label`, `contribution_pct`, `shap_value`, sorted by `abs(contribution_pct)` descending)
- **Error Responses:**
  - `422 Unprocessable Entity` on invalid bounds/types.
  - `503 Service Unavailable` if ML models are uninitialized.

---

## 8. Frontend Architecture, State Machine & Component Specifications

### 8.1 Directory & Module Inventory (`/frontend/src`)
| File | Responsibility |
|---|---|
| `main.tsx` | React 18 root mount |
| `App.tsx` | `BrowserRouter`, global `Navbar`, `/` and `/dashboard` route definitions |
| `index.css` | CSS variables, SF Pro base styles, `.apple-bento`, `.apple-pill-primary`, `.apple-slider` |
| `types/api.ts` | TypeScript interfaces matching backend Pydantic models |
| `lib/api.ts` | `fetchHealth`, `fetchPresets`, `predictCollision`, `fetchExoplanets` using `VITE_API_URL` |
| `lib/physics.ts` | Client-side `computeMutualEscapeVelocity` and `computeNormalizedVelocity` for 60 fps crosshair |
| `lib/presets.ts` | `PARAM_BOUNDS`, `DEFAULT_COMPLEX_ANGLES`, `PRESET_SHORT_LABELS`, URL parsing & serialization |
| `hooks/useCollisionSimulation.ts` | Central simulation controller, preset cubic interpolation, `AbortController`, remnant chaining |
| `components/layout/Navbar.tsx` | Sticky frosted-glass navigation bar with smooth section scrolling |
| `components/three/HeroOrbShowcase.tsx` | Studio-lit 3D landing hero planet + companion orbit + `CanvasErrorBoundary` |
| `components/three/CollisionViewport3D.tsx` | Deep-obsidian 3D orbital collision simulator with Cutaway View & 160-particle debris |
| `components/physics/PhaseSpacePlot.tsx` | Live responsive SVG Leinhardt–Stewart phase-space plot |
| `components/lab/CollisionLab.tsx` | Embedded Collision Lab UI + `SliderRow` export + 3-card Bento telemetry |
| `components/lab/AdvancedAnglesSection.tsx` | Collapsible 6-slider drawer for 3D inclination, obliquities, spin rate, and iron cores |
| `components/lab/CoreEnrichmentMeter.tsx` | Iron-core fraction meter with 55% Super-Mercury marker and pre/post delta |
| `components/lab/ParameterAttributionCard.tsx` | Top-5 TreeSHAP signed impact bar visualization |
| `components/lab/CopyShareLinkButton.tsx` | Deep-link URL copy CTA with clipboard fallback and 2s confirmation |
| `components/ExoplanetModal.tsx` | Accessible NASA Exoplanet Archive search, filter, and import modal |
| `pages/LandingPage.tsx` | Editorial hero, Collision Lab, and `#phase-physics` storytelling band |
| `pages/DashboardPage.tsx` | Mission Control sidebar, KPI strip, 60/40 workspace, chaining, run history & CSV export |

### 8.2 Simulation State Machine (`useCollisionSimulation.ts`)

```mermaid
stateDiagram-v2
    [*] --> Idle: Mount / Hydration (GET /presets, /health, initial POST /predict)
    Idle --> Idle: selectPreset() -> 420ms rAF interpolation + preview POST /predict
    Idle --> Idle: updateParam() -> cancel rAF, set "custom", simPhase="idle"
    Idle --> Approaching: simulateImpact() / reloadParamsAndSimulate() -> POST /predict ok
    Approaching --> PostImpact: 3D elapsed >= approachDuration -> onPhaseChange("post_impact")
    PostImpact --> Idle: chainRemnantToNextTarget() -> promote M_lr & Z_post, Chain #N
    PostImpact --> Idle: resetSimulation() / updateParam() / selectPreset()
    PostImpact --> Approaching: simulateImpact() / Replay
```

#### Key Concurrency & Lifecycle Guarantees
- **Request Cancellation:** Every `runPrediction()` call aborts any in-flight `predictCollision` request via `predictAbortRef.current?.abort()`, ignoring `AbortError` so rapid clicks or reloads never overwrite newer results with stale responses.
- **Animation Cancellation:** Manual `updateParam()`, `reloadParamsAndSimulate()`, `chainRemnantToNextTarget()`, and `simulateImpact()` (when a preset interpolation is mid-flight) immediately cancel pending `requestAnimationFrame` interpolation handles.
- **Latest-Value Refs:** Uses `presetsRef`, `paramsRef`, `predictionRef`, `activePresetIdRef`, and `chainIndexRef` inside `useCallback` handlers so callbacks remain referentially stable while reading fresh state.

### 8.3 URL Query Parameter Mapping (`frontend/src/lib/presets.ts`)
| Query Key | Field | Bounds | Decimals |
|---|---|---|---|
| `m1` | `target_mass` | `[0.1, 10.0]` | `2` |
| `m2` | `projectile_mass` | `[0.01, 5.0]` | `2` |
| `v` | `impact_velocity_kms` | `[5.0, 60.0]` | `1` |
| `angle` | `impact_angle_deg` | `[0, 90]` | `0` |
| `inc` | `orbital_inclination_deg` | `[-90, 90]` | `0` |
| `tobl` | `target_obliquity_deg` | `[0, 180]` | `0` |
| `pobl` | `projectile_obliquity_deg` | `[0, 180]` | `0` |
| `spin` | `target_spin_crit` | `[-1.0, 1.0]` | `2` |
| `z1` | `target_core_fraction` | `[0.05, 0.95]` | `2` |
| `z2` | `projectile_core_fraction` | `[0.05, 0.95]` | `2` |

---
### 8.4 Detailed Frontend & Backend Module Specifications

#### 8.4.1 `frontend/src/lib/api.ts` — HTTP Client Specification
- **Base URL Resolution:** Reads `import.meta.env.VITE_API_URL || "http://localhost:8000"`, stripping any trailing slash via `.replace(/\/$/, "")`.
- **Shared Fetch Wrapper (`requestJson<T>`):**
  - Automatically sets `"Content-Type": "application/json"` while preserving caller-provided headers and `AbortSignal`.
  - On non-2xx responses (`!response.ok`), reads `await response.text()` and throws `new Error(\`API \${response.status}: \${detail}\`)` so callers surface server validation or `503` details cleanly.
- **Exported Functions:**
  - `fetchHealth(signal?: AbortSignal): Promise<HealthResponse>` → `GET /health`
  - `fetchPresets(signal?: AbortSignal): Promise<PresetsResponse>` → `GET /presets`
  - `predictCollision(payload: PredictRequest, signal?: AbortSignal): Promise<PredictResponse>` → `POST /predict`
  - `fetchExoplanets(search?: string, signal?: AbortSignal): Promise<ExoplanetsResponse>` → `GET /exoplanets` (appending `?search=...` only when non-empty after trim)

#### 8.4.2 `frontend/src/lib/physics.ts` — Client-Side Escape Velocity Helper
- **Constant:** `EARTH_ESCAPE_VELOCITY_KMS = 11.186`
- **`computeMutualEscapeVelocity(mTar, mImp)`:**
  - Applies defensive floor `Math.max(0.001, m)` on both masses to prevent division by zero or `NaN` during edge manipulations.
  - Evaluates `11.186 * Math.sqrt((safeTar + safeImp) / (Math.cbrt(safeTar) + Math.cbrt(safeImp)))`, matching `backend/main.py:compute_mutual_escape_velocity`.
- **`computeNormalizedVelocity(mTar, mImp, velocityKms)`:**
  - Returns `velocityKms / computeMutualEscapeVelocity(mTar, mImp)` for instantaneous 60 fps updates in `PhaseSpacePlot.tsx`.

#### 8.4.3 `frontend/src/lib/presets.ts` — Bounds, Defaults & URL Codec
- **Default Complex Angles (`DEFAULT_COMPLEX_ANGLES`):**
  - `orbital_inclination_deg: 0`
  - `target_obliquity_deg: 0`
  - `projectile_obliquity_deg: 0`
  - `target_spin_crit: 0`
  - `target_core_fraction: 0.3`
  - `projectile_core_fraction: 0.3`
- **Preset Short Labels (`PRESET_SHORT_LABELS`):**
  - Maps API preset IDs to compact pill titles (`theia-impact` → `Theia Impact`, `mercury-mantle-stripping` → `Mercury Strip`, `super-earth-disruption` → `Super-Earth`, `gentle-accretion` → `Gentle Merger`) with fallback `preset.name.split(" (")[0]`.
- **URL Codec Edge-Case Handling:**
  - `parseQueryFloat`: Returns `null` when missing, empty after `.trim()`, or `!Number.isFinite(parsed)`.
  - `resolveBounded`: Clamps numeric query values to `[min, max]` and rounds to `bounds.decimals`; preserves `fallbackValue` when absent or invalid.
  - `syncUrlWithParams`: No-ops during SSR (`typeof window === "undefined"`) and skips `window.history.replaceState` if `nextUrl === window.location.href`.
  - `findMatchingPresetId`: Compares all 10 parameters against `presets` using tolerance `eps = 1e-4`, returning `"custom"` if any field differs.

#### 8.4.4 `frontend/src/components/lab/SliderRow` (`CollisionLab.tsx`)
- **Props:** `id`, `label`, `value`, `min`, `max`, `step`, `unit`, `decimals`, `onChange`.
- **Behavior:**
  - Computes fill percentage `pct = clamp(((value - min) / (max - min)) * 100, 0, 100)` and binds `--range-progress: ${pct}%` CSS custom property for live `#0071E3` track fill.
  - Renders accessible `<label htmlFor={id}>` paired with `tabular-nums` current value + unit and min/max scale captions below the track.

#### 8.4.5 `frontend/src/components/lab/AdvancedAnglesSection.tsx`
- **Props:** `idPrefix` (`"lab"` on `/` or `"dash"` on `/dashboard` to guarantee unique DOM IDs), `params`, `onUpdateParam`.
- **State:** Local `isOpen` boolean (`false` by default so the drawer begins collapsed).
- **Behavior:**
  - Uses Framer Motion `<AnimatePresence initial={false}>` with `height: 0 -> "auto"` (`duration: 0.28`, `ease: [0.22, 1, 0.36, 1]`) and rotating chevron (`0deg -> 180deg`).
  - Converts iron-core fractions (`0.05`–`0.95`) into user-friendly percentage sliders (`5%`–`95%`, step `5%`) while displaying the normalized decimal in parentheses (e.g., `30% (0.30)`).
  - Formats signed orbital inclination (`+15°`, `0°`, `-30°`) and signed spin rate (`+0.50`, `0.00`, `-0.50`).

#### 8.4.6 `frontend/src/components/lab/CoreEnrichmentMeter.tsx`
- **Props:** `ironFraction: number | null`, `initialCoreFraction?: number` (default `0.3`), `isSuperMercury: boolean`, `compact?: boolean`.
- **Calculations:**
  - `pct = clamp(ironFraction * 100, 0, 100)` when non-null.
  - `deltaPct = (ironFraction - initialCoreFraction) * 100`, formatted with explicit `+` or `-` sign and `% Δ` suffix.
- **Visual Indicators:**
  - Displays status pill: `Super-Mercury Candidate` (with `#FF9500` indicator dot and amber border) vs. `Standard Core` (white pill).
  - Displays `55%` vertical marker line (`left: 55%`) across the track and axis legend (`0% Fe (Silicate)`, `55% Super-Mercury`, `100% Core`).

#### 8.4.7 `frontend/src/components/lab/ParameterAttributionCard.tsx`
- **Props:** `attributions: FeatureAttribution[] | undefined`, `regime: string | undefined`.
- **Behavior:**
  - Slices top 5 attributions (`attributions?.slice(0, 5)`).
  - Computes `maxAbs = max(1, ...items.map(i => abs(i.contribution_pct)))` so bar lengths remain normalized cleanly even when all SHAP contributions are small.
  - Renders empty-state prompt (`Run a simulation to inspect per-parameter SHAP impact.`) before first prediction arrives.

#### 8.4.8 `frontend/src/components/lab/CopyShareLinkButton.tsx`
- **Props:** `params: PredictRequest`, `className?: string`.
- **Behavior:**
  - Calls `syncUrlWithParams(params)` and `buildShareUrl(params)` on click before copying.
  - Cleans up active `2000 ms` timeout on unmount to avoid React state updates on unmounted components.
  - Uses `aria-live="polite"` so screen readers announce the `"Link Copied!"` state change.

#### 8.4.9 `frontend/src/components/three/HeroOrbShowcase.tsx`
- **Scene Composition:**
  - `PlanetarySystem` wrapped in `@react-three/drei`'s `<Float speed={1.5} rotationIntensity={0.08} floatIntensity={0.22}>` and tilted `[0.18, -0.3, 0.12]`.
  - Procedural `1024 × 512` `CanvasTexture` combining polar ice-slate gradients (`#E2E8F0` → `#1E4E8C` → `#153E75`), 6 elliptical silicate/basaltic continents, and 36 atmospheric cloud streaks.
  - Three-point studio lighting: `ambientLight` (`0.8`), key `directionalLight` at `[5, 6, 5]` (`intensity=2.15`, `castShadow`), cool rim `directionalLight` at `[-6, 1.5, -4]` (`#CFE4FF`), and soft bottom fill `pointLight` (`#F5F5F7`).
  - `ContactShadows` grounding the floating orb against the `#FFFFFF` canvas.

#### 8.4.10 `frontend/src/components/three/CollisionViewport3D.tsx`
- **Responsive Camera Framing:**
  - On mount, checks container aspect ratio `size.width / size.height`; if `< 1.15` (mobile/portrait screens), scales `camera.position.z = 9.6 * (1.15 / max(0.7, aspect))` once so the full approach arc remains visible without clipping.
- **Deterministic Debris Field (`debrisSeeds`):**
  - Uses Fibonacci sphere distribution (`phi = i * 137.508 deg`, `cosTheta = 1 - ((i + 0.5) / 160) * 2`) across `DEBRIS_COUNT = 160` particles so debris clouds look physically isotropic yet remain deterministic across renders without `Math.random()` flicker.
- **Delta Clamping:**
  - Clamps frame delta `dt = Math.min(delta, 0.05)` inside `useFrame` so background tab throttling never causes projectile tunneling past contact.
- **Error Boundary:**
  - `ViewportErrorBoundary` catches WebGL context creation failures and displays `WebGL viewport unavailable in this browser context.` on `#0B0D14`.

---

## 9. Visual Design System & Accessibility Requirements

### 9.1 Color Palette & Surface Tokens (`index.css`, `tailwind.config.ts`)
| Token Name | Hex / Value | Usage |
|---|---|---|
| `--bg-canvas` / `canvas` | `#FFFFFF` | Primary page canvas (`LandingPage`, `DashboardPage` main workspace) |
| `--surface-bento` / `bento` | `#F5F5F7` | Elevated Bento cards, left inspector sidebar, modal header/footer, segmented control track |
| `--border-hairline` / `hairline` | `#D2D2D7` / `rgba(0,0,0,0.06)` / `rgba(0,0,0,0.08)` | Card borders, table dividers, plot gridlines, navbar bottom edge |
| `--text-primary` / `ink.primary` | `#1D1D1F` | Headings, KPI values, slider labels, active nav links |
| `--text-secondary` / `ink.secondary` | `#6E6E73` | Subtitles, axis labels, table timestamps, inactive nav links |
| `--accent-blue` / `apple.blue` | `#0071E3` | Primary pill CTAs, active slider tracks, Phase Plot crosshair, SHAP positive bars |
| `--accent-blue-hover` | `#0077ED` | Hover state for primary Apple pill CTAs |
| **3D Viewport Obsidian** | `#0B0D14` | Deep-space background for `CollisionViewport3D` inside `rounded-3xl` frame |
| **Frosted Glass Header** | `bg-white/75 backdrop-blur-xl` | Sticky 48px `Navbar` |

### 9.2 Semantic Regime Color System
Consistent across `CollisionLab`, `DashboardPage`, `CollisionViewport3D`, and `PhaseSpacePlot`:

| Regime | Accent Color | Badge / Pill Styling | Phase Plot Fill |
|---|---|---|---|
| **Perfect Merger** | `#34C759` (Text `#248A3D` / `#1F7A35`) | `bg-[#34C759]/12 border-[#34C759]/25` | `rgba(52, 199, 89, 0.12)` |
| **Partial Accretion** | `#0071E3` (Text `#0071E3` / `#005BB5`) | `bg-[#0071E3]/12 border-[#0071E3]/25` | `rgba(0, 113, 227, 0.12)` |
| **Hit-and-Run** | `#FF9F0A` (Text `#B25000` / `#A85A00`) | `bg-[#FF9F0A]/14 border-[#FF9F0A]/30` | `rgba(255, 159, 10, 0.12)` |
| **Catastrophic Disruption** | `#FF3B30` (Text `#D70015` / `#C41E16`) | `bg-[#FF3B30]/12 border-[#FF3B30]/25` | `rgba(255, 59, 48, 0.12)` |

### 9.3 Typography & Numeric Formatting
- **Font Stack:** `-apple-system, BlinkMacSystemFont, "SF Pro Display", "SF Pro Text", "Helvetica Neue", sans-serif` with `-webkit-font-smoothing: antialiased` and `text-rendering: optimizeLegibility`.
- **Display Tracking:** All `h1`–`h4` headings enforce `letter-spacing: -0.03em` (or `-0.02em` on compact card/KPI headings).
- **Tabular Numerals:** `.tabular-nums` (`font-variant-numeric: tabular-nums`) is mandatory on every slider readout, KPI card, table cell, phase-space coordinate pill, and CSV preview readout so numbers never jitter horizontally during `420 ms` preset animations or slider drags.

### 9.4 Bento Geometry & Precision Slider Styling
- **Bento Containers:** `rounded-3xl` (`24px`) for top-level cards and 3D viewport frames; `rounded-2xl` (`16px`) for nested diagnostic cards, KPI tiles, and tables; `rounded-full` for pills, badges, and buttons.
- **Apple Range Slider (`.apple-slider`):**
  - `4px` height track with dynamic linear gradient (`#0071E3` up to `--range-progress`, `#E5E5EA` remainder).
  - `18px × 18px` circular white thumb with subtle `rgba(0,0,0,0.12)` border and multi-layer elevation shadow; scales `1.08×` with blue ambient shadow on hover.

### 9.5 Responsive Layout Breakpoints
- **Mobile (`< 640px`):**
  - Single-column stacking across hero, Collision Lab, phase cards, KPI strip, and dashboard sidebar (sidebar renders above main workspace with `border-b`).
  - `Navbar` hides center section links (`hidden md:flex`), retaining brand logo and `Open Dashboard` pill.
  - `CollisionViewport3D` uses fixed `h-[300px]` height and zooms camera back for narrow aspect ratios.
- **Tablet (`640px – 1023px`):**
  - 2-column KPI strip (`sm:grid-cols-2`), `h-[400px]` 3D viewport, full-width segmented preset pills.
- **Desktop (`>= 1024px`, `lg` / `xl`):**
  - `/` Collision Lab uses 12-column Bento grid (`lg:col-span-4` controls + sticky `lg:col-span-8` viewport & action bar).
  - `/dashboard` locks viewport height (`lg:h-[calc(100vh-3rem)] lg:overflow-hidden`) with independent scrolling on the `280px` sidebar and main workspace, 4-column KPI strip (`xl:grid-cols-4`), and 10-column middle split (`lg:col-span-6` 3D viewport + `lg:col-span-4` analytics column).

### 9.6 Accessibility (a11y) Standards
- Semantic landmarks: `<header>`, `<main>`, `<aside>`, `<section aria-label="...">`, `<nav aria-label="Primary navigation">`.
- Explicit `<label htmlFor="...">` bindings for all core and advanced range inputs and preset `<select>`.
- Tablist semantics (`role="tablist"`, `role="tab"`, `aria-selected`) on preset switcher.
- Toggle semantics (`aria-expanded` on Advanced Angles drawer, `aria-pressed` on Cutaway View button).
- Dialog semantics (`role="dialog"`, `aria-modal="true"`, `aria-labelledby`, `autoFocus` on search input, `Escape` key handler) on `ExoplanetModal`.
- SVG `role="img"` and `aria-label` on `PhaseSpacePlot`.
- Visible keyboard focus rings (`focus-visible:ring-2 focus-visible:ring-[#0071E3]/40`).

---
## 10. Non-Functional Requirements, Deployment & CI/CD

### 10.1 Performance & Latency Requirements
| Requirement ID | Metric / Target | Specification |
|---|---|---|
| **NFR-P1** | Surrogate Inference Latency | `POST /predict` must execute XGBoost classification, 4-target regression, physics transforms, and TreeSHAP explanation in `< 50 ms` server-side after startup artifact hydration. |
| **NFR-P2** | Cold Startup Artifact Loading | Pre-trained `.joblib` files (`regime_classifier.joblib`, `remnant_regressor.joblib`, `label_encoder.joblib`, `explainer.joblib`) and `metrics.json` load once inside FastAPI `lifespan` without running `train.py` or downloading CSVs in production. |
| **NFR-P3** | 60 fps Phase-Space Tracking | `PhaseSpacePlot` crosshair movement during slider drags runs purely client-side via `computeNormalizedVelocity` without blocking on `/predict` network calls. |
| **NFR-P4** | Smooth Preset Interpolation | `selectPreset` interpolates all 10 parameters over `420 ms` using `requestAnimationFrame` cubic ease-out while issuing a single background `/predict` call for the target preset. |
| **NFR-P5** | 3D Viewport Frame Budget | `CollisionViewport3D` uses a single `InstancedMesh` (`160` dodecahedrons) rather than 160 separate React Three Fiber `<mesh>` nodes, memoizes procedural `CanvasTexture`s once per mount, and clamps `dt <= 0.05 s`. |
| **NFR-P6** | Exoplanet TAP Resilience | `GET /exoplanets` enforces a `12 s` upstream HTTP timeout, caches up to `1,000` records for `3,600 s`, and falls back seamlessly to `FALLBACK_EXOPLANETS` on network errors. |

### 10.2 Security, Validation & Reliability Requirements
| Requirement ID | Domain | Specification |
|---|---|---|
| **NFR-S1** | Input Validation | FastAPI validates all numeric bounds via Pydantic v2 `Field` constraints (`gt`, `ge`, `le`) and `before` validators; frontend enforces matching `PARAM_BOUNDS` on sliders and URL query parsing. |
| **NFR-S2** | CORS Hardening | Production deployments configure `ALLOWED_ORIGINS` as an explicit comma-separated allowlist (`allow_credentials` automatically enabled only when `"*"` is absent). |
| **NFR-S3** | Abort Safety | Frontend `useCollisionSimulation` and `ExoplanetModal` pass `AbortSignal` to all `fetch` calls and cancel pending requests on unmount or superseding user actions. |
| **NFR-S4** | WebGL Graceful Degradation | Both `HeroOrbShowcase` (`CanvasErrorBoundary`) and `CollisionViewport3D` (`ViewportErrorBoundary`) isolate Three.js runtime/context errors so UI controls and telemetry remain usable. |
| **NFR-S5** | CSV Formula & Quote Safety | `DashboardPage.exportCsv` escapes embedded double quotes (`""`) inside scenario labels before emitting RFC-4180 compatible CSV output. |

### 10.3 Containerization (`backend/Dockerfile`)
- **Base Image:** `python:3.11-slim`
- **System Dependencies:** Installs `libgomp1` (OpenMP runtime required by XGBoost on Debian slim) and clears apt lists.
- **Environment:** `PYTHONDONTWRITEBYTECODE=1`, `PYTHONUNBUFFERED=1`, `PORT=7860`.
- **Runtime Command:** `uvicorn main:app --host 0.0.0.0 --port 7860` on exposed port `7860`.
- **Dependencies (`backend/requirements.txt`):**
  - `fastapi>=0.115.0`
  - `uvicorn[standard]>=0.32.0`
  - `pydantic>=2.9.0`
  - `scikit-learn>=1.5.0`
  - `xgboost>=2.1.0`
  - `numpy>=2.0.0`
  - `pandas>=2.2.0`
  - `requests>=2.32.0`
  - `joblib>=1.4.0`
  - `shap>=0.46.0`

### 10.4 Continuous Integration (`.github/workflows/ci.yml`)
Triggered on every `push` to `main` and every `pull_request`:
1. **`backend-check` (`ubuntu-latest`, Python 3.11):**
   - Caches `pip` via `backend/requirements.txt`.
   - Installs dependencies and executes `python -c "import backend.main"`.
2. **`frontend-build` (`ubuntu-latest`, Node 20, `working-directory: frontend`):**
   - Caches `npm` via `frontend/package-lock.json`.
   - Runs `npm install`, `npx tsc --noEmit`, and `npm run build` (`tsc -b && vite build`).

### 10.5 Repository Governance & Contributor Workflow (`AGENTS.md`, `CONTRIBUTING.md`)
- **Branch Protection Discipline:** Contributors and autonomous agents must **never** commit or push directly to `main`.
- **Branch Naming Convention:**
  - Features / enhancements: `feat/issue-<number>-<short-slug>`
  - Bug fixes: `fix/issue-<number>-<short-slug>`
- **PR Linking:** Every Pull Request description must contain `Closes #<number>` so GitHub closes the corresponding issue upon merge.
- **Mandatory Pre-PR Verification Gate:**
  ```bash
  backend/.venv/bin/python -c "import backend.main"
  cd frontend && npx tsc --noEmit && npm run build
  ```
  Plus runtime verification of `GET /health`, `GET /presets`, `POST /predict`, and both `/` and `/dashboard` routes with zero browser console errors.

---

## 11. End-to-End Verification Matrix & QA Test Plan

### 11.1 Offline ML Training & Artifact Verification (`backend/train.py`)

#### QA-ML-01: Multi-Dataset Ingestion & Fallback
- **Precondition:** `backend/data/` contains `datasetL.csv`, `datasetC.csv`, `datasetS.csv` (or network access to `JingyaoDOU/PlanetCollisionDataset`).
- **Action:** Run `python backend/train.py`.
- **Expected Result:**
  - Script loads all 3 CSVs, drops invalid rows, merges `20,842` rows, prints class distribution across all 4 regimes, and exits with code `0`.
  - Saves `regime_classifier.joblib`, `remnant_regressor.joblib`, `label_encoder.joblib`, `explainer.joblib`, and `metrics.json` inside `backend/models/`.

#### QA-ML-02: Regime Classification Logic Boundary Check
- **Action:** Inspect `classify_collision_regime` across edge rows:
  1. `targ_ratio_lr = 1.15`, `gamma = 0.2`, `imp_ratio_slr = 0.05` (`1.15 > 1.1` and `0.05 < 0.1`) → `Perfect Merger`.
  2. `targ_ratio_lr = 0.85`, `imp_ratio_slr = 0.60` → `Hit-and-Run`.
  3. `targ_ratio_lr = 0.49`, `imp_ratio_slr = 0.10` → `Catastrophic Disruption`.
  4. `targ_ratio_lr = 0.75`, `imp_ratio_slr = 0.30` → `Partial Accretion`.
- **Expected Result:** Every classification matches the priority rules in Section 6.2.

#### QA-ML-03: Validation Benchmarks Persistence
- **Action:** Read `backend/models/metrics.json`.
- **Expected Result:**
  - `dataset_row_count == 20842`
  - `train_row_count + validation_row_count == 20842` (`16673 + 4169`)
  - `features` length equals `8` (`M_tar`, `gamma`, `b`, `v_mutual`, `target_core_fraction`, `projectile_core_fraction`, `target_spin_crit`, `spin_orbit_alignment`)
  - `regression_targets` length equals `4`
  - `validation_accuracy >= 0.96`

---

### 11.2 Backend API Verification (`backend/main.py` & `backend/exoplanets.py`)

#### QA-API-01: `GET /health` Nominal & Unloaded States
- **Action 1:** Start Uvicorn (`uvicorn main:app --port 8000` from `/backend`) and request `GET /health`.
- **Expected 1:** HTTP `200`, `status === "ok"`, `row_count === 20842`, `validation_metrics` includes `validation_accuracy`, `r2_scores`, `regime_classes`, `dataset_files`, `trained_at_utc`.
- **Action 2:** Test `health()` when `app.state.metrics` is missing.
- **Expected 2:** HTTP `503` with detail `"Models are not loaded."`.

#### QA-API-02: `GET /presets` Payload Integrity
- **Action:** Request `GET /presets`.
- **Expected:** HTTP `200` returning `presets` array of length `4` (`theia-impact`, `mercury-mantle-stripping`, `super-earth-disruption`, `gentle-accretion`), each with valid numeric values within `PredictRequest` bounds.

#### QA-API-03: `POST /predict` Canonical Preset Prediction
- **Action:** `POST /predict` with `theia-impact` parameters (`target_mass: 0.9`, `projectile_mass: 0.13`, `impact_velocity_kms: 11.5`, `impact_angle_deg: 45`).
- **Expected:**
  - HTTP `200`.
  - `regime` is one of the 4 valid classes; sum of `regime_probabilities` values is `~1.0`.
  - `gamma` equals `round(0.13 / 0.9, 6)` (`0.144444`).
  - `impact_parameter_b` equals `round(sin(45°), 6)` (`0.707107`).
  - `is_extrapolated === false`.
  - `post_impact_core_fraction === largest_remnant_iron_fraction`.
  - `feature_attributions` is a non-empty list sorted descending by `abs(contribution_pct)`.

#### QA-API-04: `POST /predict` Extrapolation Detection
- **Case A (High Mass Ratio):** `target_mass: 0.5`, `projectile_mass: 0.8` (`gamma = 1.6 > 1.0`).
  - **Expected:** `is_extrapolated === true`.
- **Case B (Hypervelocity):** `target_mass: 0.1`, `projectile_mass: 0.01`, `impact_velocity_kms: 200.0` (`v_mutual > 25.0`).
  - **Expected:** `is_extrapolated === true`.
- **Case C (Nominal):** `theia-impact` → `is_extrapolated === false`.

#### QA-API-05: `POST /predict` Boundary & Nullable Field Validation
- **Action 1:** Send `POST /predict` with `orbital_inclination_deg: null`, `target_core_fraction: null`.
- **Expected 1:** Pydantic `before` validators coerce them to `0.0` and `0.3`, returning HTTP `200`.
- **Action 2:** Send `target_mass: 0` or `impact_angle_deg: 95` or `target_core_fraction: 0.01`.
- **Expected 2:** HTTP `422 Unprocessable Entity`.

#### QA-API-06: `POST /predict` Legacy Alias Support
- **Action:** Send `initial_core_fraction: 0.6` and `spin_rate: -0.4` without `target_core_fraction` / `target_spin_crit`.
- **Expected:** Server uses `0.6` for `z_targ` and `-0.4` for `target_spin_crit`, returning HTTP `200`.

#### QA-API-07: `GET /exoplanets` Live, Search, Limit & Offline Fallback
- **Action 1:** `GET /exoplanets` with default parameters.
  - **Expected 1:** HTTP `200`, `count <= 250`, records sorted ascending by `pl_bmasse <= 20`.
- **Action 2:** `GET /exoplanets?search=GJ%20367&limit=10`.
  - **Expected 2:** HTTP `200`, filtered list containing `GJ 367 b` with `is_super_mercury_candidate === true`.
- **Action 3:** Simulate upstream timeout/DNS failure before cache is populated.
  - **Expected 3:** HTTP `200`, `source === "Curated NASA Exoplanet Fallback"`, `count === 6`.

---

### 11.3 Landing Page (`/`) & Embedded Collision Lab Verification

#### QA-FE-01: Initial Hydration & Above-the-Fold Stability
- **Action:** Load `/` at `1440 × 900` desktop viewport.
- **Expected:**
  - `HeroOrbShowcase` renders rotating 3D orb with orbiting companion moonlet and zero console errors.
  - Scrolling to `#collision-lab` shows `Theia Impact` selected, sliders hydrated (`0.90`, `0.13`, `11.5`, `45`), and 3 telemetry cards populated.
  - Expanding `Advanced Angles & Composition` keeps the right sticky 3D viewport and **Start Simulation** / **Reset** bar visible without vertical layout collapse.

#### QA-FE-02: Preset Switching & Interpolation Cancellation
- **Action:** Click `Super-Earth`, wait `100 ms` mid-interpolation, then immediately drag `Impact Velocity` slider.
- **Expected:**
  - `rAF` interpolation cancels immediately (`cancelAnimationFrame`), `activePresetId` becomes `"custom"`, and slider holds the user's dragged value without snapping back toward `48.0`.

#### QA-FE-03: Start Simulation & Reset Cycle
- **Action:** Click **Start Simulation**, wait for contact and `Post-Impact` phase, then click **Reset**.
- **Expected:**
  - **Start Simulation** enters `Computing Surrogate...` briefly, transitions `simPhase` through `approaching` → `post_impact`, and reveals **Replay** in the viewport.
  - **Reset** restores `simPhase = "idle"`, hides **Replay**, and re-hydrates the active preset (or `theia-impact` if custom/fallback).

---

### 11.4 3D WebGL Viewport & Cutaway Engine Verification (`CollisionViewport3D.tsx`)

#### QA-3D-01: Regime-Specific Contact Visuals
- **Perfect Merger (`Gentle Merger` preset):** Projectile coalesces smoothly into target; molten emissive glow peaks and cools; debris cloud remains hidden; accretion ring remains hidden.
- **Partial Accretion (`Theia Impact` preset):** Coalesced remnant displays rotating `#FF9F0A` torus accretion ring and `160` orbiting debris particles for `4.5 s`.
- **Hit-and-Run (`Mercury Strip` preset):** Target and projectile continue past contact along deflected vectors while leaving a fading `160`-particle wake trail.
- **Catastrophic Disruption (`Super-Earth` preset):** Target shrinks to `24%` core remnant, projectile vanishes after `0.18 s`, and `160` dodecahedron particles expand isotropically outward.

#### QA-3D-02: 3D Spin-Orbit Geometry
- **Action:** Open `Advanced Angles & Composition`, set `Orbital Inclination` to `+45°`, `Target Spin Tilt` to `60°`, `Projectile Spin Tilt` to `120°`, and `Target Spin Rate` to `-0.80`.
- **Expected:**
  - Blue `#38BDF8` approach arc tilts visibly out of the equatorial plane.
  - Cyan target polar rod tilts by `60°` and reverses spin direction; amber projectile polar rod tilts by `120°`.

#### QA-3D-03: Cutaway View & Dynamic Core Expansion
- **Action:** Enable **Cutaway View**, set `Target Iron Core` to `20%`, then run a mantle-stripping collision yielding higher `post_impact_core_fraction`.
- **Expected:**
  - Both planets switch to 3/4 cutaway shells exposing metallic iron cores and silicate mantle slice caps.
  - Iron Core / Silicate Mantle legend pill appears beneath the Cutaway button.
  - Target core mesh smoothly scales upward post-impact via `cbrt(postImpactCoreFraction)` interpolation.

#### QA-3D-04: WebGL Failure Resilience
- **Action:** Force `<Canvas>` error inside `CollisionViewport3D` or `HeroOrbShowcase`.
- **Expected:** Error boundary renders fallback UI (`WebGL viewport unavailable in this browser context.` or `OrbFallback`) without crashing the React tree.

---

### 11.5 Mission Control Dashboard (`/dashboard`) Verification

#### QA-DASH-01: Extrapolated Bounds Badge
- **Action:** Set `Target Mass = 0.20 M⊕` and `Projectile Mass = 1.00 M⊕` (`gamma = 5.0 > 1.0`), then click **Run Simulation**.
- **Expected:** `Predicted Outcome` KPI card renders the amber **Extrapolated Bounds** warning badge with tooltip `Input exceeds SPH training bounds (γ > 1.0 or v/v_esc > 25)`.

#### QA-DASH-02: NASA Exoplanet Import Workflow
- **Action:** Click **Import NASA Exoplanet**, toggle **High-Density Candidates**, type `GJ 367`, and select `GJ 367 b`.
- **Expected:**
  - Modal closes, sidebar renders `GJ 367 b` summary card, `Target Mass` updates to `0.63 M⊕`, `Target Iron Core` updates to `55%`, and URL syncs `?m1=0.63...&z1=0.55...`.

#### QA-DASH-03: Multi-Collision Remnant Chaining
- **Action:** Run `Theia Impact` on `/dashboard`, wait for `Post-Impact`, click **Chain Remnant → Next Target**, then click **Run Simulation**.
- **Expected:**
  - Sidebar pill changes from `XGBoost` to `Chain #2`.
  - `Target Mass` updates to the prior `largest_remnant_mass` (clamped `[0.1, 10.0]`) and `Target Iron Core` updates to `post_impact_core_fraction`.
  - Second simulation logs in **Simulation Run History** with a `Chain #2` badge and scenario label `Chain #2`.
  - Running `Super-Earth Catastrophic Disruption` (`Catastrophic Disruption`) hides the **Chain Remnant → Next Target** button.

#### QA-DASH-04: Run History Reload & CSV Export
- **Action:** Log 2+ simulations (including one custom or chained run), click **Reload** on an older row, then click **Export CSV**.
- **Expected:**
  - **Reload** restores all 10 parameters from that snapshot, triggers animation + `/predict`, and prepends a new entry.
  - **Export CSV** downloads `orbital-impact-runs-YYYY-MM-DD.csv` containing header + all logged rows with properly formatted numeric precision and quoted scenario names.

#### QA-DASH-05: URL Deep-Link Round-Trip & Clipboard Copy
- **Action:** Adjust sliders to custom values, click **Copy Share Link**, verify `Link Copied!` appears for 2 s, and paste the copied URL into a new browser tab.
- **Expected:**
  - New tab hydrates identical 10 slider values, sets `activePresetId = "custom"` (or matches preset if unchanged), and executes initial `/predict` automatically.

---
## 12. Agile Epic & User Story Catalog

This section translates the functional and technical requirements into an actionable product backlog organized into six Epics (`EPIC-01` through `EPIC-06`). Each User Story (`US-01` through `US-24`) maps directly to implemented capabilities in the `main` baseline (`afab340`) and defines explicit acceptance criteria for regression protection and future enhancements.

---

### EPIC-01: Editorial Landing Experience & 3D Hero Showcase
**Goal:** Deliver an approachable, Apple.com-inspired landing experience on `/` that communicates Orbital Impact's scientific value proposition and invites hands-on experimentation.

#### US-01: Frosted Glass Global Navigation
- **As a** visitor on any screen size,
- **I want** a sticky translucent navigation bar with direct jumps to `Overview`, `Collision Lab`, `Phase Physics`, and `Dashboard`,
- **So that** I can move smoothly between storytelling sections and the Mission Control workspace.
- **Priority:** P0 (Must Have)
- **Primary Files:** `frontend/src/components/layout/Navbar.tsx`, `frontend/src/App.tsx`
- **Acceptance Criteria:**
  - `Navbar` remains pinned at `top-0 z-50` with `h-12` (`48px`), `bg-white/75 backdrop-blur-xl`, and `border-b border-black/[0.08]`.
  - Clicking `Overview`, `Collision Lab`, or `Phase Physics` while on `/` smooth-scrolls to `#overview`, `#collision-lab`, or `#phase-physics`.
  - Clicking any section link while on `/dashboard` navigates to `/#<sectionId>` and scrolls smoothly to the target section.
  - The `Open Dashboard` pill CTA remains visible across mobile, tablet, and desktop breakpoints.

#### US-02: Editorial Hero Value Proposition & Scroll CTAs
- **As a** first-time visitor,
- **I want** a concise headline explaining what Orbital Impact computes and immediate CTAs to try the lab or open the dashboard,
- **So that** I understand the product in under five seconds.
- **Priority:** P0 (Must Have)
- **Primary Files:** `frontend/src/pages/LandingPage.tsx`
- **Acceptance Criteria:**
  - Hero renders `SPH-Trained Astrophysical Surrogate` eyebrow, `Planetary Collisions. Predicted in Milliseconds.` display heading (`tracking-[-0.03em]`), and concise explanatory copy.
  - Clicking **Try Collision Lab** scrolls smoothly to `#collision-lab`.
  - Clicking **Launch Full Dashboard** routes cleanly via React Router to `/dashboard`.
  - Motion entrance uses `APPLE_EASE = [0.22, 1, 0.36, 1]` without causing layout shift.

#### US-03: Studio-Lit Interactive 3D Planetary Orb
- **As a** visitor exploring the hero section,
- **I want** to drag and inspect a 3D terrestrial planet with an orbiting companion impactor,
- **So that** I experience the spatial orbital aesthetic before configuring parameters.
- **Priority:** P1 (Should Have)
- **Primary Files:** `frontend/src/components/three/HeroOrbShowcase.tsx`
- **Acceptance Criteria:**
  - `HeroOrbShowcase` generates a procedural `1024 × 512` planetary `CanvasTexture` with polar ice, continents, and cloud streaks without external image requests.
  - Companion moonlet orbits along a `1.85`-radius torus ring at steady angular velocity.
  - `OrbitControls` disables zoom and pan so vertical page scrolling over the canvas never stalls.
  - `CanvasErrorBoundary` catches WebGL errors and renders `OrbFallback`.

#### US-04: Under-the-Hood Phase Physics Educational Band
- **As an** astrophysics educator or student,
- **I want** a dedicated visual section below the Collision Lab explaining SPH surrogate modeling, Leinhardt–Stewart scaling, and real-time inference alongside a live phase-space plot,
- **So that** I can connect slider adjustments to theoretical impact boundaries.
- **Priority:** P1 (Should Have)
- **Primary Files:** `frontend/src/pages/LandingPage.tsx`, `frontend/src/components/physics/PhaseSpacePlot.tsx`
- **Acceptance Criteria:**
  - `#phase-physics` renders on a full-bleed `#F5F5F7` band separated by `border-t border-black/[0.06]`.
  - `PhaseSpacePlot` reflects the exact shared `sim.params` and `sim.prediction` state from `LandingPage`.
  - Three white rounded-3xl Bento summary cards describe `SPH Surrogate Modeling`, `Leinhardt–Stewart Scaling Laws`, and `Real-Time Inference`.

---

### EPIC-02: Interactive Collision Lab & Parameter Controls
**Goal:** Provide an intuitive, responsive parameter workbench embedded on `/` with canonical presets, precision sliders, and real-time telemetry.

#### US-05: Segmented Canonical Preset Switcher with Smooth Interpolation
- **As a** user exploring standard planetary collisions,
- **I want** a segmented pill bar of curated presets (`Theia Impact`, `Mercury Strip`, `Super-Earth`, `Gentle Merger`) that smoothly interpolates sliders when clicked,
- **So that** I can compare canonical outcomes without manually typing physical constants.
- **Priority:** P0 (Must Have)
- **Primary Files:** `frontend/src/components/lab/CollisionLab.tsx`, `frontend/src/hooks/useCollisionSimulation.ts`, `frontend/src/lib/presets.ts`
- **Acceptance Criteria:**
  - Preset tabs hydrate from `GET /presets` and fall back gracefully to `DEFAULT_PARAMS` (`theia-impact`) if `/presets` fails.
  - Selecting a preset animates all 10 numeric parameters over `420 ms` using cubic ease-out (`1 - (1 - t)^3`).
  - Moving any slider manually cancels ongoing interpolation immediately and switches the badge from `Preset` to `Custom`.

#### US-06: Core Orbital Parameter Sliders
- **As a** user configuring an impact scenario,
- **I want** tactile precision sliders for `Target Mass`, `Projectile Mass`, `Impact Velocity`, and `Impact Angle`,
- **So that** I can sweep astrophysical regimes effortlessly.
- **Priority:** P0 (Must Have)
- **Primary Files:** `frontend/src/components/lab/CollisionLab.tsx`, `frontend/src/index.css`
- **Acceptance Criteria:**
  - Each `SliderRow` binds `--range-progress` dynamically so the `#0071E3` track fill matches thumb position.
  - Numeric readouts use `.tabular-nums` and exact decimal precision (`2` for masses, `1` for velocity, `0` for angle).
  - Min and max scale labels appear below every slider track.

#### US-07: Expandable Advanced Angles & Composition Drawer
- **As a** researcher modeling 3D spin-orbit and differentiated planets,
- **I want** an expandable `Advanced Angles & Composition` drawer containing inclination, target/projectile obliquities, spin rate, and iron-core fractions,
- **So that** basic users see a clean interface while advanced users access full 3D physics.
- **Priority:** P0 (Must Have)
- **Primary Files:** `frontend/src/components/lab/AdvancedAnglesSection.tsx`
- **Acceptance Criteria:**
  - Drawer starts collapsed (`isOpen = false`) and toggles smoothly with `aria-expanded`.
  - Contains 6 compact sliders: `Orbital Inclination` (`-90°` to `+90°`), `Target Spin Tilt` (`0°` to `180°`), `Projectile Spin Tilt` (`0°` to `180°`), `Target Spin Rate` (`-1.00` to `+1.00 ω/ω_c`), `Target Iron Core` (`5%` to `95%`), and `Projectile Iron Core` (`5%` to `95%`).
  - Uses `idPrefix` (`"lab"` or `"dash"`) to avoid duplicate HTML `id` attributes.

#### US-08: Above-the-Fold Sticky 3D Viewport & Simulation Action Bar
- **As a** desktop user adjusting `Advanced Angles & Composition` in the Collision Lab,
- **I want** the right-hand 3D viewport and `Start Simulation` / `Reset` buttons to stay pinned and visible above the fold,
- **So that** I never have to scroll up and down after expanding advanced controls.
- **Priority:** P0 (Must Have)
- **Primary Files:** `frontend/src/components/lab/CollisionLab.tsx`
- **Acceptance Criteria:**
  - Right column uses `lg:sticky lg:top-20 lg:h-[calc(100vh-110px)] max-h-[680px]` with `flex-1 min-h-0` on the viewport wrapper and `shrink-0` on the control bar.
  - Expanding `Advanced Angles & Composition` in the left column does not expand or shift the right column's height.
  - `Start Simulation` displays a spinner and `Computing Surrogate...` while `isPredicting === true`.

#### US-09: Three-Card Bento Telemetry Row
- **As a** user reviewing a collision prediction on `/`,
- **I want** dedicated Bento cards for `Predicted Regime`, `Remnant Mass Breakdown`, and `Physics Diagnostics`,
- **So that** I can read probabilities, remnant masses, iron core enrichment, and dimensionless scaling in one glance.
- **Priority:** P0 (Must Have)
- **Primary Files:** `frontend/src/components/lab/CollisionLab.tsx`, `frontend/src/components/lab/CoreEnrichmentMeter.tsx`
- **Acceptance Criteria:**
  - Card A animates horizontal bars for all 4 regimes with semantic colors and bolds the winning class.
  - Card B shows `Largest Remnant`, `Second Remnant`, `Ejected Debris` (`%` and `M⊕`), and `CoreEnrichmentMeter`.
  - Card C shows `v_esc`, `v / v_esc`, `b = sin θ`, `L_net / L_crit`, and live `SPH Model Accuracy` from `/health`.

---

### EPIC-03: Real-Time 3D WebGL Collision & Cutaway Engine
**Goal:** Visualize pre-impact 3D spin-orbit geometry, regime-specific contact physics, 160-particle debris fields, and differentiated metallic iron cores.

#### US-10: Pre-Impact 3D Spin-Orbit & Trajectory Preview
- **As a** user adjusting angles and masses before clicking Start Simulation,
- **I want** the 3D scene to reflect planetary radii ($R \propto M^{1/3}$), impact offset ($b = \sin\theta$), orbital inclination arc, and tilted spin axes live,
- **So that** I can visually verify collision geometry prior to running inference.
- **Priority:** P0 (Must Have)
- **Primary Files:** `frontend/src/components/three/CollisionViewport3D.tsx`
- **Acceptance Criteria:**
  - Changing `target_mass` or `projectile_mass` scales sphere radii via `0.56 * cbrt(mass)` within clamped bounds.
  - Changing `impact_angle_deg` shifts `contactY` and updates the `#38BDF8` Bezier `<Line>` trajectory.
  - Changing `orbital_inclination_deg` tilts the approach plane around the X-axis.
  - Changing `target_obliquity_deg` or `projectile_obliquity_deg` tilts the cyan/amber polar spin-axis rods.

#### US-11: Regime-Driven Post-Impact Contact Animations
- **As a** user triggering a simulation,
- **I want** distinct visual physics for `Perfect Merger`, `Partial Accretion`, `Hit-and-Run`, and `Catastrophic Disruption`,
- **So that** the 3D outcome matches the predicted astrophysical regime.
- **Priority:** P0 (Must Have)
- **Primary Files:** `frontend/src/components/three/CollisionViewport3D.tsx`
- **Acceptance Criteria:**
  - Approach phase duration scales between `0.65 s` and `1.35 s` inversely with `impact_velocity_kms`.
  - Contact triggers `onPhaseChange("post_impact")` and an expanding `#FFD166` shockwave ring (`0.85 s`).
  - `Perfect Merger` and `Partial Accretion` coalesce bodies and cool molten glow; `Partial Accretion` adds an orbiting torus ring and `160` orbiting debris particles.
  - `Hit-and-Run` deflects both bodies along inclined trajectories with a fading debris wake.
  - `Catastrophic Disruption` shrinks the target core and blasts `160` dodecahedron debris particles outward.

#### US-12: Interactive 3/4 Cutaway Interior View
- **As a** user studying mantle stripping and Super-Mercury formation,
- **I want** a **Cutaway View** toggle in the 3D viewport that exposes each planet's metallic iron core and silicate mantle cross-section,
- **So that** I can observe pre-impact core ratios and post-impact core enrichment visually.
- **Priority:** P1 (Should Have)
- **Primary Files:** `frontend/src/components/three/CollisionViewport3D.tsx`
- **Acceptance Criteria:**
  - Clicking **Cutaway View** (`aria-pressed`) switches both spheres to `1.5π` cutaway shells with two cross-section slice caps and metallic inner cores.
  - Polar spin rotation pauses at `rotation.y = 0` while Cutaway View is active so the open quadrant always faces the viewer.
  - Post-impact target core ratio smoothly interpolates from `cbrt(initialCoreFraction)` to `cbrt(postImpactCoreFraction)`.
  - An **Iron Core / Silicate Mantle** legend pill displays when Cutaway View is active.

#### US-13: Deterministic Replay & Orbit Camera Inspection
- **As a** user analyzing a fast collision,
- **I want** to orbit/zoom the 3D camera freely and click **Replay** without waiting for another API call,
- **So that** I can inspect the impact angle and debris field from multiple viewpoints.
- **Priority:** P1 (Should Have)
- **Primary Files:** `frontend/src/components/three/CollisionViewport3D.tsx`
- **Acceptance Criteria:**
  - `OrbitControls` enables damped orbit and zoom (`minDistance=3.2`, `maxDistance=18`, `target=[-2.15, 0.35, 0]`).
  - **Replay** button appears once `simRunId > 0` and resets local `animStateRef` timer without invoking `/predict`.

---

### EPIC-04: SPH Machine Learning Surrogate & Explainability Pipeline
**Goal:** Maintain an accurate, reproducible offline SPH training pipeline and sub-50 ms FastAPI inference engine with TreeSHAP explanations.

#### US-14: Multi-Dataset SPH Ingestion & Reproducible Training
- **As an** ML engineer,
- **I want** a single script (`backend/train.py`) that fetches `datasetL.csv`, `datasetC.csv`, and `datasetS.csv`, standardizes 8 features and 4 targets, trains XGBoost models on an 80/20 stratified split, and writes metrics + TreeExplainer artifacts,
- **So that** model training is deterministic, auditable, and decoupled from API startup.
- **Priority:** P0 (Must Have)
- **Primary Files:** `backend/train.py`, `backend/models/metrics.json`
- **Acceptance Criteria:**
  - Running `python backend/train.py` uses `RANDOM_STATE = 42` and stratified split on `collision_regime`.
  - Gracefully falls back across `master`/`main` GitHub branches and local `backend/data/` files.
  - Outputs `regime_classifier.joblib`, `remnant_regressor.joblib`, `label_encoder.joblib`, `explainer.joblib`, and `metrics.json`.

#### US-15: Physics-Informed Inference & Extrapolation Guardrails
- **As an** API consumer,
- **I want** `POST /predict` to derive `v_esc`, `gamma`, `b`, `v_mutual`, `spin_orbit_alignment`, `post_impact_core_fraction`, `net_angular_momentum_ratio`, `super_mercury_candidate`, and `is_extrapolated`,
- **So that** physical consistency and out-of-distribution warnings are enforced centrally on the server.
- **Priority:** P0 (Must Have)
- **Primary Files:** `backend/main.py`
- **Acceptance Criteria:**
  - Validates bounds with Pydantic v2 (`422` on invalid inputs, `503` if models are missing).
  - Sets `is_extrapolated = True` whenever `gamma > 1.0` or `v_mutual > 25.0`.
  - Sets `super_mercury_candidate = True` whenever rounded `post_impact_core_fraction > 0.55`.

#### US-16: Per-Prediction TreeSHAP Attribution
- **As a** researcher interpreting an ML classification,
- **I want** `POST /predict` to return ranked SHAP feature attributions and `/dashboard` to render a `ParameterAttributionCard`,
- **So that** I know which physical parameters pushed the prediction toward the chosen regime.
- **Priority:** P1 (Should Have)
- **Primary Files:** `backend/main.py`, `frontend/src/components/lab/ParameterAttributionCard.tsx`
- **Acceptance Criteria:**
  - `compute_attributions` extracts class-specific SHAP values for `best_idx`, normalizes by total absolute SHAP magnitude, and sorts descending by `abs(contribution_pct)`.
  - `ParameterAttributionCard` renders up to 5 bars with signed percentage labels (`+` blue / `-` neutral gray).

---

### EPIC-05: Mission Control Dashboard, Chaining & Run History
**Goal:** Give power users a high-density `/dashboard` workspace with KPI telemetry, multi-collision chaining, session logging, and CSV export.

#### US-17: Fixed 280px Mission Control Sidebar & KPI Strip
- **As a** power user on `/dashboard`,
- **I want** a fixed `280px` left inspector sidebar and 4 top KPI cards paired with the 60/40 viewport/analytics split,
- **So that** controls, 3D visuals, phase plot, SHAP bars, and history fit cleanly in a structured Mission Control layout.
- **Priority:** P0 (Must Have)
- **Primary Files:** `frontend/src/pages/DashboardPage.tsx`
- **Acceptance Criteria:**
  - Desktop layout locks outer height (`lg:h-[calc(100vh-3rem)]`) with independent scrolling on sidebar and main canvas.
  - 4 KPI cards display `Predicted Outcome` (with optional `Extrapolated Bounds` warning), `Largest Remnant Mass`, `Ejected Debris %`, and `Energy Ratio v / v_esc`.

#### US-18: Sequential Multi-Collision Remnant Chaining
- **As a** planetary scientist modeling multi-step accretion or repeated mantle stripping,
- **I want** a one-click **Chain Remnant → Next Target** button after non-catastrophic impacts,
- **So that** the surviving largest remnant mass and post-impact core fraction become the next simulation's target planet.
- **Priority:** P1 (Should Have)
- **Primary Files:** `frontend/src/pages/DashboardPage.tsx`, `frontend/src/hooks/useCollisionSimulation.ts`
- **Acceptance Criteria:**
  - Button appears only when `simPhase === "post_impact"`, `!isPredicting`, `regime !== "Catastrophic Disruption"`, and `largest_remnant_mass >= 0.05`.
  - Clicking promotes clamped `largest_remnant_mass` to `target_mass` and clamped `post_impact_core_fraction` to `target_core_fraction`, increments `chainIndex` (`Chain #2`, `Chain #3`, ...), updates URL params, and runs a preview prediction.

#### US-19: Session Simulation Run History & One-Click Reload
- **As a** researcher running parameter sweeps,
- **I want** every triggered simulation logged automatically in a session table with a **Reload** action,
- **So that** I can compare previous runs and re-animate any prior configuration immediately.
- **Priority:** P1 (Should Have)
- **Primary Files:** `frontend/src/pages/DashboardPage.tsx`, `frontend/src/hooks/useCollisionSimulation.ts`
- **Acceptance Criteria:**
  - Only explicit simulation triggers (`isSimulatedRun === true`) append rows to `history`.
  - Each row displays timestamp, scenario name (plus `Chain #N` badge if applicable), compact physical inputs, semantic regime pill, `M_lr`, debris %, and **Reload** button.
  - Clicking **Reload** restores exact parameters + `chainIndex` and replays the 3D collision.

#### US-20: 22-Column Research CSV Export
- **As a** researcher analyzing collision sweeps in Python or Excel,
- **I want** an **Export CSV** button that downloads all session runs with full 3D angle, composition, and diagnostic columns,
- **So that** I can archive and plot results externally.
- **Priority:** P1 (Should Have)
- **Primary Files:** `frontend/src/pages/DashboardPage.tsx`
- **Acceptance Criteria:**
  - Disabled when `history.length === 0`.
  - Exports 22 columns covering timestamp, scenario, all 10 input parameters, regime, remnant masses, debris fraction, post-impact core fraction, net angular momentum ratio, Super-Mercury boolean, and dimensionless diagnostics.

---

### EPIC-06: NASA Exoplanet Archive Integration & Deep-Link Sharing
**Goal:** Connect Orbital Impact to real observational astronomy data and enable effortless reproducibility via shareable URLs.

#### US-21: Live NASA Exoplanet Archive Catalog Service
- **As a** user importing real exoplanet targets,
- **I want** the backend to fetch confirmed planets ($\le 20\,M_{\oplus}$) from the NASA Exoplanet Archive with caching and offline fallback,
- **So that** imports are fast, accurate, and resilient to external API downtime.
- **Priority:** P1 (Should Have)
- **Primary Files:** `backend/exoplanets.py`, `backend/main.py`
- **Acceptance Criteria:**
  - Queries `pscomppars` via TAP sync ADQL (`top 1000`, `default_flag=1`, `0 < pl_bmasse <= 20`).
  - Caches records in memory for `3,600 s` and reports `cached` boolean accurately.
  - Falls back to 6 curated records (`FALLBACK_EXOPLANETS`) if upstream fails while uncached.

#### US-22: Exoplanet Search, Super-Mercury Filter & Target Import Modal
- **As a** user on `/dashboard`,
- **I want** a searchable modal with quick-lookup chips and a **High-Density Candidates** filter to pick an exoplanet target,
- **So that** its mass and Super-Mercury core preset populate my simulation automatically.
- **Priority:** P1 (Should Have)
- **Primary Files:** `frontend/src/components/ExoplanetModal.tsx`, `frontend/src/pages/DashboardPage.tsx`
- **Acceptance Criteria:**
  - Supports search across `pl_name`, `hostname`, and `discoverymethod`, quick-lookup pills (`Kepler-10`, `GJ 367`, `TRAPPIST-1`, `LHS 1140`), and `High-Density Candidates` toggle.
  - Clamps `pl_bmasse` to `[0.1, 10.0]` for `target_mass` and sets `target_core_fraction = 0.55` for `is_super_mercury_candidate === true`.
  - Closes on `Escape`, backdrop click, close button, or planet selection.

#### US-23: Real-Time URL Query Parameter Synchronization
- **As a** user tweaking sliders,
- **I want** the browser URL query string to stay synchronized with all 10 parameters without adding noisy browser history entries,
- **So that** refreshing or bookmarking preserves my exact experiment.
- **Priority:** P1 (Should Have)
- **Primary Files:** `frontend/src/lib/presets.ts`, `frontend/src/hooks/useCollisionSimulation.ts`
- **Acceptance Criteria:**
  - Uses `window.history.replaceState` after interpolation settles (`animFrameRef.current === null`).
  - Parses and bounds-clamps incoming URL params (`m1`, `m2`, `v`, `angle`, `inc`, `tobl`, `pobl`, `spin`, `z1`, `z2`) on mount.

#### US-24: One-Click Share Link Clipboard Copy
- **As a** user sharing a collision setup with a colleague or class,
- **I want** a **Copy Share Link** button with immediate `Link Copied!` feedback,
- **So that** anyone opening the link reproduces my exact parameter state.
- **Priority:** P1 (Should Have)
- **Primary Files:** `frontend/src/components/lab/CopyShareLinkButton.tsx`
- **Acceptance Criteria:**
  - Copies full URL with all 10 query params via `navigator.clipboard.writeText` (or `execCommand("copy")` fallback).
  - Displays green `Link Copied!` confirmation state for `2000 ms` with `aria-live="polite"`.

---
## 13. Known Gaps, Codebase Discrepancies, Risk Register & Roadmap

### 13.1 Verified Codebase Discrepancies & Technical Debt
The following items were identified by auditing the current `main` branch (`afab340`) across `/backend`, `/frontend`, and deployment configs:

#### TD-01: Missing `exoplanets.py` in `backend/Dockerfile`
- **Observation:** `backend/main.py` imports `ExoplanetsResponse` and `fetch_nasa_exoplanets` from `exoplanets` (`backend/exoplanets.py`), whereas `backend/Dockerfile` currently runs `COPY main.py .` and `COPY models/ ./models/` without copying `exoplanets.py`.
- **Impact:** Building and running the Docker container image fails at startup with `ModuleNotFoundError: No module named 'exoplanets'`.
- **Recommended Fix:** Add `COPY exoplanets.py .` to `backend/Dockerfile` and add a Docker build + `/health` smoke check to `.github/workflows/ci.yml`.

#### TD-02: TreeSHAP `FEATURE_META` Index Alignment in `backend/main.py`
- **Observation:** The trained `XGBClassifier` in `backend/train.py` uses 8 features (`FEATURE_COLUMNS`):
  1. `M_tar`
  2. `gamma`
  3. `b`
  4. `v_mutual`
  5. `target_core_fraction`
  6. `projectile_core_fraction`
  7. `target_spin_crit`
  8. `spin_orbit_alignment`
  However, `FEATURE_META` in `backend/main.py` currently lists 6 tuples where index `5` (`"spin_rate", "Spin Rate (Ω)"`) corresponds positionally to feature index `5` (`projectile_core_fraction`), while features `6` (`effective_spin`) and `7` (`spin_orbit_alignment`) are omitted from `compute_attributions()`.
- **Impact:** `ParameterAttributionCard` misses `projectile_core_fraction` and `spin_orbit_alignment` attributions and mislabels feature index `5` (`projectile_core_fraction`) as `Spin Rate (Ω)` when `projectile_core_fraction` contributes to SHAP values.
- **Recommended Fix:** Expand `FEATURE_META` to all 8 entries in exact `FEATURE_COLUMNS` order (`M_tar`, `gamma`, `b`, `v_mutual`, `target_core_fraction`, `projectile_core_fraction`, `effective_spin`, `spin_orbit_alignment`) and normalize `denom` over all 8 SHAP values.

#### TD-03: Stale Dataset & Accuracy Copy in `LandingPage.tsx` and `README.md`
- **Observation:** `backend/models/metrics.json` reflects the upgraded multi-dataset pipeline (`20,842` merged rows across `datasetC.csv`, `datasetL.csv`, `datasetS.csv` with `96.74%` classification accuracy), whereas `LandingPage.tsx` still states `"13,000+"` / `"13,794"` and `"96.2%"`, and `README.md` still describes only `datasetL.csv` (`13,794` rows, `96.23%`).
- **Impact:** Users see `96.7% · 20,842 sims` in the live `/health` badge inside `CollisionLab.tsx` while the surrounding editorial copy states `13,794` and `96.2%`.
- **Recommended Fix:** Update `LandingPage.tsx` (or hydrate counts dynamically from `sim.health` with fallback) and refresh `README.md` architecture notes to match `metrics.json`.

#### TD-04: Ephemeral Session Run History on `/dashboard`
- **Observation:** `DashboardPage.tsx` keeps `history` strictly in component state (`useState<SimulationRunEntry[]>([])`), so refreshing `/dashboard` or navigating back from `/` clears logged simulation rows.
- **Impact:** Researchers running multi-step sweeps lose unsaved history on accidental navigation or reload.
- **Recommended Fix:** Persist capped session history (e.g., last 50 runs) in `sessionStorage` or `localStorage` with a one-click **Clear History** control.

#### TD-05: Missing Automated Pytest / Vitest Suite in CI
- **Observation:** `.github/workflows/ci.yml` verifies `import backend.main`, `npx tsc --noEmit`, and `npm run build`, but does not execute unit or integration tests (`pytest` for FastAPI endpoints/physics math or `vitest` for URL codec/physics helpers).
- **Impact:** Regressions in `classify_collision_regime`, `compute_attributions`, `parseParamsFromSearch`, or `/predict` response contracts would not be caught automatically before merge.
- **Recommended Fix:** Add `pytest` suite (`TestClient` for `/health`, `/presets`, `/exoplanets`, `/predict`) and `vitest` unit tests (`presets.ts`, `physics.ts`) to CI.

#### TD-06: Exoplanet Target Mass Clamping Beyond `10.0 M⊕`
- **Observation:** `backend/exoplanets.py` queries confirmed planets up to `pl_bmasse <= 20`, while frontend UI bounds (`PARAM_BOUNDS.target_mass`) cap sliders at `10.0 M⊕` (`DashboardPage.tsx` clamps `Math.min(10.0, ...)`).
- **Impact:** Importing a confirmed planet with mass `12 M⊕` silently clamps it to `10.00 M⊕` in the sidebar without an explicit notice badge.
- **Recommended Fix:** Either surface a subtle `"Clamped to 10.0 M⊕ slider max"` notice when `planet.pl_bmasse > 10.0` or expand `PARAM_BOUNDS.target_mass.max` to `20.0` alongside SPH bounds validation.

---

### 13.2 Project Risk Register
| Risk ID | Risk Description | Likelihood | Impact | Mitigation Strategy |
|---|---|---|---|---|
| **RSK-01** | Docker build fails due to missing `exoplanets.py` copy (`TD-01`) | High | High | Add `COPY exoplanets.py .` in `backend/Dockerfile` and run container smoke test in CI |
| **RSK-02** | NASA Exoplanet Archive TAP API experiences latency spikes or downtime | Medium | Low | 12 s request timeout, 3,600 s in-memory cache, and 6-planet `FALLBACK_EXOPLANETS` guarantee HTTP `200` |
| **RSK-03** | Client browser blocks WebGL or exhausts contexts when navigating `/` $\leftrightarrow$ `/dashboard` | Low | Medium | `CanvasErrorBoundary` and `ViewportErrorBoundary` render graceful non-WebGL fallbacks |
| **RSK-04** | XGBoost / scikit-learn / joblib artifact version skew between `train.py` and deployment | Medium | High | Pin or constrain compatible minor versions in `requirements.txt` and validate `import backend.main` + `/predict` in CI |
| **RSK-05** | Out-of-distribution user inputs ($\gamma > 1.0$ or $v / v_{\text{esc}} > 25.0$) misinterpreted as exact SPH physics | Medium | Medium | Surface `is_extrapolated` warning pill (`Extrapolated Bounds`) directly on the `Predicted Outcome` KPI card |
| **RSK-06** | Unauthenticated `CORS allow_origins=["*"]` abused in public multi-tenant deployments | Low | Medium | Configure explicit `ALLOWED_ORIGINS` env var per production deployment |

---

### 13.3 Prioritized Product Roadmap

#### Milestone v2.1 — Correctness, Packaging & Copy Alignment (Immediate)
- Fix `backend/Dockerfile` to copy `exoplanets.py` and verify container startup.
- Align `FEATURE_META` in `backend/main.py` with all 8 `FEATURE_COLUMNS` for accurate TreeSHAP attributions.
- Synchronize `LandingPage.tsx` and `README.md` statistics (`20,842` simulations, `96.7%` accuracy) with `metrics.json`.
- Display subtle clamping badge in `DashboardPage` when imported NASA exoplanets exceed `10.0 M⊕`.

#### Milestone v2.2 — Automated Testing & Session Persistence
- Add `backend/tests/test_api.py` (`pytest` + FastAPI `TestClient`) covering `/health`, `/presets`, `/exoplanets` (mocked TAP + fallback), and `/predict` physics invariants.
- Add `frontend/src/__tests__/` (`vitest`) covering `presets.ts` URL round-trips, `physics.ts` escape velocities, and CSV escaping.
- Persist `/dashboard` run history in `localStorage` with a **Clear History** action and **JSON Export** alongside CSV.

#### Milestone v3.0 — Advanced Astrophysics & Comparative Workflows
- **Side-by-Side Scenario Diff:** Compare two simulation runs (e.g., prograde vs. retrograde spin or head-on vs. grazing) in a dual-viewport or overlay Phase Plot mode.
- **Batch Parameter Sweep Runner:** Allow CSV/range sweeps over $(\theta, v_{\text{imp}})$ to render custom 2D heatmaps of remnant mass and Super-Mercury probability.
- **Regime Regressor Uncertainty Bands:** Quantile XGBoost intervals or conformal bounds displayed alongside point predictions for `largest_remnant_mass` and `post_impact_core_fraction`.

---

## Appendix A: Complete Repository File & Symbol Reference

This appendix catalogs every tracked source, configuration, and model artifact file in the repository along with its exact exported symbols and responsibilities.

### A.1 Root & CI/CD Configuration Files
1. **`.gitignore`**
   - Excludes Python virtual environments (`.venv/`), caches (`__pycache__/`), raw downloaded SPH CSVs (`backend/data/`), frontend `node_modules/`, `dist/`, `.env`, and local editor files.
2. **`AGENTS.md`**
   - Repository rules enforced for autonomous agents and contributors:
     - Branching policy: Never commit/push directly to `main`; use `feat/issue-<number>-<slug>` or `fix/issue-<number>-<slug>`.
     - PR policy: Include `Closes #<number>`.
     - UI policy: Preserve Apple.com Light Mode palette (`#FFFFFF`, `#F5F5F7`, `#D2D2D7`, `#1D1D1F`, `#6E6E73`, `#0071E3`) and `#0B0D14` 3D canvas framing.
     - Pre-PR Verification Gate: `backend/.venv/bin/python -c "import backend.main"` and `cd frontend && npx tsc --noEmit && npm run build`.
3. **`CONTRIBUTING.md`**
   - Contributor onboarding guide detailing issue assignment, branch naming, local backend/frontend smoke tests, and PR checklist.
4. **`README.md`**
   - Project overview, Mermaid system architecture and runtime sequence diagrams, local setup instructions, and Docker deployment commands.
5. **`.github/ISSUE_TEMPLATE/feature_request.md`**
   - GitHub issue template (`[Feat]: `) embedding the required contributor workflow checklist, motivation, proposed implementation, and acceptance criteria.
6. **`.github/workflows/ci.yml`**
   - GitHub Actions workflow (`CI`) defining two parallel jobs (`backend-check` on Python 3.11 and `frontend-build` on Node 20) triggered on pushes to `main` and all pull requests.

---

### A.2 Backend Files (`/backend`)
1. **`backend/main.py`**
   - **Constants:** `BASE_DIR`, `MODELS_DIR`, `DATASET_SOURCE`, `EARTH_ESCAPE_VELOCITY_KMS = 11.186`, `CURATED_PRESETS` (4 presets), `FEATURE_META`.
   - **Pydantic Models:** `PredictRequest`, `FeatureAttribution`, `PredictResponse`, `PresetScenario`, `PresetsResponse`, `HealthResponse`.
   - **Functions:**
     - `load_artifacts(app: FastAPI) -> None`: Loads joblib models, explainer, and `metrics.json` into `app.state`.
     - `lifespan(app: FastAPI)`: FastAPI async lifespan manager invoking `load_artifacts`.
     - `compute_mutual_escape_velocity(m_tar: float, m_imp: float) -> float`: Earth-density scaled escape velocity.
     - `health() -> HealthResponse`: `GET /health` handler.
     - `get_exoplanets(search: str | None = None, limit: int = 250) -> ExoplanetsResponse`: `GET /exoplanets` handler.
     - `presets() -> PresetsResponse`: `GET /presets` handler.
     - `compute_attributions(explainer, classifier, features: np.ndarray, class_idx: int) -> list[FeatureAttribution]`: TreeSHAP extractor and percentage normalizer.
     - `predict(payload: PredictRequest) -> PredictResponse`: `POST /predict` inference pipeline.
2. **`backend/exoplanets.py`**
   - **Constants:** `NASA_TAP_SYNC_URL`, `EXOPLANET_CACHE_TTL_SEC = 3600`, `_CACHE`, `FALLBACK_EXOPLANETS` (6 records).
   - **Pydantic Models:** `ExoplanetRecord`, `ExoplanetsResponse`.
   - **Functions:**
     - `_safe_float(val: Any) -> float | None`: Filters `None`, empty strings, `NaN`, and `Inf`.
     - `fetch_nasa_exoplanets(search: str | None = None, limit: int = 250) -> ExoplanetsResponse`: Queries NASA TAP sync endpoint with 12 s timeout, populates TTL cache, filters by substring, and falls back gracefully.
3. **`backend/train.py`**
   - **Constants:** `DATASET_FILENAMES`, `DATASET_BRANCHES`, `DATASET_BASE_URL`, `DEFAULT_CORE_FRACTION = 0.3`, `DEFAULT_SPIN_RATE = 0.0`, `DEFAULT_ALIGNMENT_COS = 1.0`, `REQUIRED_COLUMNS`, `FEATURE_COLUMNS`, `TARGET_COLUMNS`, `RANDOM_STATE = 42`.
   - **Functions:**
     - `_candidate_urls_for_file(filename: str) -> list[str]`
     - `download_dataset(url: str | None = None, dest: Path = DATASET_PATH) -> Path`
     - `download_datasets(data_dir: Path = DATA_DIR, filenames: Sequence[str] = DATASET_FILENAMES) -> list[Path]`
     - `classify_collision_regime(row: pd.Series) -> str`
     - `_extract_numeric_with_default(df: pd.DataFrame, candidate_columns: Sequence[str], default_value: float) -> pd.Series`
     - `_prepare_single_dataframe(raw_df: pd.DataFrame, source_name: str) -> pd.DataFrame`
     - `load_and_prepare_data(dataset_paths: Path | Sequence[Path] | None = None) -> pd.DataFrame`
     - `train_and_save_models(df: pd.DataFrame, models_dir: Path = MODELS_DIR) -> dict`
     - `main() -> None`
4. **`backend/models/*`**
   - `regime_classifier.joblib`: Trained 4-class `XGBClassifier`.
   - `remnant_regressor.joblib`: Trained 4-output `XGBRegressor`.
   - `label_encoder.joblib`: Fitted `LabelEncoder` mapping class indices `[0..3]` to string labels.
   - `explainer.joblib`: Fitted `shap.TreeExplainer` wrapping `regime_classifier.joblib`.
   - `metrics.json`: JSON summary of dataset row counts, file list, feature names, target names, regime classes, validation accuracy, per-target $R^2$, and UTC timestamp.
5. **`backend/requirements.txt` & `backend/Dockerfile`**
   - Python runtime dependencies and Debian `python:3.11-slim` container definition exposing port `7860`.

---

### A.3 Frontend Files (`/frontend`)
1. **Configuration & Styling:**
   - `frontend/package.json` & `frontend/package-lock.json`: Dependencies (`react`, `react-dom`, `react-router-dom`, `framer-motion`, `lucide-react`, `three`, `@react-three/fiber`, `@react-three/drei`) and scripts (`dev`, `build`, `preview`).
   - `frontend/.env.example`: Documents `VITE_API_URL=http://localhost:8000`.
   - `frontend/index.html`: Document title `"Orbital Impact — Prediction of Planetary Collisions"`, `scroll-smooth`, `#FFFFFF` body.
   - `frontend/tailwind.config.ts`: Custom `canvas`, `bento`, `hairline`, `ink`, `apple` colors, SF Pro font stack, `-0.03em` display letter-spacing.
   - `frontend/postcss.config.js`, `frontend/tsconfig.json`, `frontend/tsconfig.node.json`, `frontend/vite.config.ts`, `frontend/src/vite-env.d.ts`: Build and TypeScript configuration.
   - `frontend/src/index.css`: CSS custom properties and `.apple-slider` styling.
2. **Application Shell & Routing:**
   - `frontend/src/main.tsx`: React root mount.
   - `frontend/src/App.tsx`: `BrowserRouter`, `Navbar`, `/` (`LandingPage`), `/dashboard` (`DashboardPage`).
   - `frontend/src/components/layout/Navbar.tsx`: Sticky frosted header with cross-route anchor scrolling.
3. **Types, Libraries & Hooks:**
   - `frontend/src/types/api.ts`: `PredictRequest`, `FeatureAttribution`, `PredictResponse`, `PresetScenario`, `PresetsResponse`, `HealthResponse`, `ExoplanetRecord`, `ExoplanetsResponse`.
   - `frontend/src/lib/api.ts`: `fetchHealth`, `fetchPresets`, `predictCollision`, `fetchExoplanets`.
   - `frontend/src/lib/physics.ts`: `computeMutualEscapeVelocity`, `computeNormalizedVelocity`.
   - `frontend/src/lib/presets.ts`: `PARAM_BOUNDS`, `DEFAULT_COMPLEX_ANGLES`, `PRESET_SHORT_LABELS`, `getPresetShortLabel`, `parseParamsFromSearch`, `buildShareUrl`, `syncUrlWithParams`, `findMatchingPresetId`.
   - `frontend/src/hooks/useCollisionSimulation.ts`: `DEFAULT_PARAMS`, `SimulationPhase`, `UseCollisionSimulationOptions`, `useCollisionSimulation`, `CollisionSimulationController`.
4. **Feature Components & Pages:**
   - `frontend/src/components/three/HeroOrbShowcase.tsx`: Hero 3D planetary system and fallback.
   - `frontend/src/components/three/CollisionViewport3D.tsx`: Main 3D collision simulator, spin-orbit vectors, cutaway core visualization, and 160-particle debris cloud.
   - `frontend/src/components/physics/PhaseSpacePlot.tsx`: Responsive SVG Leinhardt–Stewart phase-space plot.
   - `frontend/src/components/lab/CollisionLab.tsx`: `SliderRow` and `CollisionLab` embedded workbench.
   - `frontend/src/components/lab/AdvancedAnglesSection.tsx`: Collapsible 6-slider spin-orbit & iron-core drawer.
   - `frontend/src/components/lab/CoreEnrichmentMeter.tsx`: Iron-core enrichment progress bar with 55% Super-Mercury marker.
   - `frontend/src/components/lab/ParameterAttributionCard.tsx`: Top-5 TreeSHAP bar chart card.
   - `frontend/src/components/lab/CopyShareLinkButton.tsx`: Clipboard share link pill button.
   - `frontend/src/components/ExoplanetModal.tsx`: NASA Exoplanet Archive search & import modal.
   - `frontend/src/pages/LandingPage.tsx`: `/` editorial showcase page.
   - `frontend/src/pages/DashboardPage.tsx`: `/dashboard` Mission Control page with KPI strip, remnant chaining, run history, and CSV export.

---
## Appendix B: Complete Data Dictionary, API Schemas, CSV Columns & Phase-Space Geometry

### B.1 `PredictRequest` Field-by-Field Specification (`backend/main.py`, `frontend/src/types/api.ts`)

| Field Name | Type | Required | API Bounds | UI Bounds | Default | Unit / Meaning |
|---|---|---|---|---|---|---|
| `target_mass` | `float` | Yes | `> 0.0, <= 50.0` | `[0.10, 10.0]` | `0.9` | Target planet mass in Earth masses ($M_{\oplus}$) |
| `projectile_mass` | `float` | Yes | `> 0.0, <= 50.0` | `[0.01, 5.0]` | `0.13` | Impactor (projectile) mass in Earth masses ($M_{\oplus}$) |
| `impact_velocity_kms` | `float` | Yes | `> 0.0, <= 200.0` | `[5.0, 60.0]` | `11.5` | Relative impact speed at contact ($\text{km/s}$) |
| `impact_angle_deg` | `float` | Yes | `[0.0, 90.0]` | `[0, 90]` | `45.0` | Impact angle $\theta$ (`0°` head-on to `90°` grazing) |
| `orbital_inclination_deg` | `float` | No | `[-90.0, 90.0]` | `[-90, 90]` | `0.0` | Orbital inclination $i$ tilting the incoming trajectory plane around X-axis |
| `target_obliquity_deg` | `float` | No | `[0.0, 180.0]` | `[0, 180]` | `0.0` | Target axial spin tilt relative to orbital reference normal ($\text{deg}$) |
| `projectile_obliquity_deg` | `float` | No | `[0.0, 180.0]` | `[0, 180]` | `0.0` | Projectile axial spin tilt relative to orbital reference normal ($\text{deg}$) |
| `target_spin_crit` | `float` | No | `[-1.0, 1.0]` | `[-1.00, 1.00]` | `0.0` | Target pre-impact spin rate as fraction of breakup spin $\Omega / \Omega_{\text{crit}}$ |
| `target_core_fraction` | `float` | No | `[0.05, 0.95]` | `[0.05, 0.95]` | `0.3` | Target iron-core mass fraction ($Z_{\text{tar}}$) |
| `projectile_core_fraction` | `float` | No | `[0.05, 0.95]` | `[0.05, 0.95]` | `0.3` | Projectile iron-core mass fraction ($Z_{\text{imp}}$) |
| `initial_core_fraction` | `float \| null` | No | `[0.05, 0.95]` | N/A (API alias) | `null` | Legacy/optional override for `target_core_fraction` when provided |
| `spin_rate` | `float \| null` | No | `[-1.0, 1.0]` | N/A (API alias) | `null` | Legacy/optional override for `target_spin_crit` when provided |

---

### B.2 `PredictResponse` & `FeatureAttribution` Field-by-Field Specification

| Field Name | Type | Range / Values | Precision | Description |
|---|---|---|---|---|
| `regime` | `string` | `Perfect Merger`, `Partial Accretion`, `Hit-and-Run`, `Catastrophic Disruption` | Exact label | Argmax predicted collision regime from `XGBClassifier` + `LabelEncoder` |
| `regime_probabilities` | `Record<string, number>` | Keys = 4 regime classes, values `[0, 1]` | `6` decimals | Softmax probabilities summing to `~1.0` |
| `largest_remnant_mass` | `number` | `>= 0.0` | `6` decimals | Predicted largest surviving body mass $M_{\text{lr}}$ ($M_{\oplus}$) |
| `second_remnant_mass` | `number` | `>= 0.0` | `6` decimals | Predicted second-largest surviving body mass $M_{\text{slr}}$ ($M_{\oplus}$) |
| `debris_mass_fraction` | `number` | `[0.0, 1.0]` | `6` decimals | Fraction of total colliding mass ejected as unbound debris |
| `post_impact_core_fraction` | `number` | `[0.0, 1.0]` | `6` decimals | Predicted iron-core mass fraction of largest remnant ($Z_{\text{lr}}$) |
| `largest_remnant_iron_fraction` | `number` | `[0.0, 1.0]` | `6` decimals | Compatibility alias equal to `post_impact_core_fraction` |
| `super_mercury_candidate` | `boolean` | `true \| false` | Boolean | `true` if `round(post_impact_core_fraction, 6) > 0.55` |
| `net_angular_momentum_ratio` | `number` | Signed float | `6` decimals | Combined orbital + spin angular momentum ratio ($L_{\text{net}} / L_{\text{crit}}$) |
| `escape_velocity_kms` | `number` | `> 0.0` | `6` decimals | Mutual escape velocity $v_{\text{esc}}$ ($\text{km/s}$) |
| `v_mutual` | `number` | `> 0.0` | `6` decimals | Dimensionless impact velocity ratio $v_{\text{imp}} / v_{\text{esc}}$ |
| `impact_parameter_b` | `number` | `[0.0, 1.0]` | `6` decimals | Dimensionless impact parameter $b = \sin(\theta)$ |
| `gamma` | `number` | `> 0.0` | `6` decimals | Impactor-to-target mass ratio $M_{\text{imp}} / M_{\text{tar}}$ |
| `is_extrapolated` | `boolean` | `true \| false` | Boolean | `true` when `gamma > 1.0` or `v_mutual > 25.0` |
| `feature_attributions` | `FeatureAttribution[]` | Sorted by `abs(contribution_pct)` desc | `2` / `6` dec | Per-feature TreeSHAP explanations for the winning class |

#### `FeatureAttribution` Object Fields
| Field | Type | Description |
|---|---|---|
| `feature` | `string` | Machine identifier (`M_tar`, `gamma`, `b`, `v_mutual`, `core_fraction`, `spin_rate`) |
| `label` | `string` | Human-readable label rendered in `ParameterAttributionCard` |
| `contribution_pct` | `number` | Signed percentage `(shap_value / sum(abs(shap_values))) * 100`, rounded to 2 decimals |
| `shap_value` | `number` | Raw TreeSHAP log-odds/margin contribution for `best_idx`, rounded to 6 decimals |

---

### B.3 Supporting Endpoint Schemas (`HealthResponse`, `PresetScenario`, `ExoplanetRecord`)

#### `HealthResponse` (`GET /health`)
| Field | Type | Description |
|---|---|---|
| `status` | `string` | `"ok"` when all required artifacts are loaded in `app.state` |
| `dataset_source` | `string` | `"Jingyao Dou et al. SPH Planetary Collision Dataset"` |
| `row_count` | `number` | Total merged training+validation rows (`20842`) |
| `validation_metrics.validation_accuracy` | `number` | Classifier holdout accuracy (`0.967378`) |
| `validation_metrics.r2_scores.overall_mean` | `number` | Uniform average $R^2$ across all 4 regression outputs (`0.896107`) |
| `validation_metrics.r2_scores.largest_remnant_mass` | `number` | Validation $R^2$ for largest remnant mass (`0.979989`) |
| `validation_metrics.r2_scores.second_remnant_mass` | `number` | Validation $R^2$ for second remnant mass (`0.8347`) |
| `validation_metrics.r2_scores.debris_mass_fraction` | `number` | Validation $R^2$ for debris mass fraction (`0.994015`) |
| `validation_metrics.r2_scores.post_impact_core_fraction` | `number` | Validation $R^2$ for post-impact core fraction (`0.775726`) |
| `validation_metrics.train_row_count` | `number` | Training row count (`16673`) |
| `validation_metrics.validation_row_count` | `number` | Validation row count (`4169`) |
| `validation_metrics.regime_classes` | `string[]` | Sorted class labels from `LabelEncoder.classes_` |
| `validation_metrics.dataset_files` | `string[]` | Source CSV filenames (`["datasetC.csv", "datasetL.csv", "datasetS.csv"]`) |
| `validation_metrics.trained_at_utc` | `string` | ISO-8601 UTC timestamp of model training run |

#### `ExoplanetRecord` (`GET /exoplanets`)
| Field | Type | Nullable | Precision / Filter | Description |
|---|---|---|---|---|
| `pl_name` | `string` | No | Non-empty trimmed | Confirmed planet identifier (e.g., `GJ 367 b`) |
| `hostname` | `string` | No | Non-empty trimmed | Host star name (e.g., `GJ 367`) |
| `pl_bmasse` | `number` | No | `(0, 20.0]`, 4 dec | Planet mass in Earth masses ($M_{\oplus}$) |
| `pl_rade` | `number \| null` | Yes | 3 decimals | Planet radius in Earth radii ($R_{\oplus}$) |
| `pl_orbper` | `number \| null` | Yes | 4 decimals | Orbital period in days (`d`) |
| `sy_dist` | `number \| null` | Yes | 2 decimals | Distance from Earth in parsecs (`pc`) |
| `discoverymethod` | `string \| null` | Yes | Trimmed string | Discovery technique (e.g., `Transit`, `Radial Velocity`) |
| `disc_year` | `number \| null` | Yes | Integer | Discovery year |
| `is_super_mercury_candidate` | `boolean` | No | Boolean | `true` when `pl_rade > 0.2`, `mass / rad^3 >= 1.35`, and `mass <= 5.0` |

---

### B.4 22-Column CSV Export Dictionary (`DashboardPage.tsx:exportCsv`)
File naming convention: `orbital-impact-runs-YYYY-MM-DD.csv`

| Column # | Exact CSV Header | Format / Rounding | Source Expression | Description |
|---|---|---|---|---|
| 1 | `Timestamp` | Locale `HH:MM:SS` | `item.timestamp` | Local time when simulation completed |
| 2 | `Scenario` | Quoted CSV string | `item.source` (`""`-escaped) | Preset name, `"Custom Run"`, `"Reloaded Run"`, or `"Chain #N"` |
| 3 | `Target_Mass_M_earth` | `toFixed(3)` | `item.inputs.target_mass` | Target mass in $M_{\oplus}$ |
| 4 | `Projectile_Mass_M_earth` | `toFixed(3)` | `item.inputs.projectile_mass` | Impactor mass in $M_{\oplus}$ |
| 5 | `Impact_Velocity_kms` | `toFixed(2)` | `item.inputs.impact_velocity_kms` | Impact speed in $\text{km/s}$ |
| 6 | `Impact_Angle_deg` | `toFixed(1)` | `item.inputs.impact_angle_deg` | Impact angle $\theta$ in degrees |
| 7 | `Orbital_Inclination_deg` | `toFixed(1)` | `item.inputs.orbital_inclination_deg` | Orbital inclination $i$ in degrees |
| 8 | `Target_Obliquity_deg` | `toFixed(1)` | `item.inputs.target_obliquity_deg` | Target axial tilt in degrees |
| 9 | `Projectile_Obliquity_deg` | `toFixed(1)` | `item.inputs.projectile_obliquity_deg` | Projectile axial tilt in degrees |
| 10 | `Target_Spin_Crit` | `toFixed(2)` | `item.inputs.target_spin_crit` | Target pre-impact spin fraction $\Omega / \Omega_{\text{crit}}$ |
| 11 | `Target_Core_Fraction` | `toFixed(2)` | `item.inputs.target_core_fraction` | Target initial iron core fraction |
| 12 | `Projectile_Core_Fraction` | `toFixed(2)` | `item.inputs.projectile_core_fraction` | Projectile initial iron core fraction |
| 13 | `Regime` | Quoted CSV string | `item.result.regime` | Predicted collision regime label |
| 14 | `Largest_Remnant_M_earth` | `toFixed(4)` | `item.result.largest_remnant_mass` | Predicted largest remnant mass ($M_{\oplus}$) |
| 15 | `Second_Remnant_M_earth` | `toFixed(4)` | `item.result.second_remnant_mass` | Predicted second remnant mass ($M_{\oplus}$) |
| 16 | `Debris_Fraction` | `toFixed(4)` | `item.result.debris_mass_fraction` | Predicted debris fraction `[0, 1]` |
| 17 | `Post_Impact_Core_Fraction` | `toFixed(4)` | `post_impact_core_fraction ?? largest_remnant_iron_fraction` | Predicted post-impact iron core fraction |
| 18 | `Net_Angular_Momentum_Ratio` | `toFixed(4)` | `item.result.net_angular_momentum_ratio` | Net angular momentum ratio $L_{\text{net}} / L_{\text{crit}}$ |
| 19 | `Super_Mercury_Candidate` | `"true" \| "false"` | `item.result.super_mercury_candidate` | Super-Mercury threshold flag ($Z_{\text{post}} > 0.55$) |
| 20 | `Escape_Velocity_kms` | `toFixed(3)` | `item.result.escape_velocity_kms` | Mutual escape velocity ($\text{km/s}$) |
| 21 | `Normalized_Velocity_v_vesc` | `toFixed(4)` | `item.result.v_mutual` | Dimensionless impact velocity $v / v_{\text{esc}}$ |
| 22 | `Impact_Parameter_b` | `toFixed(4)` | `item.result.impact_parameter_b` | Impact parameter $b = \sin\theta$ |

---

### B.5 Leinhardt–Stewart Phase-Space Polygon Coordinates (`PhaseSpacePlot.tsx`)
SVG viewBox: `680 × 380`, padding `left: 64`, `right: 28`, `top: 24`, `bottom: 52`, X domain `[0°, 90°]`, Y domain `[0.5×, 7.5×]`.

| Regime Polygon | Vertex List `(angle_deg, v / v_esc)` | Fill Color | Label Anchor `(angle_deg, v / v_esc)` |
|---|---|---|---|
| **Perfect Merger** | `(0, 0.5)`, `(55, 0.5)`, `(55, 1.02)`, `(30, 1.15)`, `(0, 1.38)` | `rgba(52, 199, 89, 0.12)` | `(16, 0.88)` |
| **Partial Accretion** | `(0, 1.38)`, `(30, 1.15)`, `(55, 1.02)`, `(55, 1.25)`, `(34, 1.55)`, `(34, 3.05)`, `(15, 2.55)`, `(0, 2.25)` | `rgba(0, 113, 227, 0.12)` | `(17, 1.85)` |
| **Hit-and-Run** | `(34, 1.55)`, `(55, 1.25)`, `(55, 1.02)`, `(55, 0.5)`, `(90, 0.5)`, `(90, 6.4)`, `(60, 4.9)`, `(34, 3.05)` | `rgba(255, 159, 10, 0.12)` | `(64, 2.45)` |
| **Catastrophic Disruption** | `(0, 2.25)`, `(15, 2.55)`, `(34, 3.05)`, `(60, 4.9)`, `(90, 6.4)`, `(90, 7.5)`, `(0, 7.5)` | `rgba(255, 59, 48, 0.12)` | `(28, 5.4)` |

---

### B.6 3D Viewport Physics & Rendering Constants (`CollisionViewport3D.tsx`, `HeroOrbShowcase.tsx`)

| Constant / Parameter | Value / Formula | Component | Purpose |
|---|---|---|---|
| `DEBRIS_COUNT` | `160` | `CollisionViewport3D` | Number of instanced dodecahedron particles in accretion/wake/disruption clouds |
| `rTarget` | `clamp(0.56 * cbrt(target_mass), 0.3, 1.2)` | `CollisionViewport3D` | Cube-root visual radius for target planet |
| `rProjectile` | `clamp(0.56 * cbrt(projectile_mass), 0.16, 0.94)` | `CollisionViewport3D` | Cube-root visual radius for projectile planet |
| `approachDuration` | `clamp(1.35 - (v_kms - 5) * 0.011, 0.65, 1.35)` | `CollisionViewport3D` | Speed-scaled approach flight duration (seconds) |
| `contactY` | `sin(impactAngleRad) * (rTarget + rProjectile) * 0.9` | `CollisionViewport3D` | Vertical impact offset matching $b = \sin\theta$ |
| `contactPos` | `[-(rTarget * 0.42), contactY, 0]` | `CollisionViewport3D` | 3D surface contact coordinates |
| `targetSpinSpeed` | `0.15 + (target_spin_crit ?? 0) * 2.5` | `CollisionViewport3D` | Polar angular velocity ($\text{rad/s}$) when not in cutaway mode |
| `coreRatio` | `clamp(cbrt(coreFraction), 0.28, 0.95)` | `CollisionViewport3D` | Volumetric radius ratio of metallic iron core inside silicate shell |
| `Stars` | `radius=45, depth=25, count=1200, factor=2.2` | `CollisionViewport3D` | Deep-space starfield backdrop |
| `OrbitControls` (Collision) | `target=[-2.15, 0.35, 0]`, `minDistance=3.2`, `maxDistance=18` | `CollisionViewport3D` | Camera framing and zoom bounds |
| `OrbitControls` (Hero) | `enableZoom=false`, `enablePan=false`, polar `[0.28π, 0.68π]` | `HeroOrbShowcase` | Prevents scroll-jacking while allowing orbital drag inspection |

---
## Appendix C: Canonical Presets & NASA Exoplanet Fallback Reference Catalog

### C.1 Curated Astrophysical Presets (`backend/main.py:CURATED_PRESETS`)

#### Preset 1: `theia-impact` — Theia Impact (Moon Formation)
- **Description:** `Proto-Earth (0.9 M_earth) vs. Mars-sized Theia (0.13 M_earth) at 11.5 km/s and 45 deg.`
- **Short Label:** `Theia Impact`
- **Core Parameters:**
  - `target_mass`: `0.9 M⊕`
  - `projectile_mass`: `0.13 M⊕`
  - `impact_velocity_kms`: `11.5 km/s`
  - `impact_angle_deg`: `45.0°`
- **Default 3D & Composition Parameters:**
  - `orbital_inclination_deg`: `0.0°`
  - `target_obliquity_deg`: `0.0°`
  - `projectile_obliquity_deg`: `0.0°`
  - `target_spin_crit`: `0.0`
  - `target_core_fraction`: `0.3`
  - `projectile_core_fraction`: `0.3`
- **Exact Derived Physics:**
  - `gamma` = `0.13 / 0.9` = `0.144444`
  - `impact_parameter_b` = `sin(45°)` = `0.707107`
  - `escape_velocity_kms` = `11.186 * sqrt((0.9 + 0.13) / (0.9^(1/3) + 0.13^(1/3)))` ≈ `9.336 km/s`
  - `v_mutual` = `11.5 / 9.336` ≈ `1.232×`
  - `is_extrapolated`: `false`

#### Preset 2: `mercury-mantle-stripping` — Mercury Mantle Stripping
- **Description:** `Proto-Mercury (0.11 M_earth) struck by a 0.04 M_earth impactor at 32 km/s and 34 deg.`
- **Short Label:** `Mercury Strip`
- **Core Parameters:**
  - `target_mass`: `0.11 M⊕`
  - `projectile_mass`: `0.04 M⊕`
  - `impact_velocity_kms`: `32.0 km/s`
  - `impact_angle_deg`: `34.0°`
- **Default 3D & Composition Parameters:**
  - `orbital_inclination_deg`: `0.0°`
  - `target_obliquity_deg`: `0.0°`
  - `projectile_obliquity_deg`: `0.0°`
  - `target_spin_crit`: `0.0`
  - `target_core_fraction`: `0.3`
  - `projectile_core_fraction`: `0.3`
- **Exact Derived Physics:**
  - `gamma` = `0.04 / 0.11` = `0.363636`
  - `impact_parameter_b` = `sin(34°)` = `0.559193`
  - `escape_velocity_kms` = `11.186 * sqrt((0.11 + 0.04) / (0.11^(1/3) + 0.04^(1/3)))` ≈ `4.790 km/s`
  - `v_mutual` = `32.0 / 4.790` ≈ `6.681×`
  - `is_extrapolated`: `false`

#### Preset 3: `super-earth-disruption` — Super-Earth Catastrophic Disruption
- **Description:** `Two super-Earths (4.5 M_earth and 2.2 M_earth) colliding at 48 km/s and 12 deg.`
- **Short Label:** `Super-Earth`
- **Core Parameters:**
  - `target_mass`: `4.5 M⊕`
  - `projectile_mass`: `2.2 M⊕`
  - `impact_velocity_kms`: `48.0 km/s`
  - `impact_angle_deg`: `12.0°`
- **Default 3D & Composition Parameters:**
  - `orbital_inclination_deg`: `0.0°`
  - `target_obliquity_deg`: `0.0°`
  - `projectile_obliquity_deg`: `0.0°`
  - `target_spin_crit`: `0.0`
  - `target_core_fraction`: `0.3`
  - `projectile_core_fraction`: `0.3`
- **Exact Derived Physics:**
  - `gamma` = `2.2 / 4.5` = `0.488889`
  - `impact_parameter_b` = `sin(12°)` = `0.207912`
  - `escape_velocity_kms` = `11.186 * sqrt((4.5 + 2.2) / (4.5^(1/3) + 2.2^(1/3)))` ≈ `16.924 km/s`
  - `v_mutual` = `48.0 / 16.924` ≈ `2.836×`
  - `is_extrapolated`: `false`

#### Preset 4: `gentle-accretion` — Gentle Protoplanetary Accretion
- **Description:** `Early planetary embryos (0.4 M_earth and 0.15 M_earth) merging at 7.5 km/s and 22 deg.`
- **Short Label:** `Gentle Merger`
- **Core Parameters:**
  - `target_mass`: `0.4 M⊕`
  - `projectile_mass`: `0.15 M⊕`
  - `impact_velocity_kms`: `7.5 km/s`
  - `impact_angle_deg`: `22.0°`
- **Default 3D & Composition Parameters:**
  - `orbital_inclination_deg`: `0.0°`
  - `target_obliquity_deg`: `0.0°`
  - `projectile_obliquity_deg`: `0.0°`
  - `target_spin_crit`: `0.0`
  - `target_core_fraction`: `0.3`
  - `projectile_core_fraction`: `0.3`
- **Exact Derived Physics:**
  - `gamma` = `0.15 / 0.4` = `0.375`
  - `impact_parameter_b` = `sin(22°)` = `0.374607`
  - `escape_velocity_kms` = `11.186 * sqrt((0.4 + 0.15) / (0.4^(1/3) + 0.15^(1/3)))` ≈ `7.383 km/s`
  - `v_mutual` = `7.5 / 7.383` ≈ `1.016×`
  - `is_extrapolated`: `false`

---

### C.2 NASA Exoplanet Archive Fallback Catalog (`backend/exoplanets.py:FALLBACK_EXOPLANETS`)
Used automatically whenever the upstream NASA Exoplanet Archive TAP endpoint fails or times out on an empty cache:

| Planet Name (`pl_name`) | Host (`hostname`) | Mass (`M⊕`) | Radius (`R⊕`) | Period (`d`) | Distance (`pc`) | Discovery Method | Year | Super-Mercury Candidate |
|---|---|---|---|---|---|---|---|---|
| `GJ 367 b` | `GJ 367` | `0.633` | `0.699` | `0.3219` | `9.41` | `Radial Velocity` | `2021` | `true` |
| `Kepler-10 b` | `Kepler-10` | `3.26` | `1.47` | `0.8375` | `186.5` | `Transit` | `2011` | `false` |
| `TRAPPIST-1 e` | `TRAPPIST-1` | `0.692` | `0.92` | `6.101` | `12.43` | `Transit` | `2017` | `false` |
| `Kepler-78 b` | `Kepler-78` | `1.77` | `1.228` | `0.355` | `124.8` | `Transit` | `2013` | `false` |
| `LHS 1140 b` | `LHS 1140` | `5.6` | `1.73` | `24.737` | `14.99` | `Transit` | `2017` | `false` |
| `TOI-561 b` | `TOI-561` | `2.24` | `1.42` | `0.4466` | `85.8` | `Transit` | `2020` | `false` |

### C.3 NASA TAP ADQL Query & Density Heuristic
- **Endpoint:** `https://exoplanetarchive.ipac.caltech.edu/TAP/sync`
- **ADQL Query:**
  ```sql
  select top 1000 pl_name,hostname,pl_bmasse,pl_rade,pl_orbper,sy_dist,discoverymethod,disc_year
  from pscomppars
  where default_flag=1 and pl_bmasse is not null and pl_bmasse > 0 and pl_bmasse <= 20
  order by pl_bmasse asc
  ```
- **Super-Mercury Candidate Heuristic:**
  - `density_ratio = pl_bmasse / (pl_rade ** 3)` when `pl_rade is not None and pl_rade > 0.2`, else `0.0`.
  - `is_super_mercury_candidate = bool(density_ratio >= 1.35 and pl_bmasse <= 5.0)`.
  - Notice `GJ 367 b`: `0.633 / (0.699^3) = 1.853 >= 1.35` and `0.633 <= 5.0` → flagged `true` (`Iron-Rich Candidate`).

---

## Appendix D: Detailed End-to-End Sequence Diagrams & State Flows

### D.1 Initial Mount, URL Deep-Link Resolution & Preset Hydration

```mermaid
sequenceDiagram
    actor User
    participant Browser as "Browser URL"
    participant Hook as "useCollisionSimulation"
    participant PresetsLib as "lib/presets.ts"
    participant API as "FastAPI (/presets, /health, /predict)"

    User->>Browser: Open "/" or "/dashboard?m1=1.2&z1=0.6"
    Hook->>PresetsLib: parseParamsFromSearch(window.location.search, DEFAULT_PARAMS)
    PresetsLib-->>Hook: { params, hasQueryParams }
    alt hasQueryParams == true
        Hook->>PresetsLib: syncUrlWithParams(params)
        Hook->>API: POST /predict (triggerAnimation=false)
    end
    par Fetch Presets & Health
        Hook->>API: GET /presets
        Hook->>API: GET /health
    end
    API-->>Hook: 4 Curated Presets + Validation Metrics
    alt hasQueryParams == true
        Hook->>PresetsLib: findMatchingPresetId(params, presets)
        PresetsLib-->>Hook: presetId or "custom"
    else hasQueryParams == false
        Hook->>PresetsLib: syncUrlWithParams(firstPreset)
        Hook->>API: POST /predict (firstPreset, triggerAnimation=false)
    end
```

### D.2 Preset Selection & Cubic-Ease Slider Interpolation

```mermaid
sequenceDiagram
    actor User
    participant UI as "CollisionLab / DashboardPage"
    participant Hook as "useCollisionSimulation"
    participant RAF as "requestAnimationFrame (420ms)"
    participant API as "POST /predict"

    User->>UI: Click Preset ("Mercury Strip")
    UI->>Hook: selectPreset(preset)
    Hook->>Hook: setActivePresetId("mercury-mantle-stripping")
    Hook->>Hook: setSimPhase("idle"), setChainIndex(null)
    Hook->>Hook: syncUrlWithParams(target)
    Hook->>RAF: Start 420ms cubic ease-out interpolation
    Hook->>API: POST /predict (target, triggerAnimation=false)
    loop Every animation frame until elapsed >= 420ms
        RAF-->>Hook: Interpolate all 10 parameters
        Hook-->>UI: Smoothly update sliders & PhaseSpacePlot crosshair
    end
    RAF-->>Hook: Commit exact target params & clear animFrameRef
    API-->>Hook: Return prediction JSON
    Hook-->>UI: Update telemetry cards & 3D scene idle preview
```

### D.3 Simulation Execution, 3D Contact Transition & Remnant Chaining

```mermaid
sequenceDiagram
    actor User
    participant Dash as "DashboardPage"
    participant Hook as "useCollisionSimulation"
    participant API as "POST /predict"
    participant Scene as "CollisionViewport3D"

    User->>Dash: Click "Run Simulation"
    Dash->>Hook: simulateImpact()
    Hook->>API: POST /predict (normalizedInput)
    API-->>Hook: PredictResponse (regime, remnants, SHAP, core_fraction)
    Hook->>Dash: onPredictSuccess(input, result, label, isSimulatedRun=true)
    Dash->>Dash: Prepend entry to Simulation Run History
    Hook->>Scene: simPhase="approaching", simRunId++
    Scene->>Scene: Animate Bezier approach over approachDuration (0.65s - 1.35s)
    Scene->>Hook: onPhaseChange("post_impact")
    Scene->>Scene: Play shockwave + regime physics + interpolate core ratio
    alt Non-catastrophic && largest_remnant_mass >= 0.05
        Dash-->>User: Render "Chain Remnant -> Next Target" CTA
        User->>Dash: Click "Chain Remnant -> Next Target"
        Dash->>Hook: chainRemnantToNextTarget()
        Hook->>Hook: Promote M_lr -> target_mass, Z_post -> target_core_fraction, Chain #N
        Hook->>API: POST /predict (nextInput, triggerAnimation=false)
    end
```

### D.4 NASA Exoplanet Search, Filter & Import Flow

```mermaid
sequenceDiagram
    actor User
    participant Dash as "DashboardPage"
    participant Modal as "ExoplanetModal"
    participant API as "GET /exoplanets"
    participant NASA as "NASA TAP Sync API"

    User->>Dash: Click "Import NASA Exoplanet"
    Dash->>Modal: open = true
    Modal->>API: GET /exoplanets
    alt In-memory cache fresh (< 3600s)
        API-->>Modal: Cached ExoplanetsResponse
    else Cache expired or empty
        API->>NASA: ADQL query (top 1000, pl_bmasse <= 20)
        alt NASA 200 OK
            NASA-->>API: JSON rows -> parse & flag Super-Mercuries
            API-->>Modal: Live ExoplanetsResponse
        else Timeout / Error
            API-->>Modal: FALLBACK_EXOPLANETS (6 curated planets)
        end
    end
    User->>Modal: Toggle "High-Density Candidates" & search "GJ 367"
    User->>Modal: Select "GJ 367 b" (0.633 M_earth, is_super_mercury_candidate=true)
    Modal->>Dash: onSelectPlanet(planet)
    Dash->>Dash: Clamp mass [0.1, 10.0], set target_mass=0.63, target_core_fraction=0.55
```

---
## Appendix E: Module-by-Module Behavioral Contracts & Edge Cases

This appendix specifies the exact behavioral invariants, edge-case guards, and failure-handling contracts for each backend and frontend module in `main` (`afab340`).

---

### E.1 `backend/main.py` — FastAPI Inference Engine Contract
- **Startup Artifact Contract (`load_artifacts`):**
  - Must check existence of `regime_classifier.joblib`, `remnant_regressor.joblib`, `label_encoder.joblib`, and `metrics.json` inside `MODELS_DIR` (`backend/models/`).
  - Raises `RuntimeError(f"Missing required model artifact: {artifact}")` immediately during `lifespan` if any required file is missing, preventing silent partial startup.
  - Loads `explainer.joblib` if present; otherwise constructs `shap.TreeExplainer(app.state.classifier)` dynamically so inference remains operational even if `explainer.joblib` was omitted.
- **CORS Policy Contract:**
  - Parses `ALLOWED_ORIGINS` env var by splitting on `,` and stripping whitespace; defaults to `["*"]` when unset or empty.
  - Disables `allow_credentials` (`False`) whenever `"*"` is present in `allowed_origins` to obey browser Fetch/CORS specifications.
- **Input Coercion Contract (`PredictRequest`):**
  - `mode="before"` validators ensure explicit JSON `null` values for `orbital_inclination_deg`, `target_obliquity_deg`, `projectile_obliquity_deg`, and `target_spin_crit` normalize to `0.0`, while `null` values for `target_core_fraction` and `projectile_core_fraction` normalize to `0.3`.
  - Supports legacy optional fields `initial_core_fraction` and `spin_rate`; when non-null, they override `target_core_fraction` and `target_spin_crit` respectively.
- **Inference & Clamping Invariants (`predict`):**
  - Clips `z_targ` and `z_imp` to `[0.05, 0.95]` and `target_spin_crit` to `[-1.0, 1.0]`.
  - Clips `spin_orbit_alignment` and `effective_spin` to `[-1.0, 1.0]`.
  - Enforces non-negative physical masses via `max(0.0, float(reg_pred[i]))` on `largest_remnant_mass` and `second_remnant_mass`.
  - Clips `debris_mass_fraction` and `post_impact_core_fraction` strictly to `[0.0, 1.0]`.
  - Handles multi-format SHAP return shapes (`list` of class arrays, 3D `(n_samples, n_features, n_classes)` tensor, or 2D array) inside `compute_attributions`.
  - Guards zero-division in SHAP normalization (`denom > 1e-12`), returning `0.0` percentage when all SHAP values are effectively zero.

---

### E.2 `backend/train.py` — Offline SPH Pipeline Contract
- **Dataset Acquisition Contract (`download_datasets`):**
  - Iterates over `("datasetL.csv", "datasetC.csv", "datasetS.csv")`.
  - Reuses existing non-empty local CSVs in `backend/data/` without re-downloading.
  - Attempts `master` branch first, falling back to `main` on HTTP `404`.
  - Logs warnings and skips unreachable files as long as at least one dataset exists; raises `RuntimeError` only when zero datasets are available.
- **Data Cleaning Contract (`_prepare_single_dataframe`):**
  - Drops rows with missing values in `REQUIRED_COLUMNS` (`M_tar`, `gamma`, `b`, `v_mutual`, `targ_ratio_lr`, `imp_ratio_slr`) and coerces non-numeric strings to `NaN` before dropping again.
  - Extracts optional core/spin columns across known upstream header aliases (`ztarg`, `zimp`, `spin_speed`, `Z_lr`) via `_extract_numeric_with_default`, filling missing columns cleanly with physics defaults (`0.3`, `0.0`, `1.0`).
- **Training & Serialization Contract (`train_and_save_models`):**
  - Casts feature matrix `X` and regression targets `y_reg` to `float32`.
  - Performs deterministic 80/20 stratified split (`RANDOM_STATE = 42`, `stratify=y_cls`).
  - Trains `XGBClassifier` (`multi:softprob`) and multi-output `XGBRegressor` (`tree_method="hist"`, `multi_strategy="one_output_per_tree"`).
  - Persists all 4 `.joblib` binaries plus `metrics.json` (formatted with 2-space indentation and trailing newline).

---

### E.3 `backend/exoplanets.py` — NASA TAP Integration Contract
- **Cache Lifecycle (`fetch_nasa_exoplanets`):**
  - Stores a module-level `_CACHE` dictionary (`timestamp`, `records`).
  - Serves cached results directly when `(now - timestamp) < 3600` (`EXOPLANET_CACHE_TTL_SEC`), setting `cached = True`.
  - On cache miss or expiration, queries NASA TAP sync (`timeout=12`) for `top 1000` confirmed planets (`default_flag=1`, `0 < pl_bmasse <= 20`) ordered ascending by `pl_bmasse`.
- **Sanitization & Resilience:**
  - Filters out rows missing `pl_name`, `hostname`, or valid `pl_bmasse` in `(0, 20.0]`.
  - Uses `_safe_float` to sanitize `NaN`, `Inf`, `None`, and empty strings before Pydantic instantiation.
  - Only updates `_CACHE` when `parsed` is non-empty.
  - On any upstream exception (`requests.RequestException`, JSON parse failure, etc.), preserves stale cache if available or substitutes `FALLBACK_EXOPLANETS` (`6` planets) with `source = "Curated NASA Exoplanet Fallback"`.
- **Filtering & Pagination:**
  - Applies case-insensitive substring match against `pl_name`, `hostname`, and `discoverymethod`.
  - Clamps `limit` to `[1, 1000]` (`max(1, min(limit, 1000))`).

---

### E.4 `frontend/src/hooks/useCollisionSimulation.ts` — Simulation Controller Contract
- **Mount & Initialization Invariants:**
  - Parses `window.location.search` synchronously once via `initialQueryRef` so first render reflects URL parameters with zero flicker.
  - If URL query parameters were present on load, runs `syncUrlWithParams` and an immediate preview `runPrediction(..., false)` while `/presets` loads in parallel; once presets arrive, resolves `activePresetId` via `findMatchingPresetId`.
  - If no URL query parameters were present, waits for `/presets`, selects `presets[0]` (`theia-impact`), syncs URL, and runs initial preview `POST /predict`.
  - Falls back to `DEFAULT_PARAMS` if `/presets` fails (unless aborted or URL params already hydrated).
  - Fetches `/health` independently in parallel; ignores `/health` failures gracefully without blocking simulation controls.
- **Concurrency & Cleanup Invariants:**
  - Cancels active `AbortController`s (`controller.abort()`, `predictAbortRef.current?.abort()`) and active `requestAnimationFrame` loops on unmount.
  - Every `runPrediction` aborts any prior in-flight `/predict` request and suppresses `AbortError` from setting UI error state.
- **Parameter Update & Preset Selection Contracts:**
  - `updateParam(key, value)` cancels active preset animation, sets `activePresetId = "custom"`, resets `simPhase = "idle"`, and updates `params`.
  - `selectPreset(preset)` resets `simPhase = "idle"` and `chainIndex = null`, starts `420 ms` cubic-ease `rAF` interpolation across all 10 fields, syncs URL to `target`, and triggers preview prediction.
  - `simulateImpact()` resolves `activeInput` from the matched preset (if `activePresetId` matches a preset) or `paramsRef.current`, cancels any mid-flight `rAF` interpolation, snaps sliders to `activeInput`, and runs `POST /predict` with `triggerAnimation = true`.
  - `reloadParamsAndSimulate(input, label, reloadedChainIndex)` restores `input`, sets `activePresetId = "custom"`, restores `chainIndex`, and executes `runPrediction(input, true, label, reloadedChainIndex)`.
  - `chainRemnantToNextTarget()` verifies eligibility (`prediction !== null`, `regime !== "Catastrophic Disruption"`, `largest_remnant_mass >= 0.05`), clamps next `target_mass` to `[0.1, 10.0]` and `target_core_fraction` to `[0.05, 0.95]`, increments `chainIndex`, resets `simPhase = "idle"` and `simRunId = 0`, syncs URL, and triggers preview prediction labeled `"Chain #N"`.
  - `resetSimulation()` resets `simPhase = "idle"`, `simRunId = 0`, `chainIndex = null`, and re-selects the active preset (or `presets[0]` / `DEFAULT_PARAMS`).

---

### E.5 `frontend/src/components/three/CollisionViewport3D.tsx` — 3D Engine Contract
- **Camera & Framing Invariants:**
  - Initial camera sits at `[-2.15, 2.15, 9.6]` (`fov: 46`) targeting `[-2.15, 0.35, 0]`.
  - One-time framing effect adjusts `camera.position.z` when `aspect < 1.15` so portrait mobile viewports fit both approach start (`x = -4.9`) and target (`x = 0`).
- **Trajectory & Spin-Axis Invariants:**
  - `startPos` and `approachCurve` midpoint rotate `(dy, dz)` around the X-axis by `inclinationRad`.
  - Target planet group rotates around Z-axis by `targetObliquityRad`; projectile group rotates around Z-axis by `projectileObliquityRad`.
  - Glowing polar axis rods (`length = 2.75`) and directional cones stay aligned to each planet's tilted obliquity frame even while the inner mesh spins around its local Y-axis.
- **Animation Lifecycle Invariants:**
  - `simRunId === 0` resets `replayNonce` to `0`.
  - Changing `simRunId > 0` or `replayNonce > 0` resets `animStateRef.current = { active: true, elapsed: 0, contactTriggered: false }`.
  - Idle state (`!state.active`) positions target at `(0, 0, 0)` and projectile at `startPos`, hiding shockwave, accretion ring, and debris `InstancedMesh`.
  - Approach phase (`elapsed < approachDuration`) eases projectile along `approachCurve` (`u * u * 0.85 + u * 0.15`).
  - Contact transition fires `onPhaseChange("post_impact")` exactly once per run (`!state.contactTriggered`).
- **Cutaway Mode Invariants:**
  - Toggling `cutaway === true` swaps solid spheres for 3/4 `sphereGeometry` shells (`phiStart = π/2`, `phiLength = 1.5π`) + two cross-section `circleGeometry` mantle caps + inner metallic core spheres.
  - Locks `targetSpinRef.current.rotation.y = 0` and `projectileSpinRef.current.rotation.y = 0` during cutaway mode so the exposed interior quadrant never rotates away from the viewer.
  - Smoothly animates target core scale toward `cbrt(postImpactCoreFraction)` post-impact using frame-rate-independent exponential smoothing (`1 - Math.exp(-dt * 4.5)`).

---

### E.6 `frontend/src/components/three/HeroOrbShowcase.tsx` — Hero 3D Contract
- **Rendering & Memory Safety:**
  - Generates procedural `1024 × 512` `CanvasTexture` once inside `useMemo(..., [])`.
  - Uses `dpr={[1, 2]}` and `gl={{ antialias: true, alpha: true }}` so the orb floats seamlessly over the `#FFFFFF` page background.
  - Wraps `<Canvas>` in `CanvasErrorBoundary` falling back to `OrbFallback` CSS orb if WebGL fails.
  - Disables zoom and pan on `OrbitControls` and clamps polar angle to `[0.28π, 0.68π]` to prevent awkward top/bottom gimbal flips.

---

### E.7 `frontend/src/components/physics/PhaseSpacePlot.tsx` — Live SVG Plot Contract
- **Real-Time Fallback Calculation:**
  - Checks if `prediction` exists and `abs(prediction.impact_parameter_b - sin(impact_angle_deg)) < 0.005`; if true, displays `prediction.v_mutual`; otherwise computes `computeNormalizedVelocity(target_mass, projectile_mass, impact_velocity_kms)` directly so crosshair tracking stays instantaneous while sliders move.
- **Coordinate Clamping:**
  - `xToPx` clamps `impact_angle_deg` to `[0, 90]`.
  - `yToPx` clamps `vNorm` to `[0.5, 7.5]`.
- **Compact vs. Full Modes:**
  - `compact={true}` (used on `/dashboard`) adjusts heading size from `20px` to `16px` while preserving full interactive SVG legibility.

---

### E.8 `frontend/src/components/lab/CollisionLab.tsx` — Embedded Workbench Contract
- **Sticky Layout Guarantee:**
  - Uses `items-start` on the 12-column Bento grid so the left parameter card grows naturally when `AdvancedAnglesSection` opens without stretching the right sticky column (`lg:sticky lg:top-20 lg:h-[calc(100vh-110px)] max-h-[680px]`).
- **Telemetry Calculations:**
  - Computes `largestPct = clamp((largestMass / totalInputMass) * 100, 0, 100)`, `secondPct = clamp((secondMass / totalInputMass) * 100, 0, 100)`, and `debrisPct = clamp(debrisFrac * 100, 0, 100)`.
  - Guards `totalInputMass > 0` before division.
  - Displays `"Connecting..."` in the `SPH Model Accuracy` badge until `health` resolves.

---

### E.9 `frontend/src/pages/DashboardPage.tsx` — Mission Control Contract
- **Run History Recording Rule:**
  - `handlePredictSuccess` ignores initial mount and preset preview predictions (`if (!isSimulatedRun) return;`) and records only explicit user-initiated simulations (`Run Simulation`, `Reload`).
  - Assigns unique client-side ID `${Date.now()}-${Math.random().toString(36).slice(2, 7)}` and local timestamp (`HH:MM:SS`).
- **Exoplanet Import Callback:**
  - Stores selected planet in `importedExoplanet` for sidebar summary display.
  - Clamps `planet.pl_bmasse` to `[0.1, 10.0]` (`toFixed(2)`) and calls `updateParam("target_mass", clampedMass)`.
  - If `planet.is_super_mercury_candidate === true`, also calls `updateParam("target_core_fraction", 0.55)`.
  - Selecting a canonical preset clears `importedExoplanet` (`setImportedExoplanet(null)`).
- **CSV Export Contract:**
  - Early-returns if `history.length === 0`.
  - Escapes quotes in `item.source` (`replace(/"/g, '""')`), creates UTF-8 `Blob`, triggers programmatic anchor click with `download="orbital-impact-runs-YYYY-MM-DD.csv"`, and revokes object URL immediately.

---

### E.10 `frontend/src/components/ExoplanetModal.tsx` — Modal UX Contract
- **Fetch Lifecycle:**
  - Triggers `fetchExoplanets(undefined, controller.signal)` only when `open === true` and aborts on close/unmount.
- **Keyboard & Focus UX:**
  - `autoFocus` places cursor directly in the search input upon opening.
  - Registers `keydown` listener for `Escape` while open to close the modal cleanly.
- **Client-Side Filtering:**
  - Filters cached list by `onlySuperMercury` toggle and case-insensitive substring match across `pl_name`, `hostname`, and `discoverymethod`.
  - Caps rendered DOM list to `filtered.slice(0, 100)` while reporting `Showing X of Y confirmed planets` in the modal footer.

---

### E.11 `frontend/src/lib/presets.ts` — URL Codec Contract
- **Query Key Isolation:**
  - `buildShareUrl` preserves the current `window.location.href` origin and pathname (working identically on `/` and `/dashboard`) and updates only the 10 simulation keys (`m1`, `m2`, `v`, `angle`, `inc`, `tobl`, `pobl`, `spin`, `z1`, `z2`).
- **Validation Resilience:**
  - Non-numeric or `Infinity`/`NaN` query strings are ignored via `Number.isFinite`, falling back to `DEFAULT_PARAMS`.
  - Out-of-range query numbers are clamped safely to `PARAM_BOUNDS` before populating slider state or sending `/predict` requests.

---
## Appendix F: Local Development, Deployment, Troubleshooting & Release Runbook

### F.1 Prerequisites
| Tool | Minimum Version | Purpose |
|---|---|---|
| **Python** | `3.11+` | FastAPI backend, Uvicorn server, XGBoost & SHAP inference, offline `train.py` |
| **Node.js & npm** | `Node 20+` | React 18 frontend, Vite 5 bundler, TypeScript 5.6 compiler |
| **Git** | `2.40+` | Feature branch workflow (`feat/issue-<n>-<slug>`, `fix/issue-<n>-<slug>`) |
| **Docker (Optional)** | `24+` | Containerized backend builds on port `7860` |
| **macOS OpenMP (`libomp`)** | Latest Homebrew | Required runtime shared library for XGBoost on macOS (`brew install libomp`) |

---

### F.2 Local Setup Commands by Operating System

#### F.2.1 Windows (PowerShell 5.1 / Git Bash)
**Backend (`/backend`):**
```powershell
cd backend
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
uvicorn main:app --reload --port 8000
```
*(In Git Bash, activate with `source .venv/Scripts/activate`.)*

**Frontend (`/frontend`):**
```powershell
cd frontend
Copy-Item .env.example .env
npm install
npm run dev
```
Open `http://localhost:5173`.

#### F.2.2 macOS & Linux
**Backend (`/backend`):**
```bash
# macOS only:
brew install libomp

cd backend
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
uvicorn main:app --reload --port 8000
```

**Frontend (`/frontend`):**
```bash
cd frontend
cp .env.example .env
npm install
npm run dev
```
Open `http://localhost:5173`.

---

### F.3 Offline Model Retraining Workflow
Only required when updating datasets, feature engineering, or XGBoost hyperparameters:
```bash
cd backend
python train.py
```
1. Checks `backend/data/` for `datasetL.csv`, `datasetC.csv`, and `datasetS.csv`; downloads missing files from `JingyaoDOU/PlanetCollisionDataset` (`master` then `main` fallback).
2. Merges and cleans `20,842` rows, prints feature summary statistics and class distribution.
3. Trains `XGBClassifier`, multi-output `XGBRegressor`, `LabelEncoder`, and `shap.TreeExplainer`.
4. Writes `.joblib` binaries and `metrics.json` to `backend/models/` and prints validation classification report + per-target $R^2$ scores.

---

### F.4 Environment Variables Reference

| Variable | Component | Default | Description |
|---|---|---|---|
| `VITE_API_URL` | Frontend (`frontend/src/lib/api.ts`) | `http://localhost:8000` | Base URL of FastAPI inference backend (injected at Vite build time) |
| `ALLOWED_ORIGINS` | Backend (`backend/main.py`) | `*` | Comma-separated CORS allowlist (e.g., `https://orbital-impact.example.com`) |
| `PORT` | Backend Docker (`backend/Dockerfile`) | `7860` | Exposed container HTTP port |

---

### F.5 Production Build & Containerization
**Frontend Static Bundle:**
```bash
cd frontend
VITE_API_URL="https://your-api-domain.example.com" npm run build
```
Outputs production assets into `frontend/dist/`.

**Backend Container (`backend/Dockerfile`):**
*(Note: Ensure `COPY exoplanets.py .` is included per `TD-01` before building.)*
```bash
cd backend
docker build -t orbital-impact-api .
docker run -p 7860:7860 -e ALLOWED_ORIGINS="https://your-frontend-domain.com" orbital-impact-api
```

---

### F.6 Troubleshooting Matrix

| Symptom / Error | Root Cause | Resolution |
|---|---|---|
| `XGBoostError: libomp.dylib not found` (macOS) | Missing OpenMP runtime required by `xgboost` | Run `brew install libomp` and restart your virtualenv shell |
| `ModuleNotFoundError: No module named 'exoplanets'` in Docker | `backend/Dockerfile` omits `COPY exoplanets.py .` (`TD-01`) | Add `COPY exoplanets.py .` before `CMD` in `backend/Dockerfile` |
| `RuntimeError: Missing required model artifact` on API boot | One or more files missing in `backend/models/` | Restore tracked `.joblib` + `metrics.json` files or run `python backend/train.py` |
| Frontend displays `API Connected` unavailable / CORS error in browser | Backend not running on `VITE_API_URL` or `ALLOWED_ORIGINS` blocks frontend origin | Verify `uvicorn main:app --port 8000` is running and `ALLOWED_ORIGINS` includes the frontend origin |
| `GET /exoplanets` returns `"Curated NASA Exoplanet Fallback"` | NASA Exoplanet Archive TAP endpoint timed out (`> 12 s`) or container lacks outbound internet | Expected graceful degradation; retry after network access is restored or wait 1 h cache TTL |
| `WebGL viewport unavailable in this browser context.` | Hardware acceleration disabled or browser WebGL context limit reached | Enable hardware acceleration in browser settings; UI controls and Phase Plot remain fully functional |
| `Permission denied (403)` when pushing to `origin` | Contributor lacks push permissions to upstream `Sayan-Mukherjee99/PCOL.git` | Push feature/fix branch to personal fork (`git push -u fork <branch>`) and open a PR against upstream `main` |
| `bash: number: No such file or directory` in terminal | Literal `<number>` placeholder pasted into bash | Replace `<number>` with an actual integer (e.g., `feat/issue-20-prd`) without angle brackets |

---

### F.7 Mandatory Pre-PR Verification & Release Checklist
Before opening or updating any Pull Request targeting `main`:
1. Confirm branch is named `feat/issue-<number>-<slug>` or `fix/issue-<number>-<slug>` (never `main`).
2. Run backend import check from repository root:
   - Linux/macOS: `backend/.venv/bin/python -c "import backend.main"`
   - Windows: `backend\.venv\Scripts\python.exe -c "import backend.main"`
   - Also verify `uvicorn main:app` launches cleanly from `/backend`.
3. Run frontend typecheck and production bundle build:
   ```bash
   cd frontend && npx tsc --noEmit && npm run build
   ```
4. Smoke-test `/health`, `/presets`, `/exoplanets`, and `/predict`, plus both `/` and `/dashboard` in a browser with zero console errors.
5. Verify PR description includes `Closes #<number>` and screenshots/verification summary for UI changes.

---

## Appendix G: Astrophysical & Engineering Glossary

| Term | Domain | Definition in Orbital Impact |
|---|---|---|
| **SPH (Smoothed-Particle Hydrodynamics)** | Astrophysics | Meshfree Lagrangian fluid simulation method representing colliding planets as thousands to millions of self-gravitating particles solving shock heating, equation-of-state compression, and debris ejection. |
| **Leinhardt–Stewart Scaling** | Astrophysics | Universal analytical scaling framework (2012) characterizing giant-impact transitions between merging, partial accretion, hit-and-run, and catastrophic disruption as functions of $v / v_{\text{esc}}$, $\gamma$, and $b$. |
| **Earth Mass ($M_{\oplus}$)** | Astrophysics | Unit of planetary mass equal to Earth's mass ($\approx 5.972 \times 10^{24}\,\text{kg}$). Used for `target_mass`, `projectile_mass`, `largest_remnant_mass`, and `second_remnant_mass`. |
| **Earth Radius ($R_{\oplus}$)** | Astrophysics | Unit of planetary radius equal to Earth's radius ($\approx 6,371\,\text{km}$). Displayed for imported NASA exoplanets (`pl_rade`). |
| **Mutual Escape Velocity ($v_{\text{esc}}$)** | Astrophysics | Minimum relative speed required for two colliding spheres of masses $M_{\text{tar}}, M_{\text{imp}}$ to escape mutual gravitational binding, computed assuming Earth-like bulk density ($R \propto M^{1/3}$). |
| **Normalized Velocity ($v_{\text{mutual}}$ / $v / v_{\text{esc}}$)** | Astrophysics | Ratio of impact speed `impact_velocity_kms` to mutual escape velocity `escape_velocity_kms`. Values near `1×` favor mergers; high values (`> 2–6×`) drive mantle stripping or disruption. |
| **Mass Ratio ($\gamma$)** | Astrophysics | Impactor-to-target mass ratio $M_{\text{imp}} / M_{\text{tar}}$. Training SPH bounds cover $\gamma \le 1.0$; larger values trigger `is_extrapolated`. |
| **Impact Parameter ($b$)** | Astrophysics | Dimensionless grazing offset $b = \sin(\theta_{\text{impact}})$, spanning `0.0` (head-on at `0°`) to `1.0` (tangential grazing at `90°`). |
| **Orbital Inclination ($i$)** | Astrophysics | Angle (`-90°` to `+90°`) tilting the impactor's incoming trajectory plane out of the equatorial reference plane. |
| **Obliquity (Spin Tilt)** | Astrophysics | Angle (`0°` to `180°`) between a planet's rotational spin axis and the orbital reference normal (`target_obliquity_deg`, `projectile_obliquity_deg`). |
| **Breakup Spin Rate ($\Omega / \Omega_{\text{crit}}$)** | Astrophysics | Target's pre-impact angular rotation rate normalized to its critical centrifugal breakup speed (`-1.0` retrograde to `+1.0` prograde). |
| **Spin-Orbit Alignment** | Astrophysics | Effective cosine coupling factor combining target and projectile obliquities relative to orbital inclination, scaling effective angular momentum transfer. |
| **Iron Core Mass Fraction ($Z$)** | Astrophysics | Fraction of a planet's mass residing in its differentiated metallic iron-nickel core (`target_core_fraction`, `projectile_core_fraction`, `post_impact_core_fraction`). Earth is ~`0.32`; Mercury is ~`0.70`. |
| **Super-Mercury Candidate** | Astrophysics | High-density rocky planet whose iron-core fraction exceeds `55%` (`post_impact_core_fraction > 0.55`) or whose observed bulk density ratio `pl_bmasse / pl_rade^3 >= 1.35` (`pl_bmasse <= 5.0 M⊕`). |
| **Perfect Merger** | Collision Regime | Low-energy collision where impactor and target coalesce nearly completely (`targ_ratio_lr > 1.0 + 0.5 * gamma` and `imp_ratio_slr < 0.1`) with minimal escaping debris. |
| **Partial Accretion** | Collision Regime | Intermediate-energy impact where the target grows partially while shedding a silicate/molten debris disk and minor ejecta. |
| **Hit-and-Run** | Collision Regime | Oblique collision (`imp_ratio_slr >= 0.5` and `targ_ratio_lr >= 0.8`) where the impactor grazes the target, strips outer mantle material, and escapes as an intact second remnant. |
| **Catastrophic Disruption** | Collision Regime | High-energy impact where less than half of the original target mass remains in the largest remnant (`targ_ratio_lr < 0.5`), shattering the bodies into an expanding debris field. |
| **Net Angular Momentum Ratio ($L_{\text{net}} / L_{\text{crit}}$)** | Astrophysics | Combined normalized orbital and spin angular momentum delivered to the post-impact system. |
| **Extrapolated Bounds (`is_extrapolated`)** | ML Safety | Flag indicating inputs exceed the primary SPH dataset regime (`gamma > 1.0` or `v_mutual > 25.0`), warning users that tree predictions extrapolate beyond training coverage. |
| **XGBoost Surrogate** | Machine Learning | Gradient-boosted decision tree ensemble (`XGBClassifier` + `XGBRegressor`) trained offline on SPH outcomes to deliver sub-50 ms approximations of hydrodynamical physics. |
| **TreeSHAP** | Explainable AI | Exact polynomial-time Shapley value algorithm (`shap.TreeExplainer`) quantifying each input feature's positive or negative contribution to a tree ensemble prediction. |
| **Bento Grid** | UI Design | Apple-inspired modular card layout organizing controls, 3D viewports, and telemetry into clean rounded containers (`rounded-3xl`, `#F5F5F7`) separated by hairline borders. |
| **Cutaway View** | 3D Visualization | Cross-sectional rendering mode (`1.5π` spherical shell + slice caps) exposing inner metallic iron cores inside silicate mantles. |
| **Remnant Chaining** | Product Workflow | Multi-stage simulation mode feeding a surviving post-impact remnant (`M_lr`, `Z_post`) directly into the next collision as the updated target planet (`Chain #N`). |
| **TAP (Table Access Protocol)** | Astronomy Data | Virtual Observatory HTTP/ADQL query standard used by NASA Exoplanet Archive (`pscomppars` table) to fetch confirmed exoplanet parameters programmatically. |

---
## Appendix H: Comprehensive Requirements Traceability Matrix (RTM)

The Requirements Traceability Matrix links every product requirement, user story, source module, and verification test case across Orbital Impact (`PCOL`).

### H.1 Functional Requirements Traceability

| Req ID | Requirement Summary | User Story | Source Files & Symbols | QA Test IDs |
|---|---|---|---|---|
| **FR-1.1** | Editorial Hero & CTAs on `/` | `US-02` | `LandingPage.tsx` (`LandingPage`, `scrollToLab`) | `QA-FE-01` |
| **FR-1.2** | Studio-lit 3D Planetary Orb & Fallback | `US-03` | `HeroOrbShowcase.tsx` (`HeroOrbShowcase`, `PlanetarySystem`, `CanvasErrorBoundary`, `OrbFallback`) | `QA-FE-01`, `QA-3D-04` |
| **FR-1.3** | Under-the-Hood Phase Physics Band | `US-04` | `LandingPage.tsx`, `PhaseSpacePlot.tsx` | `QA-FE-01` |
| **FR-2.1** | Segmented Canonical Presets & 420 ms Interpolation | `US-05` | `CollisionLab.tsx`, `useCollisionSimulation.ts` (`selectPreset`), `presets.ts` (`PRESET_SHORT_LABELS`) | `QA-FE-02` |
| **FR-2.2** | Core & Advanced Parameter Sliders | `US-06`, `US-07` | `CollisionLab.tsx` (`SliderRow`), `AdvancedAnglesSection.tsx`, `index.css` (`.apple-slider`) | `QA-FE-01`, `QA-3D-02` |
| **FR-2.3** | Sticky Viewport & Above-the-Fold Action Bar | `US-08` | `CollisionLab.tsx` (`lg:sticky lg:top-20`, `simulateImpact`, `resetSimulation`) | `QA-FE-01`, `QA-FE-03` |
| **FR-2.4** | Three-Card Bento Telemetry Row | `US-09` | `CollisionLab.tsx`, `CoreEnrichmentMeter.tsx` | `QA-FE-01` |
| **FR-3.1** | Live Phase-Space Axes & 60 fps Crosshair | `US-04` | `PhaseSpacePlot.tsx`, `physics.ts` (`computeNormalizedVelocity`) | `QA-FE-01` |
| **FR-3.2** | Leinhardt–Stewart Regime Boundary Polygons | `US-04` | `PhaseSpacePlot.tsx` (`mergerPoints`, `accretionPoints`, `hitAndRunPoints`, `disruptionPoints`) | `QA-FE-01` |
| **FR-3.3** | Compact Phase Plot Mode & Legend Pills | `US-04`, `US-17` | `PhaseSpacePlot.tsx` (`compact` prop) | `QA-FE-01` |
| **FR-4.1** | Fixed 280px Mission Control Sidebar | `US-17` | `DashboardPage.tsx` (`<aside>`, preset select, 2×2 grid, `ExoplanetModal` trigger) | `QA-DASH-01`, `QA-DASH-02` |
| **FR-4.2** | Four Top KPI Cards & Extrapolation Badge | `US-15`, `US-17` | `DashboardPage.tsx` (`Predicted Outcome`, `Largest Remnant Mass`, `Ejected Debris %`, `Energy Ratio v / v_esc`) | `QA-DASH-01` |
| **FR-4.3** | 60/40 Split Workspace with Attribution & Core Meter | `US-16`, `US-17` | `DashboardPage.tsx`, `CollisionViewport3D.tsx`, `PhaseSpacePlot.tsx`, `CoreEnrichmentMeter.tsx`, `ParameterAttributionCard.tsx` | `QA-3D-01`, `QA-DASH-03` |
| **FR-4.4** | Session Run History Table & One-Click Reload | `US-19` | `DashboardPage.tsx` (`handlePredictSuccess`, `history`, `reloadParamsAndSimulate`) | `QA-DASH-04` |
| **FR-5.1** | Deep-Obsidian 3D Scene & Cube-Root Radii | `US-10` | `CollisionViewport3D.tsx` (`rTarget`, `rProjectile`, `createRockyMoltenTexture`, `Stars`) | `QA-3D-01`, `QA-3D-04` |
| **FR-5.2** | 3D Spin-Orbit Geometry & Inclined Trajectory Arc | `US-10` | `CollisionViewport3D.tsx` (`inclinationRad`, `targetObliquityRad`, `projectileObliquityRad`, `approachCurve`) | `QA-3D-02` |
| **FR-5.3** | Speed-Scaled Contact & 4-Regime Animations | `US-11` | `CollisionViewport3D.tsx` (`approachDuration`, `shockwaveRef`, `accretionRingRef`, `debrisRef`) | `QA-3D-01` |
| **FR-5.4** | 3/4 Cutaway View & Post-Impact Core Interpolation | `US-12` | `CollisionViewport3D.tsx` (`cutaway`, `animatedCoreRatioRef`, `targetCoreRef`, `projectileCoreRef`) | `QA-3D-03` |
| **FR-5.5** | Viewport Status Pill, Hint & Replay Button | `US-13` | `CollisionViewport3D.tsx` (`replayNonce`, `OrbitControls`) | `QA-3D-01`, `QA-FE-03` |
| **FR-6.1** | Remnant Chaining Eligibility Guard | `US-18` | `DashboardPage.tsx` (`canChainRemnant`), `useCollisionSimulation.ts` | `QA-DASH-03` |
| **FR-6.2** | Remnant-to-Target Promotion & `Chain #N` State | `US-18` | `useCollisionSimulation.ts` (`chainRemnantToNextTarget`, `chainIndex`) | `QA-DASH-03` |
| **FR-7.1** | NASA TAP Query, 1 h Cache & 6-Planet Fallback | `US-21` | `backend/exoplanets.py` (`fetch_nasa_exoplanets`, `FALLBACK_EXOPLANETS`), `backend/main.py` (`get_exoplanets`) | `QA-API-07` |
| **FR-7.2** | Exoplanet Modal Search, Filter & Target Import | `US-22` | `ExoplanetModal.tsx`, `DashboardPage.tsx` (`onSelectPlanet`) | `QA-DASH-02` |
| **FR-8.1** | TreeSHAP Attribution Card (Top 5) | `US-16` | `ParameterAttributionCard.tsx`, `backend/main.py` (`compute_attributions`) | `QA-API-03` |
| **FR-8.2** | Core Enrichment Meter & 55% Super-Mercury Marker | `US-09`, `US-15` | `CoreEnrichmentMeter.tsx`, `backend/main.py` (`super_mercury_candidate`) | `QA-DASH-02`, `QA-DASH-03` |
| **FR-9.1** | 10-Parameter URL Query Parsing & `replaceState` Sync | `US-23` | `presets.ts` (`parseParamsFromSearch`, `syncUrlWithParams`, `findMatchingPresetId`), `useCollisionSimulation.ts` | `QA-DASH-05` |
| **FR-9.2** | Copy Share Link with Clipboard Fallback | `US-24` | `CopyShareLinkButton.tsx` (`copyTextToClipboard`, `buildShareUrl`) | `QA-DASH-05` |
| **FR-10.1** | 22-Column CSV Export & Quote Escaping | `US-20` | `DashboardPage.tsx` (`exportCsv`) | `QA-DASH-04` |

### H.2 Non-Functional & Governance Traceability

| Req ID | Requirement Summary | Source Files & Symbols | Verification Method |
|---|---|---|---|
| **NFR-P1** | Sub-50 ms Surrogate Inference | `backend/main.py` (`predict`, preloaded `app.state` models) | API timing check on `POST /predict` |
| **NFR-P2** | Lifespan Artifact Preloading (No Runtime Training) | `backend/main.py` (`lifespan`, `load_artifacts`) | Startup inspection & `GET /health` (`QA-API-01`) |
| **NFR-P3** | 60 fps Client-Side Phase Crosshair | `PhaseSpacePlot.tsx`, `physics.ts` | Interactive slider drag inspection |
| **NFR-P4** | Smooth `420 ms` Cubic-Ease Interpolation | `useCollisionSimulation.ts` (`selectPreset`) | Visual & cancellation check (`QA-FE-02`) |
| **NFR-P5** | Instanced Debris & Delta-Clamped 3D Loop | `CollisionViewport3D.tsx` (`DEBRIS_COUNT=160`, `dt = min(delta, 0.05)`) | Performance & tab-switch inspection |
| **NFR-P6** | NASA TAP 12 s Timeout, 3600 s Cache & Fallback | `backend/exoplanets.py` (`fetch_nasa_exoplanets`) | `QA-API-07` |
| **NFR-S1** | Pydantic v2 + Frontend `PARAM_BOUNDS` Validation | `backend/main.py` (`PredictRequest`), `presets.ts` (`PARAM_BOUNDS`) | `QA-API-05`, `QA-DASH-05` |
| **NFR-S2** | Environment-Configured `ALLOWED_ORIGINS` CORS | `backend/main.py` (`CORSMiddleware`) | Container & env configuration review |
| **NFR-S3** | `AbortController` Request Cancellation | `useCollisionSimulation.ts`, `ExoplanetModal.tsx`, `lib/api.ts` | Rapid interaction & unmount checks |
| **NFR-S4** | WebGL Error Boundaries (`Hero` & `Collision` Viewports) | `HeroOrbShowcase.tsx`, `CollisionViewport3D.tsx` | `QA-3D-04` |
| **NFR-S5** | CSV Double-Quote Escaping (`""`) | `DashboardPage.tsx` (`exportCsv`) | `QA-DASH-04` |

---

## Appendix I: Complete UI Copy, Labels, Tooltips & ARIA Inventory

This inventory documents the exact user-facing strings, accessibility labels, tooltips, and status messages present in the frontend components to protect UI consistency and simplify future copy reviews or localization.

### I.1 `Navbar.tsx`
- **Brand Title:** `Orbital Impact`
- **Nav ARIA Label:** `Primary navigation`
- **Navigation Items:** `Overview`, `Collision Lab`, `Phase Physics`, `Dashboard`
- **Primary Button:** `Open Dashboard`

### I.2 `LandingPage.tsx`
- **Hero Eyebrow:** `SPH-Trained Astrophysical Surrogate`
- **Hero H1:** `Planetary Collisions.` / `Predicted in Milliseconds.`
- **Hero Subtitle:** `XGBoost surrogate models trained on 13,000+ Smoothed-Particle Hydrodynamics (SPH) supercomputer simulations predict accretion, grazing hit-and-run trajectories, and catastrophic disruption instantly.` *(flagged in `TD-03` for sync to `20,842`)*
- **Hero Buttons:** `Try Collision Lab`, `Launch Full Dashboard`
- **Phase Physics Eyebrow:** `Under the Hood`
- **Phase Physics H2:** `The physics of planetary impact regimes.`
- **Phase Physics Subtitle:** `Adjust any parameter in the Collision Lab above and watch the live phase-space crosshair move across merger, accretion, hit-and-run, and catastrophic disruption boundaries.`
- **3-Column Bento Headings:**
  1. `SPH Surrogate Modeling`
  2. `Leinhardt–Stewart Scaling Laws`
  3. `Real-Time Inference`

### I.3 `CollisionLab.tsx`
- **Section Eyebrow:** `Interactive Collision Lab`
- **Section H2:** `Configure an impact. Watch physics unfold.`
- **Section Subtitle:** `Choose a canonical giant-impact preset or tune the planetary masses, velocity, and obliquity to run live XGBoost surrogate inference.`
- **Tablist ARIA Label:** `Astrophysical collision presets`
- **Loading Presets Text:** `Loading presets...`
- **Custom Configuration Description:** `Custom parameter configuration — click Simulate Impact to compute outcome.`
- **Parameter Card Title / Subtitle:** `Impact Parameters` / `Pre-collision orbital state`
- **Parameter Card Badge:** `Custom` or `Preset`
- **Core Slider Labels & Units:**
  - `Target Mass` (`M⊕`, `0.1`–`10.0`)
  - `Projectile Mass` (`M⊕`, `0.01`–`5.0`)
  - `Impact Velocity` (`km/s`, `5.0`–`60.0`)
  - `Impact Angle` (`deg`, `0`–`90`)
- **Action Bar Buttons:** `Reset`, `Start Simulation`, `Computing Surrogate...`
- **Telemetry Card Titles & Labels:**
  - Card A: `Predicted Regime` (`Perfect Merger`, `Partial Accretion`, `Hit-and-Run`, `Catastrophic Disruption`)
  - Card B: `Remnant Mass Breakdown`, `M⊕ total input`, `Largest Remnant`, `Second Remnant`, `Ejected Debris`
  - Card C: `Physics Diagnostics`, `Dimensionless Scaling`, `Escape Velocity (v_esc)`, `Normalized Velocity (v / v_esc)`, `Impact Parameter (b = sin θ)`, `Net Angular Momentum (L_net / L_crit)`, `SPH Model Accuracy`, `Connecting...`

### I.4 `AdvancedAnglesSection.tsx`
- **Drawer Toggle Label:** `Advanced Angles & Composition`
- **Compact Slider Labels & Bounds:**
  - `Orbital Inclination` (`-90°` to `+90°`)
  - `Target Spin Tilt` (`0°` to `180°`)
  - `Projectile Spin Tilt` (`0°` to `180°`)
  - `Target Spin Rate` (`-1.00` to `+1.00`, unit `ω/ω_c`)
  - `Target Iron Core` (`5%` to `95%`)
  - `Projectile Iron Core` (`5%` to `95%`)

### I.5 `CoreEnrichmentMeter.tsx`, `ParameterAttributionCard.tsx` & `CopyShareLinkButton.tsx`
- **`CoreEnrichmentMeter`:**
  - Title: `Core Enrichment`
  - Status Badges: `Super-Mercury Candidate`, `Standard Core`
  - Threshold Marker Tooltip: `Super-Mercury threshold (55% Z_lr)`
  - Scale Labels: `0% Fe (Silicate)`, `55% Super-Mercury`, `100% Core`
- **`ParameterAttributionCard`:**
  - Title: `Parameter Attribution`
  - Badge: `SHAP · <regime>` or `TreeSHAP`
  - Empty State: `Run a simulation to inspect per-parameter SHAP impact.`
- **`CopyShareLinkButton`:**
  - Default State: `Copy Share Link`
  - Copied State: `Link Copied!` (`aria-live="polite"`)

### I.6 `DashboardPage.tsx`
- **Sidebar Header:** `Mission Control` (`Chain #N` or `XGBoost`)
- **Preset Section Label:** `Astrophysical Preset`, option `Custom Configuration`
- **NASA Import Button:** `Import NASA Exoplanet`
- **Sliders Section Label:** `Orbital Parameters`
- **Action Button:** `Run Simulation` / `Simulating...`
- **API Status Footer:** `API Connected` / `Connecting...`, `<acc>% Acc`
- **KPI Strip ARIA Label:** `Key telemetry metrics`
- **KPI Titles:**
  - `Predicted Outcome` (warning badge `Extrapolated Bounds`, tooltip `Input exceeds SPH training bounds (γ > 1.0 or v/v_esc > 25)`)
  - `Largest Remnant Mass` (`% M_tot`, conditional button `Chain Remnant → Next Target`)
  - `Ejected Debris %`
  - `Energy Ratio v / v_esc`
- **Analytics Readout:** `Net Angular Momentum (L_net / L_crit)`
- **Run History Section:**
  - Heading: `Simulation Run History`
  - Subtitle: `<N> run logged in this session` / `<N> runs logged in this session`
  - Export Button: `Export CSV`
  - Table Headers: `Time`, `Scenario`, `Inputs (M_tar / M_imp / v / θ)`, `Regime`, `Remnant (M_lr)`, `Debris`, `Action`
  - Empty Row: `Run a simulation to record telemetry snapshots here.`
  - Row Action Button: `Reload`

### I.7 `ExoplanetModal.tsx`
- **Dialog Title:** `Import NASA Exoplanet Target`
- **Subtitle:** `Confirmed planets ≤ 20 M⊕ from <source>`
- **Close Button ARIA Label:** `Close modal`
- **Search Input Placeholder:** `Search planet or host star (e.g., Kepler-10b, GJ 367b)...`
- **Filter Toggle:** `High-Density Candidates`
- **Quick Lookup Chips:** `Kepler-10`, `GJ 367`, `TRAPPIST-1`, `LHS 1140`, plus `Clear filter`
- **Loading State:** `Querying NASA Exoplanet Archive TAP service...`
- **Empty State:** `No confirmed exoplanets match “<query>”.`
- **Row Badge & Action:** `Iron-Rich Candidate`, `Import Target →`
- **Footer:** `Showing <N> of <M> confirmed planets` · `Target slider range: 0.10 – 10.00 M⊕`

### I.8 `CollisionViewport3D.tsx`, `HeroOrbShowcase.tsx` & `PhaseSpacePlot.tsx`
- **`CollisionViewport3D`:**
  - Fallback: `WebGL viewport unavailable in this browser context.`
  - Phase Labels: `Post-Impact`, `Impact Approach`, `Orbital Ready`
  - Cutaway Button: `Cutaway View` (`aria-pressed`)
  - Cutaway Legend: `Iron Core`, `Silicate Mantle`
  - Bottom Hint: `Drag to orbit · Scroll to zoom`
  - Replay Button: `Replay`
- **`HeroOrbShowcase`:**
  - Bottom Hint: `Drag to inspect 3D orbital geometry`
- **`PhaseSpacePlot`:**
  - Title / Subtitle: `Collision Regime Phase Space` / `Impact Angle (θ) vs. Normalized Velocity (v / v_esc)`
  - SVG ARIA Label: `Collision Regime Phase Space Plot`
  - Axis Titles: `Impact Angle θ (deg)`, `Normalized Velocity (v / v_esc)`

---
## Appendix J: Subsystem Verification Checklists & Reference Test Vectors

This appendix provides actionable sign-off checklists and concrete reference test vectors for contributors, reviewers, and CI/QA engineers validating changes across **Orbital Impact (`PCOL`)**.

---

### J.1 Backend ML & Artifact Integrity Checklist (`backend/train.py`, `backend/models/`)
- [ ] `backend/models/regime_classifier.joblib` exists and loads cleanly via `joblib.load`.
- [ ] `backend/models/remnant_regressor.joblib` exists and outputs a 4-element vector `[largest_remnant_mass, second_remnant_mass, debris_mass_fraction, post_impact_core_fraction]`.
- [ ] `backend/models/label_encoder.joblib` contains the exact 4 classes in alphabetical order: `["Catastrophic Disruption", "Hit-and-Run", "Partial Accretion", "Perfect Merger"]`.
- [ ] `backend/models/explainer.joblib` exists and accepts `float32` `(1, 8)` feature matrices without throwing shape/feature-count errors.
- [ ] `backend/models/metrics.json` parses cleanly as UTF-8 JSON and contains `dataset_row_count`, `dataset_files`, `train_row_count`, `validation_row_count`, `features`, `regression_targets`, `regime_classes`, `validation_accuracy`, `r2_scores`, and `trained_at_utc`.
- [ ] `classify_collision_regime` evaluates `Perfect Merger` before `Hit-and-Run`, `Hit-and-Run` before `Catastrophic Disruption`, and defaults remaining intermediate cases to `Partial Accretion`.
- [ ] `download_datasets` resolves `datasetL.csv`, `datasetC.csv`, and `datasetS.csv` across `master` then `main` branches and falls back to existing local files in `backend/data/`.
- [ ] `debris_mass_fraction` targets remain clamped strictly within `[0.0, 1.0]`.
- [ ] `target_core_fraction` and `projectile_core_fraction` remain clipped within `[0.05, 0.95]`.
- [ ] `target_spin_crit` and `spin_orbit_alignment` remain clipped within `[-1.0, 1.0]`.

---

### J.2 Backend FastAPI Server & Endpoint Checklist (`backend/main.py`, `backend/exoplanets.py`)
- [ ] `python -c "import backend.main"` succeeds cleanly from repository root.
- [ ] `uvicorn main:app --port 8000` boots cleanly from `/backend` and loads artifacts inside `lifespan`.
- [ ] `GET /health` returns HTTP `200` with `status: "ok"` and `row_count: 20842` when artifacts are loaded.
- [ ] `GET /health` returns HTTP `503` when `app.state.metrics` is uninitialized.
- [ ] `GET /presets` returns HTTP `200` with all 4 presets (`theia-impact`, `mercury-mantle-stripping`, `super-earth-disruption`, `gentle-accretion`).
- [ ] `GET /exoplanets` returns HTTP `200` with `source`, `cached`, `count`, and `exoplanets` list.
- [ ] `GET /exoplanets?search=GJ+367` returns `GJ 367 b` flagged `is_super_mercury_candidate: true`.
- [ ] `GET /exoplanets?limit=5` respects `limit` clamping `[1, 1000]` and returns at most `5` records.
- [ ] `GET /exoplanets` gracefully serves `FALLBACK_EXOPLANETS` (`6` planets) when NASA TAP times out (`12 s`) and cache is empty.
- [ ] `POST /predict` computes `escape_velocity_kms` matching `11.186 * sqrt((m_tar + m_imp) / (m_tar^(1/3) + m_imp^(1/3)))`.
- [ ] `POST /predict` computes `gamma = m_imp / m_tar` and `impact_parameter_b = sin(radians(impact_angle_deg))`.
- [ ] `POST /predict` sets `is_extrapolated = true` when `gamma > 1.0` or `v_mutual > 25.0`.
- [ ] `POST /predict` sets `super_mercury_candidate = true` when rounded `post_impact_core_fraction > 0.55`.
- [ ] `POST /predict` honors nullable optional fields (`null` angles → `0.0`, `null` cores → `0.3`).
- [ ] `POST /predict` rejects out-of-range parameters (`target_mass <= 0`, `target_mass > 50`, `impact_angle_deg > 90`, `impact_velocity_kms > 200`, `target_core_fraction < 0.05`) with HTTP `422`.
- [ ] `ALLOWED_ORIGINS` env var configures CORS origins properly; `allow_credentials` is `false` when `"*"` is used and `true` when explicit origins are provided.

---

### J.3 Reference `curl` Verification Commands for Local Backend Smoke Testing

#### Check Service Health
```bash
curl -s http://localhost:8000/health
```

#### Check Curated Presets
```bash
curl -s http://localhost:8000/presets
```

#### Check NASA Exoplanet Search & Super-Mercury Flag
```bash
curl -s "http://localhost:8000/exoplanets?search=GJ%20367&limit=10"
```

#### Run Nominal `theia-impact` Prediction
```bash
curl -s -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "target_mass": 0.9,
    "projectile_mass": 0.13,
    "impact_velocity_kms": 11.5,
    "impact_angle_deg": 45.0,
    "orbital_inclination_deg": 0.0,
    "target_obliquity_deg": 0.0,
    "projectile_obliquity_deg": 0.0,
    "target_spin_crit": 0.0,
    "target_core_fraction": 0.3,
    "projectile_core_fraction": 0.3
  }'
```

#### Run Extrapolated-Bounds Verification (`gamma > 1.0`)
```bash
curl -s -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "target_mass": 0.2,
    "projectile_mass": 1.0,
    "impact_velocity_kms": 20.0,
    "impact_angle_deg": 30.0
  }'
```

#### Run Invalid-Bounds Verification (Expect HTTP `422`)
```bash
curl -i -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "target_mass": -1.0,
    "projectile_mass": 0.13,
    "impact_velocity_kms": 11.5,
    "impact_angle_deg": 45.0
  }'
```

---

### J.4 Frontend Build, TypeScript & Static Hygiene Checklist (`frontend/`)
- [ ] `cd frontend && npx tsc --noEmit` completes with zero TypeScript errors.
- [ ] `cd frontend && npm run build` (`tsc -b && vite build`) completes with zero errors.
- [ ] `VITE_API_URL` defaults cleanly to `http://localhost:8000` when `.env` is absent.
- [ ] No duplicate DOM element `id` attributes exist between `CollisionLab` (`idPrefix="lab"`) and `DashboardPage` (`idPrefix="dash"`).
- [ ] Zero React `Warning:` or WebGL errors appear in DevTools Console across `/` and `/dashboard`.

---

### J.5 Landing Showcase (`/`) & Collision Lab Sign-Off Checklist
- [ ] Frosted glass `Navbar` renders at `48px` height (`h-12`) with working anchor links (`Overview`, `Collision Lab`, `Phase Physics`) and `Open Dashboard` pill CTA.
- [ ] `HeroOrbShowcase` renders rotating procedural terrestrial planet + orbiting moonlet + contact shadow.
- [ ] Dragging on `HeroOrbShowcase` orbits smoothly without zooming or blocking page scroll.
- [ ] Clicking **Try Collision Lab** scrolls smoothly to `#collision-lab`.
- [ ] All 4 preset tabs (`Theia Impact`, `Mercury Strip`, `Super-Earth`, `Gentle Merger`) animate the active pill smoothly (`layoutId="collisionLabPresetPill"`).
- [ ] Selecting a preset interpolates all 10 parameters smoothly over `420 ms` and updates URL query parameters once complete.
- [ ] Manually adjusting any slider cancels any active interpolation immediately and displays the `Custom` badge.
- [ ] Expanding **Advanced Angles & Composition** reveals all 6 compact sliders (`Orbital Inclination`, `Target Spin Tilt`, `Projectile Spin Tilt`, `Target Spin Rate`, `Target Iron Core`, `Projectile Iron Core`).
- [ ] Expanding the advanced drawer keeps the sticky right 3D viewport and **Start Simulation** / **Reset** bar visible above the fold on desktop (`lg`).
- [ ] Clicking **Start Simulation** transitions through `Computing Surrogate...`, animates the 3D projectile approach, triggers post-impact physics, and reveals **Replay**.
- [ ] Clicking **Reset** restores `simPhase = "idle"`, clears `chainIndex`, and resets parameters to the active preset (or `theia-impact` fallback).
- [ ] Bottom telemetry cards render regime probabilities, remnant mass breakdown, `CoreEnrichmentMeter`, physics diagnostics, and live `SPH Model Accuracy` badge.
- [ ] `#phase-physics` band renders `PhaseSpacePlot` SVG and 3 white Bento cards on `#F5F5F7` background.

---

### J.6 3D WebGL Viewport & Cutaway Physics Checklist (`CollisionViewport3D.tsx`)
- [ ] Starfield (`1,200` stars) and deep-obsidian `#0B0D14` backdrop render inside `rounded-3xl` Bento frame.
- [ ] Cube-root radius scaling visibly reflects changes to `target_mass` (`0.1`–`10.0 M⊕`) and `projectile_mass` (`0.01`–`5.0 M⊕`).
- [ ] `impact_angle_deg` (`0°`–`90°`) updates vertical contact point `contactY` and `#38BDF8` Bezier arc before launch.
- [ ] `orbital_inclination_deg` (`-90°`–`+90°`) tilts the approach trajectory plane out of the equatorial plane.
- [ ] `target_obliquity_deg` and `projectile_obliquity_deg` tilt the glowing cyan/amber polar spin-axis rods.
- [ ] `target_spin_crit` changes target spin speed and direction (`-1.0` retrograde vs `+1.0` prograde).
- [ ] `Perfect Merger` coalesces both bodies into a single cooling molten planet with no accretion torus or debris cloud.
- [ ] `Partial Accretion` coalesces bodies and displays a rotating `#FF9F0A` torus ring plus `160` orbiting debris particles.
- [ ] `Hit-and-Run` deflects both target and projectile along inclined paths with a fading `160`-particle wake.
- [ ] `Catastrophic Disruption` shrinks the target to a hot core remnant and blasts `160` dodecahedron debris fragments radially outward.
- [ ] Enabling **Cutaway View** reveals 3/4 mantle shells, slice caps, metallic iron cores, and the `Iron Core / Silicate Mantle` legend pill.
- [ ] Enabling **Cutaway View** freezes planetary Y-spin (`rotation.y = 0`) so the open cutaway quadrant remains facing the camera.
- [ ] Post-impact target iron core smoothly animates from `initialCoreFraction` to `postImpactCoreFraction` when a simulation completes.
- [ ] Narrow/portrait viewports auto-adjust camera Z distance (`aspect < 1.15`) so the full orbital scene stays framed.
- [ ] Clicking **Replay** restarts the approach + contact animation cleanly without issuing a redundant `/predict` request.

---

### J.7 Mission Control Dashboard (`/dashboard`) Sign-Off Checklist
- [ ] Left sidebar renders at fixed `280px` width on desktop (`lg:w-[280px]`) with independent vertical scrolling.
- [ ] Preset `<select>` dropdown and 2×2 quick-preset button grid stay synchronized with `activePresetId`.
- [ ] Clicking **Import NASA Exoplanet** opens `ExoplanetModal`; selecting a planet updates `target_mass` (and `target_core_fraction = 0.55` for Super-Mercury candidates) and renders the imported planet summary card.
- [ ] Selecting any canonical preset clears the `importedExoplanet` summary banner.
- [ ] Clicking **Run Simulation** updates all 4 KPI cards (`Predicted Outcome`, `Largest Remnant Mass`, `Ejected Debris %`, `Energy Ratio v / v_esc`).
- [ ] Inputs with `gamma > 1.0` or `v_mutual > 25.0` display the amber **Extrapolated Bounds** badge on `Predicted Outcome`.
- [ ] `ParameterAttributionCard` renders up to 5 ranked TreeSHAP bars with positive (`#0071E3`) and negative (`#AEAEB2`) styling.
- [ ] `CoreEnrichmentMeter` displays `% Fe`, `% Δ` relative to `target_core_fraction`, `55%` vertical marker line, and **Super-Mercury Candidate** badge when `super_mercury_candidate === true`.
- [ ] `Net Angular Momentum (L_net / L_crit)` displays rounded to 3 decimal places.
- [ ] **Chain Remnant → Next Target** appears only when `simPhase === "post_impact"`, `!isPredicting`, `regime !== "Catastrophic Disruption"`, and `largest_remnant_mass >= 0.05`.
- [ ] Clicking **Chain Remnant → Next Target** promotes clamped remnant mass and core fraction, switches sidebar badge to `Chain #2`, and sets up the next chained run.
- [ ] **Simulation Run History** logs every simulated run (excluding mount/preset previews) with `Time`, `Scenario` (`Chain #N` badge when applicable), `Inputs`, `Regime` pill, `M_lr`, `Debris`, and **Reload** button.
- [ ] Clicking **Reload** restores exact 10 parameters and `chainIndex`, re-runs `/predict`, and replays the 3D collision.
- [ ] Clicking **Export CSV** is disabled when `history.length === 0` and downloads a valid 22-column `orbital-impact-runs-YYYY-MM-DD.csv` file when runs exist.

---

### J.8 URL Deep-Linking & Reference Share Test Vectors

#### Test Vector 1: Canonical `theia-impact` URL
```text
/dashboard?m1=0.9&m2=0.13&v=11.5&angle=45&inc=0&tobl=0&pobl=0&spin=0&z1=0.3&z2=0.3
```
- **Expected:** Hydrates `theia-impact` preset (`activePresetId === "theia-impact"`), not `"custom"`.

#### Test Vector 2: Custom 3D Spin-Orbit + Iron-Rich Mercury Target URL
```text
/dashboard?m1=0.63&m2=0.18&v=28.5&angle=38&inc=-22&tobl=45&pobl=110&spin=0.65&z1=0.55&z2=0.4
```
- **Expected:** Hydrates exact bounded values across all 10 sliders, sets `activePresetId === "custom"`, positions `PhaseSpacePlot` crosshair immediately, and runs initial `POST /predict`.

#### Test Vector 3: Malformed & Out-of-Bounds URL Resilience
```text
/?m1=999&m2=-5&v=abc&angle=120&inc=-200&tobl=300&pobl=NaN&spin=4&z1=0.01&z2=0.99
```
- **Expected:**
  - `m1` clamps to `10.0` (`PARAM_BOUNDS.target_mass.max`)
  - `m2` clamps to `0.01` (`PARAM_BOUNDS.projectile_mass.min`)
  - `v` (`"abc"`) falls back to `DEFAULT_PARAMS.impact_velocity_kms` (`11.5`)
  - `angle` clamps to `90`
  - `inc` clamps to `-90`
  - `tobl` clamps to `180`
  - `pobl` (`"NaN"`) falls back to `0`
  - `spin` clamps to `1.0`
  - `z1` clamps to `0.05`
  - `z2` clamps to `0.95`
  - Application loads with zero runtime exceptions.

---

### J.9 Design System & Accessibility Sign-Off Checklist
- [ ] Page canvas uses `#FFFFFF` and elevated Bento containers use `#F5F5F7` with `border-black/[0.06]` or `#D2D2D7` hairlines.
- [ ] All headings use SF Pro system stack with `-0.03em` display tracking (`-0.02em` on card titles).
- [ ] All dynamic numeric readouts use `.tabular-nums` (`font-variant-numeric: tabular-nums`).
- [ ] Primary CTAs use `#0071E3` (`hover:bg-[#0077ED]`) pill styling (`rounded-full`).
- [ ] Every form control (`<input type="range">`, `<select>`) has a programmatic `<label htmlFor="...">`.
- [ ] Keyboard `Tab` navigation reaches all interactive controls with visible `focus-visible` outlines.
- [ ] `ExoplanetModal` traps focus visually via backdrop, autofocuses the search input, and closes on `Escape`.
- [ ] Mobile (`375px` width) renders zero horizontal page overflow across `/` and `/dashboard`.

---

## Appendix K: Layout Wireframes, Worked Physics Examples & Operational Playbook

### K.1 Structural Wireframes (Desktop Breakpoint `>= 1024px`)

#### K.1.1 Sticky Navigation Bar (`Navbar.tsx`, `h-12`)
```text
+---------------------------------------------------------------------------------------------------+
| (*) Orbital Impact         Overview   Collision Lab   Phase Physics   Dashboard    [Open Dashboard]|
+---------------------------------------------------------------------------------------------------+
```

#### K.1.2 Landing Page (`/`, `LandingPage.tsx`)
```text
+---------------------------------------------------------------------------------------------------+
|                                  SPH-Trained Astrophysical Surrogate                              |
|                             Planetary Collisions. Predicted in Milliseconds.                      |
|                     XGBoost surrogate models trained on SPH simulations predict...                |
|                        [ Try Collision Lab ]      Launch Full Dashboard >                         |
|                                                                                                   |
|                        +---------------------------------------------------+                      |
|                        |         HeroOrbShowcase (3D WebGL Canvas)         |                      |
|                        |     Rotating Terrestrial Orb + Moonlet Torus      |                      |
|                        +---------------------------------------------------+                      |
|                                Drag to inspect 3D orbital geometry                                |
+---------------------------------------------------------------------------------------------------+
|                                    Interactive Collision Lab                                      |
|                         Configure an impact. Watch physics unfold.                                |
|                 ( (Theia Impact) | Mercury Strip | Super-Earth | Gentle Merger )                  |
|                                                                                                   |
| +----------------------------------+ +----------------------------------------------------------+ |
| | Impact Parameters       [Preset] | | [● Partial Accretion · Orbital Ready]     [Cutaway View] | |
| |                                  | |                                                          | |
| | Target Mass          0.90 M⊕     | |              Deep-Obsidian 3D Viewport                   | |
| | [======o-------------------]     | |                       (#0B0D14)                          | |
| |                                  | |        *  Projectile ----->  ( Target )                  | |
| | Projectile Mass      0.13 M⊕     | |           Bezier Arc (#38BDF8) + Spin Rods               | |
| | [==o-----------------------]     | |                                                          | |
| |                                  | | Drag to orbit · Scroll to zoom                [Replay]   | |
| | Impact Velocity      11.5 km/s   | +----------------------------------------------------------+ |
| | [====o---------------------]     | | Partial Accretion · 0.90 vs 0.13 M⊕ at 11.5 km/s         | |
| |                                  | |                                [Reset] [▶ Start Simulation] |
| | Impact Angle          45 deg     | +----------------------------------------------------------+ |
| | [============o-------------]     |                                                              |
| |                                  |                                                              |
| | [ Advanced Angles & Comp.  v ]   |                                                              |
| |                                  |                                                              |
| | [ Copy Share Link ]              |                                                              |
| +----------------------------------+                                                              |
|                                                                                                   |
| +------------------------------+ +------------------------------+ +-----------------------------+ |
| | Predicted Regime             | | Remnant Mass Breakdown       | | Physics Diagnostics         | |
| | Partial Accretion            | | 1.03 M⊕ total input          | | Dimensionless Scaling       | |
| |                              | |                              | |                             | |
| | Perfect Merger        [==]   | | Largest Remnant    [======]  | | Escape Velocity   9.34 km/s | |
| | Partial Accretion     [====] | | Second Remnant     [==]      | | Normalized Vel.   1.232x    | |
| | Hit-and-Run           [=]    | | Ejected Debris     [=]       | | Impact Parameter  0.707     | |
| | Catastrophic Disr.    []     | |                              | | Net Ang. Momentum 0.101     | |
| |                              | | Core Enrichment (55% mark)   | | [✓ SPH Model Accuracy 96.7%]| |
| +------------------------------+ +------------------------------+ +-----------------------------+ |
+---------------------------------------------------------------------------------------------------+
|                                         Under the Hood (#F5F5F7)                                  |
|                              The physics of planetary impact regimes.                             |
| +-----------------------------------------------------------------------------------------------+ |
| | Collision Regime Phase Space (SVG)                     [θ = 45° · v/v_esc = 1.23x]            | |
| |  7.5x |                         Catastrophic Disruption                                       | |
| |  3.0x |   Partial Accretion        (+) Crosshair            Hit-and-Run                       | |
| |  0.5x |   Perfect Merger                                                                      | |
| |       +--------------------------------------------------------------------------- 90°        | |
| +-----------------------------------------------------------------------------------------------+ |
| [ SPH Surrogate Modeling ]      [ Leinhardt-Stewart Scaling Laws ]      [ Real-Time Inference ]   |
+---------------------------------------------------------------------------------------------------+
```

#### K.1.3 Mission Control Dashboard (`/dashboard`, `DashboardPage.tsx`)
```text
+--------------------+------------------------------------------------------------------------------+
| Mission Control    | [Predicted Outcome]  [Largest Remnant]   [Ejected Debris %]  [v / v_esc]     |
|           [XGBoost]| [  (+ Extrapolated)] [+ Chain Remnant ->]                                    |
|                    +---------------------------------------------+--------------------------------+
| Preset Select [v]  |                                             | PhaseSpacePlot (compact)       |
| [Theia]  [Mercury] |       CollisionViewport3D (#0B0D14)         |                                |
| [SuperE] [Gentle ] |       60% Width (lg:col-span-6)             |--------------------------------|
|                    |                                             | CoreEnrichmentMeter (compact)  |
| [Import Exoplanet] |       Cutaway View / Spin-Orbit /           | Net Angular Momentum (L_net)   |
| (Imported Summary) |       160-Particle Debris Cloud             |--------------------------------|
|                    |                                             | ParameterAttributionCard       |
| Orbital Parameters |                                             | (Top 5 TreeSHAP Bars)          |
| - Target Mass      +---------------------------------------------+--------------------------------+
| - Projectile Mass  | Simulation Run History                                          [Export CSV] |
| - Impact Velocity  | +--------------------------------------------------------------------------+ |
| - Impact Angle     | | Time | Scenario | Inputs | Regime | Remnant (M_lr) | Debris | [Reload]   | |
| [Advanced Angles v]| | ...  | Chain #2 | ...    | ...    | ...            | ...    | [Reload]   | |
|                    | +--------------------------------------------------------------------------+ |
| [ Run Simulation ] |                                                                              |
| [Copy Share Link ] |                                                                              |
| ✓ API Connected    |                                                                              |
+--------------------+------------------------------------------------------------------------------+
```

#### K.1.4 NASA Exoplanet Import Modal (`ExoplanetModal.tsx`)
```text
+----------------------------------------------------------------------------------+
| (Globe) Import NASA Exoplanet Target                                         [X] |
| Confirmed planets <= 20 M⊕ from NASA Exoplanet Archive (pscomppars)              |
|----------------------------------------------------------------------------------|
| [ (Search) Search planet or host star...          ]  [ * High-Density Candidates]|
| Quick lookup: [Kepler-10] [GJ 367] [TRAPPIST-1] [LHS 1140]          Clear filter |
|----------------------------------------------------------------------------------|
| GJ 367 b   [Iron-Rich Candidate]                                      0.63 M⊕    |
|   Host: GJ 367 · Radius: 0.70 R⊕ · Period: 0.32 d · Dist: 9.4 pc   Import Target>|
|----------------------------------------------------------------------------------|
| Kepler-10 b                                                           3.26 M⊕    |
|   Host: Kepler-10 · Radius: 1.47 R⊕ · Period: 0.84 d · 186.5 pc    Import Target>|
|----------------------------------------------------------------------------------|
| Showing X of Y confirmed planets                    Target slider range: 0.1-10  |
+----------------------------------------------------------------------------------+
```

---

### K.2 Worked Step-by-Step Physics & Feature Engineering Walkthroughs

#### Walkthrough 1: `theia-impact` (Standard Planar Differentiation)
- **Inputs:**
  - `target_mass` = `0.9`
  - `projectile_mass` = `0.13`
  - `impact_velocity_kms` = `11.5`
  - `impact_angle_deg` = `45.0`
  - `orbital_inclination_deg` = `0.0`
  - `target_obliquity_deg` = `0.0`
  - `projectile_obliquity_deg` = `0.0`
  - `target_spin_crit` = `0.0`
  - `target_core_fraction` = `0.3`
  - `projectile_core_fraction` = `0.3`
- **Step 1 — Mutual Escape Velocity:**
  - `0.9^(1/3)` ≈ `0.965489`
  - `0.13^(1/3)` ≈ `0.506580`
  - `(0.9 + 0.13) / (0.965489 + 0.506580)` = `1.03 / 1.472069` ≈ `0.699695`
  - `v_esc` = `11.186 * sqrt(0.699695)` ≈ `9.3568 km/s`
- **Step 2 — Dimensionless Ratios:**
  - `gamma` = `0.13 / 0.9` = `0.144444`
  - `b` = `sin(45°)` = `0.707107`
  - `v_mutual` = `11.5 / 9.3568` ≈ `1.22905`
- **Step 3 — 3D Spin-Orbit Coupling:**
  - `inc_rad = 0`, `targ_obl_rad = 0`, `proj_obl_rad = 0`
  - `spin_orbit_alignment` = `cos(0) * (0.85 + 0.15 * cos(0))` = `1.0`
  - `effective_spin` = `0.0 * 1.0` = `0.0`
- **Step 4 — Net Angular Momentum Ratio:**
  - `orbital_l_norm` = `(0.144444 / (1.144444^2)) * 0.707107 * 1.22905 * 1.0` ≈ `0.09585`
  - `spin_l_norm` = `0.35 * 0.0 * 1.0` = `0.0`
  - `net_angular_momentum_ratio` ≈ `0.09585`
- **Step 5 — Extrapolation Check:**
  - `gamma <= 1.0` and `v_mutual <= 25.0` → `is_extrapolated = false`.

#### Walkthrough 2: Inclined Spinning Super-Mercury Mantle Stripping
- **Inputs:**
  - `target_mass` = `0.63` (e.g., imported `GJ 367 b`)
  - `projectile_mass` = `0.25`
  - `impact_velocity_kms` = `30.0`
  - `impact_angle_deg` = `35.0`
  - `orbital_inclination_deg` = `20.0`
  - `target_obliquity_deg` = `50.0`
  - `projectile_obliquity_deg` = `110.0`
  - `target_spin_crit` = `0.60`
  - `target_core_fraction` = `0.55`
  - `projectile_core_fraction` = `0.40`
- **Step 1 — Mutual Escape Velocity:**
  - `0.63^(1/3)` ≈ `0.857262`, `0.25^(1/3)` ≈ `0.629961`
  - `v_esc` = `11.186 * sqrt(0.88 / 1.487223)` ≈ `8.6048 km/s`
- **Step 2 — Dimensionless Ratios:**
  - `gamma` = `0.25 / 0.63` = `0.396825`
  - `b` = `sin(35°)` = `0.573576`
  - `v_mutual` = `30.0 / 8.6048` ≈ `3.4864`
- **Step 3 — 3D Spin-Orbit Alignment:**
  - `targ_obl_rad - inc_rad` = `30°` (`cos(30°) ≈ 0.866025`)
  - `proj_obl_rad - inc_rad` = `90°` (`cos(90°) = 0.0`)
  - `spin_orbit_alignment` = `0.866025 * (0.85 + 0.15 * 0.0)` ≈ `0.736122`
  - `effective_spin` = `0.60 * 0.736122` ≈ `0.441673`
- **Step 4 — Mass-Weighted Core Shift:**
  - `gamma / (1 + gamma)` = `0.396825 / 1.396825` ≈ `0.284091`
  - `1 - 0.5 * b` = `1 - 0.286788` = `0.713212`
  - `mass_weighted_z_shift` = `(0.40 - 0.55) * 0.284091 * 0.713212` ≈ `-0.03039`
  - Added to regressor base prediction `base_z_lr`, clipped to `[0.0, 1.0]`.
- **Step 5 — Angular Momentum:**
  - `orbital_l_norm` = `(0.396825 / 1.396825^2) * 0.573576 * 3.4864 * cos(20°)` ≈ `0.38219`
  - `spin_l_norm` = `0.35 * 0.60 * cos(30°)` ≈ `0.18187`
  - `net_angular_momentum_ratio` ≈ `0.56406`

#### Walkthrough 3: Out-of-Distribution (`is_extrapolated = true`) Case
- **Inputs:** `target_mass = 0.25`, `projectile_mass = 0.50`, `impact_velocity_kms = 15.0`, `impact_angle_deg = 20.0`.
- **Calculation:** `gamma = 0.50 / 0.25 = 2.0 > 1.0`.
- **Result:** Backend returns `is_extrapolated = true`; Dashboard `Predicted Outcome` card renders the amber **Extrapolated Bounds** badge.

---

### K.3 Sample HTTP Error & Health Payloads

#### `422 Unprocessable Entity` (FastAPI/Pydantic Bounds Failure)
Triggered when, for example, `impact_angle_deg` is `105` (`> 90.0`):
```json
{
  "detail": [
    {
      "type": "less_than_equal",
      "loc": ["body", "impact_angle_deg"],
      "msg": "Input should be less than or equal to 90",
      "input": 105,
      "ctx": { "le": 90.0 }
    }
  ]
}
```

#### `503 Service Unavailable` (Uninitialized ML State)
Triggered if `app.state.classifier`, `regressor`, `label_encoder`, or `metrics` is missing:
```json
{
  "detail": "Inference models are not initialized."
}
```

#### `GET /exoplanets` Fallback Response Shape
```json
{
  "source": "Curated NASA Exoplanet Fallback",
  "cached": false,
  "count": 6,
  "exoplanets": [
    {
      "pl_name": "GJ 367 b",
      "hostname": "GJ 367",
      "pl_bmasse": 0.633,
      "pl_rade": 0.699,
      "pl_orbper": 0.3219,
      "sy_dist": 9.41,
      "discoverymethod": "Radial Velocity",
      "disc_year": 2021,
      "is_super_mercury_candidate": true
    }
  ]
}
```

---

### K.4 Git & Pull Request Operational Playbook (Per `AGENTS.md` & `CONTRIBUTING.md`)

1. **Sync local `main` from upstream `origin`:**
   ```bash
   git checkout main
   git pull origin main
   ```
2. **Create an issue-scoped branch (never commit directly to `main`):**
   ```bash
   git checkout -b feat/issue-20-prd-and-docs
   ```
3. **Stage only intended files (avoid untracked temporary directories or unrelated local artifacts):**
   ```bash
   git add PRD.md
   git status
   ```
4. **Run the mandatory pre-PR verification gate:**
   ```bash
   backend/.venv/bin/python -c "import backend.main"
   cd frontend && npx tsc --noEmit && npm run build
   ```
5. **Commit and push to personal fork (`fork`) if upstream `origin` is read-only:**
   ```bash
   git commit -m "docs: add comprehensive PRD.md"
   git push -u fork feat/issue-20-prd-and-docs
   ```
6. **Open Pull Request against `Sayan-Mukherjee99/PCOL:main`:**
   - Include `Closes #<issue-number>` in the PR description.
   - Attach verification output confirming zero Python import errors, zero TypeScript errors, and clean Vite production build.

---

### K.5 Document Revision History

| Version | Date (UTC) | Baseline Commit | Authoring Notes |
|---|---|---|---|
| `1.0` | `2026-12-15` | `afab340` | Initial PRD covering architecture, functional requirements, ML specs, and known gaps |
| `2.0` | `2026-12-15` | `afab340` | Expanded full engineering specification with Agile Epic/User Story catalog, complete API/CSV/3D data dictionaries, worked physics walkthroughs, wireframes, RTM, and QA verification suite |

---

## Appendix L: TypeScript Contracts, Design Tokens & End-to-End Telemetry Lineage

### L.1 Complete TypeScript API Contract Reference (`frontend/src/types/api.ts`)

#### `PredictRequest`
```ts
export interface PredictRequest {
  target_mass: number;
  projectile_mass: number;
  impact_velocity_kms: number;
  impact_angle_deg: number;
  orbital_inclination_deg: number;
  target_obliquity_deg: number;
  projectile_obliquity_deg: number;
  target_spin_crit: number;
  target_core_fraction: number;
  projectile_core_fraction: number;
}
```

#### `FeatureAttribution` & `PredictResponse`
```ts
export interface FeatureAttribution {
  feature: string;
  label: string;
  contribution_pct: number;
  shap_value: number;
}

export interface PredictResponse {
  regime: string;
  regime_probabilities: Record<string, number>;
  largest_remnant_mass: number;
  second_remnant_mass: number;
  debris_mass_fraction: number;
  post_impact_core_fraction: number;
  largest_remnant_iron_fraction: number;
  super_mercury_candidate: boolean;
  net_angular_momentum_ratio: number;
  escape_velocity_kms: number;
  v_mutual: number;
  impact_parameter_b: number;
  gamma: number;
  is_extrapolated: boolean;
  feature_attributions: FeatureAttribution[];
}
```

#### `PresetScenario` & `PresetsResponse`
```ts
export interface PresetScenario {
  id: string;
  name: string;
  description: string;
  target_mass: number;
  projectile_mass: number;
  impact_velocity_kms: number;
  impact_angle_deg: number;
  orbital_inclination_deg: number;
  target_obliquity_deg: number;
  projectile_obliquity_deg: number;
  target_spin_crit: number;
  target_core_fraction: number;
  projectile_core_fraction: number;
}

export interface PresetsResponse {
  presets: PresetScenario[];
}
```

#### `HealthResponse`
```ts
export interface HealthResponse {
  status: string;
  dataset_source: string;
  row_count: number;
  validation_metrics: {
    validation_accuracy: number;
    r2_scores: {
      overall_mean: number;
      largest_remnant_mass: number;
      second_remnant_mass: number;
      debris_mass_fraction: number;
      largest_remnant_iron_fraction?: number;
      post_impact_core_fraction?: number;
    };
    train_row_count: number;
    validation_row_count: number;
    regime_classes: string[];
    dataset_files?: string[];
    trained_at_utc: string;
  };
}
```

#### `ExoplanetRecord` & `ExoplanetsResponse`
```ts
export interface ExoplanetRecord {
  pl_name: string;
  hostname: string;
  pl_bmasse: number;
  pl_rade: number | null;
  pl_orbper: number | null;
  sy_dist: number | null;
  discoverymethod: string | null;
  disc_year: number | null;
  is_super_mercury_candidate: boolean;
}

export interface ExoplanetsResponse {
  source: string;
  cached: boolean;
  count: number;
  exoplanets: ExoplanetRecord[];
}
```

---

### L.2 Component Prop & Controller Interface Catalog

| Component / Hook | Interface / Signature | Key State / Props |
|---|---|---|
| `useCollisionSimulation` | `options?: UseCollisionSimulationOptions` | Returns `presets`, `activePresetId`, `params`, `prediction`, `health`, `isPredicting`, `error`, `simRunId`, `simPhase`, `chainIndex`, `setSimPhase`, `updateParam`, `selectPreset`, `simulateImpact`, `reloadParamsAndSimulate`, `chainRemnantToNextTarget`, `resetSimulation` |
| `CollisionLab` | `{ sim: CollisionSimulationController }` | Consumes controller state; exports `SliderRow` helper component |
| `SliderRow` | `{ id, label, value, min, max, step, unit, decimals, onChange }` | Binds `--range-progress` CSS variable for Apple-style track fill |
| `AdvancedAnglesSection` | `{ idPrefix, params, onUpdateParam }` | Local `isOpen` toggle; renders 6 `CompactSlider` controls |
| `CoreEnrichmentMeter` | `{ ironFraction, initialCoreFraction?, isSuperMercury, compact? }` | Renders `% Fe`, delta `% Δ`, 55% threshold marker, and Super-Mercury badge |
| `ParameterAttributionCard` | `{ attributions, regime }` | Renders top 5 TreeSHAP items with signed bars |
| `CopyShareLinkButton` | `{ params, className? }` | Local `copied` boolean + `timerRef` (2,000 ms reset) |
| `PhaseSpacePlot` | `{ params, prediction, compact? }` | Renders responsive `680×380` SVG + live pulsing crosshair |
| `CollisionViewport3D` | `{ params, prediction, simRunId, simPhase, onPhaseChange }` | Local `replayNonce` & `cutaway` state; wraps `<Canvas>` in `ViewportErrorBoundary` |
| `HeroOrbShowcase` | `()` (no props) | Wraps `PlanetarySystem` `<Canvas>` in `CanvasErrorBoundary` with `OrbFallback` |
| `ExoplanetModal` | `{ open, onClose, onSelectPlanet }` | Local `planets`, `source`, `query`, `onlySuperMercury`, `loading`, `error` |
| `DashboardPage` | `()` (no props) | Local `history: SimulationRunEntry[]`, `exoplanetModalOpen`, `importedExoplanet` |
| `LandingPage` | `()` (no props) | Instantiates `useCollisionSimulation()` and shares `sim` across `CollisionLab` and `PhaseSpacePlot` |

---

### L.3 Complete CSS & Tailwind Design Token Specification (`index.css`, `tailwind.config.ts`)

#### CSS Custom Properties (`:root`)
- `--bg-canvas`: `#ffffff`
- `--surface-bento`: `#f5f5f7`
- `--border-hairline`: `#d2d2d7`
- `--text-primary`: `#1d1d1f`
- `--text-secondary`: `#6e6e73`
- `--accent-blue`: `#0071e3`
- `--accent-blue-hover`: `#0077ed`

#### Tailwind Theme Extensions (`tailwind.config.ts`)
- `colors.canvas`: `#FFFFFF`
- `colors.bento`: `#F5F5F7`
- `colors.hairline`: `#D2D2D7`
- `colors.ink.primary`: `#1D1D1F`
- `colors.ink.secondary`: `#6E6E73`
- `colors.apple.blue`: `#0071E3`
- `colors.apple.blueHover`: `#0077ED`
- `letterSpacing.display`: `-0.03em`
- `fontFamily.sans`: `["-apple-system", "BlinkMacSystemFont", '"SF Pro Display"', '"SF Pro Text"', '"Helvetica Neue"', "sans-serif"]`

#### Utility & Component Classes (`index.css`)
- `.apple-bento`: Applies `background-color: var(--surface-bento)` and `1px solid var(--border-hairline)`.
- `.apple-pill-primary`: Flex-centered pill button with `rounded-full`, `#0071E3` fill, `#0077ED` hover, white medium text, and `focus-visible` `#0071E3/40` ring.
- `.tabular-nums`: Sets `font-variant-numeric: tabular-nums`.
- `.apple-slider`: Custom cross-browser range input (`-webkit-slider-thumb` and `-moz-range-thumb`) with `4px` dynamic gradient track and `18px` elevated white circular thumb.

---

### L.4 End-to-End Parameter-to-Output Lineage Matrix

| UI Control (`Slider` / `Input`) | `PredictRequest` Field | Backend Transform (`backend/main.py`) | XGBoost Feature Index | Primary Visual & Telemetry Outputs |
|---|---|---|---|---|
| **Target Mass** | `target_mass` | Direct `M_tar` + `v_esc` + `gamma` | `0` (`M_tar`), `1` (`gamma`), `3` (`v_mutual`) | `rTarget` sphere scale, `PhaseSpacePlot` Y-position, `Largest Remnant Mass`, `v_esc`, `v_mutual` |
| **Projectile Mass** | `projectile_mass` | `gamma = m_imp / m_tar` + `v_esc` | `1` (`gamma`), `3` (`v_mutual`) | `rProjectile` sphere scale, `Second Remnant`, `v_esc`, `is_extrapolated` (`gamma > 1.0`) |
| **Impact Velocity** | `impact_velocity_kms` | `v_mutual = v_imp / v_esc` | `3` (`v_mutual`) | `approachDuration` speed, `debris` expansion speed, `PhaseSpacePlot` Y-position, `v / v_esc` KPI |
| **Impact Angle** | `impact_angle_deg` | `b = sin(radians(angle))` | `2` (`b`) | `contactY` offset, Bezier arc endpoint, `PhaseSpacePlot` X-position, `b = sin θ` readout |
| **Orbital Inclination** | `orbital_inclination_deg` | `spin_orbit_alignment` + `orbital_l_norm` | `6` (`effective_spin`), `7` (`spin_orbit_alignment`) | 3D X-axis tilt of `startPos` & `approachCurve`, Hit-and-Run deflection Z-tilt, `L_net / L_crit` |
| **Target Spin Tilt** | `target_obliquity_deg` | `cos(targ_obl - inc)` inside alignment & `spin_l_norm` | `6`, `7` | 3D Z-rotation of target planet & cyan polar spin rod, `L_net / L_crit` |
| **Projectile Spin Tilt** | `projectile_obliquity_deg` | `cos(proj_obl - inc)` inside alignment | `6`, `7` | 3D Z-rotation of projectile planet & amber polar spin rod |
| **Target Spin Rate** | `target_spin_crit` | `effective_spin = spin * alignment` + `spin_l_norm` | `6` (`effective_spin`) | Target 3D axial rotation speed (`0.15 + spin * 2.5` rad/s), `L_net / L_crit` |
| **Target Iron Core** | `target_core_fraction` | `z_targ` + `mass_weighted_z_shift` | `4` (`target_core_fraction`) | Pre-impact cutaway core scale, `CoreEnrichmentMeter` baseline & `% Δ`, `post_impact_core_fraction` |
| **Projectile Iron Core** | `projectile_core_fraction` | `z_imp` + `mass_weighted_z_shift` | `5` (`projectile_core_fraction`) | Projectile cutaway core scale, `post_impact_core_fraction`, `super_mercury_candidate` |

---

### L.5 Build & Deployment Artifact Checklist
- `backend/models/regime_classifier.joblib` (tracked in Git)
- `backend/models/remnant_regressor.joblib` (tracked in Git)
- `backend/models/label_encoder.joblib` (tracked in Git)
- `backend/models/explainer.joblib` (tracked in Git)
- `backend/models/metrics.json` (tracked in Git)
- `backend/data/datasetL.csv`, `datasetC.csv`, `datasetS.csv` (gitignored, downloaded locally on demand by `backend/train.py`)
- `frontend/dist/` (gitignored, generated by `npm run build`)

---

## Appendix M: Automated Test Suite Blueprint (`pytest` & `vitest`)

As noted in `TD-05`, `.github/workflows/ci.yml` currently runs import, typecheck, and Vite production build verification. This appendix defines the concrete automated test specifications ready for implementation in `backend/tests/` (`pytest`) and `frontend/src/__tests__/` (`vitest`).

---

### M.1 Backend Test Specification (`backend/tests/test_api.py` & `test_train.py`)

#### M.1.1 Required Test Fixtures
1. **`client` (`FastAPI TestClient`):**
   - Uses `with TestClient(app) as c:` so FastAPI `lifespan` executes `load_artifacts(app)` before test requests run.
2. **`unloaded_client`:**
   - Clears `app.state.metrics`, `app.state.classifier`, `app.state.regressor`, and `app.state.label_encoder` temporarily to verify `503 Service Unavailable` guardrails.
3. **`sample_sph_dataframe`:**
   - Minimal synthetic `pandas.DataFrame` containing `M_tar`, `gamma`, `b`, `v_mutual`, `targ_ratio_lr`, `imp_ratio_slr` covering all 4 `classify_collision_regime` branches.

#### M.1.2 Backend Unit & Integration Test Cases

| Test Function | Target Module | Assertions & Expected Behavior |
|---|---|---|
| `test_health_ok` | `main.py` | `GET /health` returns `200`, `status == "ok"`, `row_count == 20842`, `validation_accuracy > 0.96`. |
| `test_health_uninitialized_returns_503` | `main.py` | `GET /health` returns `503` with `"Models are not loaded."` when `app.state.metrics` is `None`. |
| `test_presets_returns_four_canonical_scenarios` | `main.py` | `GET /presets` returns `200`, `len(presets) == 4`, IDs match `{"theia-impact", "mercury-mantle-stripping", "super-earth-disruption", "gentle-accretion"}`. |
| `test_predict_theia_preset_invariants` | `main.py` | `POST /predict` returns `200`, `sum(regime_probabilities.values()) == pytest.approx(1.0, abs=1e-4)`, `is_extrapolated is False`, `0.0 <= debris_mass_fraction <= 1.0`, `post_impact_core_fraction == largest_remnant_iron_fraction`. |
| `test_predict_escape_velocity_formula` | `main.py` | `compute_mutual_escape_velocity(1.0, 1.0)` equals `11.186`; `compute_mutual_escape_velocity(0.9, 0.13)` matches analytical formula within `1e-6`. |
| `test_predict_extrapolated_high_gamma` | `main.py` | `target_mass=0.2, projectile_mass=0.5` (`gamma=2.5`) yields `is_extrapolated is True`. |
| `test_predict_extrapolated_high_v_mutual` | `main.py` | `target_mass=0.1, projectile_mass=0.01, impact_velocity_kms=200.0` yields `v_mutual > 25.0` and `is_extrapolated is True`. |
| `test_predict_nullable_defaults` | `main.py` | Sending `null` for `orbital_inclination_deg`, `target_obliquity_deg`, `projectile_obliquity_deg`, `target_spin_crit`, `target_core_fraction`, and `projectile_core_fraction` coerces safely and returns `200`. |
| `test_predict_legacy_field_aliases` | `main.py` | Sending `initial_core_fraction=0.65` and `spin_rate=0.5` without new field names applies them cleanly. |
| `test_predict_invalid_bounds_returns_422` | `main.py` | Invalid values (`target_mass <= 0`, `impact_angle_deg > 90`, `impact_velocity_kms > 200`, `target_core_fraction < 0.05`) return HTTP `422`. |
| `test_predict_uninitialized_models_returns_503` | `main.py` | Missing `app.state.classifier` returns `503` with `"Inference models are not initialized."`. |
| `test_predict_super_mercury_threshold` | `main.py` | High-core collision pushing `post_impact_core_fraction > 0.55` sets `super_mercury_candidate is True`; `<= 0.55` sets `False`. |
| `test_exoplanets_live_mocked_tap_and_cache` | `exoplanets.py` | Mocking `requests.get` parses valid rows, flags `density_ratio >= 1.35 and mass <= 5.0`, and serves subsequent calls with `cached=True` within TTL. |
| `test_exoplanets_timeout_uses_fallback` | `exoplanets.py` | Mocking `requests.get` to raise `requests.Timeout` with empty cache returns `200`, `source == "Curated NASA Exoplanet Fallback"`, and `len(exoplanets) == 6`. |
| `test_exoplanets_search_and_limit` | `exoplanets.py` | `GET /exoplanets?search=GJ+367&limit=1` returns `count == 1` and `pl_name == "GJ 367 b"`. |
| `test_classify_collision_regime_branches` | `train.py` | Verifies all 4 branch thresholds (`Perfect Merger`, `Hit-and-Run`, `Catastrophic Disruption`, `Partial Accretion`). |
| `test_prepare_single_dataframe_cleaning` | `train.py` | Verifies rows with `NaN` required columns are dropped, core fractions clipped `[0.05, 0.95]`, and spin rates clipped `[-1.0, 1.0]`. |

---

### M.2 Frontend Unit & Component Test Specification (`frontend/src/__tests__/`)

#### M.2.1 `presets.test.ts` (`frontend/src/lib/presets.ts`)
| Test Case | Assertions |
|---|---|
| `parseParamsFromSearch returns fallback when query is empty` | `hasQueryParams === false` and `params` deep-equals `DEFAULT_PARAMS`. |
| `parseParamsFromSearch clamps out-of-range query parameters` | `m1=999` → `10.0`, `m2=-1` → `0.01`, `angle=120` → `90`, `inc=-150` → `-90`, `z1=0.0` → `0.05`, `z2=1.0` → `0.95`. |
| `parseParamsFromSearch ignores NaN and non-finite strings` | `v=abc&pobl=Infinity` preserves fallback values while keeping `hasQueryParams` accurate for valid keys. |
| `buildShareUrl serializes all 10 parameters` | Generated URL contains `m1`, `m2`, `v`, `angle`, `inc`, `tobl`, `pobl`, `spin`, `z1`, `z2` rounded to `PARAM_BOUNDS[key].decimals`. |
| `findMatchingPresetId matches within eps=1e-4` | Exact or `1e-5`-perturbed preset values return preset ID; perturbations `> 1e-4` return `"custom"`. |
| `getPresetShortLabel maps canonical IDs and falls back cleanly` | `"mercury-mantle-stripping"` → `"Mercury Strip"`; unknown `"foo-bar (Test)"` → `"foo-bar"`. |

#### M.2.2 `physics.test.ts` (`frontend/src/lib/physics.ts`)
| Test Case | Assertions |
|---|---|
| `computeMutualEscapeVelocity matches Earth reference` | `computeMutualEscapeVelocity(1.0, 1.0)` ≈ `11.186`. |
| `computeMutualEscapeVelocity matches backend Theia value` | `computeMutualEscapeVelocity(0.9, 0.13)` matches `backend/main.py` within `1e-6`. |
| `computeMutualEscapeVelocity guards near-zero inputs` | Passing `0` or negative values clamps to `0.001` without returning `NaN` or `Infinity`. |
| `computeNormalizedVelocity divides velocity by v_esc` | `computeNormalizedVelocity(0.9, 0.13, 11.5)` equals `11.5 / computeMutualEscapeVelocity(0.9, 0.13)`. |

#### M.2.3 `api.test.ts` (`frontend/src/lib/api.ts`)
| Test Case | Assertions |
|---|---|
| `requestJson attaches Content-Type and forwards AbortSignal` | Verifies `fetch` receives `"Content-Type": "application/json"` and caller `signal`. |
| `requestJson throws descriptive Error on non-2xx status` | HTTP `422` with body `"Invalid"` rejects with `Error("API 422: Invalid")`. |
| `fetchExoplanets omits empty search query` | `fetchExoplanets("   ")` requests `/exoplanets` without `?search=`. |
| `fetchExoplanets encodes trimmed search query` | `fetchExoplanets(" GJ 367 ")` requests `/exoplanets?search=GJ+367`. |

#### M.2.4 Interactive Component & Workflow Tests (`Testing Library`)
| Test Suite | Key Scenarios Covered |
|---|---|
| `AdvancedAnglesSection.test.tsx` | Starts collapsed (`aria-expanded="false"`); clicking toggle expands all 6 sliders (`aria-expanded="true"`); updating `Target Iron Core` slider to `60` calls `onUpdateParam("target_core_fraction", 0.6)`. |
| `CoreEnrichmentMeter.test.tsx` | Displays `—` when `ironFraction === null`; displays `+25.0% Δ` and `Super-Mercury Candidate` badge when `ironFraction=0.55` (`initialCoreFraction=0.30`, `isSuperMercury=true`); renders `55%` threshold marker. |
| `ParameterAttributionCard.test.tsx` | Renders empty prompt when `attributions` is undefined; slices to top 5 items when more are provided; formats positive signs (`+42.1%`) vs negative signs (`-12.5%`). |
| `CopyShareLinkButton.test.tsx` | Mocks `navigator.clipboard.writeText`, verifies `Link Copied!` appears after click, and confirms reset back to `Copy Share Link` after `2000 ms` fake timer advance. |
| `ExoplanetModal.test.tsx` | Fetches `/exoplanets` on `open=true`, filters by search query and `High-Density Candidates` toggle, triggers `onSelectPlanet` + `onClose` on row click, and closes on `Escape` key press. |
| `DashboardPage.test.tsx` | Verifies `Chain Remnant → Next Target` stays hidden on `Catastrophic Disruption`, records run history only on explicit simulation runs, verifies `Reload`, and validates 22-column CSV output with escaped quotes. |

---

### M.3 Recommended CI Workflow Extension (`.github/workflows/ci.yml`)
When implementing the automated suites above, extend `.github/workflows/ci.yml` with:
- In `backend-check`: `pytest backend/tests -v`
- In `frontend-build`: `npx vitest run` prior to `npx tsc --noEmit && npm run build`
- Optional container check: `docker build -f backend/Dockerfile backend/` after resolving `TD-01`.

---

## Appendix N: SPH Dataset Schema Mapping & Code Review Guide

### N.1 Multi-Dataset Ingestion & Column Resolution (`backend/train.py`)
The training script merges three upstream CSV tables from `https://raw.githubusercontent.com/JingyaoDOU/PlanetCollisionDataset`:
- `datasetL.csv` (canonical giant-impact suite; `13,794` rows in standalone release)
- `datasetC.csv` (compositional / core-fraction suite)
- `datasetS.csv` (planetary spin suite)
Combined merged row count after cleaning: **`20,842`** rows (`16,673` training / `4,169` validation).

#### N.1.1 Required Upstream Columns (`REQUIRED_COLUMNS`)
Every row lacking valid numeric values for any of these 6 columns is dropped during `_prepare_single_dataframe`:
1. `M_tar`: Target planet mass ($M_{\oplus}$)
2. `gamma`: Impactor-to-target mass ratio ($M_{\text{imp}} / M_{\text{tar}}$)
3. `b`: Impact parameter ($\sin\theta \in [0, 1]$)
4. `v_mutual`: Impact velocity normalized to mutual escape velocity ($v_{\text{imp}} / v_{\text{esc}}$)
5. `targ_ratio_lr`: Largest remnant mass normalized to original target mass ($M_{\text{lr}} / M_{\text{tar}}$)
6. `imp_ratio_slr`: Second-largest remnant mass normalized to original impactor mass ($M_{\text{slr}} / M_{\text{imp}}$)

#### N.1.2 Alias Resolution for Composition, Spin & Post-Impact Core (`_extract_numeric_with_default`)
Because `datasetL.csv`, `datasetC.csv`, and `datasetS.csv` differ in optional header naming, `_prepare_single_dataframe` resolves normalized model columns in priority order:

| Normalized Column | Candidate Header Priority | Default Value | Clipping Range |
|---|---|---|---|
| `target_core_fraction` | `target_core_fraction` → `ztarg` → `projectile_core_fraction` | `0.3` (`DEFAULT_CORE_FRACTION`) | `[0.05, 0.95]` |
| `projectile_core_fraction` | `projectile_core_fraction` → `zimp` → `ztarg` | `0.3` (`DEFAULT_CORE_FRACTION`) | `[0.05, 0.95]` |
| `target_spin_crit` | `target_spin_crit` → `spin_speed` | `0.0` (`DEFAULT_SPIN_RATE`) | `[-1.0, 1.0]` |
| `spin_orbit_alignment` | `spin_orbit_alignment` | `1.0` (`DEFAULT_ALIGNMENT_COS`) | `[-1.0, 1.0]` |
| `post_impact_core_fraction` | `post_impact_core_fraction` → `Z_lr` → `target_core_fraction` | `target_core_fraction` | `[0.0, 1.0]` |

---

### N.2 Senior Pull Request Review Checklist
Reviewers evaluating PRs against `main` should verify the following cross-cutting invariants:

#### N.2.1 Physics & ML Consistency
- Any change to `EARTH_ESCAPE_VELOCITY_KMS` (`11.186`) or `compute_mutual_escape_velocity` in `backend/main.py` must be mirrored identically in `frontend/src/lib/physics.ts` so `PhaseSpacePlot` crosshair positions match server `v_mutual`.
- Any change to `FEATURE_COLUMNS` order in `backend/train.py` requires retraining all `.joblib` artifacts and updating the feature vector assembly order in `backend/main.py:predict` as well as `FEATURE_META`.
- Any change to `PARAM_BOUNDS` in `frontend/src/lib/presets.ts` must remain within `PredictRequest` Pydantic bounds in `backend/main.py`.

#### N.2.2 State & Concurrency Safety
- Async fetches in React hooks and modals must accept and forward an `AbortSignal` and clean up on unmount.
- Manual slider edits (`updateParam`) must cancel any running `requestAnimationFrame` preset interpolation (`animFrameRef`) so UI controls never fight the user.
- Preview predictions (`triggerAnimation = false`) must never append entries to `/dashboard`'s Simulation Run History table.

#### N.2.3 Apple Light Mode & 3D Framing Integrity
- Keep `#FFFFFF` canvas, `#F5F5F7` Bento cards, `#1D1D1F` / `#6E6E73` ink hierarchy, `#0071E3` pills, `-0.03em` display tracking, and `.tabular-nums` on telemetry values.
- Keep `#0B0D14` 3D canvases framed inside `rounded-3xl` containers and ensure `AdvancedAnglesSection` expansion never shifts `/`'s right sticky viewport or action buttons off-screen.
- Keep `HeroOrbShowcase` zoom disabled (`enableZoom={false}`) and `CollisionViewport3D` wrapped in `ViewportErrorBoundary`.

#### N.2.4 Documentation & Branch Hygiene
- Confirm no direct commits/pushes to `main`.
- Confirm `PRD.md`, `README.md`, and `backend/models/metrics.json` stay aligned whenever model metrics or API contracts evolve.
- Confirm PR description contains `Closes #<issue-number>` and passes both CI checks (`import backend.main` and `npx tsc --noEmit && npm run build`).

---

### N.3 Change Impact Quick-Reference Matrix

Use this matrix when planning new issues or PRs to identify every file affected by a given change type:

| Change Type | Backend Files | Frontend Files | Verification Focus |
|---|---|---|---|
| **Add / Modify Curated Preset** | `backend/main.py` (`CURATED_PRESETS`) | `frontend/src/lib/presets.ts` (`PRESET_SHORT_LABELS`) | `GET /presets`, preset pill labels, `420 ms` interpolation, `findMatchingPresetId` |
| **Add / Modify Input Parameter or Slider Bounds** | `backend/main.py` (`PredictRequest`, `predict`), `backend/train.py` (`FEATURE_COLUMNS`) | `frontend/src/types/api.ts`, `frontend/src/lib/presets.ts` (`PARAM_BOUNDS`, URL codec), `CollisionLab.tsx` / `AdvancedAnglesSection.tsx`, `DashboardPage.tsx` (CSV headers) | `422` bounds, URL query round-trip, CSV export columns, `useCollisionSimulation` |
| **Update ML Models / Retrain on New SPH Data** | `backend/train.py`, `backend/models/*.joblib`, `backend/models/metrics.json` | `LandingPage.tsx` (if stats updated) | `GET /health`, `POST /predict`, TreeSHAP `FEATURE_META` alignment |
| **Modify TreeSHAP Attribution Labels** | `backend/main.py` (`FEATURE_META`, `compute_attributions`) | `frontend/src/components/lab/ParameterAttributionCard.tsx` | Top-5 bar rendering, signed `%`, `abs(contribution_pct)` sort |
| **Adjust Super-Mercury Threshold or Core Logic** | `backend/main.py` (`super_mercury_candidate`), `backend/exoplanets.py` (`is_super_mercury_candidate`) | `frontend/src/components/lab/CoreEnrichmentMeter.tsx`, `frontend/src/components/ExoplanetModal.tsx`, `CollisionViewport3D.tsx` | Core meter `55%` marker, cutaway core scaling, modal filter toggle |
| **Modify 3D Visuals, Cutaway or Debris Physics** | None | `frontend/src/components/three/CollisionViewport3D.tsx`, `HeroOrbShowcase.tsx` | 4 regime animations, cutaway Y-spin lock, `ViewportErrorBoundary`, mobile aspect framing |
| **Modify Phase-Space Regime Polygons** | None | `frontend/src/components/physics/PhaseSpacePlot.tsx`, `frontend/src/lib/physics.ts` | Live crosshair tracking, compact mode on `/dashboard`, legend colors |
| **Change NASA Exoplanet Query or Fallback** | `backend/exoplanets.py` (`NASA_TAP_SYNC_URL`, `FALLBACK_EXOPLANETS`) | `frontend/src/components/ExoplanetModal.tsx`, `DashboardPage.tsx` (`onSelectPlanet`) | 12 s timeout fallback, 3,600 s cache, target mass clamping |
| **Update CSV Export Columns or Run History** | None | `frontend/src/pages/DashboardPage.tsx` (`headers`, `rows`, `SimulationRunEntry`) | Quote escaping, 22-column alignment, `Reload` state restoration |
| **Modify Branding, Colors or Typography** | None | `frontend/tailwind.config.ts`, `frontend/src/index.css`, `Navbar.tsx`, `index.html` | Apple Light Mode palette (`#FFFFFF`, `#F5F5F7`, `#0071E3`), `-0.03em` display tracking, `.tabular-nums` |
| **Modify Docker or CI Pipeline** | `backend/Dockerfile`, `backend/requirements.txt` | `frontend/package.json` | `.github/workflows/ci.yml`, `import backend.main`, `npx tsc --noEmit && npm run build` |

---

### N.4 Endpoint, Route & Query Parameter Quick-Reference Card

#### Backend HTTP Endpoints (`backend/main.py`, `backend/exoplanets.py`)
| Endpoint | Method | Query / Body | Primary Consumers |
|---|---|---|---|
| `/health` | `GET` | None | `useCollisionSimulation` (accuracy badge in `CollisionLab` & `DashboardPage`) |
| `/presets` | `GET` | None | `useCollisionSimulation` (segmented pill bar & sidebar selector) |
| `/exoplanets` | `GET` | `?search=&limit=250` | `ExoplanetModal` (`fetchExoplanets`) |
| `/predict` | `POST` | `PredictRequest` JSON | `useCollisionSimulation` (`runPrediction`) |

#### Frontend Routes (`frontend/src/App.tsx`)
| Path | Page Component | Anchor Sections |
|---|---|---|
| `/` | `LandingPage` | `#overview`, `#collision-lab`, `#phase-physics` |
| `/dashboard` | `DashboardPage` | Mission Control workspace (no hash anchors) |

#### URL Query Parameter Reference (`frontend/src/lib/presets.ts`)
| Key | Parameter | Min | Max | Decimals |
|---|---|---|---|---|
| `m1` | `target_mass` | `0.1` | `10.0` | `2` |
| `m2` | `projectile_mass` | `0.01` | `5.0` | `2` |
| `v` | `impact_velocity_kms` | `5.0` | `60.0` | `1` |
| `angle` | `impact_angle_deg` | `0` | `90` | `0` |
| `inc` | `orbital_inclination_deg` | `-90` | `90` | `0` |
| `tobl` | `target_obliquity_deg` | `0` | `180` | `0` |
| `pobl` | `projectile_obliquity_deg` | `0` | `180` | `0` |
| `spin` | `target_spin_crit` | `-1.0` | `1.0` | `2` |
| `z1` | `target_core_fraction` | `0.05` | `0.95` | `2` |
| `z2` | `projectile_core_fraction` | `0.05` | `0.95` | `2` |

---

### N.5 Verification & Build Command Quick Reference

#### Backend Python Import & Syntax Check
```bash
python -c "import backend.main"
python -m py_compile backend/main.py backend/train.py backend/exoplanets.py
```

#### Backend Dev Server
```bash
cd backend
uvicorn main:app --reload --port 8000
```

#### Frontend Typecheck, Build & Dev Server
```bash
cd frontend
npx tsc --noEmit
npm run build
npm run dev
```

#### Git Branch & Fork Push Flow
```bash
git checkout -b feat/issue-20-prd
git add PRD.md
git commit -m "docs: add comprehensive PRD.md"
git push -u fork feat/issue-20-prd
```

---

## 13. v3.0 Upgrade Specification — Analytical Scaling, Uncertainty, Inverse Solver, Extended Grids & About Architecture

### 13.1 Summary of v3.0 Capabilities
Release v3.0 expands **Orbital Impact (`PCOL`)** from an SPH surrogate viewer into a unified analytical + machine-learning + inverse-design astrophysics workbench:
1. **Leinhardt & Stewart (2012) Analytical Benchmarking (`backend/physics.py`)**:
   - Every `POST /api/predict` response now computes exact specific impact energy $Q_R$, gravity-regime disruption threshold $Q^*_{RD}(\gamma, b, R_{C1})$, disruption ratio $Q_R/Q^*_{RD}$, and analytical remnant mass $M_{lr,\text{analytical}}$ alongside XGBoost predictions.
2. **Cambioni / Emsenhuber Giant-Impact Estimators**:
   - Returns circumplanetary debris disk mass (`debris_disk_mass_ratio`, `debris_disk_mass`) and volatile/water retention fraction (`volatile_retention_fraction`).
3. **Quantile Uncertainty Intervals (`reg:quantileerror`)**:
   - Trains 10th and 90th percentile XGBoost quantile regressors (`quantile_regressors.joblib`) achieving empirical 80% coverage of `91.08%` on `largest_remnant_mass` and `87.10%` on `post_impact_core_fraction`, returned as `remnant_mass_ci_low/high` and `core_fraction_ci_low/high`.
4. **NASA/JPL Small-Body Database (SBDB) Proxy (`GET /api/sbdb/search`)**:
   - Cached, regex-sanitized proxy (`backend/sbdb.py`) to `https://ssd-api.jpl.nasa.gov/sbdb.api` for Solar System asteroids and dwarf planets (Ceres, Vesta, Pallas, Psyche, Apophis), surfaced inside a new **Solar System Bodies** tab in `ExoplanetModal.tsx` with Target/Projectile assignment and expanded slider lower bounds (`target_mass >= 0.001 M⊕`, `projectile_mass >= 0.0001 M⊕`, `impact_velocity_kms >= 1.0 km/s`).
5. **Vectorized 2D Regime Phase Map (`POST /api/predict/batch`)**:
   - Evaluates up to `400` `(impact_angle_deg, v_mutual)` grid points in milliseconds (`PhaseSpacePlot.tsx`) with hover inspection, live slider crosshair tracking, and a toggleable Leinhardt & Stewart (2012) analytical disruption curve.
6. **Reverse Collision Inverse Solver (`POST /api/inverse-solve`)**:
   - Vectorized `scipy.optimize.differential_evolution` optimizer (`< 2s` deadline) reconstructing the top-3 distinct pre-collision trajectories matching a target planet's mass and iron core fraction $Z_{lr}$, integrated via `InverseSolverDrawer.tsx` with one-click **Load into Lab**.
7. **Precomputed 105,840-Row Scientific Reference Grids (`backend/generate_grids.py`, `backend/benchmarks.py`)**:
   - Commits `sph_extended_phase_grid.csv` (`51,840` rows) and `leinhardt_stewart_benchmark_grid.csv` (`54,000` rows), indexed at FastAPI startup in `BenchmarkStore` via `scipy.spatial.cKDTree` and served on `GET /api/benchmarks` and `GET /api/health` (`benchmark_grid_rows`).
8. **60 FPS Instanced 3D Rendering & Code-Splitting**:
   - Post-impact ejecta and circumplanetary debris disks render via `THREE.InstancedMesh` (`DEBRIS_COUNT = 220`), while `DashboardPage`, `HeroOrbShowcase`, and `CollisionViewport3D` are lazy-loaded via `React.lazy()` + `<Suspense>`.
9. **Persistent Footer & Interactive About Modal (`Footer.tsx`, `AboutModal.tsx`)**:
   - Apple-style Light Mode footer mounted in `App.tsx` with quick links (`Phase Physics`, `Data Sources`, `GitHub`) and an **About** pill button opening a structured 4-tab modal (`Overview`, `Datasets & Catalogs`, `Physics & Math`, `ML & Architecture`) with ESC-key and backdrop dismissal.

### 13.2 v3.0 API Endpoints & Non-Functional Targets
| Endpoint | Performance Target | Verified Output / Behavior |
|---|---|---|
| `POST /api/predict` | `< 50 ms` | Surrogate + 80% CIs + L&S (2012) metrics + disk/volatiles + 8 SHAP attributions |
| `POST /api/predict/batch` | `< 30 ms` (400 pts) | Observed `3.4 ms` for 20×20 grid + 20-pt L&S disruption boundary |
| `POST /api/inverse-solve` | `< 2000 ms` | Observed `31.4 ms` returning top-3 distinct candidate impacts |
| `GET /api/sbdb/search` | `< 1500 ms` uncached / `< 5 ms` cached | Sanitizes query input; derives `mass_earth` from JPL `GM` or diameter + density |
| `GET /api/benchmarks` | `< 10 ms` | `cKDTree` nearest-neighbor lookup across `105,840` precomputed rows |
| `backend/.venv/bin/pytest` | `< 10 s` | `13` unit & integration tests across physics, endpoints, SBDB, benchmarks & inverse solver |

