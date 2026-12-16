# Orbital Impact (`PCOL`)

Full-stack astrophysical machine-learning web platform for predicting planetary collision outcomes. It combines XGBoost surrogate and quantile uncertainty models trained on 20,842 Smoothed-Particle Hydrodynamics (SPH) simulations with Leinhardt & Stewart (2012) analytical scaling laws, TreeSHAP feature attribution, a SciPy differential-evolution inverse solver, live NASA/JPL observational catalog proxies, and an interactive Three.js 3D spin-orbit viewport.

## Contents

- [Key Features](#key-features)
- [Tech Stack](#tech-stack)
- [Project Structure](#project-structure)
- [Local Installation & Setup](#local-installation--setup)
- [Usage Guide & Core Workflows](#usage-guide--core-workflows)
- [Contributing](#contributing)

---

## Key Features

- **Surrogate & Quantile Inference**: Classifies impacts into 4 regimes (`Perfect Merger`, `Partial Accretion`, `Hit-and-Run`, `Catastrophic Disruption`) and predicts largest remnant mass, second remnant mass, debris mass fraction, and post-impact iron core fraction ($Z_{lr}$) with 80% empirical quantile confidence intervals and out-of-distribution extrapolation flags.
- **Analytical Physics Cross-Checks**: Computes mutual escape velocity ($v_{\text{esc}}$), specific impact energy ($Q_R$), Leinhardt & Stewart (2012) catastrophic disruption threshold ($Q^*_{RD}$), analytical remnant mass ratio, circumplanetary debris disk mass ratio, and volatile/water retention fraction.
- **TreeSHAP Feature Attribution**: Computes per-prediction SHAP contributions across all 8 dimensionless kinematic, compositional, and spin-orbit model features.
- **Vectorized 2D Phase-Space Sweep**: Evaluates up to 400 `(impact_angle_deg, v_mutual)` grid points per request alongside the analytical $Q_R = Q^*_{RD}$ disruption boundary curve in an interactive SVG phase map.
- **Inverse Collision Solver**: Uses vectorized `scipy.optimize.differential_evolution` (within a `< 2s` budget) to reconstruct up to 3 distinct pre-collision ancestor trajectories matching a target remnant mass, $Z_{lr}$, and optional preferred regime.
- **Interactive 3D Spin-Orbit Viewport**: Lazy-loaded Three.js (`@react-three/fiber`) visualization on a `#0B0D14` canvas featuring pre-impact approach, impact flash, core/mantle cutaway cross-section toggle, spin-axis obliquity rods, 220-particle `THREE.InstancedMesh` ejecta/disk rendering, and 4 camera presets.
- **Sequential Remnant Chaining**: Feeds the surviving largest remnant mass and $Z_{lr}$ directly into the next collision target to model multi-impact planetary evolution.
- **Live NASA & JPL Catalog Import**: Cached, sanitized backend proxies for the NASA Exoplanet Archive TAP API (`pscomppars`, with offline fallback) and NASA/JPL Small-Body Database (`sbdb.api` for asteroids and dwarf planets such as Ceres, Vesta, Pallas, Psyche, and Apophis).
- **Two Views & Shareable State**: Apple.com Light Mode showcase + embedded Collision Lab at `/`, full-screen Mission Control at `/dashboard` (with run history table and CSV export), `AboutModal` technical reference, and bidirectional URL query parameter syncing.

---

## Tech Stack

| Layer | Technologies |
|---|---|
| **Frontend** | React 18 (`^18.3.1`), TypeScript (`^5.6.3`), Vite (`^5.4.11`), Tailwind CSS (`^3.4.15`), React Router DOM (`^6.28.0`), Framer Motion (`^11.11.17`), Lucide React (`^0.460.0`) |
| **3D Graphics** | Three.js (`^0.169.0`), `@react-three/fiber` (`^8.17.10`), `@react-three/drei` (`^9.114.3`) |
| **Backend API** | Python `3.11+`, FastAPI (`>=0.115.0`), Uvicorn (`>=0.32.0`), Pydantic v2 (`>=2.9.0`), Requests (`>=2.32.0`), Joblib (`>=1.4.0`) |
| **ML & Scientific Computing** | XGBoost (`>=2.1.0`), SHAP (`>=0.46.0`), scikit-learn (`>=1.5.0`), SciPy (`>=1.13.0`), NumPy (`>=2.0.0`), Pandas (`>=2.2.0`) |
| **Testing, CI & Packaging** | `pytest`, TypeScript `tsc --noEmit`, GitHub Actions (`.github/workflows/ci.yml`), Docker (`python:3.11-slim` + `libgomp1`) |

### Model Validation Summary (`backend/models/metrics.json`)

Trained on 20,842 SPH rows (`datasetL.csv`, `datasetC.csv`, `datasetS.csv`) using an 80/20 split (16,673 train / 4,169 validation):

| Target / Metric | Score | Notes |
|---|---|---|
| Regime Classification Accuracy | `96.74%` (`0.967378`) | 4 impact regime classes |
| Overall Mean $R^2$ | `0.8989` (`0.898948`) | Multi-output `XGBRegressor` |
| Largest Remnant Mass $R^2$ | `0.9806` (`0.98059`) | 80% quantile coverage: `91.08%` |
| Second Remnant Mass $R^2$ | `0.8407` (`0.840697`) | Secondary surviving body |
| Debris Mass Fraction $R^2$ | `0.9941` (`0.994107`) | Clamped over $M_{\text{tot}}$ |
| Post-Impact Core Fraction ($Z_{lr}$) $R^2$ | `0.7804` (`0.780397`) | 80% quantile coverage: `87.10%` |

---

## Project Structure

```text
.
├── .github/
│   ├── ISSUE_TEMPLATE/
│   │   └── feature_request.md
│   └── workflows/
│       └── ci.yml                          # Backend import check + frontend typecheck & Vite build
├── .gitignore
├── AGENTS.md                               # Repository agent & contributor rules
├── CONTRIBUTING.md                         # Contributor workflow, standards & verification gate
├── PRD.md                                  # Product requirements & scientific specifications
├── README.md
├── pytest.ini                              # Configures pythonpath=. and testpaths=backend/tests
├── backend/
│   ├── Dockerfile                          # python:3.11-slim + libgomp1, exposes port 7860
│   ├── benchmarks.py                       # BenchmarkStore & cKDTree nearest-neighbor lookup
│   ├── exoplanets.py                       # Cached NASA Exoplanet Archive TAP proxy + fallback
│   ├── generate_grids.py                   # Generates SPH (51,840) & L&S (54,000) CSV grids
│   ├── main.py                             # FastAPI app, schemas, inference, batch sweep, inverse solver
│   ├── physics.py                          # Leinhardt & Stewart (2012), disk & volatile estimators
│   ├── requirements.txt                    # Python dependencies
│   ├── sbdb.py                             # Cached, regex-sanitized NASA/JPL SBDB proxy
│   ├── train.py                            # Downloads Jingyao Dou SPH datasets & trains models
│   ├── data/
│   │   ├── cumulative.csv                  # Kepler cumulative catalog reference CSV
│   │   ├── leinhardt_stewart_benchmark_grid.csv  # 54,000 L&S analytical scaling rows
│   │   ├── meteorite-landings.csv          # Meteorite landings catalog CSV
│   │   ├── planets.csv                     # Reference planetary catalog CSV
│   │   ├── planets_updated.csv             # Updated planetary catalog CSV
│   │   └── sph_extended_phase_grid.csv     # 51,840 precomputed SPH surrogate phase-space rows
│   ├── models/
│   │   ├── explainer.joblib                # Persisted SHAP TreeExplainer
│   │   ├── label_encoder.joblib            # Regime LabelEncoder
│   │   ├── metrics.json                    # Split counts, features & validation metrics
│   │   ├── quantile_regressors.joblib      # 10th/90th quantile models for mass & core fraction
│   │   ├── regime_classifier.joblib        # XGBClassifier
│   │   └── remnant_regressor.joblib        # Multi-output XGBRegressor
│   └── tests/
│       ├── test_api_endpoints.py           # Health, presets, predict, batch sweep & bounds tests
│       ├── test_inverse_solver.py          # Differential-evolution reconstruction tests
│       └── test_physics_scaling.py         # L&S scaling, bounds & benchmark grid tests
└── frontend/
    ├── .env.example                        # VITE_API_URL template
    ├── index.html
    ├── package.json
    ├── package-lock.json
    ├── postcss.config.js
    ├── tailwind.config.ts
    ├── tsconfig.json
    ├── tsconfig.node.json
    ├── vite.config.ts                      # Dev server pinned to port 5173
    └── src/
        ├── App.tsx                         # Router (/ and /dashboard), Navbar, Footer, AboutModal
        ├── index.css
        ├── main.tsx
        ├── vite-env.d.ts
        ├── components/
        │   ├── ExoplanetModal.tsx          # NASA Exoplanet Archive & JPL SBDB search/import modal
        │   ├── lab/
        │   │   ├── AdvancedAnglesSection.tsx
        │   │   ├── CollisionLab.tsx
        │   │   ├── CopyShareLinkButton.tsx
        │   │   ├── CoreEnrichmentMeter.tsx
        │   │   ├── InverseSolverDrawer.tsx
        │   │   ├── ParameterAttributionCard.tsx
        │   │   └── ScenarioSelectorBar.tsx
        │   ├── layout/
        │   │   ├── AboutModal.tsx
        │   │   ├── Footer.tsx
        │   │   └── Navbar.tsx
        │   ├── physics/
        │   │   └── PhaseSpacePlot.tsx      # 400-pt 2D regime phase map + L&S Q*_RD curve
        │   └── three/
        │       ├── CollisionViewport3D.tsx # 3D simulation canvas, cutaway core & InstancedMesh
        │       └── HeroOrbShowcase.tsx     # Landing hero 3D planetary orb showcase
        ├── hooks/
        │   └── useCollisionSimulation.ts   # Simulation state, presets, URL sync & remnant chaining
        ├── lib/
        │   ├── api.ts                      # Typed fetch client for /api/* endpoints
        │   ├── physics.ts                  # Client-side v_esc, Q_R/Q*_RD & scaling helpers
        │   └── presets.ts                  # Parameter bounds & URL query string serialization
        ├── pages/
        │   ├── DashboardPage.tsx           # Full-screen Mission Control (/dashboard)
        │   └── LandingPage.tsx             # Showcase, Collision Lab & Phase Physics (/)
        └── types/
            └── api.ts                      # TypeScript interfaces matching FastAPI schemas
```

---

## Local Installation & Setup

### Prerequisites

- **Python**: `3.11+`
  - **macOS**: XGBoost requires OpenMP (`brew install libomp`).
  - **Linux / Docker**: Requires `libgomp1` when using minimal Debian images.
- **Node.js**: `20+` and `npm`

### 1. Environment Variables

| Scope | Variable | Default | Description |
|---|---|---|---|
| Frontend (`frontend/.env`) | `VITE_API_URL` | `http://localhost:8000` | Base URL of the FastAPI backend (no trailing slash). Template provided in `frontend/.env.example`. |
| Backend | `ALLOWED_ORIGINS` | `*` | Comma-separated list of allowed CORS origins (e.g. `https://your-frontend-domain.com`). |
| Backend Container | `PORT` | `7860` | Port exposed in `backend/Dockerfile`. |

Create the frontend environment file:

```bash
cp frontend/.env.example frontend/.env
```

On Windows PowerShell:

```powershell
Copy-Item frontend/.env.example frontend/.env
```

### 2. Backend Setup (`/backend`)

Pre-trained model artifacts (`backend/models/*.joblib`) and calibrated benchmark grids (`backend/data/sph_extended_phase_grid.csv`, `backend/data/leinhardt_stewart_benchmark_grid.csv`) are already committed in the repository, so you can run the server immediately after installing dependencies.

**macOS / Linux:**

```bash
python3 -m venv backend/.venv
backend/.venv/bin/pip install -r backend/requirements.txt
backend/.venv/bin/uvicorn main:app --reload --port 8000 --app-dir backend
```

**Windows (PowerShell):**

On Windows 10/11, bare `python` may invoke the Microsoft Store App Execution Alias (`%LOCALAPPDATA%\Microsoft\WindowsApps\python.exe`) and fail with *"Python was not found"* (exit code `9009`). Use the Windows Python Launcher (`py -3`) or run the bundled startup script (`.\start-dev.ps1`) so `python`, `pip`, `uvicorn`, and `pytest` always use the isolated `backend\.venv` interpreter:

```powershell
# Recommended: validate environment, start both servers, and verify /api/health
.\start-dev.ps1 -InstallMissing

# Check prerequisites and interpreter isolation without starting servers
.\start-dev.ps1 -CheckOnly

# Manual setup with py launcher (avoids the Microsoft Store alias)
py -3 -m venv backend\.venv
backend\.venv\Scripts\python.exe -m pip install -r backend\requirements.txt
backend\.venv\Scripts\python.exe -m uvicorn main:app --host 127.0.0.1 --port 8000 --app-dir backend
```

> **Windows Troubleshooting:** If `where.exe python` shows `WindowsApps\python.exe` before your real Python installation, either use `.\start-dev.ps1` / `py -3` and explicit `backend\.venv\Scripts\python.exe -m ...` commands, or turn off `python.exe` / `python3.exe` under **Windows Settings -> Apps -> Advanced app settings -> App execution aliases**. Never delete or alter system PATH entries unnecessarily.

The FastAPI server listens on `http://localhost:8000` (interactive OpenAPI docs at `http://localhost:8000/docs`).

#### Optional: Retraining Models & Regenerating Benchmark Grids

```bash
# Download raw SPH datasets (datasetL.csv, datasetC.csv, datasetS.csv) and retrain XGBoost/quantile/SHAP models
backend/.venv/bin/python backend/train.py

# Regenerate the 51,840-row SPH grid and 54,000-row L&S benchmark grid CSVs
backend/.venv/bin/python backend/generate_grids.py
```

*(On Windows, use `backend\.venv\Scripts\python.exe` in place of `backend/.venv/bin/python`.)*

### 3. Frontend Setup (`/frontend`)

```bash
cd frontend
npm install
npm run dev
```

Vite starts on `http://localhost:5173` (configured with `strictPort: true` in `frontend/vite.config.ts`).

### 4. Verification & Test Commands

Run all checks from the repository root (`pytest` requires `pytest` installed in the virtual environment):

```bash
# Backend import check (matches CI)
backend/.venv/bin/python -c "import backend.main"

# Backend unit & integration test suite (install pytest if not already present)
backend/.venv/bin/pip install pytest
backend/.venv/bin/pytest

# Frontend TypeScript check & production build (matches CI)
cd frontend && npx tsc --noEmit && npm run build

# Playwright end-to-end suite (installs Chromium once via: cd frontend && npx playwright install chromium)
cd frontend && npx tsc --noEmit -p e2e/tsconfig.json && npm run test:e2e
```

### 5. Docker (Backend)

```bash
cd backend
docker build -t orbital-impact-api .
docker run -p 7860:7860 -e ALLOWED_ORIGINS="https://your-frontend-domain.com" orbital-impact-api
```

Note: `backend/Dockerfile` sets `PORT=7860` and copies `main.py` and `models/` into `/app`. Ensure sibling modules (`benchmarks.py`, `exoplanets.py`, `physics.py`, `sbdb.py`) and `data/` are available if building a self-contained container image.

---

## Usage Guide & Core Workflows

### 1. Interactive Collision Lab (`/`) and Mission Control (`/dashboard`)

- **Presets**: Choose from 4 curated historical scenarios via `/api/presets`:
  - `theia-impact` (*Theia -> Proto-Earth*)
  - `mercury-mantle-stripping` (*Mercury Mantle Strip*)
  - `pluto-charon-capture` (*Pluto-Charon Capture*)
  - `super-earth-merger` (*Super-Earth Head-On Merger*)
- **Parameters**: Adjust Target Mass (`0.001–10.0` $M_\oplus$ in UI, `0–50` in API), Projectile Mass (`0.0001–5.0` $M_\oplus$ in UI), Impact Velocity (`1–60` km/s in UI), Impact Angle (`0–90` deg), and expand **Advanced Angles & Composition** to configure orbital inclination (`-90` to `90` deg), target/projectile obliquities (`0–180` deg), normalized target spin (`-1.0` to `1.0` $\omega/\omega_{\text{crit}}$), and target/projectile iron core fractions (`0.05–0.95`).
- **3D Viewport & Telemetry**: Run simulations to animate approach, impact flash, and post-impact outcome with optional core/mantle cutaway cross-section, inspect regime probabilities, 80% quantile bands, core enrichment, circumplanetary disk mass, volatile retention, and TreeSHAP parameter attributions.
- **2D Phase-Space Map**: Inspect the live crosshair across the 400-point `(impact_angle_deg, v_mutual)` regime map overlaid with the Leinhardt & Stewart (2012) $Q_R = Q^*_{RD}$ boundary curve.

### 2. Reverse Reconstruction (Inverse Solver)

Open the **Inverse Solver** drawer to specify a target post-impact remnant mass, target core fraction ($Z_{lr}$), and optional preferred regime. The backend solves for up to 3 distinct pre-collision candidate trajectories via `POST /api/inverse-solve`, which can be loaded directly into the lab.

### 3. Sequential Collision Chaining & Catalog Imports

- **Remnant Chaining**: After a simulation on `/dashboard`, chain the surviving remnant (`largest_remnant_mass` and `post_impact_core_fraction`) into the next collision target and export the run history table to CSV.
- **Observational Catalogs**: Open the catalog modal to search and import confirmed terrestrial exoplanets from the NASA Exoplanet Archive (`GET /api/exoplanets`) or Solar System small bodies from NASA/JPL SBDB (`GET /api/sbdb/search`) as simulation targets or projectiles.
- **Shareable URLs**: Use the share link button to copy a deep link encoding the current 10 physical parameters in URL query strings (`m1`, `m2`, `v`, `angle`, `inc`, `tobl`, `pobl`, `spin`, `z1`, `z2`).

### 4. Backend API Endpoints

All endpoints are mounted at both root paths and `/api/*` prefixes:

| Endpoint | Method | Description |
|---|---|---|
| `/api/health` | `GET` | Service health, SPH training row count (`20,842`), benchmark row count (`105,840`), and `metrics.json` validation scores |
| `/api/presets` | `GET` | Returns the 4 curated planetary collision scenarios |
| `/api/benchmarks` | `GET` | Benchmark grid summary and optional `cKDTree` nearest-neighbor lookup across the 105,840 SPH + L&S rows |
| `/api/exoplanets` | `GET` | Cached NASA Exoplanet Archive (`pscomppars`) query proxy (`?search=&limit=250`) with offline fallback |
| `/api/sbdb/search` | `GET` | Cached, regex-sanitized NASA/JPL Small-Body Database proxy (`?q=Ceres`) with curated fallback bodies |
| `/api/predict` | `POST` | Surrogate regime probabilities, remnant masses, 80% quantile intervals, L&S (2012) metrics, disk/volatile estimators, and 8 SHAP attributions |
| `/api/predict/batch` | `POST` | Vectorized 2D sweep (up to 400 `(angle, v_mutual)` points) + analytical disruption boundary curve |
| `/api/inverse-solve` | `POST` | SciPy `differential_evolution` inverse reconstruction returning up to 3 candidate ancestor impacts |

---

## Contributing

See [PRD.md](PRD.md), [CONTRIBUTING.md](CONTRIBUTING.md), and [AGENTS.md](AGENTS.md) for full architecture specifications and contributor rules. Key guidelines:

1. **Branching**: Never commit or push directly to `main`. Branch from the latest `main` using `feat/issue-<number>-<slug>` or `fix/issue-<number>-<slug>`.
2. **Pull Requests**: Include `Closes #<number>` in every PR description so GitHub links and closes the corresponding issue on merge.
3. **Design & Code Standards**: Preserve the Apple.com Light Mode palette (`#FFFFFF`, `#F5F5F7`, `#1D1D1F`, `#6E6E73`, `#0071E3`) and `#0B0D14` 3D viewport framing in `/frontend`, and maintain dual-import compatibility (`import backend.main` from root and `uvicorn main:app` from `/backend`) in `/backend`.
4. **Pre-PR Verification Gate**: Run both checks from the repository root before opening or updating any PR:

```bash
backend/.venv/bin/python -c "import backend.main"
cd frontend && npx tsc --noEmit && npm run build
```

Also run `pytest` when modifying backend inference, physics scaling, benchmarks, or API endpoints.
