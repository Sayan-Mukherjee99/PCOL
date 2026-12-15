# Orbital Impact — Prediction of Planetary Collisions (`PCOL`)

Full-stack astrophysical machine-learning web platform combining **20,842 Smoothed-Particle Hydrodynamics (SPH)** supercomputer simulations, **Leinhardt & Stewart (2012)** analytical scaling laws, **XGBoost** surrogate & quantile uncertainty models, **TreeSHAP** explainability, a **SciPy differential-evolution inverse solver**, live **NASA/JPL observational catalogs**, and a **60 FPS Three.js WebGL** spin-orbit viewport inside an **Apple.com Light Mode** interface.

---

## Tech Stack

| Layer | Technologies |
|---|---|
| **Frontend UI** | React 18, TypeScript, Vite, Tailwind CSS, React Router, Framer Motion, Lucide React |
| **3D Visualization** | Three.js, `@react-three/fiber`, `@react-three/drei`, `THREE.InstancedMesh` (220 ejecta particles), lazy code-splitting |
| **Backend API** | Python 3.11+, FastAPI, Uvicorn, Pydantic v2, Joblib, Requests |
| **Machine Learning & Optimization** | XGBoost (`XGBClassifier`, multi-output `XGBRegressor`, `reg:quantileerror` 10th/90th CI), SHAP (`TreeExplainer`), SciPy (`differential_evolution`, `cKDTree`), scikit-learn, NumPy, Pandas |
| **Verification & Deployment** | `pytest` unit/integration suites, TypeScript `tsc --noEmit`, GitHub Actions CI, Docker (`python:3.11-slim` + `libgomp1`, port `7860`) |

---

## Scientific Datasets & Analytical Reference Grids

| Source / Artifact | Scale / Coverage | Role in Platform |
|---|---|---|
| **Jingyao Dou et al. SPH Corpus** (`datasetL.csv`, `datasetC.csv`, `datasetS.csv`) | `20,842` 3D SPH simulations | Unified training corpus across mass ratios, core fractions ($Z$), and pre-impact spins ($\Omega$) |
| **Extended SPH Phase Grid** (`backend/data/sph_extended_phase_grid.csv`) | `51,840` multi-dimensional rows | Precomputed XGBoost surrogate + CI lookup grid indexed via `cKDTree` in `BenchmarkStore` |
| **Leinhardt & Stewart Benchmark Grid** (`backend/data/leinhardt_stewart_benchmark_grid.csv`) | `54,000` analytical scaling rows | Calibrated $Q_R$, $Q^*_{RD}$, $M_{lr,\text{analytical}}$, disk mass, and volatile retention reference |
| **NASA Exoplanet Archive TAP API** (`pscomppars`) + Kepler Catalog (`cumulative.csv`) | Live TAP sync (1-hour cache) | Confirmed terrestrial planets & high-density Super-Mercury candidates imported directly as targets |
| **NASA/JPL Small-Body Database (SBDB)** + Meteorite Landings | Live `ssd-api.jpl.nasa.gov/sbdb.api` | Real Solar System asteroids & dwarf planets (Ceres, Vesta, Pallas, Psyche, Apophis) via `GET /api/sbdb/search` |

---

## System Architecture

```mermaid
flowchart TB
    subgraph Client["Frontend (React 18 + TypeScript + Three.js)"]
        Nav["Frosted Glass Navbar & Footer + AboutModal"]
        Landing["'/' Showcase — HeroOrbShowcase (lazy), CollisionLab, Interactive 2D Phase Map"]
        Dash["'/dashboard' Mission Control — Sidebar, 4 KPIs, 3D Viewport, Inverse Solver, CSV History"]
        Modals["ExoplanetModal (NASA TAP + JPL SBDB) & InverseSolverDrawer"]
        Hook["useCollisionSimulation Hook (URL Sync, rAF Preset Interpolation, Remnant Chaining)"]
        ApiClient["lib/api.ts (VITE_API_URL -> /api/*)"]
        Nav --> Landing
        Nav --> Dash
        Landing --> Hook
        Dash --> Hook
        Modals --> Hook
        Hook --> ApiClient
    end

    subgraph Server["Backend API (FastAPI + Uvicorn — Root & /api Router)"]
        Health["GET /api/health & GET /api/presets"]
        Predict["POST /api/predict (Surrogate + 80% CI + L&S 2012 + Disk/Volatiles + SHAP)"]
        Batch["POST /api/predict/batch (400-pt Vectorized Phase Sweep + L&S Boundary)"]
        Inverse["POST /api/inverse-solve (SciPy differential_evolution < 2s)"]
        Benchmarks["GET /api/benchmarks (105,840-row cKDTree Lookup)"]
        Proxies["GET /api/exoplanets & GET /api/sbdb/search (Cached Proxies)"]
        Models["Joblib State (XGBClassifier, XGBRegressor, Quantile Models, TreeExplainer, BenchmarkStore)"]
        Predict --> Models
        Batch --> Models
        Inverse --> Models
        Benchmarks --> Models
        Health --> Models
    end

    subgraph External["External Scientific APIs"]
        NASATAP["NASA Exoplanet Archive TAP"]
        JPLSBDB["NASA/JPL SBDB API"]
    end

    ApiClient -- "HTTPS / JSON (CORS: ALLOWED_ORIGINS)" --> Server
    Proxies <--> External
```

---

## System Data Flow

```mermaid
sequenceDiagram
    actor User
    participant UI as "React UI (Lab / Dashboard / About)"
    participant Hook as "useCollisionSimulation"
    participant API as "FastAPI (/api/predict, /batch, /inverse-solve, /sbdb)"
    participant Engine as "XGBoost + Quantiles + L&S Physics + SHAP"
    participant Scene as "Three.js InstancedMesh Viewport"

    User->>UI: Load "/", import JPL/NASA body, or click Historical Preset
    UI->>API: GET /api/presets, GET /api/health, POST /api/predict/batch
    API-->>UI: 400-pt 2D Phase Grid + L&S Q*_RD Curve + Model Telemetry
    User->>UI: Click "Start Simulation" / "Run Simulation"
    Hook->>API: POST /api/predict (10 physical spin-orbit & core parameters)
    API->>Engine: Transform to 8 features + Run Classifier, Regressors, Quantiles, L&S 2012, TreeSHAP
    Engine-->>API: Regime, 80% CI, Analytical M_lr, Disk/Volatiles, Top-8 SHAP Values
    API-->>Hook: 200 OK JSON Prediction
    Hook->>Scene: Animate 3D approach, spin-axis obliquity rods, cutaway core & 220-particle InstancedMesh ejecta
    User->>UI: Open Inverse Solver or About Modal ("About" Footer Button)
    UI->>API: POST /api/inverse-solve (target remnant mass & Z_lr)
    API-->>UI: Top-3 reconstructed ancestor impacts ready for "Load into Lab"
```

---

## Physical & Mathematical Formulation

1. **Mutual Escape Velocity & Normalized Kinematics**:
   $$v_{\text{esc}} = 11.186 \sqrt{\frac{M_{\text{tar}} + M_{\text{imp}}}{M_{\text{tar}}^{1/3} + M_{\text{imp}}^{1/3}}} \quad [\text{km/s}]$$
   - Mass ratio $\gamma = M_{\text{imp}} / M_{\text{tar}}$, impact parameter $b = \sin\theta$, normalized velocity $v_{\text{mutual}} = v_{\text{imp}} / v_{\text{esc}}$.
   - 3D spin-orbit geometry aligns target/projectile obliquities ($\psi_t, \psi_p$), orbital inclination ($i$), and critical spin ratio ($\omega/\omega_{\text{crit}}$):
     $$\text{align} = \cos(\psi_t - i)\,[0.85 + 0.15\cos(\psi_p - i)]$$
   - Net normalized angular momentum ratio:
     $$\frac{L_{\text{net}}}{L_{\text{crit}}} = \frac{\gamma}{(1+\gamma)^2} b \left(\frac{v_{\text{imp}}}{v_{\text{esc}}}\right)\cos(i) + 0.35\left(\frac{\omega}{\omega_{\text{crit}}}\right)\cos(\psi_t - i)$$

2. **Leinhardt & Stewart (2012) Disruption Threshold ($Q^*_{RD}$)**:
   - Specific impact energy $Q_R = \frac{1}{2} \mu v_{\text{imp}}^2 / M_{\text{tot}}$ compared against gravity-regime catastrophic disruption energy $Q^*_{RD}(\gamma, b, R_{C1})$ computed from equal-mass threshold $Q^*_{RD,\gamma=1} = c^* \frac{4\pi}{5} \rho_1 G R_{C1}^2$, mass-ratio scaling, and oblique interacting fraction $\alpha(b)$.
   - Predicts analytical remnant mass $M_{lr,\text{analytical}}/M_{\text{tot}}$ across merging, hit-and-run grazing, and super-catastrophic ($-1.5$ power law) regimes.

3. **Circumplanetary Disk & Volatile Retention (Cambioni / Emsenhuber Physics)**:
   - Debris disk mass ratio $M_{\text{disk}}/M_{\text{tot}}$ couples $\gamma/(1+\gamma)^2$, $\sin(2\theta)$, and energy ratio $Q_R/Q^*_{RD}$.
   - Volatile/water retention decays exponentially with normalized shock energy $Q_R/Q^*_{RD}$, ejected debris fraction, and core enrichment $\max(0, Z_{\text{lr}} - Z_{\text{tar}})$.

---

## Machine Learning Validation Metrics

Trained via `backend/train.py` (`20,842` SPH rows, 80/20 stratified split — `16,673` train / `4,169` validation, persisted in `/backend/models/metrics.json`):

| Metric | Score | Notes |
|---|---|---|
| **Regime Classification Accuracy** | **`96.74%`** (`0.967378`) | 4 classes: Perfect Merger, Partial Accretion, Hit-and-Run, Catastrophic Disruption |
| **Overall Mean $R^2$** | **`0.8989`** (`0.898948`) | Multi-output `XGBRegressor` |
| **Largest Remnant Mass $R^2$** | **`0.9806`** | 80% empirical quantile coverage: **`91.08%`** |
| **Debris Mass Fraction $R^2$** | **`0.9941`** | Clamped conservation over $M_{\text{tot}}$ |
| **Post-Impact Core Fraction ($Z_{lr}$) $R^2$** | **`0.7804`** | 80% empirical quantile coverage: **`87.10%`**; Super-Mercury flag at $Z_{lr} > 0.55$ |

---

## API Endpoint Reference

All endpoints are served at both root paths and `/api/*` prefixes:

| Endpoint | Method | Purpose |
|---|---|---|
| `/api/health` | `GET` | API health, SPH training row count (`20,842`), benchmark grid count (`105,840`), and validation metrics |
| `/api/presets` | `GET` | 4 historical impact presets (*Theia → Proto-Earth*, *Mercury Mantle Strip*, *Pluto–Charon Capture*, *Super-Earth Head-On Merger*) |
| `/api/predict` | `POST` | Surrogate regime/remnant prediction, 80% quantile CIs, L&S (2012) analytical benchmarks, disk/volatile estimators, and 8 SHAP attributions |
| `/api/predict/batch` | `POST` | Vectorized 2D parameter sweep (up to `400` points) returning regime phase grid + L&S analytical disruption curve |
| `/api/exoplanets` | `GET` | Cached NASA Exoplanet Archive `pscomppars` proxy (`?search=&limit=250`) with offline fallback |
| `/api/sbdb/search` | `GET` | Cached, regex-sanitized NASA/JPL Small-Body Database proxy (`?q=Ceres`) for asteroids & dwarf planets |
| `/api/inverse-solve` | `POST` | SciPy `differential_evolution` inverse solver (`< 2s`) returning top-3 pre-collision scenarios matching target mass & $Z_{lr}$ |
| `/api/benchmarks` | `GET` | Summary and `cKDTree` nearest-neighbor lookup across the `105,840`-row SPH + L&S benchmark grids |

---

## Repository Structure

```text
.
├── .github/
│   ├── ISSUE_TEMPLATE/feature_request.md
│   └── workflows/ci.yml
├── .gitignore
├── AGENTS.md
├── CONTRIBUTING.md
├── PRD.md
├── README.md
├── pytest.ini
├── backend/
│   ├── Dockerfile                 # python:3.11-slim + libgomp1, port 7860
│   ├── benchmarks.py              # cKDTree indexer over 105,840-row reference grids
│   ├── exoplanets.py              # NASA Exoplanet Archive TAP proxy + fallback
│   ├── generate_grids.py          # Generator for SPH & L&S benchmark CSVs
│   ├── main.py                    # FastAPI inference, batch sweep, inverse solver & proxies
│   ├── physics.py                 # Leinhardt & Stewart (2012), disk & volatile estimators
│   ├── requirements.txt           # Backend Python dependencies
│   ├── sbdb.py                    # Cached NASA/JPL SBDB proxy + mass derivation
│   ├── train.py                   # Multi-dataset SPH training & quantile regressor pipeline
│   ├── data/
│   │   ├── sph_extended_phase_grid.csv          # 51,840 surrogate phase-space rows
│   │   └── leinhardt_stewart_benchmark_grid.csv # 54,000 L&S analytical scaling rows
│   ├── models/                    # Tracked Joblib models & metrics.json
│   └── tests/
│       ├── test_api_endpoints.py
│       ├── test_inverse_solver.py
│       └── test_physics_scaling.py
└── frontend/
    ├── .env.example
    ├── package.json
    ├── vite.config.ts
    └── src/
        ├── App.tsx                # Lazy Dashboard route, Footer & AboutModal
        ├── components/
        │   ├── ExoplanetModal.tsx # Confirmed Exoplanets + JPL Solar System Bodies tabs
        │   ├── lab/
        │   │   ├── AdvancedAnglesSection.tsx
        │   │   ├── CollisionLab.tsx
        │   │   ├── CopyShareLinkButton.tsx
        │   │   ├── CoreEnrichmentMeter.tsx
        │   │   ├── InverseSolverDrawer.tsx
        │   │   └── ParameterAttributionCard.tsx
        │   ├── layout/
        │   │   ├── AboutModal.tsx # Interactive Overview / Datasets / Physics / Architecture modal
        │   │   ├── Footer.tsx     # Apple Light Mode footer with prominent About CTA
        │   │   └── Navbar.tsx
        │   ├── physics/PhaseSpacePlot.tsx
        │   └── three/
        │       ├── CollisionViewport3D.tsx # InstancedMesh debris/disk + cutaway core + spin rods
        │       └── HeroOrbShowcase.tsx
        ├── hooks/useCollisionSimulation.ts
        ├── lib/
        │   ├── api.ts
        │   ├── physics.ts
        │   └── presets.ts
        ├── pages/
        │   ├── DashboardPage.tsx
        │   └── LandingPage.tsx
        └── types/api.ts
```

---

## Quick-Start Setup

### 1. Backend (`/backend`)
> **macOS note**: XGBoost requires OpenMP (`brew install libomp`).

```bash
cd backend
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# Optional: re-train XGBoost classifier, regressors & quantile models on all 20,842 SPH rows
python train.py

# Optional: regenerate the 105,840-row extended SPH & L&S reference CSVs
python generate_grids.py

# Start FastAPI server on port 8000
uvicorn main:app --reload --port 8000
```

Run backend verification from the repository root:

```bash
backend/.venv/bin/python -c "import backend.main"
backend/.venv/bin/pytest
```

### 2. Frontend (`/frontend`)

```bash
cd frontend
cp .env.example .env   # defaults VITE_API_URL=http://localhost:8000
npm install
npx tsc --noEmit
npm run build
npm run dev
```

Open `http://localhost:5173` in your browser (`/` for the Apple-style showcase + Collision Lab, `/dashboard` for full-screen Mission Control).

---

## Production Deployment

- **Backend Container (`/backend/Dockerfile`)**:
  ```bash
  cd backend
  docker build -t orbital-impact-api .
  docker run -p 7860:7860 -e ALLOWED_ORIGINS="https://your-frontend-domain.com" orbital-impact-api
  ```
- **Frontend Static Build (`/frontend`)**:
  Set `VITE_API_URL` to your deployed backend URL and run `cd frontend && npm run build`.
