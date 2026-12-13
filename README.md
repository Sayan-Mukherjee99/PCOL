# Orbital Impact — Prediction of Planetary Collisions

Full-stack astrophysical machine-learning application powered by a real **Smoothed-Particle Hydrodynamics (SPH)** giant-impact dataset and an **Apple.com Light Mode** interface. Given planetary masses, relative impact velocity, and impact angle, Orbital Impact predicts the collision regime, remnant masses, and escaped debris fraction in milliseconds alongside real-time 3D WebGL orbital simulations and phase-space diagnostics.

---

## Tech Stack

| Layer | Technologies |
|---|---|
| **Frontend** | React 18, TypeScript, Vite, Tailwind CSS, React Router, Framer Motion, Lucide React |
| **3D Visualization** | Three.js, `@react-three/fiber`, `@react-three/drei` |
| **Backend API** | Python 3.11+, FastAPI, Uvicorn, Pydantic v2, Joblib, Requests |
| **Machine Learning & Physics** | XGBoost (`XGBClassifier`, multi-output `XGBRegressor`), scikit-learn, NumPy, Pandas |
| **Dataset** | [Jingyao Dou et al. SPH Planetary Collision Dataset](https://github.com/JingyaoDOU/PlanetCollisionDataset) (`datasetL.csv`, `13,794` SPH simulations) |
| **Deployment** | Docker (`python:3.11-slim` + `libgomp1`, port `7860`), environment-configured CORS & `VITE_API_URL` |

---

## System Architecture

```mermaid
flowchart TB
    subgraph Client["Frontend (React + TypeScript + Three.js)"]
        Nav["Frosted Glass Navbar"]
        Landing["'/' Landing Showcase - Hero 3D Orb, Collision Lab, Phase Physics"]
        Dash["'/dashboard' Mission Control - Sidebar, KPIs, 3D Viewport, Phase Plot, Run History"]
        Hook["useCollisionSimulation Hook - AbortController, Preset Interpolation, Physics Preview"]
        ApiClient["lib/api.ts (VITE_API_URL)"]
        Nav --> Landing
        Nav --> Dash
        Landing --> Hook
        Dash --> Hook
        Hook --> ApiClient
    end

    subgraph Server["Backend API (FastAPI + Uvicorn)"]
        Health["GET /health"]
        Presets["GET /presets"]
        Predict["POST /predict"]
        Physics["Physics Feature Transform (v_esc, gamma, b, v_mutual)"]
        Models["Joblib Artifacts in app.state (XGBClassifier, XGBRegressor, LabelEncoder, metrics.json)"]
        Predict --> Physics --> Models
        Health --> Models
    end

    subgraph Offline["Offline Training Pipeline (backend/train.py)"]
        Fetch["Download datasetL.csv (13,794 rows)"]
        Prep["Regime Labeling and Remnant Targets (80/20 Stratified Split)"]
        Train["Train XGBClassifier and Multi-Output XGBRegressor"]
        Fetch --> Prep --> Train --> Models
    end

    ApiClient -- "HTTPS / JSON (CORS: ALLOWED_ORIGINS)" --> Server
```

---

## System Data Diagram

### 1. Data Transformation Pipeline (SPH Raw Data to UI Telemetry)

```mermaid
flowchart LR
    Raw["datasetL.csv (M_tar, gamma, b, v_mutual, targ_ratio_lr, imp_ratio_slr)"] --> TrainClean["Drop Nulls & Compute Targets (Regime Class + Remnant Masses)"]
    TrainClean --> Artifacts["Saved Models (regime_classifier.joblib, remnant_regressor.joblib, label_encoder.joblib)"]

    UserInputs["User Controls (target_mass, projectile_mass, impact_velocity_kms, impact_angle_deg)"] --> Transform["Physics Scaling (v_esc, gamma, b = sin theta, v_mutual)"]
    Transform --> Inference["XGBoost Surrogate Inference"]
    Artifacts --> Inference

    Inference --> Payload["JSON Prediction (regime, regime_probabilities, largest_remnant_mass, second_remnant_mass, debris_mass_fraction)"]
    Payload --> UI3D["3D Orbital Viewport (Coalescence / Grazing Wake / 160-Particle Cloud)"]
    Payload --> UIMetrics["Telemetry Cards, SVG Phase Plot & CSV Run History"]
```

### 2. Runtime Request & Simulation Data Flow

```mermaid
sequenceDiagram
    actor User
    participant UI as "React UI (CollisionLab / Dashboard)"
    participant Hook as "useCollisionSimulation"
    participant API as "FastAPI (/health, /presets, /predict)"
    participant ML as "XGBoost + LabelEncoder"
    participant Scene as "Three.js CollisionViewport3D"

    User->>UI: Open "/" or "/dashboard"
    UI->>API: GET /presets & GET /health
    API-->>UI: 4 Curated Presets + Model Accuracy Metrics
    User->>UI: Select Preset or Adjust Sliders
    Hook-->>UI: Smooth rAF Slider Interpolation + 60fps Phase Crosshair
    User->>UI: Click "Simulate Impact" / "Run Simulation"
    Hook->>API: POST /predict (target_mass, projectile_mass, v_kms, angle_deg)
    API->>ML: Compute [M_tar, gamma, b, v_mutual] & Predict
    ML-->>API: Regime Probabilities + Remnant Masses + Debris Fraction
    API-->>Hook: 200 OK JSON Prediction
    Hook->>Scene: Trigger Contact Animation for Predicted Regime
    Hook->>UI: Update KPIs, Phase Plot & Append Run History Row (CSV Exportable)
```

---

## System Design

### 1. Offline SPH Dataset & ML Training Pipeline (`/backend/train.py`)
1. **Ingestion**: Downloads `datasetL.csv` (`13,794` rows, `54` columns) into `/backend/data/datasetL.csv` if not already cached locally and validates required columns (`M_tar`, `gamma`, `b`, `v_mutual`, `targ_ratio_lr`, `imp_ratio_slr`).
2. **Feature Space ($X$)**:
   - `M_tar`: Target planet mass ($M_\oplus$)
   - `gamma`: Impactor-to-target mass ratio ($M_{\text{imp}} / M_{\text{tar}}$)
   - `b`: Impact parameter ($\sin\theta$, from `0` head-on to `1` grazing)
   - `v_mutual`: Impact velocity normalized by mutual escape velocity ($v_{\text{imp}} / v_{\text{esc}}$)
3. **Derived Targets ($Y$)**:
   - **4 Collision Regimes** (`XGBClassifier`):
     - **Perfect Merger**: `targ_ratio_lr > 1.0 + 0.5 * gamma` and `imp_ratio_slr < 0.1`
     - **Hit-and-Run**: `imp_ratio_slr >= 0.5` and `targ_ratio_lr >= 0.8`
     - **Catastrophic Disruption**: `targ_ratio_lr < 0.5`
     - **Partial Accretion**: All remaining intermediate cases
   - **3 Continuous Targets** (multi-output `XGBRegressor`):
     - `largest_remnant_mass = targ_ratio_lr * M_tar`
     - `second_remnant_mass = imp_ratio_slr * (gamma * M_tar)`
     - `debris_mass_fraction = clip(1.0 - ((largest_remnant_mass + second_remnant_mass) / (M_tar * (1.0 + gamma))), 0.0, 1.0)`
4. **Validation Benchmarks** (80/20 stratified split, `11,035` train / `2,759` validation, persisted in `/backend/models/metrics.json`):
   - **Regime Classification Accuracy**: `96.23%` (`0.962305`)
   - **Overall Mean $R^2$**: `0.9471` (`largest_remnant_mass`: `0.9764`, `second_remnant_mass`: `0.8732`, `debris_mass_fraction`: `0.9916`)

### 2. Physics-Informed Inference API (`/backend/main.py`)
Loads the pre-trained `.joblib` models and `metrics.json` during FastAPI `lifespan` startup so production containers serve predictions immediately without retraining:
- **`GET /health`**: Returns service status, dataset provenance, row count, and validation metrics.
- **`GET /presets`**: Returns 4 curated scenarios (`Theia Impact (Moon Formation)`, `Mercury Mantle Stripping`, `Super-Earth Catastrophic Disruption`, `Gentle Protoplanetary Accretion`).
- **`POST /predict`**: Validates user inputs (`target_mass`, `projectile_mass`, `impact_velocity_kms`, `impact_angle_deg`), computes mutual escape velocity assuming Earth-like bulk density scaling $R \propto M^{1/3}$:
  $$v_{\text{esc}} = 11.186 \sqrt{\frac{M_{\text{tar}} + M_{\text{imp}}}{M_{\text{tar}}^{1/3} + M_{\text{imp}}^{1/3}}}$$
  derives `gamma`, `b`, and `v_mutual`, and returns predicted regime probabilities, remnant masses, debris fraction, and derived physics diagnostics.

### 3. Frontend Architecture & Apple.com Light Mode UI (`/frontend`)
- **Visual System**: Pure `#FFFFFF` canvas, `#F5F5F7` elevated Bento cards, `#D2D2D7` / `rgba(0,0,0,0.06)` hairlines, frosted `bg-white/75 backdrop-blur-xl` navigation, `#1D1D1F` / `#6E6E73` typography with `-0.03em` display tracking and `tabular-nums` telemetry readouts, and `#0071E3` pill CTAs.
- **Route `"/"` (`LandingPage.tsx`)**:
  - **Hero Showcase**: Editorial display typography paired with an interactive studio-lit 3D planetary orb (`HeroOrbShowcase.tsx`).
  - **Interactive Collision Lab (`CollisionLab.tsx`)**: Segmented preset pill bar, 4 precision sliders, deep-obsidian (`#0B0D14`) 3D orbital viewport (`CollisionViewport3D.tsx`) with regime-driven contact animations (coalescence + molten cooling, grazing wake, or 160-particle shattering cloud), and 3 Bento telemetry cards.
  - **Under-the-Hood Phase Physics**: Full-bleed `#F5F5F7` band with a live responsive SVG Collision Regime Phase Plot (`PhaseSpacePlot.tsx`) tracking slider inputs in real time, plus a 3-column summary Bento grid.
- **Route `"/dashboard"` (`DashboardPage.tsx`)**:
  - Fixed `280px` macOS-style inspector sidebar (`Preset` selector, sliders, `"Run Simulation"`), 4 top KPI cards, 60/40 split 3D Viewport + live Phase Space Plot, and a bottom **Simulation Run History** table with one-click `"Reload"` and `"Export CSV"`.

---

## Repository Structure

```text
.
├── .gitignore
├── README.md
├── backend/
│   ├── Dockerfile                 # python:3.11-slim + libgomp1, exposes port 7860
│   ├── main.py                    # FastAPI server (/health, /presets, /predict)
│   ├── requirements.txt           # Backend Python dependencies
│   ├── train.py                   # SPH dataset downloader & XGBoost training script
│   └── models/                    # Tracked Joblib artifacts & metrics.json
│       ├── label_encoder.joblib
│       ├── metrics.json
│       ├── regime_classifier.joblib
│       └── remnant_regressor.joblib
└── frontend/
    ├── .env.example               # Documents VITE_API_URL
    ├── index.html
    ├── package.json
    ├── tailwind.config.ts
    ├── tsconfig.json
    ├── tsconfig.node.json
    ├── vite.config.ts
    └── src/
        ├── App.tsx
        ├── index.css
        ├── main.tsx
        ├── components/
        │   ├── lab/CollisionLab.tsx
        │   ├── layout/Navbar.tsx
        │   ├── physics/PhaseSpacePlot.tsx
        │   └── three/
        │       ├── CollisionViewport3D.tsx
        │       └── HeroOrbShowcase.tsx
        ├── hooks/useCollisionSimulation.ts
        ├── lib/
        │   ├── api.ts
        │   └── physics.ts
        ├── pages/
        │   ├── DashboardPage.tsx
        │   └── LandingPage.tsx
        └── types/api.ts
```

---

## Running Locally

### 1. Backend (`/backend`)
> **macOS note**: XGBoost requires OpenMP (`brew install libomp`).

```bash
cd backend
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# Optional: re-download SPH datasetL.csv and retrain models
python train.py

# Start FastAPI server
uvicorn main:app --reload --port 8000
```

### 2. Frontend (`/frontend`)

```bash
cd frontend
cp .env.example .env   # defaults VITE_API_URL=http://localhost:8000
npm install
npm run dev
```

Open `http://localhost:5173` in your browser.

---

## Production Deployment

- **Backend Container (`/backend/Dockerfile`)**:
  ```bash
  cd backend
  docker build -t orbital-impact-api .
  docker run -p 7860:7860 -e ALLOWED_ORIGINS="https://your-frontend-domain.com" orbital-impact-api
  ```
- **Frontend Static Build (`/frontend`)**:
  Set `VITE_API_URL` to your deployed backend URL and run:
  ```bash
  cd frontend
  npm run build
  ```
