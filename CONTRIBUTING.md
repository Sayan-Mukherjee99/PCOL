# Contributing to Orbital Impact (`PCOL`)

Thank you for helping advance **Orbital Impact — Prediction of Planetary Collisions**! To preserve scientific rigor, UI consistency, and CI health across the codebase, please follow these contributor guidelines carefully.

---

## 1. Git Branch & Pull Request Workflow

1. **Never push directly to `main`.**
   All contributor changes—features, bug fixes, ML/physics upgrades, UI work, and documentation—must arrive through a reviewed Pull Request.
2. **Claim an issue first.**
   Browse open issues (`good first issue` or `help wanted`), comment to claim one, and wait to be assigned before writing code.
3. **Create a dedicated branch from the latest `main`:**
   - Features / enhancements: `feat/issue-<number>-<short-slug>`
   - Bug fixes: `fix/issue-<number>-<short-slug>`

   ```bash
   git checkout main
   git pull origin main
   git checkout -b feat/issue-1-ui-polish
   ```
4. **Link the issue in your PR description:**
   Include `Closes #<number>` (for example, `Closes #7`) in your Pull Request body so GitHub automatically links and closes the issue upon merge.

---

## 2. Local Environment Setup

### Backend (`/backend`)
- **Python**: `3.11+` recommended (macOS XGBoost requires `brew install libomp`).
```bash
python3 -m venv backend/.venv
backend/.venv/bin/pip install -r backend/requirements.txt pytest
backend/.venv/bin/uvicorn main:app --reload --port 8000 --app-dir backend
```

### Frontend (`/frontend`)
- **Node.js**: `20+`
```bash
cd frontend
cp .env.example .env
npm install
npm run dev
```
Open `http://localhost:5173` (`/` and `/dashboard`).

---

## 3. Coding Standards

### Frontend (Apple.com Light Mode & TypeScript Strictness)
- **Design Tokens**: Preserve the Apple.com Light Mode palette (`#FFFFFF` canvas, `#F5F5F7` elevated Bento surfaces, `#D2D2D7` / `rgba(0,0,0,0.06)` hairlines, frosted `bg-white/75 backdrop-blur-xl` navigation and footer, `#1D1D1F` primary ink, `#6E6E73` secondary ink, `#0071E3` pill CTAs, `-0.03em` display tracking, and `tabular-nums` on telemetry readouts).
- **3D Viewport Framing**: Keep the `#0B0D14` Three.js orbital canvas framed inside rounded Bento containers. On `/`, keep the right sticky 3D column height constrained (`lg:h-[calc(100vh-110px)] max-h-[680px]`) so expanding **Advanced Angles & Composition** never pushes the **Start Simulation** bar off-screen.
- **Performance**: Lazy-load heavy 3D/workspace views with `React.lazy()` + `<Suspense>`, use `THREE.InstancedMesh` for high-particle debris/disks, and enforce `tsc --noEmit` with zero errors or `any` leaks.

### Backend (Python / FastAPI / Scientific Typing)
- Use `from __future__ import annotations`, explicit Pydantic v2 models (`Field` bounds matching `frontend/src/lib/presets.ts`), and clean `try/except ImportError` dual-import patterns so both `python -c "import backend.main"` (from repo root) and `uvicorn main:app` (from `backend/`) succeed cleanly.
- Maintain input sanitization on external API proxies (`sbdb.py`, `exoplanets.py`) and explicit TTL caches with safe fallbacks.
- Keep functions small, documented, and side-effect-safe.

---

## 4. Physics & ML Validation Checklist

When modifying `backend/physics.py`, `backend/train.py`, `backend/main.py`, or `backend/benchmarks.py`:
- [ ] Verify mutual escape velocity scaling $v_{\text{esc}} = 11.186\sqrt{(M_1+M_2)/(M_1^{1/3}+M_2^{1/3})}$ and dimensionless parameters ($\gamma, b = \sin\theta, v/v_{\text{esc}}$).
- [ ] Verify conservation & bounds: $0 \le \text{debris\_mass\_fraction} \le 1$, $0 \le Z_{\text{lr}} \le 1$, $0 \le \text{volatile\_retention\_fraction} \le 1$, and $0 \le M_{\text{disk}}/M_{\text{tot}} \le 0.25$.
- [ ] Confirm 80% quantile intervals bracket or bracket-bound point predictions (`remnant_mass_ci_low <= largest_remnant_mass <= remnant_mass_ci_high`).
- [ ] Ensure `FEATURE_META` in `backend/main.py` stays strictly ordered with `FEATURE_COLUMNS` in `backend/train.py` for accurate TreeSHAP attribution.
- [ ] Confirm `backend/data/sph_extended_phase_grid.csv` and `backend/data/leinhardt_stewart_benchmark_grid.csv` load cleanly via `BenchmarkStore`.

---

## 5. Mandatory Pre-PR Verification Gate

Before opening or updating any Pull Request, run all checks from the repository root and fix every error:

```bash
backend/.venv/bin/python -c "import backend.main"
backend/.venv/bin/pytest
cd frontend && npx tsc --noEmit && npm run build
```

If updating docs, models, or API schemas, keep `PRD.md`, `README.md`, and `frontend/src/types/api.ts` synchronized.
