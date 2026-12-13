# Contributing to Orbital Impact

Thank you for helping improve **Orbital Impact — Prediction of Planetary Collisions**! To keep our repository clean, reviewable, and production-ready, please follow these contribution rules.

---

## Core Contribution Rules

1. **Never push directly to `main`.**
   All changes—features, bug fixes, UI refinements, and documentation—must arrive through a reviewed Pull Request.

2. **Comment on an issue first to get assigned before writing code.**
   Find an open issue (look for `good first issue` or `help wanted`), comment that you'd like to work on it, and wait to be assigned so multiple contributors don't duplicate effort.

3. **Always create a dedicated branch from `main`.**
   Sync `main` first, then branch off using the exact naming convention:
   - Features / enhancements: `feat/issue-<number>-<short-slug>`
   - Bug fixes: `fix/issue-<number>-<short-slug>`

   ```bash
   git checkout main
   git pull origin main
   git checkout -b feat/issue-1-ui-polish
   ```

4. **Test both `/backend` and `/frontend` locally before committing.**
   - **Backend (`/backend`)**:
     ```bash
     cd backend
     source .venv/bin/activate
     python -m py_compile main.py train.py
     uvicorn main:app --reload --port 8000
     ```
     Verify `GET http://localhost:8000/health`, `GET http://localhost:8000/presets`, and `POST http://localhost:8000/predict`.
   - **Frontend (`/frontend`)**:
     ```bash
     cd frontend
     npm install
     npm run build
     npm run dev
     ```
     Confirm `npm run build` (`tsc -b && vite build`) passes with zero TypeScript or Vite bundling errors, and verify both `"/"` and `"/dashboard"` in your browser with zero console errors.

5. **Open a Pull Request referencing `Closes #<issue-number>`.**
   Push your feature/fix branch to your fork (or origin branch) and open a Pull Request against `main` with `Closes #<issue-number>` in the PR description so GitHub automatically links and closes the issue upon merge.

---

## Quick Pull Request Checklist

- [ ] Assigned to the issue before starting work
- [ ] Branched from latest `main` using `feat/issue-<number>-<short-slug>` or `fix/issue-<number>-<short-slug>`
- [ ] Tested `/backend` endpoints and `/frontend` `npm run build` locally
- [ ] PR description includes `Closes #<issue-number>`
