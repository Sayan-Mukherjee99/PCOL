# Orbital Impact — Repository Agent & Contributor Rules

All autonomous agents and contributors working in this repository **must** follow these rules on every task.

## 1. Git Branch & Pull Request Workflow

- **Never commit or push directly to `main`.**
- Always create a dedicated branch from the latest `main` before editing code:
  - Features / enhancements: `feat/issue-<number>-<slug>`
  - Bug fixes: `fix/issue-<number>-<slug>`
- Every Pull Request description **must** include `Closes #<number>` (for example, `Closes #7`) so GitHub automatically links and closes the corresponding issue on merge.

## 2. UI & Design System Consistency

- Preserve the **Apple.com Light Mode** aesthetic across all `/frontend` changes:
  - Pure `#FFFFFF` canvas, `#F5F5F7` elevated Bento surfaces, `#D2D2D7` / `rgba(0,0,0,0.06)` hairlines.
  - Translucent frosted glass header (`bg-white/75 backdrop-blur-xl`), `#1D1D1F` primary ink, `#6E6E73` secondary ink, and `#0071E3` pill CTAs.
  - SF Pro system typography stack with tight display tracking (`-0.03em`) and `tabular-nums` on numeric telemetry readouts.
  - Keep the `#0B0D14` deep-obsidian 3D orbital viewport well-framed inside rounded Bento cards.

## 3. Mandatory Pre-PR Verification Gate

Before opening or updating any Pull Request, run **both** verification checks from the repository root and fix every error first:

```bash
backend/.venv/bin/python -c "import backend.main"
cd frontend && npx tsc --noEmit && npm run build
```

When running in CI or a global Python environment, verify `python -c "import backend.main"` succeeds cleanly from the repository root as well as `uvicorn main:app` from `/backend`.
