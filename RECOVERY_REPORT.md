# NIDS Sentinel — Development Recovery Report

Date: 2026-12-25
Repository: `AI-Based Network Intrusion Detection System` (local workspace, branch `main`, HEAD `c43a0ac`)
Recovered by: Freebuff (taking over from OpenCode)

## 1. Repository state at takeover

- Git had only the original 4 tracked files: `nids_main.py`, `README.md`, `requirements.txt`, `.gitignore`.
- The OpenCode work was **untracked**: `backend/`, `frontend/`, `TASKS.md`, `data/`, `models/`, `reports/`, `.venv/`.
- `TASKS.md` was stale: it marked Phase 1 done and Phases 2–11 "not started", but the repository already contained a large backend and frontend implementation covering most of those phases.
- Environment present: Python 3.11.9, Node v24.13.0, npm 11.18.0, `.venv` populated, `frontend/node_modules` installed.
- Database `data/nids_sentinel.db` existed but was empty (0 users, 0 datasets, 0 models, 0 flows, 0 alerts, 0 incidents).
- `models/`, `reports/`, `data/uploads`, `data/samples`, `data/raw`, `data/processed` were empty.
- Missing at takeover: `RECOVERY_REPORT.md`, `AGENTS.md`, `DEVELOPMENT_LOG.md`, `docs/`, `setup.ps1`, `start.ps1`, `.env.example`, `.github/workflows`, `Dockerfile`, `docker-compose.yml`, `LICENSE` (referenced by the old README), `legacy/` (claimed in TASKS.md but absent), frontend test files, and a prepared demo dataset/model.

## 2. Existing architecture found

Single FastAPI backend (`backend/app`) + React/TypeScript/Vite/Tailwind frontend (`frontend`).

Backend modules:

- `api/routes`: auth, health, system (audit/errors/events/knowledge), dashboard, traffic, alerts, incidents, models/training, datasets, simulation, capture + PCAP, reports, settings/rules, topology.
- `core`: defaults (settings + 8 built-in rules), event bus (SSE), rate limiter, security (bcrypt + JWT), error log.
- `database`: SQLAlchemy models (17 tables), SQLite session, lightweight migration runner (`0001_baseline`).
- `detection`: versioned 23-feature schema (`1.0`), hybrid engine (Random Forest / Logistic Regression + Isolation Forest + rules), risk scoring, local explainability (occlusion/linear fallback), MITRE-aligned knowledge base.
- `ml`: synthetic generators, dataset adapters/validation, leakage-safe training pipeline, checksum-verified model registry.
- `traffic`: bidirectional flow aggregator, PCAP parser, passive live capture manager (Scapy/Npcap).
- `services`: alert, analysis, audit, dashboard, dataset, health, incident, model, report, settings, simulation, topology.
- `reporting`: ReportLab PDF builder.
- `tests`: 78 pytest tests (unit, API, E2E smoke, simulation/capture/PCAP, reports/dashboard).

Frontend modules: `pages/` (Overview, Traffic, Alerts + Alert detail, Incidents + Incident detail, Topology, Simulation Lab with synthetic/live/PCAP tabs, Models, Datasets, Reports, Logs, Settings, Auth), `components/`, `context/`, `lib/`.

## 3. Verification performed at takeover

| Check | Result at takeover |
|---|---|
| Backend `pytest` | **78 passed** (64 s) |
| Frontend `tsc --noEmit` | **Failed** — 30 type errors across 8 pages (unused imports, invalid `Csv` icon, wrong `HYPERPARAM_HINTS` type, `timeAgo` typed for strings only) |
| Frontend `eslint` | **Failed** — 21 errors (unused vars) |
| Frontend `vitest` | **No test files found** |
| Frontend production build | Would fail because `tsc --noEmit` runs first |
| Demo dataset/model | Missing (empty DB, empty `models/`) |
| Docs / scripts / CI | Missing |
| Live capture dependencies | Npcap **not installed** on this machine |

## 4. Defects found and repaired

1. **Frontend broken build** — fixed 30 TypeScript errors and 21 ESLint errors across `DatasetsPage`, `IncidentDetailPage`, `IncidentsPage`, `ModelsPage`, `ReportsPage`, `SettingsPage`, `SimulationPage`, `LogsPage` (`timeAgo` now accepts epoch milliseconds), `format.ts`.
2. **No demo data/model** — added idempotent `backend/scripts/bootstrap_demo.py`; `setup.ps1` now creates a 4,000-row synthetic dataset, trains Random Forest, and activates it when no active model exists.
3. **Missing alert data source** — `Alert` had no data-source field (spec requires data source on each alert). Added `Alert.source`, migration `0002_alert_source` (idempotent `ALTER TABLE`), engine persistence, API serialization, and UI display in the alert feed/detail.
4. **Inaccurate UI security claim** — Models page claimed a "restricted unpickler"; the registry actually uses checksum-verified `joblib.load` from the local models directory. Text corrected to match reality.
5. **Unknown API route response differed when built UI existed** — with `frontend/dist` present, the SPA fallback returned `{"detail":"Not found."}` instead of `{"detail":"Not Found"}` for `/api/v1/...`. Fixed so API 404s are consistent.
6. **Missing spec report types** — implementation had 5 report types. Added `traffic` (network traffic analysis), `simulation` (simulation evaluation), and `capture` (capture session summary) for both PDF and CSV; now 8 types (`executive`, `traffic`, `threat`, `incidents`, `model`, `simulation`, `capture`, `audit`).
7. **Missing engineering scaffolding** — added `setup.ps1`, `start.ps1`, `.env.example`, `.gitignore` expansion, `LICENSE` (MIT per README), `legacy/streamlit_app.py` + `legacy/README.md`, Dockerfile/compose (optional), GitHub Actions CI, frontend unit tests (16 tests), `backend/scripts/verify_live_e2e.py`.

## 5. Useful work preserved

- All OpenCode backend modules, tests, database schema, frontend pages/components, tailwind design system, and `nids_main.py` were kept. No rewrites were done. The original Streamlit app remains at `nids_main.py` and a copy at `legacy/streamlit_app.py`.
- Backend tests (78) were passing before changes and still pass after changes.

## 6. Security concerns reviewed

- Passwords: bcrypt; tokens: JWT HS256 with env secret (setup.ps1 generates `.env`); roles admin/analyst enforced by `AdminUser` dependencies.
- Uploads: extension/content/magic-byte validation, size caps, duplicate-header rejection, path traversal guards, temp-file cleanup for PCAP.
- Model artifacts: local-only, checksum-verified, feature-schema checked; no model upload endpoint exists.
- API 404/SPA behavior fixed (item 5 above).
- Live capture: disabled by default, admin-enabled setting, explicit authorization flag required, passive only, no payload persistence, bounded duration/packets/flows.
- Note: `DATA_DIR` / logs are local; `.env` and databases are gitignored.

## 7. Remaining blockers / limitations

- **Live capture verification is BLOCKED on this machine**: Npcap is not installed (`preflight.available=false`, `npcap_installed=false`). The capture code path is covered by mocked tests only. See `docs/LIVE_CAPTURE_GUIDE.md`.
- Demo model is trained on **synthetic data only**; its measured metrics (accuracy 0.9788, macro F1 0.9751 on the held-out synthetic test split) do not establish real-world effectiveness.
- SHAP is not installed; local explanations use documented occlusion/linear fallbacks and are labelled as such.
- UNSW-NB15 support is partial (unavailable features remain NaN and are median-imputed inside the training pipeline; recorded in model metadata).
- Browser-level end-to-end tests (Playwright) were not implemented. UI was not visually reviewed by the agent; it was verified through production build, API/HTTP checks, and frontend unit tests.
- The original README's ~97% accuracy claims were fabricated; they were removed and replaced by measured metrics.

## 8. Recommended recovery actions (all completed except live capture)

1. Fix frontend typecheck/lint and add unit tests — done.
2. Add setup/start scripts, `.env` generation, demo dataset/model bootstrap — done.
3. Add alert source field + migration + UI display — done.
4. Add missing report types — done.
5. Verify full live workflow (auth, dataset, training, simulation, alerts, incidents, reports, PCAP, restart persistence) — done via `verify_live_e2e.py` (46 + 6 checks passed in the final run).
6. Install Npcap and run an authorized live capture session to close the remaining BLOCKED item — user action required.
