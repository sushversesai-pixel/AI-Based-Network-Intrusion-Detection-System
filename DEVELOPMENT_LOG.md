# Development Log — NIDS Sentinel

All entries are UTC, 2026-12-25.

## 1. Recovery audit (takeover from OpenCode)

- Inspected repo: branch `main` at `c43a0ac`; only `nids_main.py`, `README.md`, `requirements.txt`, `.gitignore` tracked.
- Found untracked OpenCode implementation: `backend/` (~70 files), `frontend/` (~35 source files), `TASKS.md` (stale), `.venv`, empty runtime dirs.
- Environment: Python 3.11.9, Node v24.13.0, npm 11.18.0.
- Ran backend tests: **78 passed** (64.02 s).
- Ran frontend checks: `tsc --noEmit` failed with 30 errors; ESLint 21 errors; Vitest found no tests.
- Database `data/nids_sentinel.db`: empty (no users/datasets/models/flows/alerts). `models/` empty.
- Missing: recovery docs, docs/, setup/start scripts, .env.example, CI, Docker files, LICENSE, legacy copy, frontend tests, demo data/model.

## 2. Frontend repair

- Fixed `DatasetsPage.tsx`: removed unused imports, replaced non-existent `Csv` icon with `FileSpreadsheet`.
- Fixed `LogsPage.tsx` type errors by widening `timeAgo` in `format.ts` to accept ISO strings or epoch milliseconds.
- Fixed `ModelsPage.tsx`: `HYPERPARAM_HINTS` type corrected, removed unused imports/state; corrected "restricted unpickler" claim to match actual checksum-verified `joblib.load`.
- Removed unused imports/state in `IncidentDetailPage`, `IncidentsPage`, `ReportsPage`, `SettingsPage`, `SimulationPage`.
- Result: typecheck 0 errors, ESLint 0 errors (13 warnings), production build OK.

## 3. Setup, startup and demo data

- Added `backend/scripts/bootstrap_demo.py`: idempotent demo dataset (4000 rows, seed 42) + Random Forest training + activation.
- Added `setup.ps1`, `start.ps1`, `.env.example`; expanded `.gitignore`; added `LICENSE` (MIT), `legacy/streamlit_app.py`, `legacy/README.md`, optional `Dockerfile`/`docker-compose.yml`.
- Ran `setup.ps1`: created `.env` with random JWT secret, rebuilt frontend, created dataset `DS-19ABB34631`, trained/activated `Random Forest v1` (`MDL-4CB7F4B179`).
- Measured demo metrics (synthetic test split, 2400/800/800): accuracy 0.9788, macro F1 0.9751, binary recall 1.0, FPR 0.0174, ROC-AUC 0.9996; training 2.447 s; inference latency 0.1778 ms/flow.

## 4. Live end-to-end verification (first run) and fixes

- Added `backend/scripts/verify_live_e2e.py` (full + persistence phases) against isolated temp data dirs on port 8010.
- First run: 6 checks failed. Analysis:
  - 4 were incorrect script assertions (fresh temp instance has no pre-existing model; overview shape is `flows.total`; incident events use `event_type`; PCAP analysis reports verdict totals not `flows_processed`) — script corrected.
  - 1 was a real gap: dataset creation is intentionally allowed for analysts in the UI (delete is admin-only), so the RBAC assertion was replaced with admin-only checks (settings, training, dataset deletion) — all rejected with 403.
  - 1 was a real gap: alerts had no data-source field — implemented.
- Implemented alert source: `Alert.source` column, idempotent migration `0002_alert_source`, engine sets `flow.source`, serializer returns `source`, Alerts page/detail display it, test added.

## 5. Built-UI 404 consistency fix

- After `frontend/dist` existed, SPA fallback returned `{"detail":"Not found."}` for unknown `/api/v1/...`, breaking `test_unknown_routes_return_json_404`. Changed fallback to `{"detail":"Not Found"}`. Full pytest: **78 passed**.

## 6. Report types completion

- Spec lists traffic analysis, simulation evaluation and capture session summary reports; only 5 types existed.
- Added `traffic`, `simulation`, `capture` to schema literal, `report_service` (collection, PDF sections, CSV builders, titles), route descriptions, frontend icons, and tests. Reports now: 8 types × PDF/CSV.
- Focused report tests pass; verified all 8 types in live E2E run.

## 7. Live E2E verification (final)

- Full phase: **43/43 checks passed** at this run (later re-run after the 3 report types were added: **46/46**; see section 11).
- Persistence phase (server restarted with same DB): **6/6 checks passed** (admin account, incident, status, notes, active model, alerts).
- Live capture preflight: `available=false`, `npcap_installed=false` → live capture verification **BLOCKED** (Npcap not installed). No malicious traffic was generated.

## 8. Startup verification

- `start.ps1 -NoBrowser`: backend healthy on 127.0.0.1:8000 (`setup_required=true`, `model=active`), built UI served (200 text/html), Vite dev server 200 on 127.0.0.1:5173, `/api/v1/health` via dev proxy 200, `/docs` 200.
- Early test attempt killed the script while Vite was starting (EPIPE); re-test with proper wait succeeded.

## 9. Tests executed (final)

| Command | Result |
|---|---|
| `backend`: `.venv\Scripts\python.exe -m pytest` | 78 passed |
| `frontend`: `npm run typecheck` | passed (0 errors) |
| `frontend`: `npm run lint` | passed (0 errors, 13 warnings) |
| `frontend`: `npm test` | 16 passed (2 files) |
| `frontend`: `npm run build` | passed (dist generated) |
| `verify_live_e2e.py --phase full` | 43/43 at this run; final re-run 46/46 (section 11) |
| `verify_live_e2e.py --phase persistence` | 6/6 passed |

## 10. Architectural decisions

- Kept OpenCode's architecture; no rewrites. Single-page React app served by Vite dev proxy or FastAPI static fallback.
- Alert data source stored on the alert (not derived on read) so it survives flow pruning; migration is forward-only and idempotent.
- Report types added in the existing PDF/CSV builder structure; capture report uses stored `last_capture_summary` + capture audit events + live_capture flows.
- Model artifacts stay local and checksum-verified; no unpickler customization was added because the trust boundary is local training plus checksum; UI wording corrected honestly.
- Demo setup keeps the first-run admin creation for the browser; bootstrap creates only data/model with actor `setup`.

## 11. Final checks and documentation (2026-12-26)

- Wrote remaining docs: `docs/TESTING.md`, `docs/LIVE_CAPTURE_GUIDE.md`, `docs/DEMO_SCRIPT.md`, `docs/INTERVIEW_GUIDE.md`, plus `FINAL_REPORT.md`.
- Final runs after report-type and alert-source changes:
  - Backend pytest: **78 passed** (54.65 s).
  - Frontend: typecheck 0 errors; ESLint 0 errors (13 warnings); Vitest **16 passed** (2 files); production build OK (JS bundle 1,030.32 kB, built in 17.93 s).
  - Live E2E (isolated temp dirs, port 8010): full phase **46/46 passed** (includes PDF checks for traffic, simulation and capture reports); persistence phase **6/6 passed** after server restart.
  - Live capture preflight in the E2E run: `available=False`, `npcap_installed=False` → still **BLOCKED**.
- No servers left running. No git commit or push was made.

## 12. Remaining blockers / next task

- **BLOCKED**: live capture verification. Required user actions: install Npcap (https://npcap.com/, WinPcap API-compatible mode), restart backend, enable capture in Settings as admin, select an authorized interface and confirm authorization.
- **Next recommended task**: run an authorized short live capture after Npcap install; verify `capture` report and cleanup. Optional: browser-level E2E (Playwright) and visual UI review.
- No git commit/push was made (requires user approval).

## 13. Portfolio verification pass (2026-12-26, second session)

- Re-inspected state; live capture still **BLOCKED** (no Npcap, `preflight.available=false`). No driver installed.
- Fixed 13 ESLint warnings: 5 hook dependency warnings fixed in `AlertDetailPage.tsx`, `DatasetsPage.tsx`, `LogsPage.tsx`, `ModelsPage.tsx`; 8 `react-refresh/only-export-components` warnings suppressed with file-level comments in `AuthContext.tsx`, `EventsContext.tsx`, `ThemeContext.tsx`, `ToastContext.tsx`, `components/ui.tsx`. Lint: 0 errors, 0 warnings.
- Fixed the alert `last_seen_at` ordering defect in `backend/app/detection/engine.py` (`max(existing, flow.timestamp, now)`). Old demo alerts created before the fix still show inverted times in the local demo database; newly generated alerts are correct (verified through the API and Playwright).
- Added Playwright browser E2E: `frontend/playwright.config.ts` (isolated temp dirs, real backend on port 8030, built `frontend/dist`, Chromium reused via `NIDS_CHROMIUM_PATH`), `frontend/e2e/{helpers.ts,global-teardown.ts,sentinel.spec.ts}`, synthetic CIC-format fixture (600 rows) and generator. 18 serial tests. Debug iterations: strict-mode H1 duplication (scoped page heading checks to `<main>`), flow inspector is a drawer (not navigation), alerts/incidents rows are clickable rows (not links), alert severity filter is client-side (no URL parameter), triage button label changes to "Move to Acknowledged" after selecting a status, Models detail tabs are "Test metrics & confusion" / "Curves & threshold sweep" (no "ROC" tab).
- Added `frontend/scripts/capture-screenshots.mjs` (`npm run screenshots`). Captured 16 screenshots into `docs/screenshots/` (1440×900; mobile 390×844). Removed the 3 low-resolution placeholders.
- Demo instance: created admin for browser inspection; ran bounded simulation 600 records / seed 42 (54.9 s) and later 80 records / seed 11 after restarting the backend with the fixed engine (18 new alerts, all with `last_seen_at >= created_at`); created incident `INC-EAD266FBAE`. Demo database is gitignored.
- Real-dataset sample evaluation on an isolated backend: fetched 1,400 CIC-IDS2017 flow rows (588 KB) and 1,000 UNSW-NB15 rows (242 KB) from the HuggingFace datasets-server rows API. CIC: upload OK, hybrid analysis F1 0.0177 with the synthetic-trained demo model, Random Forest training completed (accuracy 0.9926, weighted F1 0.9906, macro F1 0.8056). UNSW: upload OK, hybrid analysis F1 0.4892, training failed after duplicate removal left a singleton class. Samples and temp backend deleted afterwards.
- Security review: no hardcoded production secrets in tracked code; `npm audit --omit=dev` reports 2 advisories in react-router / react-router-dom 6.30.6 (fix requires react-router-dom@7.18.8, not applied); `pip-audit` not installed (not run).
- Validated `docker compose config` (valid), parsed CI YAML locally (jobs backend, frontend), no Docker build/run (daemon not running), no push (CI not executed on GitHub).
- Final checks in this pass:
  - Backend pytest: **78 passed**.
  - Frontend: typecheck passed; lint **0 errors, 0 warnings**; Vitest **16 passed**; build passed (JS 1,030.42 kB, CSS 39.83 kB).
  - Live HTTP E2E: full **46/46**; persistence **6/6**.
  - Playwright: **18/18 passed** (2.8 min).
  - `start.ps1 -NoBrowser` startup smoke: health 200, built UI 200, `/docs` 200, dev server 200, dev proxy health 200.
- Cleanup: stopped all servers (ports 8000, 5173, 8010, 8030 free), removed temporary directories and Playwright `test-results`.
- Docs updated: `README.md` (screenshots, verification results, real-data sample, limitations), `FINAL_REPORT.md` (Section H), `TASKS.md`, `DEVELOPMENT_LOG.md`, `docs/TESTING.md`, `docs/SECURITY.md`, `docs/DATASET_GUIDE.md`; new `RELEASE_CHECKLIST.md`.
- No git commit or push was made.

## Update (2026-12-26, Phases 1–6)

- Phase 1: react-router 6.30.6 → 7.18.8; typecheck 0, lint 0, Vitest 16, build passed; npm audit --omit=dev 0.
- Phase 2: pip-audit installed; pytest 8.4.2 → 9.2.0, setuptools 65.5.0 → 84.2.1; pillow 13.0.0 CVE-2026-137940 documented (no fix); requirements-dev.txt updated.
- Phase 3: full CIC-IDS2017 Friday benchmark (703,245 rows); metrics + 5 charts in docs/benchmark/; LR/RF/IF; 2 models registered inactive (MDL-F9FBBC2514, MDL-A6B2B8799E); synthetic demo MDL-4CB7F4B179 stays active; live-capture compatibility confirmed on 112 flows.
- Phase 4: 78 pytest, 16 Vitest, 18 Playwright, live E2E 46/46 + 6/6, start.ps1 smoke, Docker build/up/health/down, security review, gitignore/tracked-files check.
- Phase 5: docs updated (README, FINAL_REPORT, TASKS, DEVELOPMENT_LOG, RELEASE_CHECKLIST, docs/*).
- Phase 6: release prep; no commit/push.
