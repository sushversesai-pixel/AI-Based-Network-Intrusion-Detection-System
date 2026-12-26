# Testing Guide

## Automated test suites

### Backend (pytest) — 78 tests

```powershell
cd backend
..\.venv\Scripts\python.exe -m pytest
```

Tests use an isolated temporary data/models/reports directory and test JWT secret configured in `tests/conftest.py` before app import. They never touch the project database.

| Test file | Coverage |
|---|---|
| `tests/test_unit_core.py` | Feature schema/sanitisation, flow aggregation, label normalisation, rules, risk scoring, verdict correlation, security helpers |
| `tests/test_api_core.py` | Health/meta, auth setup/login, password policy, RBAC, error shapes, security headers, unknown-route 404, settings/rules, users, health/logs |
| `tests/test_datasets_models_analysis.py` | Synthetic dataset creation, CSV upload validation (duplicate headers, binary, empty, size/rows), mapping, preview, dataset analysis, training pipeline, model registry/activation/rollback, evaluation metrics |
| `tests/test_alerts_incidents.py` | Alert listing/filtering/sorting/search, summary, detail evidence/knowledge/flows, dedup, status workflow, notes, incident lifecycle, linking, timeline, persistence |
| `tests/test_simulation_capture_pcap.py` | Scenario validation, bounded simulation + ground-truth metrics, continuous monitoring start/stop, PCAP parsing/caps, PCAP analysis + alerts, capture preflight/authorization/start/stop/cleanup with mocked sniffers and real Scapy packet objects |
| `tests/test_reports_dashboard.py` | Dashboard overview/timeseries, topology filtering, report generation for all 8 types (PDF + CSV), downloads, CSV injection protection, deletion, audit trail |
| `tests/test_e2e_smoke.py` | First-run status, public health/meta, 401 on protected routes, dataset → training → activation with real metrics, model active summary |

Edge cases covered include empty/missing columns, invalid labels, NaN/infinity handling, zero-duration flows, invalid uploads, incompatible models, unauthorized/role-restricted requests, capture without authorization, missing capture driver (mocked), repeated start/stop, and restart recovery of interrupted runs.

### Frontend (Vitest) — 16 tests

```powershell
cd frontend
npm run typecheck
npm run lint
npm test
npm run build
```

- `src/lib/format.test.ts` — number/byte/ratio formatting, missing/non-finite values, ISO and epoch time formatting, labels/tones, risk colour bands, cell formatting, shape coercion, query building.
- `src/lib/api.test.ts` — `ApiError` and error message extraction.

### Browser end-to-end tests (Playwright) — 18 tests

```powershell
cd frontend
npm run build          # the Playwright web server serves frontend/dist
npm run test:e2e       # or: npx playwright test
```

- `playwright.config.ts` starts a real backend with `uvicorn` on `127.0.0.1:8030` against a fresh temporary directory (`nids-e2e-*` in the OS temp folder, never the project database), with its own JWT secret and rate limiting disabled. `reuseExistingServer` is false, so stop anything using port 8030 first. `global-teardown.ts` removes the temporary directory.
- The browser is Chromium. Set `NIDS_CHROMIUM_PATH` to reuse an existing Chromium/Chrome executable; otherwise install Playwright's browser once with `npx playwright install chromium`. On the delivery machine Playwright 1.66.1 expected Chromium build 1260, so the cached build 1223 was used through `NIDS_CHROMIUM_PATH`.
- `e2e/sentinel.spec.ts` runs 18 tests serially because they walk one persistent workflow:

| Test | What it proves |
|---|---|
| First-run setup | Creates the admin through the real form and lands on the empty overview |
| Logout / invalid login / login | Wrong password is rejected with a message; correct login works |
| Navigation sweep | All 11 pages render, no console errors or failed requests, no horizontal overflow; empty states before traffic exists |
| CSV dataset upload | Uploads `e2e/fixtures/synthetic-cic-format.csv` (600 synthetic rows, CICFlowMeter column names) as CIC-IDS2017; API confirms 600 rows, 23 features |
| Training and activation | Starts Random Forest training in the UI, waits for completion, activates, checks the active summary (`feature_schema` 1.0, compatible) |
| Bounded simulation | Runs 120 records from the UI; all 120 flows persisted; ground-truth panel shown |
| Dashboard | Measured totals (120 flows), charts rendered, empty state gone |
| Traffic + flow inspector | Server-side verdict filter (all rows malicious, count between 0 and 120), inspector drawer with evidence/features/risk breakdown, standalone `/flows/:id` page |
| Alert triage | Critical alert detail with evidence and data source; status change to acknowledged with note; API status and note persisted; `last_seen_at >= created_at` |
| Incident from alert | Dialog prefilled with a title; incident created with the alert linked |
| Incident workflow | Move to Investigating, then Contained; note added; timeline has at least 2 events |
| Model Intelligence | Active/Compatible chips, ROC curve tab, measured metrics from the API |
| Reports | Generates PDF and CSV reports and downloads both files (non-empty) |
| Settings | Changes the alert minimum risk, saves, survives reload, restores; live capture tab text |
| Live capture honesty | With Npcap missing, the panel says capture is unavailable; with Npcap present it expects the interface selector |
| Analyst RBAC | Analyst sees read-only settings, save button disabled; PATCH /settings and POST /training return 403 |
| Disconnected backend | Aborted API routes show "Backend unreachable" + Retry; after restoring routes the login screen appears |
| Mobile (390×844) | No horizontal overflow on overview and 6 more pages; drawer navigation works |

The fixture generator is `e2e/fixtures/build_fixture.py` (seed 42). The fixture CSV is synthetic data written with CICFlowMeter column names; it is the only CSV exempted from the `*.csv` gitignore rule.

### Screenshots

```powershell
cd frontend
$env:NIDS_DEMO_PASSWORD = "<password of the demo account>"
# optional: $env:NIDS_SCREENSHOT_BASE = "http://127.0.0.1:8000"; $env:NIDS_DEMO_USER = "admin"; $env:NIDS_CHROMIUM_PATH = "..."
npm run screenshots
```

`scripts/capture-screenshots.mjs` signs in to a running instance (read-only pages; the only write is the sign-in) and saves 16 PNGs to `docs/screenshots/`: login, overview, traffic, flow inspector, alerts, alert detail, incidents, incident detail, topology, simulation, models, datasets, reports, logs, settings, mobile overview. It exits non-zero if the browser logs any error.

### Static checks and build

- `npm run typecheck` — `tsc --noEmit` (strict TypeScript).
- `npm run lint` — ESLint (0 errors and 0 warnings at the 2026-12-26 pass).
- `npm run build` — `tsc --noEmit && vite build` producing `frontend/dist`.

## Live end-to-end verification

`backend/scripts/verify_live_e2e.py` drives the real HTTP API against an isolated temporary backend instance (recommended port 8010 with temporary `NIDS_DATA_DIR`, `NIDS_MODELS_DIR`, `NIDS_REPORTS_DIR`, `NIDS_JWT_SECRET`, `NIDS_RATE_LIMIT_ENABLED=false`).

Full phase checks (46): public health, first-run flag, meta schema, 401 unauthenticated, admin setup/login, analyst creation/login, admin-only rejections (403 for settings, training, dataset delete), synthetic dataset creation/validation, training acceptance/completion/metrics/latency/activation, bounded simulation (all records processed, benign and suspicious/malicious detections), alerts generated with `synthetic_simulation` source, flows query, dashboard totals, alert status/note, incident create/link/status/note/timeline, PDF + CSV reports (executive, threat) and PDFs for traffic/simulation/capture, PCAP analysis + `pcap_analysis` alert source, invalid PCAP 400, capture status/preflight, system health, audit log.

Persistence phase (6): after stopping and restarting the backend with the same data directory, verify the admin account, incident, status, notes, active model and alerts persist.

### Example (Git Bash)

```bash
TMP=$(mktemp -d)
export NIDS_DATA_DIR="$(cygpath -m "$TMP")/data"
export NIDS_MODELS_DIR="$(cygpath -m "$TMP")/models"
export NIDS_REPORTS_DIR="$(cygpath -m "$TMP")/reports"
export NIDS_JWT_SECRET="e2e-secret-0123456789abcdef0123456789abcdef"
export NIDS_RATE_LIMIT_ENABLED="false"
export NIDS_E2E_BASE="http://127.0.0.1:8010/api/v1"

(cd backend && ../.venv/Scripts/python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8010 > "$TMP/s1.log" 2>&1) &
.venv/Scripts/python.exe backend/scripts/verify_live_e2e.py --phase full
# stop the server on port 8010, restart it with the same env, then:
.venv/Scripts/python.exe backend/scripts/verify_live_e2e.py --phase persistence
```

The script exits non-zero if any check fails.

## Startup verification

1. Run `setup.ps1` (creates demo dataset/model, builds frontend).
2. Run `start.ps1 -NoBrowser`; confirm:
   - `http://127.0.0.1:8000/api/v1/health` → `{"status":"ok",...,"model":"active"}`.
   - `http://127.0.0.1:8000/` → 200 HTML (built UI).
   - `http://127.0.0.1:5173/` → 200 HTML (dev server) and `/api/v1/health` via the Vite proxy → 200.
   - `http://127.0.0.1:8000/docs` → 200.

## Continuous integration

`.github/workflows/ci.yml` runs on push and pull request:

- Backend job: Python 3.11, `pip install -r requirements-dev.txt`, `python -m pytest`.
- Frontend job: Node 20, `npm ci`, typecheck, lint, test, build.

## What was and was not verified on the delivery machine

Verified (final portfolio pass, 2026-12-26, updated after Phases 1–6): backend pytest **78 passed** (pytest 9.2.0); frontend typecheck passed (0 errors); ESLint **0 errors, 0 warnings**; Vitest **16 passed**; production build passed (JS 1,047.04 kB, CSS 39.83 kB); live E2E full phase **46/46** and persistence **6/6**; Playwright **18/18 passed**; 16 screenshots captured with no browser errors; `start.ps1 -NoBrowser -BackendOnly` startup smoke passed (backend healthy on 8000, health 200); `docker compose config` valid; `docker compose build` + `up -d` + health 200 on 127.0.0.1:8001 + `down` passed; CI YAML parses locally.

Additional Phase 3 verification: full CIC-IDS2017 Friday benchmark (703,245 rows) trained Logistic Regression + Random Forest + Isolation Forest; metrics and 5 charts in `docs/benchmark/`; models registered inactive; live-capture compatibility confirmed on 112 stored flows.

Not verified / blocked:
- **Live packet capture runtime** — Npcap IS installed on this machine and preflight reports `available=true`; recorded user evidence exists (capture `CAP-15E4A1DEFE`, 1,500 packets, 112 flows). Automated preflight passes; deeper capture optional.
- **GitHub Actions CI** — YAML validated locally; not executed on GitHub (nothing was pushed).
- **Backend dependency audit** — `pip-audit` reports only `pillow 13.0.0` (CVE-2026-137940, no fix); pytest upgraded to 9.2.0, setuptools to 84.2.1.
- **Frontend dependency audit (full)** — 6 dev-only advisories (vitest/vite/tinypool/esbuild); `npm audit --omit=dev` is 0 after the React Router upgrade to 7.18.8.
- Playwright runs Chromium only; no WebKit/Firefox projects and no accessibility audit.

See `FINAL_REPORT.md` and `RELEASE_CHECKLIST.md` for the recorded results and known issues.
