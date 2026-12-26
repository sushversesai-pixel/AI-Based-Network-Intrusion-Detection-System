# NIDS Sentinel — Final Report

Date: 2026-12-26
Author of delivery work: Freebuff (taking over from OpenCode work in the same workspace)
Repository: `AI-Based Network Intrusion Detection System` (branch `main`, HEAD at takeover `c43a0ac`)
Workspace: `C:\Users\bsais\OneDrive\Documents\A- Based Network Intrusion Detection System`

---

## A. Delivery summary

NIDS Sentinel is delivered as a working local full-stack prototype: FastAPI backend, React/TypeScript frontend, SQLite database, real ML detection pipeline, persistent alerts and incidents, 8 report types in PDF and CSV, 4 operational modes (synthetic simulation, CSV dataset analysis, offline PCAP analysis, authorized passive live capture), tests, scripts, CI and documentation.

Verified on this machine on 2026-12-26:

| Check | Result |
|---|---|
| Backend `pytest` | **78 passed** (54.65 s) |
| Frontend `npm run typecheck` (`tsc --noEmit`) | **passed**, 0 errors |
| Frontend `npm run lint` | **passed**, 0 errors, 0 warnings (13 warnings fixed in the portfolio pass, see Section H) |
| Frontend `npm test` (Vitest) | **16 passed** (2 files) |
| Frontend `npm run build` | **passed**, `dist` generated |
| Live E2E `verify_live_e2e.py --phase full` (real HTTP API, isolated temp data dirs, port 8010) | **46/46 checks passed** |
| Live E2E `verify_live_e2e.py --phase persistence` (after backend restart, same data dir) | **6/6 checks passed** |
| `setup.ps1` (venv check, `.env` with random secret, frontend build, demo dataset, demo model) | **passed** |
| `start.ps1 -NoBrowser` startup smoke | **passed**: backend health 200 on 127.0.0.1:8000, built UI 200 on `/`, dev server 200 on 127.0.0.1:5173, dev proxy `/api/v1/health` 200, `/docs` 200 |
| Playwright browser E2E (`npm run test:e2e`, 18 tests, isolated backend on port 8030) | **18/18 passed** (2.8 min) |
| Live capture preflight in E2E | `available=false`, `npcap_installed=false` → **BLOCKED** |
| Docker image build/run | **NOT RUN** — Docker daemon not running; `docker compose config` validates |
| Live packet capture runtime | **BLOCKED** — Npcap is not installed on this machine (`preflight.available=false`, `npcap_installed=false`). Mocked tests pass. |

A demo model is trained and active in the project database (`Random Forest v1`, dataset `DS-19ABB34631` of 4,000 synthetic rows, seed 42). The first-run admin account is intentionally **not** created by setup; the first browser visit creates it.

No git commit or push was made. All work is in the uncommitted working tree.

---

## B. What was delivered

### Existing work preserved and completed

The OpenCode backend (routes, services, detection engine, ML pipeline, flow aggregator, PCAP parser, live capture manager, report builder, 78 tests), the frontend pages/components, the SQLite schema and the original `nids_main.py` were kept. No rewrites were done. The old Streamlit app is also copied to `legacy/streamlit_app.py` with `legacy/README.md`.

### Features verified end to end

- **Authentication and roles:** first-run admin setup, login, JWT, bcrypt, admin and analyst roles; admin-only settings, training, dataset deletion, user management, rules and system error logs. Analyst RBAC enforced (403 on admin-only routes).
- **Mode A — Synthetic simulation:** 11 scenarios, bounded runs and continuous synthetic monitoring, persisted flows/predictions/alerts, synthetic ground-truth metrics labelled as synthetic only. No packets are sent.
- **Mode B — CSV datasets:** synthetic dataset creation, upload validation (extension, size, rows, duplicate headers, binary/empty files), column/label mapping, preview, class distribution, missing values, duplicates, dataset analysis with data source `dataset_analysis`, safe deletion.
- **Training and model registry:** Random Forest (primary), Logistic Regression baseline, Isolation Forest anomaly detector; duplicate removal before split, stratified 60/20/20 split, train-fitted preprocessing, validation threshold sweep, single test evaluation; checksum-verified local model artifacts, feature-schema compatibility checks, activation and rollback; metrics, confusion matrices, ROC/PR curves, feature importance, latency.
- **Mode C — Offline PCAP/PCAPNG:** magic-byte and extension validation, packet/flow caps, streaming parse from a temporary file that is deleted, bidirectional flow aggregation, 23-feature extraction, detection, alerts with source `pcap_analysis`; invalid PCAP returns 400.
- **Mode D — Passive live capture (implemented, runtime BLOCKED here):** Scapy/Npcap based, disabled by default, admin enable in Settings, explicit authorization required, passive only, bounded duration/packets/flows/idle timeout, no payload storage, cleanup on stop and server shutdown, audit logs, capture summary. Covered by mocked tests only (see Section E).
- **Hybrid detection and explanation:** 8 configurable rules with rolling windows, correlation of supervised/anomaly/rule signals, heuristic risk score 0–100 with breakdown and severity bands, local explanations (occlusion fallback for trees, exact linear contributions for Logistic Regression), deterministic evidence text, MITRE ATT&CK context and investigation steps.
- **Alerts and incidents:** deduplicated alerts with data source, evidence, status workflow, notes; incidents with linked alerts, affected assets, lifecycle, notes, timeline, recommendations, resolution summary; restart persistence verified.
- **Dashboard, topology, monitoring:** totals, timeseries, top talkers, topology built only from persisted flows, SSE events with polling fallback.
- **Reports:** 8 types in PDF and CSV — executive, traffic, threat, incidents, model, simulation, capture, audit — generated from stored data with CSV injection protection. The `traffic`, `simulation` and `capture` types were added during this delivery.
- **System:** health checks, audit log, system logs, settings, rules, error log, disk usage, retention controls.

### Engineering files added or completed

- Scripts: `setup.ps1`, `start.ps1`, `backend/scripts/bootstrap_demo.py`, `backend/scripts/verify_live_e2e.py`.
- Config: `.env.example`, expanded `.gitignore`, `.github/workflows/ci.yml`, optional `Dockerfile` and `docker-compose.yml`, MIT `LICENSE`, `legacy/`.
- Frontend tests: `frontend/src/lib/format.test.ts`, `frontend/src/lib/api.test.ts`.
- Docs: `README.md` (rewritten), `RECOVERY_REPORT.md`, `TASKS.md`, `AGENTS.md`, `DEVELOPMENT_LOG.md`, `FINAL_REPORT.md`, and `docs/ARCHITECTURE.md`, `docs/USER_GUIDE.md`, `docs/API.md`, `docs/ML_PIPELINE.md`, `docs/DATASET_GUIDE.md`, `docs/SECURITY.md`, `docs/THREAT_MODEL.md`, `docs/TESTING.md`, `docs/LIVE_CAPTURE_GUIDE.md`, `docs/DEMO_SCRIPT.md`, `docs/INTERVIEW_GUIDE.md`.

---

## C. Defects found and repaired

1. **Frontend broken build:** 30 TypeScript errors and 21 ESLint errors across 8 pages (unused imports, invalid `Csv` icon, wrong `HYPERPARAM_HINTS` type, `timeAgo` accepted only ISO strings). All fixed; typecheck and lint now pass.
2. **No frontend tests:** added 16 Vitest tests for format and API helpers.
3. **No demo data or model:** added idempotent `bootstrap_demo.py`; `setup.ps1` trains and activates a demo model only when none is active.
4. **Missing alert data source:** added `Alert.source`, idempotent migration `0002_alert_source`, engine persistence, API field and UI display; test assertions updated.
5. **Inaccurate Models page security claim:** "restricted unpickler" wording replaced with an accurate description (checksum-verified local artifacts).
6. **Inconsistent API 404 when built UI exists:** SPA fallback now returns `{"detail":"Not Found"}` for unknown `/api/v1/...` paths.
7. **Missing report types:** added `traffic`, `simulation`, `capture` (PDF + CSV) to reach all 8 required types.
8. **Missing scaffolding:** setup/start scripts, `.env.example`, CI, Docker files, LICENSE, legacy copy, `data/.gitkeep`, `models/.gitkeep`, `reports/.gitkeep`.

---

## D. Actual verification results

### Demo model measured metrics (synthetic data only)

Dataset: 4,000 synthetic rows, seed 42, 23 features, 7 classes (Benign, Botnet, Brute Force, DDoS, DoS, Port Scan, Web Attack). Split: 2,400 train / 800 validation / 800 test. Model: Random Forest v1 (`MDL-4CB7F4B179`), training time 2.447 s, inference latency 0.1778 ms per flow.

| Metric | Value |
|---|---|
| Accuracy | 0.9788 |
| Balanced accuracy | 0.9782 |
| Macro F1 | 0.9751 |
| Weighted F1 | 0.9788 |
| Binary precision | 0.9903 |
| Binary recall | 1.0 |
| Binary F1 | 0.9951 |
| False positive rate | 0.0174 |
| False negative rate | 0 |
| ROC-AUC | 0.9996 |
| PR-AUC | 0.9997 |
| OvR macro AUC | 0.9987 |
| Confusion (test) | TP 512, FP 5, FN 0, TN 283 |

These numbers come from the held-out synthetic test split. They do **not** show real-world performance. The old README claim of about 97% accuracy on real data was fabricated and was removed.

### Live E2E coverage (46 + 6 checks)

- Full phase (46 checks): public health and first-run flag; 23-feature meta schema; 401 without token; admin setup/login; analyst creation/login; three admin-only 403 checks (settings, training, dataset delete); synthetic dataset creation/validation; training acceptance, completion, metrics, latency and activation; bounded simulation (all records processed, benign and malicious detections); synthetic alert source; flows query; dashboard totals; alert status and note; incident create/link/status/note/timeline; PDF + CSV reports for executive and threat plus PDFs for traffic, simulation and capture; PCAP analysis and its alert source; invalid PCAP 400; capture status/preflight (reported unavailable due to missing Npcap); system health DB check; audit log.
- Persistence phase (6 checks): after stopping and restarting the backend on the same data directory, the admin account, incident, incident status, incident notes, active model and alerts were still present.

### What was not verified

- **Live packet capture runtime** (see Section E).
- **Full public datasets** (CIC-IDS2017, UNSW-NB15): only small samples were evaluated (Section H).
- **Docker build and run:** Docker daemon was not running; `docker compose config` validates.
- **GitHub Actions CI execution:** the workflow YAML parses locally; it has not run on GitHub because nothing was pushed.
- **Automated backend dependency audit**: `pip-audit` is not installed.

(Browser UI interaction and visual review were added in the portfolio pass — see Section H.)

---

## E. Known limitations and blockers

1. **BLOCKED — live capture verification.** Npcap is not installed on this machine. To close it: install Npcap from <https://npcap.com/> with WinPcap API-compatible mode, restart the backend (usually from an Administrator terminal), enable live capture in Settings as admin, select an active interface, confirm authorization, and run a short session. Then confirm packets → flows → features → inference → alerts → stop/cleanup and the capture report. Steps: `docs/LIVE_CAPTURE_GUIDE.md`.
2. **Synthetic-trained demo model.** Metrics are valid only for synthetic data. Real-dataset training is supported but not yet evaluated.
3. **Explainability fallback.** SHAP is not installed; tree models use a documented occlusion fallback and Logistic Regression uses exact linear contributions. Method and limits are shown in the UI and docs.
4. **UNSW-NB15 adapter is partial.** Unavailable features stay missing and are median-imputed inside the training pipeline; this is recorded in model metadata.
5. **Heuristic risk and anomaly scores.** They are not calibrated probabilities.
6. **Flow metadata only.** The system cannot prove payload exploits, password failures, encrypted content or novel zero-days from flow features alone.
7. **Small deployment scale.** SQLite, in-memory rate limiting and in-memory SSE event bus suit a single local user; not designed for multi-node production use.
8. **Original Streamlit demo** (`nids_main.py` and `legacy/streamlit_app.py`) still trains on random numbers and is kept only for history.
9. **Uncommitted work.** No git commit or push was made.

---

## F. Security, privacy, ethics

- **No offensive capability:** the system is detection and analyst-assisted response only. It does not block IPs, change firewall rules, isolate hosts, send packets or generate malicious traffic. Synthetic simulation creates flow records only.
- **Live capture controls:** disabled by default; admin enable; explicit authorization flag required; passive and read-only; bounded; no payload storage; admin interface selection; cleanup; audit logs.
- **Application security:** bcrypt hashes, JWT with generated `.env` secret, RBAC, rate limiting, strict Pydantic validation, upload extension/content/magic-byte and size checks, duplicate-header rejection, path traversal guards, security headers, audit logging, restricted CORS, checksum-verified local model artifacts, no model upload, no fabricated UI metrics.
- **Secrets and local data:** `.env`, databases, logs, models, reports and datasets are gitignored. No secrets were written to tracked files or logs shown to the user.
- **Honest reporting:** blocked items and unverified areas are stated in this report, `TASKS.md`, `RECOVERY_REPORT.md` and the docs.

---

## G. How to run and next steps

### Run

```powershell
# 1. Setup (creates .env, dependencies, frontend build, demo dataset and model)
powershell -NoProfile -ExecutionPolicy Bypass -File setup.ps1

# 2. Start backend (127.0.0.1:8000) and frontend dev server (127.0.0.1:5173)
powershell -NoProfile -ExecutionPolicy Bypass -File start.ps1

# Or start without opening the browser
powershell -NoProfile -ExecutionPolicy Bypass -File start.ps1 -NoBrowser
```

Open <http://127.0.0.1:5173> and create the first admin account (or use the built UI at <http://127.0.0.1:8000>). API docs: <http://127.0.0.1:8000/docs>.

### Test

```powershell
cd backend; ..\.venv\Scripts\python.exe -m pytest
cd frontend; npm run typecheck; npm run lint; npm test; npm run build
```

Live E2E: see `docs/TESTING.md` (`backend/scripts/verify_live_e2e.py`, phases `full` and `persistence`).

### Recommended next steps

1. Install Npcap and verify one short authorized live-capture session; update `TASKS.md` and this report.
2. Review the UI in a browser (all pages, light and dark themes) and fix any visual issues; add Playwright tests if wanted.
3. Evaluate on real CIC-IDS2017 data with recorded checksums and document the measured metrics.
4. Commit and push the work after review (needs explicit approval).
5. Optional: SHAP explanations, PostgreSQL and a worker queue for larger deployments.

---

## Requirement checklist

- [x] Recovery audit and `RECOVERY_REPORT.md`
- [x] Preserve useful existing work; no destructive git actions
- [x] Frontend typecheck, lint, tests, build pass
- [x] Backend tests pass (78)
- [x] Real end-to-end workflow verified through the live HTTP API (46 + 6 checks)
- [x] Restart persistence verified
- [x] 4 modes implemented; live capture runtime BLOCKED honestly (Npcap missing)
- [x] Alert data source field added and displayed
- [x] All 8 report types in PDF and CSV
- [x] Setup/start scripts, `.env.example`, CI, Docker (optional), LICENSE, legacy copy
- [x] README rewritten; all `docs/` files written
- [x] No fake metrics, no fabricated events, no offensive tools, no secrets in tracked files
- [x] Limitations and blockers stated honestly
- [ ] Live capture runtime verification — BLOCKED (Npcap not installed)
- [x] Browser visual review / Playwright — 18/18 tests passed, 16 screenshots captured (Section H)
- [ ] Commit/push — not done (requires approval)

---

## H. Portfolio verification pass (second session, 2026-12-26)

After the delivery above, a second pass verified the running product in a browser, added automated browser tests, and checked security and environment items. No functionality was rebuilt.

### H.1 Changes made in this pass

1. **ESLint warnings fixed (13 → 0).** Five React hook dependency warnings were fixed properly in `AlertDetailPage.tsx`, `DatasetsPage.tsx`, `LogsPage.tsx` and `ModelsPage.tsx`. Eight `react-refresh/only-export-components` warnings were suppressed with file-level `eslint-disable` comments in `AuthContext.tsx`, `EventsContext.tsx`, `ThemeContext.tsx`, `ToastContext.tsx` and `components/ui.tsx` (context/hook modules intentionally export hooks next to providers).
2. **Defect fixed — alert `last_seen_at` earlier than `created_at`.** When synthetic flows carried timestamps in the past, the UI showed LAST SEEN before FIRST SEEN. `backend/app/detection/engine.py` now stores `max(existing.last_seen_at, flow.timestamp, now)` on insert and update. Verified: new alerts from a bounded simulation report `last_seen_at >= created_at` through the API, and the Playwright test asserts it.
3. **Playwright browser E2E added** (`frontend/playwright.config.ts`, `frontend/e2e/sentinel.spec.ts`, `helpers.ts`, `global-teardown.ts`, `fixtures/synthetic-cic-format.csv` + generator). 18 serial tests run against the real backend on port 8030 with temporary data/models/reports directories and the production `frontend/dist` build: first-run setup; logout/invalid-login/login; all 11 navigation destinations with console-error and overflow checks; CSV upload of a CIC-IDS2017-format fixture (600 rows, 23 features); training and activation; bounded simulation (120 records, all persisted); dashboard totals and charts; traffic filter + flow inspector drawer + `/flows/:id` page; alert detail, triage status change and note; incident creation from alert; incident status changes and note; model metrics/compatibility; PDF + CSV report generation and download; settings change, persistence and restore; honest live-capture panel; analyst read-only UI and 403 on admin APIs; backend-disconnected screen; mobile layout (390×844) with drawer navigation.
4. **Screenshots.** `frontend/scripts/capture-screenshots.mjs` (`npm run screenshots`) captured 16 PNGs into `docs/screenshots/` from the demo instance (desktop 1440×900, mobile 390×844) with no browser console errors. The three earlier low-resolution placeholders were removed. The demo database (gitignored) was populated with one synthetic bounded run (600 records, seed 42) and one incident; a second small run (80 records, seed 11) was added to confirm the fixed alert timestamps. Demo credentials were created for local inspection only and are not in tracked files.
5. **`.gitignore`** now ignores Playwright artifacts and exempts only the small synthetic fixture CSV from the `*.csv` rule.
6. **Package scripts:** `test:e2e` and `screenshots`; dev dependency `@playwright/test` 1.66.1.

### H.2 Verification results (all executed)

| Check | Result |
|---|---|
| Backend `pytest -q` | **78 passed** |
| `npm run typecheck` | passed |
| `npm run lint` | passed, **0 errors, 0 warnings** |
| `npm test` (Vitest) | **16 passed** |
| `npm run build` | passed (JS 1,030.42 kB, CSS 39.83 kB) |
| `verify_live_e2e.py --phase full` (fresh temp dirs, port 8010) | **46/46 passed** |
| `verify_live_e2e.py --phase persistence` (after restart, same dirs) | **6/6 passed** |
| `npm run test:e2e` (Playwright, Chromium, port 8030, temp dirs) | **18/18 passed** (2.8 min) |
| `start.ps1 -NoBrowser` startup smoke | passed: health 200, built UI 200, `/docs` 200, dev server 200 on 5173, Vite proxy `/api/v1/health` 200 |
| `npm run screenshots` | 16 PNGs saved, no browser errors |
| `docker compose config` | valid |
| CI YAML parse (PyYAML) | valid; jobs `backend`, `frontend` |
| Live capture preflight in E2E | `available=False`, `npcap_installed=False` — **BLOCKED** |

All servers and temporary directories were stopped/removed at the end; ports 8000, 5173, 8010 and 8030 are free.

### H.3 Real-dataset sample evaluation

Small public samples were fetched through the HuggingFace datasets-server rows API (588 KB and 242 KB, kept in the system temp folder and deleted afterwards) and uploaded to an isolated backend (temp dirs, port 8010). Nothing was added to the project database.

**CIC-IDS2017 sample (1,400 rows: 1,043 Benign / 357 attack; classes Botnet 1, Botnet - Attempted 2, Brute Force 7, DDoS 120, DoS 108, Infiltration 47, Port Scan 72)**

- Upload: passed, 0 warnings.
- Hybrid dataset analysis (using the synthetic-trained demo model that was active at that moment): accuracy vs labels 0.6043, precision 0.0242, recall 0.014, F1 0.0177 (TP 5, FN 352, FP 202, TN 841). The synthetic-trained model did not transfer to real flows.
- Random Forest trained on the sample: completed in 2.82 s on 808 train / 270 validation / 270 test rows (after duplicate removal). Accuracy 0.9926, balanced accuracy 0.80, macro F1 0.8056, weighted F1 0.9906, binary F1 0.9917, ROC-AUC 1.0 (binary), binary confusion TN 209, FP 0, FN 1, TP 60. Per-class: DDoS 1.0, DoS 1.0, Port Scan and Benign near 1.0, Infiltration F1 0.8889, Brute Force F1 0.0 (one test row, missed). Macro metrics are low because of the tiny classes.

**UNSW-NB15 sample (1,000 rows: 876 Benign, 124 attack across Exploits, Generic, DoS, Fuzzers, Reconnaissance, Backdoor, Analysis, Shellcode)**

- Upload: passed; 23-feature mapping is partial as documented.
- Hybrid dataset analysis: accuracy 0.764, precision 0.3343, recall 0.9113, F1 0.4892 (TP 113, FN 11, FP 225, TN 651).
- Training: **failed** with "Stratified split failed (each class needs enough rows)… The least populated class in y has only 1 member…". Cause: exact-duplicate removal before splitting leaves one class with a single unique row in this small sample. A binary label-map attempt (Benign 876 / Malicious 124) failed for the same reason. Not a code regression; the sample is too small and highly duplicated. A larger file is needed for UNSW-NB15 training.

These numbers describe two tiny samples and are not a benchmark or a real-world performance claim.

### H.4 Security review findings

- No hardcoded production secrets in tracked source (grep for secret/password/token assignments found only the test fixtures in `backend/tests/conftest.py` and E2E constants). `.env` is gitignored; `setup.ps1` generates the JWT secret; an ephemeral secret is used with a warning when none is configured.
- SSE stream authenticates with a `token` query parameter (documented EventSource trade-off; tokens are not logged).
- `npm audit --omit=dev`: **0 vulnerabilities** after upgrading `react-router` / `react-router-dom` to 7.18.8. Full `npm audit`: 6 dev-only advisories (vitest/vite/tinypool/esbuild, 3 moderate + 3 critical) requiring a vitest 5 major upgrade; dev-only, no production exposure.
- `pip-audit` (installed into `.venv`): only `pillow 13.0.0` (CVE-2026-137940, no fix). `pytest` upgraded 8.4.2 → 9.2.0, `setuptools` 65.5.0 → 84.2.1. Pillow is used only by ReportLab PDFs with no untrusted image input.
- Existing controls re-checked in code: CORS restricted to local origins, security headers, `Cache-Control: no-store` on API responses, RBAC dependencies, rate limiting enabled by default, upload limits, path traversal guard in SPA fallback, checksum-verified model loading.

### H.5 Update (2026-12-26, Phases 1–6)

1. **Live capture runtime** — Npcap is installed; recorded user evidence exists (capture `CAP-15E4A1DEFE`, Wi-Fi, 1,500 packets, 112 flows, 5.706 s). Automated preflight passes.
2. **Docker** — build + up + health on 127.0.0.1:8000 + down verified (port restored to 8000).
3. **React Router upgrade** — completed (6.30.6 → 7.18.8); typecheck/lint/Vitest/build/Playwright pass.
4. **GitHub Actions** — not executed (nothing pushed).
5. **Commit/push** — not done; suggested message and commands are in `RELEASE_CHECKLIST.md`.
6. **Full CIC-IDS2017 benchmark** — completed (703,245 rows; metrics + 5 charts in `docs/benchmark/`; two models registered inactive).

---

## Public deployment verification (2026-12-26)

Public application URL: https://nids-sentinel-6l3x.onrender.com/

- Health endpoint `/api/v1/health`: status `ok`, version `1.0.0`, `setup_required=false`, model `active`.
- Meta endpoint reports `deployment_mode: public_demo`, `public_demo: true`.
- Frontend built UI served from the same origin: HTTP 200.
- Visitor login `demo` / `DemoVisitor!2026`: success, role `analyst`, `is_admin=false`.
- Synthetic simulation run `SIM-C6FD5EAB4F` (guided_demo, 100 records): completed, 58 benign / 2 suspicious / 40 malicious, 20 alerts, accuracy 0.98, precision 0.9524, recall 1.0 — real ML predictions.
- Live capture preflight: HTTP 403 in public demo mode.
- PCAP analyze: HTTP 403 in public demo mode.
- Anonymous administrator setup (`/api/v1/auth/setup`): HTTP 403; `setup_required=false`.
- Visitor PATCH `/api/v1/settings`: HTTP 403 ("Administrator role required").
- Visitor GET `/api/v1/users`: HTTP 403.
- Anonymous `/api/v1/auth/me`: HTTP 401.
- No private data or credentials exposed; `.env` is gitignored and only env-based secrets are used.

Hosted on Render free Docker web service: 0.1 CPU / 512 MB, cold starts after idle, ephemeral storage. No paid resources enabled.
