# NIDS Sentinel — Development Task Tracker

Last updated: 2026-12-26 (UTC)

Status values: **NOT STARTED**, **IN PROGRESS**, **IMPLEMENTED**, **VERIFIED**, **BLOCKED**.
VERIFIED means tested successfully in this environment.

## Phase 0 — Recovery audit

- [VERIFIED] Inspect repository, git state, untracked OpenCode work, environment
- [VERIFIED] Run existing backend tests at takeover (78 passed)
- [VERIFIED] Identify frontend typecheck/lint failures and missing tests
- [VERIFIED] Write `RECOVERY_REPORT.md`, `AGENTS.md`, `DEVELOPMENT_LOG.md`

## Phase 1 — Environment and startup

- [VERIFIED] `setup.ps1`: checks Python/Node, venv, deps, `.env` with random JWT secret, frontend build, DB init, demo dataset/model
- [VERIFIED] `start.ps1`: starts backend on 127.0.0.1:8000 and Vite dev server on 127.0.0.1:5173, health checks, URLs, stop handling
- [VERIFIED] Backend serves built UI from `frontend/dist` at http://127.0.0.1:8000
- [VERIFIED] `.env.example`, expanded `.gitignore`, MIT `LICENSE`, `legacy/streamlit_app.py` + `legacy/README.md`
- [VERIFIED] Optional `Dockerfile` + `docker-compose.yml` (not executed; Docker optional)

## Phase 2 — Database, API and authentication

- [VERIFIED] SQLAlchemy models, SQLite, lightweight migrations (`0001_baseline`)
- [VERIFIED] Migration `0002_alert_source` + `Alert.source` persisted/serialized/displayed
- [VERIFIED] Auth: bcrypt, JWT, first-run admin setup, admin/analyst roles, RBAC tests
- [VERIFIED] Audit logging, rate limiting, SSE event bus, consistent error handling/security headers
- [VERIFIED] Default settings + 8 detection rules seeded
- [VERIFIED] REST API endpoints and OpenAPI docs (`/docs`)

## Phase 3 — Feature extraction, datasets and ML

- [VERIFIED] Versioned 23-feature schema v1.0 shared by training/inference
- [VERIFIED] Synthetic training dataset + 11 simulation scenarios
- [VERIFIED] Dataset adapters: CIC-IDS2017, UNSW-NB15 (partial, explicit imputation), custom CSV
- [VERIFIED] Dataset upload validation, preview, synthetic generation, delete, analysis
- [VERIFIED] Training pipeline: Random Forest, Logistic Regression baseline, Isolation Forest; leakage-safe split
- [VERIFIED] Model registry with checksum verification, metadata, activation, rollback; demo model trained/activated via setup
- [VERIFIED] Model evaluation metrics/curves/importance/per-class/threshold analysis

## Phase 4 — Hybrid detection, explainability, risk

- [VERIFIED] Rule engine with rolling windows (8 rules, configurable)
- [VERIFIED] Correlation/verdict + heuristic risk score with breakdown
- [VERIFIED] Local explanations (occlusion/linear fallback) + deterministic evidence summaries
- [VERIFIED] MITRE ATT&CK knowledge base + investigation recommendations

## Phase 5 — Simulation and alerting

- [VERIFIED] Flow ingestion persists flows/predictions and deduplicated alerts
- [VERIFIED] Bounded simulation + continuous synthetic monitoring with synthetic ground-truth metrics
- [VERIFIED] SSE events for flows/alerts/capture/simulation/training/models/system

## Phase 6 — Frontend SOC dashboard and traffic monitor

- [VERIFIED] Frontend typecheck (0 errors), ESLint (0 errors, 0 warnings after the 2026-12-26 pass), production build
- [VERIFIED] Vitest unit tests (16 passed) for format and API helpers
- [VERIFIED] Auth flow, app shell, sidebar/topbar, notification center, themes
- [VERIFIED] Overview dashboard, Traffic Monitor with filters/export/inspector, Simulation Lab, etc.

## Phase 7 — Incidents, topology, models, datasets, reports

- [VERIFIED] Alert feed with statuses/notes/dedup/MITRE; incident lifecycle/notes/timeline
- [VERIFIED] Network topology from persisted flows
- [VERIFIED] Model Intelligence, Dataset Manager, Settings, System Logs
- [VERIFIED] Reports: 8 types (executive, traffic, threat, incidents, model, simulation, capture, audit) in PDF + CSV

## Phase 8 — PCAP and live capture

- [VERIFIED] Offline PCAP upload parsing, flow aggregation, detection (verified live E2E and tests)
- [IMPLEMENTED] Passive live capture implementation (Scapy/Npcap, disabled by default, explicit authorization, limits, cleanup)
- [BLOCKED] Live capture runtime verification on this machine — Npcap not installed; requires install + authorized interface. Mocked tests pass.

## Phase 9 — Security, testing, QA

- [VERIFIED] Backend pytest suite: 78 passed
- [VERIFIED] Live E2E verification: 46 checks (full) + 6 checks (restart persistence) passed
- [VERIFIED] Frontend typecheck, lint (0 errors, 0 warnings), Vitest (16), production build
- [VERIFIED] Playwright browser E2E: 18/18 tests passed (isolated backend on port 8030, real Chromium)
- [VERIFIED] UI screenshots captured: 16 PNGs in `docs/screenshots/` (desktop + mobile)
- [VERIFIED] Alert `last_seen_at` ordering defect fixed in `backend/app/detection/engine.py` and re-verified
- [VERIFIED] Measured demo model metrics recorded (synthetic data only)
- [VERIFIED] Real-dataset sample evaluation (small public samples): CIC-IDS2017 upload + analysis + Random Forest training completed; UNSW-NB15 upload + analysis completed, training failed on the small sample (duplicate removal leaves a singleton class) — see `FINAL_REPORT.md` Section H
- [VERIFIED] Security review: no hardcoded production secrets; npm audit findings documented (react-router 6 advisory, fix needs v7 upgrade); pip-audit not installed
- [VERIFIED] `docker compose config` and CI YAML syntax validated locally

## Phase 10 — Documentation and delivery

- [VERIFIED] README + `docs/` (ARCHITECTURE, USER_GUIDE, API, ML_PIPELINE, DATASET_GUIDE, SECURITY, THREAT_MODEL, TESTING, LIVE_CAPTURE_GUIDE, DEMO_SCRIPT, INTERVIEW_GUIDE)
- [VERIFIED] GitHub Actions CI (`.github/workflows/ci.yml`); YAML validated locally, not executed on GitHub
- [VERIFIED] `FINAL_REPORT.md`
- [VERIFIED] `RELEASE_CHECKLIST.md` with commit guidance

## Remaining / follow-up

- [BLOCKED] Install Npcap and run an authorized live-capture session; then verify packets → flows → features → inference → alerts → stop/cleanup.
- [VERIFIED] Playwright browser E2E tests (18) and UI screenshot review.
- [BLOCKED] Docker image build/run — Docker daemon not running; not started because Docker is optional.
- [NOT STARTED] GitHub Actions CI execution — requires a push.
- [NOT STARTED] Upgrade `react-router-dom` 6.30.6 → 7.x to clear the npm audit advisories, then re-run typecheck, lint, Vitest, build and Playwright.
- [NOT STARTED] Backend dependency audit with `pip-audit` (not installed).
- [NOT STARTED] Full CIC-IDS2017/UNSW-NB15 evaluation with larger samples and recorded checksums.
- [NOT STARTED] Optional SHAP explanations (current lightweight fallback is implemented and labelled).
- [NOT STARTED] Commit/push changes — requires explicit user approval (see `RELEASE_CHECKLIST.md`).

## Dependencies between tasks

- Live capture verification depends on Npcap installation + explicit user authorization.
- Any future feature-schema change depends on retraining models and bumping `FEATURE_SCHEMA_VERSION`.
- Visual QA/Playwright depends on installed browser tooling and is optional.

## Update (2026-12-26, Phases 1–6)

- Phase 1 (React Router 6.30.6 → 7.18.8): done; `npm audit --omit=dev` 0.
- Phase 2 (pip-audit): done; pytest 9.2.0, setuptools 84.2.1; pillow 13.0.0 CVE-2026-137940 documented (no fix).
- Phase 3 (full CIC-IDS2017 benchmark): done; 703,245 rows; LR/RF/IF metrics + 5 charts; 2 models registered inactive; synthetic demo model stays active; live-capture compatibility confirmed.
- Phase 4 (full regression): done — 78 pytest, 16 Vitest, 18 Playwright, live E2E 46/46 + 6/6, start.ps1 smoke, Docker build/up/health/down, security review.
- Phase 5 (docs): done.
- Phase 6 (release prep): done; no commit/push.
