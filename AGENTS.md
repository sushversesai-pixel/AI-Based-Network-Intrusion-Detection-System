# AGENTS.md — Developer and coding-agent instructions

## Project objective

NIDS Sentinel is a local, defensible AI-powered Network Intrusion Detection and
Threat Intelligence System for a Windows student laptop. It must be a genuine
detection system (real ML, real flow features, real alerts, real persistence),
not a mock dashboard. It is an **intrusion detection and analyst-assisted
response** platform — never an autonomous prevention system.

## Architecture (short)

- `backend/app`: FastAPI + SQLAlchemy/SQLite + scikit-learn + Scapy.
  - `api/routes` — versioned REST under `/api/v1`; SSE at `/api/v1/events`.
  - `detection` — 23-feature schema v1.0, hybrid engine (supervised + Isolation Forest + rules), risk scoring, local explanations, MITRE knowledge base.
  - `ml` — synthetic generators, dataset adapters, leakage-safe training, checksum-verified model registry.
  - `traffic` — bidirectional flow aggregator, PCAP parsing, passive live capture (Scapy/Npcap).
  - `services` — business logic (alerts, incidents, datasets, models, reports, settings, simulation, topology, health).
  - `database` — models + forward-only migrations (`migrations.py`).
- `frontend/src`: React 18 + TypeScript + Vite + Tailwind + Recharts + Lucide. Talks only to the backend REST/SSE API.
- `backend/scripts/bootstrap_demo.py` — idempotent demo dataset + model setup.
- `backend/scripts/verify_live_e2e.py` — live HTTP end-to-end verification against an isolated backend instance.
- `legacy/streamlit_app.py` — preserved original demo (not part of the app).
- `data/`, `models/`, `reports/` — generated runtime artifacts (gitignored).

## Environment requirements

- Windows 10/11, Python 3.11 (3.10+ supported), Node.js 18+ (20 LTS recommended), npm.
- Optional: Npcap (https://npcap.com/) only for live capture. Never install it silently.
- No GPU, Docker, paid APIs, or external AI services required.

## Standard commands

From project root (Git Bash / PowerShell):

```powershell
# Full setup (venv, deps, .env, frontend build, demo dataset/model)
powershell -NoProfile -ExecutionPolicy Bypass -File .\setup.ps1
# Start backend + frontend
powershell -NoProfile -ExecutionPolicy Bypass -File .\start.ps1
# Backend tests
cd backend; ..\.venv\Scripts\python.exe -m pytest
# Frontend checks
cd frontend; npm run typecheck; npm run lint; npm test; npm run build
# Live E2E verification (requires a running isolated backend; see scratch env vars in docs/TESTING.md)
.venv\Scripts\python.exe backend\scripts\verify_live_e2e.py --phase full
```

## Coding conventions

- Python 3.11, `from __future__ import annotations`, Pydantic v2 models with `extra="forbid"`, SQLAlchemy 2.0 typed mappings.
- Keep REST responses JSON-serializable dicts built by service serializers. Services own transactions; routes raise HTTP errors.
- Use UTC (`utcnow()` from `database.base`). All timestamps stored with `UTCDateTime`.
- Never store raw packet payloads. Store flow metadata/features only.
- Frontend: strict TypeScript, shared helpers in `src/lib`, deliberately literal Tailwind class strings (JIT).
- No unused imports/vars; ESLint and `tsc` must pass before finishing.

## Security requirements

- Keep auth mandatory on all routes except `/health`, `/auth/setup-status`, `/auth/setup`, `/auth/login`, `/meta` as currently defined.
- Passwords: bcrypt. Tokens: JWT HS256 with `NIDS_JWT_SECRET` from env/.env. Never hardcode secrets; never commit `.env`.
- Admin-only actions use `AdminUser` (user management, settings/rules, training/activation/deletion, dataset deletion, report deletion). Analysts can triage alerts/incidents, run simulations/analysis/PCAP, create datasets.
- Validate every uploaded file: size cap, extension, magic bytes/binary check, duplicate headers, row caps; guard paths against traversal.
- Only load locally trained model artifacts, after SHA-256 checksum and schema validation. Do not add model upload/deserialization from untrusted sources.
- Live capture must stay disabled by default, passive only, require explicit `authorization_confirmed`, and release resources on stop/shutdown.
- Do not add offensive capabilities (traffic generation, scanning, exploits, credential attacks, evasion).
- No fabricated metrics or fake UI data. Missing values show as unavailable.

## Data and ML rules

- Feature schema lives in `detection/feature_schema.py` (`FEATURE_SCHEMA_VERSION = "1.0"`, 23 features). Changing it requires a version bump, retraining, and migration handling.
- Training: dedup → stratified 60/20/20 split → fit imputer/scaler on train only → tune/analyze on validation → evaluate once on test. Never tune on test.
- Synthetic ground-truth labels stay separate from model features. Always label synthetic results as synthetic.
- If a model output is used in docs/UI, record the dataset and split that produced it.

## Database changes

- Add columns via a new entry in `database/migrations.py` using idempotent DDL (check existing columns first). Never edit an applied migration.

## Testing and verification

- Backend: `pytest` covers feature extraction, rules, risk, alerts, incidents, auth/RBAC, datasets, training, simulation, capture mocks, PCAP, reports, dashboard, topology, health, E2E smoke.
- Frontend: Vitest tests for `src/lib/format.ts` and `src/lib/api.ts`. Add tests for new pure helpers.
- After changes, run the smallest relevant check. Before milestones, run full pytest + frontend typecheck/lint/test/build and `verify_live_e2e.py`.
- Do not claim tests passed unless executed. Report BLOCKED items honestly (live capture needs Npcap + authorization).

## Preserving existing work / resuming

- Read `AGENTS.md`, `TASKS.md`, `RECOVERY_REPORT.md`, `DEVELOPMENT_LOG.md`, then `FINAL_REPORT.md` before continuing.
- Do not use destructive git commands, reset, force-push, or push without explicit user approval. Keep uncommitted changes.
- Prefer repairing existing modules over rewriting. Preserve `legacy/` and `nids_main.py`.
- Update `TASKS.md` and `DEVELOPMENT_LOG.md` at each milestone with actual results and the exact next task.
