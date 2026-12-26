# Security Guide

NIDS Sentinel implements secure-by-design controls for a local deployment. It is not claimed to be independently audited or enterprise-certified.

## Authentication

- First-run administrator creation via `POST /auth/setup` only while the user table is empty (protected by a lock and rate limit); afterwards 409.
- Password policy: minimum 10 characters, lowercase, uppercase, digit; max 128 chars; bcrypt hashing (`bcrypt` library) with constant-time verification; dummy hash comparison for unknown usernames to reduce timing leaks.
- JWT access tokens (HS256, PyJWT) signed with `NIDS_JWT_SECRET`.
  - `setup.ps1` generates `.env` with a 48-byte random secret if `.env` is missing.
  - If no secret is configured, an ephemeral random secret is used and a warning is logged (sessions expire on restart). Never commit `.env`.
- Token expiry: `NIDS_ACCESS_TOKEN_EXPIRE_MINUTES` (default 720).
- Failed logins and auth events are written to the audit log; login rate limit defaults to 15/minute per client.
- SSE stream authenticates via `?token=` query parameter (documented trade-off of EventSource); tokens are not logged.

## Authorization (RBAC)

| Capability | Admin | Analyst |
|---|---|---|
| Health/meta/dashboard/traffic/alerts/incidents read | yes | yes |
| Alert triage/notes, incident create/update/notes/link | yes | yes |
| Simulation start/stop, dataset create/upload/analyze, PCAP analyze, reports generate/download | yes | yes |
| Users management | yes | no (403) |
| Settings + detection rules + retention | yes | no (403) |
| Model training/activation/deletion | yes | no (403) |
| Dataset deletion, report deletion | yes | no (403) |
| Enable live capture | yes | no (settings are admin-only) |
| Start/stop authorized passive capture | yes (when enabled) | yes (when enabled) |
| Server error log | yes | no (403) |

Admin-only routes use the `AdminUser` dependency; all other protected routes use `CurrentUser`. Tests cover unauthorized (401) and role-restricted (403) access.

## Input, upload and data safety

- All JSON request bodies use strict Pydantic models (`extra="forbid"`) with length/range bounds.
- Uploads:
  - Datasets: `.csv` only, size cap, binary-content check, duplicate-header check, row/column caps, safe display names, storage inside `data/uploads` or `data/samples`, path traversal blocked.
  - PCAP: `.pcap/.pcapng/.cap` extensions, magic-byte validation, size cap, packet/flow caps, temporary file deleted after parsing, no payload persistence.
  - No model upload endpoint exists; models are created only by the local training pipeline.
- SQL access uses SQLAlchemy parameter binding (no raw string SQL with user input; only static DDL in migrations).
- XSS: React escapes output; the frontend never injects raw HTML from API data.
- CSRF: API uses `Authorization: Bearer` headers (no auth cookies), so cookie-based CSRF does not apply; CORS is restricted to configured origins.
- Spreadsheet formula injection is neutralised in exported CSV cells (leading `= + - @`, tab, CR prefixed with `'`).
- Security headers: `X-Content-Type-Options: nosniff`, `X-Frame-Options: DENY`, `Referrer-Policy: no-referrer`, `Permissions-Policy`; API responses use `Cache-Control: no-store`.
- Consistent error handling: stack traces are not returned to clients; unexpected errors go to console and the admin error log.
- Rate limiting (`core/rate_limit.py`) on login, setup, training start, dataset generation/upload/analyze, simulation start, capture start, PCAP analyze and report generation.

## Model artifact trust

- Artifacts live in `models/` and are referenced by filename only (no traversal).
- SHA-256 checksum from the database is verified before loading.
- Bundle format, feature schema version, exact feature list, classifier interface and `Benign` class are validated.
- Only artifacts produced by this application's own training pipeline should exist in `models/`. Joblib/Pickle files from other sources must never be placed there or uploaded.

## Privacy and network monitoring

- Flow metadata only; packet payloads, credentials and tokens are never stored or logged.
- Live capture is disabled by default, requires an admin to enable it, requires explicit authorization confirmation, runs passively (never sends packets) and is bounded by duration, packet limit, idle timeout and flow-table cap; resources stop on session end or server shutdown.
- Capture sessions cannot inspect traffic that the selected interface cannot see. Users must only capture traffic they are authorized to monitor.
- Retention limits for flows, alerts, audit logs, simulations and reports are configurable in Settings.

## Audit logging

Recorded actions include auth setup/login/failures/password changes, user management, dataset create/delete, model training/activation/deletion, simulation starts/stops/completion, capture started/completed/failed, PCAP analysis, report generation/download/deletion, alert/incident changes, settings and rule updates. Audit log access is authenticated and filterable.

## Deployment guidance

- Local defaults bind to `127.0.0.1`; CORS allows only local Vite ports by default.
- Keep the local deployment on `127.0.0.1`. For any shared or public deployment:
  - Put the API behind HTTPS (reverse proxy with TLS).
  - Set a strong, unique `NIDS_JWT_SECRET`, restrict `NIDS_CORS_ORIGINS`, and use environment variables rather than defaults.
  - Replace SQLite and the in-memory rate limiter/event bus if multiple workers/instances are needed.
  - Add independent security review/penetration testing and dependency scanning.
  - Disable or tightly control live capture and review legal/consent requirements.

## Dependency and vulnerability checks

- Backend dependencies are pinned with version ranges in `backend/requirements.txt`; dev tools in `backend/requirements-dev.txt`; frontend uses `package-lock.json` (`npm ci` in CI/setup when lockfile present).
- CI runs tests, typecheck, lint and production build on every push/PR. It does not run a vulnerability scanner.
- Audit run on 2026-12-26 (updated after Phase 1–2): `react-router` / `react-router-dom` upgraded from 6.30.6 to 7.18.8. `npm audit --omit=dev` now reports **0 vulnerabilities**. Full `npm audit` reports 6 dev-only advisories (vitest/vite/tinypool/esbuild, 3 moderate + 3 critical) that require a vitest 5 major upgrade; dev-only, no production exposure.
- `pip-audit` (installed into `.venv`) run on `backend/requirements.txt`: only `pillow 13.0.0` (CVE-2026-137940, no fix available). Pillow is used only by ReportLab PDF generation with no untrusted image input. `pytest` upgraded 8.4.2 → 9.2.0 and `setuptools` 65.5.0 → 84.2.1 resolved the other advisories.

## Known gaps / honest limitations

- Not independently audited; no claim of enterprise-grade security.
- Single-node SQLite and in-memory rate limiting/event bus.
- Tokens remain valid until expiry after password change (documented in the API response).
- No MFA; accounts are local only.
- Live capture on Windows requires Npcap and appropriate privileges.
- Frontend unit tests cover shared helpers; Playwright browser tests (18) cover functional UI flows, not dedicated security tests (XSS/CSRF). Playwright runs Chromium only.
- Frontend production dependencies have 0 open advisories after the React Router 7 upgrade; 6 dev-only advisories remain (vitest toolchain). Backend dependency audit: only pillow 13.0.0 CVE-2026-137940 (no fix).
- The SSE endpoint accepts the JWT as a `?token=` query parameter (needed for `EventSource`); keep access logs private and prefer the `Authorization` header for all other endpoints.
