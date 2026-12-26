# Changelog

## [1.0.0] — 2026-12-26

### Added
- Full-stack NIDS Sentinel: React 18 + TypeScript frontend, FastAPI backend, scikit-learn ML engine.
- Synthetic traffic simulation with ML predictions, rule-based detection, risk scoring.
- Authorized passive live network capture (Npcap on Windows) with flow aggregation.
- Offline traffic analysis (PCAP upload, CSV dataset analysis).
- SOC dashboard: alerts, incidents, network topology, model intelligence, reports.
- Offline CIC-IDS2017 Friday benchmark (Logistic Regression, Random Forest, Isolation Forest).
- Windows startup scripts (`start.ps1`, `setup.ps1`) and Docker Compose deployment.
- Public demonstration mode on Render free Docker web service (synthetic only, capture disabled).
- GitHub Actions CI workflow (backend pytest, frontend typecheck/lint/test/build).

### Security
- React Router upgraded to 7.18.8 (`npm audit --omit=dev`: 0 vulnerabilities).
- Backend dependency audit: only Pillow CVE-2026-137940 (no fix; ReportLab-only).
- Public demo mode disables live capture, PCAP upload, and first-run admin setup.

### Known limitations
- 6 development-only npm advisories remain (Vitest toolchain; requires major upgrade).
- Pillow CVE-2026-137940 has no fix available.
- Playwright tests run on Chromium only.
- Benchmark scope limited to CIC-IDS2017 Friday flows.
- Public demo uses free CPU hardware and ephemeral storage.
- Public demo live URL: https://nids-sentinel-6l3x.onrender.com/ (visitor login: `demo` / `DemoVisitor!2026`).
- Render free tier: 0.1 CPU / 512 MB, cold starts after idle, ephemeral storage.