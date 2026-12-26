# NIDS Sentinel — Release Checklist

Date: 2026-12-26
Scope: local portfolio release of NIDS Sentinel v1.0.0 in this workspace.
All results below are from checks actually run in this workspace. Blocked or unverified items are marked as such.

## 1. Code quality

| Check | Status | Evidence |
|---|---|---|
| Backend tests (`pytest`, 78 tests) | PASS | `cd backend && ../.venv/Scripts/python.exe -m pytest` → 78 passed (pytest 9.2.0) |
| Frontend typecheck (`tsc --noEmit`) | PASS | 0 errors |
| Frontend lint (`eslint .`) | PASS | 0 errors, 0 warnings |
| Frontend unit tests (Vitest, 16 tests) | PASS | 2 files, 16 passed |
| Frontend production build | PASS | `dist/` rebuilt (JS 1,047.04 kB, CSS 39.83 kB) |
| Alert `last_seen_at` < `created_at` defect | FIXED | `backend/app/detection/engine.py` now takes `max(existing, flow.timestamp, now)` |
| React Router upgrade (6.30.6 → 7.18.8) | DONE | `react-router` 7.18.8 + `react-router-dom` 7.18.8; typecheck 0, lint 0, Vitest 16, build passed; `npm audit --omit=dev` now 0 vulnerabilities |

## 2. End-to-end verification

| Check | Status | Evidence |
|---|---|---|
| Live HTTP API E2E — full phase | PASS | `verify_live_e2e.py --phase full` → 46/46 checks (isolated temp dirs, port 8010) |
| Live HTTP API E2E — persistence phase | PASS | `verify_live_e2e.py --phase persistence` → 6/6 checks after backend restart |
| Browser E2E (Playwright) | PASS | `cd frontend && npm run test:e2e` → 18/18 tests passed (real backend + built UI, isolated temp dirs, port 8030) |
| Startup smoke (`start.ps1 -NoBrowser -BackendOnly`) | PASS | backend healthy on 8000, health 200, model active |
| Screenshots | DONE | 16 PNGs in `docs/screenshots/` (1440×900, mobile 390×844) |

## 3. Environment-dependent checks (honest status)

| Check | Status | Notes |
|---|---|---|
| Live packet capture runtime | **USER EVIDENCE RECORDED** | Npcap is installed on this machine. `data/nids_sentinel.db` holds `capture.started`/`capture.completed` for capture `CAP-15E4A1DEFE` on interface "Wi-Fi": 1,500 packets seen, 112 flows processed, benign 3 / suspicious 46 / malicious 63, 90 new + 11 updated alerts, 5.706 s, decision-after-finalization avg 3614.27 ms (p95 5550.05 ms). Automated preflight reports `available=true`. |
| Docker image build and run | PASS | `docker compose config` OK; `docker compose build` OK; `docker compose up -d` → health 200 on `127.0.0.1:8000`; `docker compose down` clean |
| GitHub Actions CI | PASS | Run 51971962535 success on deployment commit 39ded99; workflow YAML parses locally. |
| Backend dependency audit (`pip-audit`) | FINDINGS (1, no fix) | Only `pillow 13.0.0` (CVE-2026-137940, no fix available). `pytest` upgraded 8.4.2 → 9.2.0 and `setuptools` 65.5.0 → 84.2.1 resolved the other advisories. Pillow is used only by ReportLab PDFs with no untrusted image input. |
| Frontend dependency audit (`npm audit --omit=dev`) | PASS | 0 vulnerabilities after React Router upgrade |
| Frontend dependency audit (`npm audit`, full) | FINDINGS (6, dev-only) | 3 moderate + 3 critical in vitest/vite/tinypool/esbuild. Requires a vitest 5 major upgrade; not done (dev-only, no production exposure). Documented. |

## 4. Real dataset evaluation (full benchmark)

Source: CIC-IDS2017 Friday flow CSVs (3 files, 212,346,752 bytes total), fetched from the public HuggingFace mirror `c01dsnap/CIC-IDS2017` (unmodified official MachineLearningCVE release; UNB portal is form-gated). SHA-256 hashes in `data/raw/cicids2017_sha256.txt`. See `docs/benchmark/cicids2017_friday_metrics.json` and `docs/benchmark/charts/`.

| Metric | Logistic Regression | Random Forest | Isolation Forest |
|---|---|---|---|
| Accuracy | 0.9326 | 0.9982 | 0.8510 |
| Macro F1 | 0.6171 | 0.9245 | 0.6953 (binary F1) |
| Binary F1 | 0.8946 | 0.9969 | 0.6953 |
| ROC-AUC (binary) | 0.9903 | 0.9999 | 0.8603 |
| PR-AUC (binary) | 0.9738 | 0.9999 | 0.7158 |
| FPR | — | — | 0.0492 |
| Training duration | 93.8 s | 91.1 s | (benign rows only) |
| Inference latency | 0.0145 ms/flow | 0.1743 ms/flow | 0.0983 ms/flow |
| Model size | 208,879 B | 1,309,690 B | (inside bundle) |

Dataset: 703,245 usable rows (Benign 414,322; DDoS 128,027; Port Scan 158,930; Botnet 1,966), 23 features, 235,263 exact duplicate rows removed before splitting, stratified 60/20/20 split (seed 42). Imputed features: none for CIC-IDS2017 (all 23 available). Charts: `model_comparison.png`, `per_class_f1.png`, `confusion_matrix_random_forest.png`, `roc_curve_random_forest.png`, `pr_curve_random_forest.png`.

Registered as INACTIVE ModelRecord entries (so the synthetic demo model stays active):
- `MDL-F9FBBC2514` Logistic Regression (baseline) - CIC-IDS2017
- `MDL-A6B2B8799E` Random Forest - CIC-IDS2017
- Synthetic demo model `MDL-4CB7F4B179` remains active.

Live-capture compatibility: 112 stored live-capture flows scored successfully with both bundles; `derive_flow_features` keys match the 23-feature schema. Benchmark models were not activated for live capture.

## 5. Security review summary

- No hardcoded production secrets in tracked source (only test fixtures in `backend/tests/conftest.py` and E2E test constants).
- `.env`, databases, models, reports, uploads and CSV files are gitignored (only the small synthetic E2E fixture CSV is exempted).
- SSE auth uses a query token (documented EventSource trade-off in `docs/SECURITY.md`).
- CORS restricted to local origins, security headers set, rate limiting enabled by default, bcrypt + JWT, RBAC enforced (403 verified for analyst on admin routes), upload validation and size caps, checksum-verified model artifacts.
- Open items: pillow CVE-2026-137940 (no fix, low exposure) and 6 dev-only npm advisories (vitest/vite/tinypool/esbuild, requires vitest 5 major upgrade).

## 6. Documentation

- [x] `README.md` updated (screenshots, verification results, real-data sample, limitations)
- [x] `FINAL_REPORT.md` updated
- [x] `TASKS.md` updated
- [x] `DEVELOPMENT_LOG.md` updated
- [x] `docs/TESTING.md` updated (Playwright + screenshot instructions, current results)
- [x] `docs/SECURITY.md` updated (dependency audit status)
- [x] `docs/DATASET_GUIDE.md` updated (real sample notes + benchmark)
- [x] `docs/LIVE_CAPTURE_GUIDE.md` updated (user evidence)
- [x] `docs/DEMO_SCRIPT.md` updated
- [x] `docs/INTERVIEW_GUIDE.md` updated
- [x] `docs/benchmark/cicids2017_friday_metrics.json` + 5 charts
- [x] `RELEASE_CHECKLIST.md` (this file)

## 7. Repository state

- All work is in the uncommitted working tree on branch `main`; no commit or push was made.
- Runtime artifacts (`data/`, `models/`, `reports/`, `.env`, `frontend/dist`, `test-results`) are ignored; only the synthetic E2E fixture CSV and benchmark charts/JSON are tracked.
- `docs/screenshots/*.png` are intended to be tracked (16 new PNGs).
- No background servers were left running (ports 8000, 5173, 8010, 8030 free); the unrelated Docker container on port 8000 was stopped and restarted.

## 8. Known issues to decide before release

1. **pillow CVE-2026-137940** — no fix available; Pillow is used only by ReportLab PDFs with no untrusted image input. Document and monitor.
2. **6 dev-only npm advisories** (vitest/vite/tinypool/esbuild, 3 moderate + 3 critical) — require a vitest 5 major upgrade. Dev-only, no production exposure. Schedule separately.
3. **Live capture** — runtime evidence now recorded; automated preflight passes. Optional deeper capture can be run by the user.
4. **UNSW-NB15 training on small samples** — use a larger file; the partial adapter cannot train where duplicate removal leaves a class with fewer than 2 unique rows.

## 9. Suggested commit

Do not commit until you review `git status` and `git diff --stat`. Suggested commands:

```bash
git add -A
git status --short
git commit -m "Portfolio release prep: Phase 1-6 complete

- Phase 1: upgrade react-router 6.30.6 -> 7.18.8 (npm audit --omit=dev: 0 vulns)
- Phase 2: pip-audit; upgrade pytest 8.4.2 -> 9.2.0, setuptools 65.5.0 -> 84.2.1; pillow CVE-2026-137940 documented (no fix)
- Phase 3: full CIC-IDS2017 Friday benchmark (703,245 rows): LR/RF/IF metrics + 5 charts + inactive model registration; synthetic demo model stays active
- Phase 4: 78 pytest, 16 Vitest, 18 Playwright, live E2E 46/46 + 6/6, start.ps1 smoke, Docker build/up/health/down, security review
- Phase 5: docs updated (README, FINAL_REPORT, TASKS, DEVELOPMENT_LOG, RELEASE_CHECKLIST, docs/*)
- Phase 6: release prep (no commit/push)"
```

The commit footer is added by the tool only when the user asks for a commit; add your own attribution if needed.

## 10. Public deployment verification (Render free)

| Check | Status | Evidence |
|---|---|---|
| Public app URL | PASS | https://nids-sentinel-6l3x.onrender.com/ (HTTP 200, built UI) |
| Backend health `/api/v1/health` | PASS | status `ok`, version `1.0.0`, `setup_required=false`, model `active` |
| Meta `/api/v1/meta` | PASS | `deployment_mode: public_demo`, `public_demo: true` |
| Visitor login `demo` / `DemoVisitor!2026` | PASS | role `analyst`, `is_admin=false` |
| Synthetic simulation (guided_demo, 100 records) | PASS | completed, 58 benign / 2 suspicious / 40 malicious, 20 alerts, accuracy 0.98 |
| Live capture preflight | BLOCKED (by design) | HTTP 403 in public demo mode |
| PCAP analyze | BLOCKED (by design) | HTTP 403 in public demo mode |
| Anonymous admin setup `/auth/setup` | BLOCKED (by design) | HTTP 403; `setup_required=false` |
| Visitor PATCH `/settings` | BLOCKED (by design) | HTTP 403 "Administrator role required" |
| Visitor GET `/users` | BLOCKED (by design) | HTTP 403 |
| Anonymous `/auth/me` | BLOCKED (by design) | HTTP 401 |
| Paid resources | NONE | Render free Docker web service only (0.1 CPU / 512 MB) |
| Render free-tier limits | DOCUMENTED | cold starts after idle; ephemeral storage |

GitHub release v1.0.0 updated with the public demonstration URL; tag `v1.0.0` preserved.
