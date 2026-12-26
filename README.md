# NIDS Sentinel — AI-Powered Network Intrusion Detection & Threat Intelligence System

**Detect. Analyze. Explain. Respond.**

Author: **Sai Susmitha B**
Original repository: <https://github.com/sushversesai-pixel/AI-Based-Network-Intrusion-Detection-System>

- GitHub: <https://github.com/sushversesai-pixel/AI-Based-Network-Intrusion-Detection-System>
- Public demo (Render free Docker web service, public demo mode): <https://nids-sentinel-6l3x.onrender.com/>
- Public demo visitor login: username `demo`, password `DemoVisitor!2026` (analyst role, read-only demo access).
- Live capture, PCAP upload, and anonymous administrator setup are disabled in the public demo.
- Render free tier: 0.1 CPU / 512 MB, cold starts after idle, ephemeral storage (data resets on redeploy/restart).
- Local Docker demo verified in public demo mode on port 8000; see RELEASE_CHECKLIST.md.

NIDS Sentinel is a local, explainable mini Security Operations Center for a Windows laptop. It combines a real network-flow detection pipeline (machine learning + anomaly detection + defensive rules), persistent alert and incident management, an analyst UI, reporting, and four operational modes: synthetic simulation, CSV dataset analysis, offline PCAP analysis, and authorized passive live capture.

> It is an **intrusion detection and analyst-assisted response** platform. It does not block IPs, change firewall rules, or generate malicious traffic. Synthetic training metrics do not prove real-world performance.

---

## Overview

**Problem.** The original project was a single-file Streamlit demo that trained a Random Forest on randomly generated numbers in browser memory. It had no real traffic processing, no persistence, no tests, no security controls, and README accuracy claims (~97%) that were never measured. Students also need a way to demonstrate cybersecurity concepts without Kali Linux, GPUs, paid APIs, or risky offensive tools.

**Solution.** NIDS Sentinel keeps the original Streamlit demo as `legacy/streamlit_app.py`, and provides a full-stack application:

- **Backend:** Python 3.11, FastAPI, Uvicorn, Pydantic v2, SQLAlchemy 2, SQLite, scikit-learn, Scapy, ReportLab, Joblib.
- **Frontend:** React 18, TypeScript, Vite 6, Tailwind CSS, Recharts, Lucide icons.
- **Detection:** Random Forest (primary), Logistic Regression baseline, Isolation Forest anomaly detector, 8 configurable rules, threat correlation, heuristic risk scoring, local explanations, MITRE ATT&CK knowledge base.
- **Networking:** bidirectional flow aggregation, offline PCAP upload analysis, passive live capture with Npcap (optional, disabled by default).
- **Real-time:** Server-Sent Events (SSE) with polling fallback.

## Key features

- **Four operational modes** with clear data-source labels (`synthetic_simulation`, `synthetic_monitoring`, `dataset_analysis`, `pcap_analysis`, `live_capture`, `api`):
  1. Synthetic traffic simulation / continuous synthetic monitoring (local flow records only, no packets sent).
  2. CSV dataset upload and analysis (CIC-IDS2017, UNSW-NB15 partial, custom CSV mapping).
  3. Offline PCAP/PCAPNG upload → flow aggregation → detection.
  4. Authorized passive live capture on a selected interface (explicit consent required).
- **Hybrid detection engine:** supervised classification + unsupervised anomaly detection + rule-based behavioural detection, with evidence preserved from each method.
- **Explainable AI:** local feature contributions (occlusion fallback for trees, exact linear contributions for Logistic Regression) plus deterministic, evidence-based explanation text. Global feature importance is shown separately.
- **Transparent risk score (0–100)** with weighted breakdown (supervised 0.45, anomaly 0.20, rules 0.25, repetition 0.10; configurable) and severity bands: informational 0–24, low 25–49, medium 50–69, high 70–84, critical 85–100.
- **Alert center:** deduplicated persistent alerts with data source, evidence, status workflow (new → acknowledged → investigating → resolved / false positive), notes, MITRE context and suggested investigation steps.
- **Incident center:** create incidents from related alerts; lifecycle open → investigating → contained → resolved → closed; affected assets, notes, timeline, recommendations, resolution summary.
- **Network topology:** interactive graph built only from persisted flows.
- **Model Intelligence:** train, compare, activate and roll back models; measured metrics, confusion matrices, ROC/PR curves, threshold sweep, feature importance, training history, latency.
- **Dataset Manager:** synthetic generation, upload validation, column/label mapping, preview, class distribution, missing values, duplicates, safe deletion.
- **Reports:** PDF and CSV for 8 types — executive security summary, network traffic analysis, alert/threat report, incident report, model card, simulation evaluation, capture session summary, audit activity.
- **Security:** bcrypt password hashing, JWT auth, first-run admin setup, admin/analyst roles, rate limiting, restricted CORS, upload validation, path-traversal guards, security headers, audit logging, checksum-verified local model artifacts.
- **System health, logs and settings:** DB connectivity, model status, capture dependency status, disk usage, retention controls, configurable thresholds/rules.

## Architecture

```mermaid
flowchart LR
    subgraph Sources["Data sources"]
        SIM["Synthetic simulation"]
        CSV["CSV dataset upload"]
        PCAP["Offline PCAP/PCAPNG"]
        LIVE["Passive live capture<br/>(Scapy + Npcap)"]
    end

    SIM --> ING["Ingestion + validation"]
    CSV --> ING
    PCAP --> FLOW["Bidirectional flow aggregation"]
    LIVE --> FLOW
    ING --> FLOW
    FLOW --> FEAT["Feature extraction<br/>(schema v1.0, 23 features)"]
    FEAT --> PRE["Preprocessing<br/>(train-fitted imputer/scaler)"]
    PRE --> RF["Random Forest /<br/>Logistic Regression"]
    PRE --> IF["Isolation Forest"]
    FEAT --> RULES["Rule engine<br/>(rolling windows)"]
    RF --> CORR["Threat correlation +<br/>risk scoring (0-100)"]
    IF --> CORR
    RULES --> CORR
    CORR --> XAI["Explainable AI<br/>(local contributions + evidence)"]
    XAI --> ALERT["Alert generation + deduplication"]
    ALERT --> DB[("SQLite<br/>flows, predictions, alerts,<br/>incidents, models, audit")]
    DB --> API["FastAPI REST /api/v1 + SSE /events"]
    API --> UI["React SOC Dashboard"]
    UI --> ANA["Investigation, incidents,<br/>topology, reports"]
    DB --> REP["PDF / CSV reports"]
```

## Technology stack

| Layer | Tools |
|---|---|
| Frontend | React 18, TypeScript, Vite 6, Tailwind CSS 3, Recharts, Lucide icons, React Router |
| Backend | Python 3.11, FastAPI, Uvicorn, Pydantic v2, SQLAlchemy 2, SQLite |
| ML | scikit-learn (Random Forest, Logistic Regression, Isolation Forest), pandas, NumPy, Joblib |
| Network | Scapy, Npcap (optional, Windows live capture), offline PCAP parsing |
| Reporting | ReportLab (PDF), CSV exports |
| Testing | pytest + FastAPI TestClient (78 tests), Vitest (16 tests), Playwright browser E2E (18 tests), ESLint, TypeScript, Vite build |
| CI / Deploy | GitHub Actions, local Windows scripts, optional Docker |

## Repository structure

```text
.
├── backend/
│   ├── app/
│   │   ├── api/routes/      # REST + SSE endpoints
│   │   ├── core/            # settings defaults, events, security, rate limit
│   │   ├── database/        # models, session, migrations
│   │   ├── detection/       # feature schema, hybrid engine, rules, risk, explain, knowledge
│   │   ├── ml/              # synthetic data, dataset adapters, training, registry
│   │   ├── reporting/       # ReportLab PDF builder
│   │   ├── services/        # alerts, incidents, datasets, models, reports, simulation, ... 
│   │   ├── traffic/         # flow aggregator, PCAP parser, live capture
│   │   ├── schemas/         # strict request models
│   │   ├── config.py
│   │   └── main.py
│   ├── scripts/
│   │   ├── bootstrap_demo.py       # demo dataset + model (idempotent)
│   │   └── verify_live_e2e.py      # live HTTP end-to-end verification
│   ├── tests/               # 78 pytest tests
│   ├── requirements.txt
│   ├── requirements-dev.txt
│   └── pytest.ini
├── frontend/
│   ├── src/                 # pages, components, contexts, lib (+ Vitest tests)
│   ├── e2e/                 # Playwright browser E2E specs, helpers and fixture
│   ├── scripts/             # capture-screenshots.mjs (UI screenshots)
│   ├── playwright.config.ts
│   └── package.json
├── docs/                    # detailed documentation + docs/screenshots/ (16 PNGs)
├── legacy/                  # preserved original Streamlit demo + README
├── data/ models/ reports/   # runtime artifacts (gitignored)
├── setup.ps1  start.ps1     # Windows setup / start scripts
├── Dockerfile  docker-compose.yml
├── .env.example  .gitignore  LICENSE
├── nids_main.py             # original Streamlit app (preserved)
├── RECOVERY_REPORT.md  TASKS.md  AGENTS.md  DEVELOPMENT_LOG.md  FINAL_REPORT.md
└── README.md
```

## Windows installation

**Requirements:** Windows 10/11, Python 3.11 (3.10+), Node.js 18+ (20 LTS recommended), npm. No GPU, Docker, Kali Linux, VMware or paid services required.

Open PowerShell in the project folder and run:

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\setup.ps1
```

`setup.ps1` checks Python/Node, creates/reuses `.venv`, installs backend dependencies, installs frontend dependencies, creates `.env` with a random JWT secret, builds the frontend, initializes the database, and prepares a reproducible 4,000-row synthetic demo dataset plus a trained, active Random Forest demo model. It does not need changes to system-wide PowerShell execution policy.

### Quick start

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\start.ps1
```

- Dev UI: <http://127.0.0.1:5173>
- Built UI served by the API: <http://127.0.0.1:8000>
- API base: <http://127.0.0.1:8000/api/v1>
- API docs (Swagger): <http://127.0.0.1:8000/docs>

On first visit, create the administrator account in the browser (password: at least 10 characters, with lowercase, uppercase and a digit). Press `Ctrl+C` in the start window to stop the services. Use `-BackendOnly` to start only the API + built UI, or `-NoBrowser` to skip opening the browser.

### Manual fallback commands (if scripts are blocked)

```powershell
# Backend (terminal 1)
cd backend
..\.venv\Scripts\python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8000

# Frontend dev server (terminal 2)
cd frontend
npm run dev
```

Or serve only the built UI from the backend at <http://127.0.0.1:8000> after `npm run build`.

## Screenshots

Captured from the running demo instance with `npm run screenshots` (Playwright, 1440×900; mobile 390×844). All 16 PNGs are in [`docs/screenshots/`](docs/screenshots/): login, overview, traffic, flow inspector, alerts, alert detail, incidents, incident detail, topology, simulation, models, datasets, reports, logs, settings, mobile overview.

| Overview | Flow inspector |
|---|---|
| ![Overview dashboard](docs/screenshots/02-overview.png) | ![Flow inspector drawer](docs/screenshots/04-flow-inspector.png) |
| **Alert detail** | **Incident detail** |
| ![Alert detail with evidence](docs/screenshots/06-alert-detail.png) | ![Incident detail with workflow](docs/screenshots/08-incident-detail.png) |
| **Model Intelligence** | **Mobile overview** |
| ![Model Intelligence page](docs/screenshots/11-models.png) | ![Mobile overview](docs/screenshots/16-mobile-overview.png) |

The demo database behind these screenshots contains synthetic simulation traffic only (plus one incident created from an alert). Live capture is not shown because it is unavailable on this machine (Npcap missing).

## Operational modes

| Mode | Where in UI | Admin needed? | Notes |
|---|---|---|---|
| Synthetic simulation / monitoring | Simulation Lab → Synthetic traffic | No | Local flow records only; no packets are sent; ground truth kept separate from features |
| CSV dataset analysis | Dataset Manager | Create: any user; delete: admin | CIC-IDS2017, UNSW-NB15 (partial), custom mapping |
| Offline PCAP analysis | Simulation Lab → PCAP analysis | No | `.pcap/.pcapng/.cap`, bounded, no payload retention, graceful errors |
| Authorized live capture | Simulation Lab → Live capture | Any signed-in user, but **admin must enable** capture in Settings | Needs Npcap on Windows; explicit authorization confirmation; disabled by default |

## Datasets

- **Synthetic demo dataset:** generated locally by `setup.ps1` / `bootstrap_demo.py` or the Dataset Manager (200–200,000 rows, reproducible seed). Labels: Benign, DoS, DDoS, Port Scan, Brute Force, Botnet, Web Attack.
- **CIC-IDS2017:** download from the official source <https://www.unb.ca/cic/datasets/ids-2017.html> (MachineLearningCSV.zip / GeneratedLabelledFlows.zip). Upload a CSV; the adapter auto-detects CICFlowMeter columns and `Label`.
- **UNSW-NB15 (partial):** official source <https://research.unsw.edu.au/projects/unsw-nb15-dataset>. Features that cannot be derived are kept as missing and median-imputed inside the training pipeline; they are listed in model metadata.
- **Custom CSV:** upload with optional JSON column mapping and label mapping.

Large datasets are **not** downloaded automatically and are gitignored. See [docs/DATASET_GUIDE.md](docs/DATASET_GUIDE.md).

## Model training and evaluation

1. Open **Dataset Manager** and generate a synthetic dataset or upload a CSV.
2. Open **Model Intelligence**, choose the dataset and algorithm (Random Forest or Logistic Regression), adjust hyperparameters within safe bounds, and start training.
3. Training runs in a bounded background thread with live progress; metrics are measured on a held-out 20% test split of the selected dataset (stratified 60% train / 20% validation / 20% test; exact duplicates removed before splitting; imputer/scaler fitted on the training split only).
4. Activate the model (admin). Incompatible or checksum-failed artifacts cannot be activated; rollback means activating an earlier compatible model.

Reported metrics include accuracy, balanced accuracy, precision/recall/F1 (macro, weighted, binary malicious-vs-benign), FPR, FNR, ROC-AUC, PR-AUC, per-class metrics, confusion matrix, threshold sweep (validation split), feature importance, training duration and measured per-row inference latency. Unavailable metrics are shown as unavailable.

See [docs/ML_PIPELINE.md](docs/ML_PIPELINE.md).

### Real-dataset sample evaluation (small samples, 2026-12-26)

To check the adapters on real data, two small public samples were uploaded to an isolated backend (via the HuggingFace datasets-server rows API; 588 KB and 242 KB, not committed):

| Sample | Rows | Upload | Hybrid analysis (with the synthetic-trained demo model) | Random Forest training on the sample |
|---|---|---|---|---|
| CIC-IDS2017 flow CSV (`bvk/CICIDS-2017`) | 1,400 (1,043 benign / 357 attack) | Passed, 0 warnings | Accuracy 0.6043, precision 0.0242, recall 0.014, F1 0.0177 — the synthetic-trained model does not transfer to real flows | Completed in 2.82 s on 808/270/270 train/val/test rows: accuracy 0.9926, weighted F1 0.9906, macro F1 0.8056, binary F1 0.9917 (TN 209, FP 0, FN 1, TP 60) |
| UNSW-NB15 (`Mouwiya/UNSW-NB15`) | 1,000 (876 benign / 124 attack, 8 categories) | Passed | Accuracy 0.764, precision 0.3343, recall 0.9113, F1 0.4892 | Failed: after exact-duplicate removal one class has only 1 unique row, so the stratified split cannot run. A larger sample is needed. |

Interpretation: macro F1 on the CIC sample is pulled down by classes with 1–7 rows (Brute Force had a single test row and was missed); the weighted F1 is dominated by the large DDoS/DoS/Benign classes. These are tiny samples, not a benchmark. Do not quote them as real-world performance.

## Live capture prerequisites and limits

Live capture is **optional** and **disabled by default**. Everything else works without it.

1. Install Npcap from <https://npcap.com/> (enable *WinPcap API-compatible Mode*).
2. Restart the backend. On Windows, capturing usually needs an elevated (Administrator) terminal, or Npcap installed with *Allow non-admin users to use Npcap*.
3. Sign in as admin → **Settings → Live Capture** → enable live capture, choose default duration, idle timeout, max packets.
4. Open **Simulation Lab → Live capture (passive)**, select an interface, read the visibility note, enter a duration and confirm authorization, then start.

The system only inspects traffic visible to the selected interface on this host. A normal laptop cannot automatically monitor every device on a switched network. Only flow metadata is processed; packet payloads are never stored. Capture stops at the duration/packet limit, on user stop, or on backend shutdown, and resources are released. See [docs/LIVE_CAPTURE_GUIDE.md](docs/LIVE_CAPTURE_GUIDE.md).

On the machine used for this delivery, Npcap is not installed, so live capture verification is **BLOCKED** (preflight reports `available=false`). Offline PCAP and simulation are verified.

## API

Base path: `/api/v1`. Authentication: `Authorization: Bearer <JWT>` for all endpoints except health, setup-status, setup, login and meta. Interactive docs at `/docs`.

Main endpoints:

- Auth/users: `POST /auth/setup`, `POST /auth/login`, `GET /auth/me`, `PATCH /auth/me`, `POST /auth/change-password`, `GET/POST /users`, `PATCH /users/{id}`
- Health/system: `GET /health`, `GET /system/health`, `GET /meta`, `GET /events` (SSE), `GET /logs/audit`, `GET /logs/errors`, `GET /knowledge`
- Dashboard/traffic: `GET /dashboard/overview`, `GET /dashboard/timeseries`, `GET /traffic`, `GET /traffic/{id}`, `GET /traffic/export`, `GET /topology`
- Alerts/incidents: `GET /alerts`, `GET /alerts/summary`, `GET /alerts/{id}`, `PATCH /alerts/{id}`, `POST /alerts/{id}/notes`, `GET /incidents`, `POST /incidents`, `GET/PATCH/DELETE /incidents/{id}`, `POST /incidents/{id}/notes`, `POST/DELETE /incidents/{id}/alerts`
- Datasets/models: `GET/POST /datasets/*`, `GET /models`, `POST /models/{id}/activate`, `GET /training`, `POST /training`, `POST /training/state`
- Modes: `GET /simulation/scenarios`, `POST /simulation/run`, `POST /simulation/monitor/start`, `POST /simulation/stop`, `GET /capture/status`, `POST /capture/preflight`, `POST /capture/start`, `POST /capture/stop`, `POST /pcap/analyze`
- Reports/settings: `GET /reports/meta`, `GET/POST /reports`, `GET /reports/{id}/download`, `DELETE /reports/{id}`, `GET/PATCH /settings`, `POST /settings/retention/run`, `GET /rules`, `PATCH /rules/{rule_key}`

Full details: [docs/API.md](docs/API.md).

## Testing

```powershell
# Backend (78 tests)
cd backend
..\.venv\Scripts\python.exe -m pytest

# Frontend checks
cd ..\frontend
npm run typecheck
npm run lint
npm test
npm run build

# Browser E2E (Playwright; starts its own isolated backend on port 8030, needs frontend/dist)
npm run test:e2e

# Optional: capture UI screenshots from a running demo instance into ../docs/screenshots
$env:NIDS_DEMO_PASSWORD = "<demo password>"; npm run screenshots
```

Results of this delivery (2026-12-26): backend pytest **78 passed**; frontend typecheck passed; ESLint **0 errors, 0 warnings**; Vitest **16 passed**; production build passed; live HTTP E2E **46/46** (full) and **6/6** (persistence); Playwright **18/18** passed. Details and the Playwright harness are in [docs/TESTING.md](docs/TESTING.md); actual results are in [FINAL_REPORT.md](FINAL_REPORT.md) and [RELEASE_CHECKLIST.md](RELEASE_CHECKLIST.md).

Note for Playwright on this machine: Playwright 1.66.1 expects Chromium build 1260; the cached Chromium 1223 was reused by setting `NIDS_CHROMIUM_PATH`. On a new machine run `npx playwright install chromium` once, or set `NIDS_CHROMIUM_PATH`.

## Security considerations

- Passwords hashed with bcrypt; JWT tokens signed with `NIDS_JWT_SECRET` (generated into `.env` by `setup.ps1`; never committed).
- Roles: admin (users, settings, rules, training/activation/deletion, dataset/report deletion) and analyst (triage, incidents, simulations, dataset creation/analysis, PCAP).
- Restricted CORS, rate limiting for auth/expensive endpoints, security headers, strict request models (`extra="forbid"`), no-store caching on API responses.
- Uploads: `.csv` and `.pcap/.pcapng/.cap` only, bounded size/rows/packets/flows, magic-byte checks, duplicate-header rejection, path traversal guards, temporary files deleted.
- Model artifacts: only locally trained Joblib files in `models/`, loaded after SHA-256 checksum and feature-schema validation. Model uploads are not supported.
- Audit logging of auth, admin, training, dataset, capture, report and incident actions.
- Bind to `127.0.0.1` by default. Public deployment needs HTTPS, strong secrets, a real database/proxy review and independent security validation; do not expose the dev server directly.

See [docs/SECURITY.md](docs/SECURITY.md) and [docs/THREAT_MODEL.md](docs/THREAT_MODEL.md).

## Known limitations

- Demo model is trained on **synthetic data only** (measured test accuracy 0.9788, macro F1 0.9751 on that synthetic split — not real-world performance).
- Live capture runtime verification is **BLOCKED** on this machine (Npcap missing); implementation and mocked tests exist.
- SHAP is not installed; local explanations use lightweight fallbacks and are labelled as estimates.
- UNSW-NB15 adapter is partial; unavailable features are median-imputed and recorded.
- Flow metadata cannot confirm authentication failures, HTTP payload exploits, DNS tunnel contents or real zero-day attacks; those are surfaced as suspicions requiring log correlation.
- Risk score and anomaly score are heuristics, not calibrated probabilities.
- SQLite single-node storage, in-memory rate limiter/event bus, SSE with polling fallback — suitable for a local student demo, not multi-node scale.
- Browser E2E (Playwright, 18 tests) and screenshots now exist; accessibility and multi-browser testing were not done (Chromium only).
- Full CIC-IDS2017 Friday benchmark completed (703,245 rows; see `docs/benchmark/cicids2017_friday_metrics.json` and `docs/benchmark/charts/`): Random Forest accuracy 0.9982 / macro F1 0.9245 / binary F1 0.9969 / ROC-AUC 0.9999; Logistic Regression 0.9326 / 0.6171 / 0.8946 / 0.9903; Isolation Forest 0.8510 / 0.6953 / 0.8603. Benchmark models registered as INACTIVE so the synthetic demo model stays active. Live capture is verified via recorded user evidence (capture `CAP-15E4A1DEFE`). Docker build/up/health/down verified on port 8000.
- `npm audit --omit=dev` reports 0 vulnerabilities after upgrading `react-router-dom` to 7.18.8. Full `npm audit` reports 6 dev-only advisories (vitest/vite/tinypool/esbuild, 3 moderate + 3 critical) that require a vitest 5 major upgrade; dev-only, no production exposure. `pip-audit` reports 1 advisory: `pillow 13.0.0` (CVE-2026-137940, no fix available); Pillow is used only by ReportLab PDFs with no untrusted image input. pytest upgraded 8.4.2 → 9.2.0 and setuptools 65.5.0 → 84.2.1.
- Docker image build and run verified locally (public demo mode; port 8000); `docker compose config` validates. GitHub Actions CI passed on GitHub (run 51928126708).
- The original Streamlit app remains legacy only.

## Future improvements

- Install Npcap and verify live capture end-to-end with an authorized interface.
- Add SHAP (optional, if resources allow) or persist richer local explanations.
- Full CIC-IDS2017/UNSW-NB15 evaluation with documented dataset checksums, and a larger UNSW-NB15 sample for training.
- Upgrade `react-router-dom` to 7.x after re-running the browser E2E suite; add `pip-audit` to CI.
- Accessibility audit and a WebKit/Firefox Playwright project.
- PostgreSQL option, external worker queue, and retention/archival tuning for larger deployments.
- Additional protocol decoders (DNS query metadata) for DNS-tunnelling indicators.

## Documentation

- [Architecture](docs/ARCHITECTURE.md)
- [User Guide](docs/USER_GUIDE.md)
- [API Reference](docs/API.md)
- [ML Pipeline](docs/ML_PIPELINE.md)
- [Dataset Guide](docs/DATASET_GUIDE.md)
- [Security](docs/SECURITY.md)
- [Threat Model](docs/THREAT_MODEL.md)
- [Testing](docs/TESTING.md)
- [Live Capture Guide](docs/LIVE_CAPTURE_GUIDE.md)
- [Demo Script](docs/DEMO_SCRIPT.md)
- [Interview Guide](docs/INTERVIEW_GUIDE.md)
- [Release Checklist](RELEASE_CHECKLIST.md)
- [Recovery Report](RECOVERY_REPORT.md) · [Final Report](FINAL_REPORT.md) · [Task Tracker](TASKS.md) · [Development Log](DEVELOPMENT_LOG.md) · [Agent Instructions](AGENTS.md)

## License

MIT License — see [LICENSE](LICENSE). Copyright (c) 2026 Sai Susmitha B.
