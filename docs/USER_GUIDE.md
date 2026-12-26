# User Guide

## 1. Install and start

1. Open PowerShell in the project folder.
2. Run `powershell -NoProfile -ExecutionPolicy Bypass -File .\setup.ps1`.
   - Checks Python 3.10+ and Node 18+.
   - Creates/reuses `.venv`, installs backend and frontend dependencies.
   - Creates `.env` with a random JWT secret if missing.
   - Builds `frontend/dist`.
   - Initializes the SQLite database and, if no active model exists, creates a 4,000-row synthetic demo dataset, trains a Random Forest and activates it.
3. Run `powershell -NoProfile -ExecutionPolicy Bypass -File .\start.ps1`.
4. Open <http://127.0.0.1:5173> (dev server) or <http://127.0.0.1:8000> (built UI served by the API). Press `Ctrl+C` in the start window to stop both services.

Manual fallback: see README "Manual fallback commands".

## 2. First-run setup and roles

- On first visit, the app shows the setup screen. Create the administrator account.
  - Username: 3–32 characters (`A-Z a-z 0-9 _ . -`).
  - Password: at least 10 characters, with lowercase, uppercase and a digit.
- **Administrator:** everything analysts can do, plus user management, system settings, detection rules, training/activation/deletion of models, deletion of datasets and reports, and enabling live capture.
- **Analyst:** investigate alerts and incidents, run simulations, create/upload/analyze datasets, analyze PCAP files, view models/settings/health, generate reports.

## 3. Navigation

| Page | Purpose |
|---|---|
| **Overview** | Stored statistics (flows, verdicts, alerts, incidents), time-range charts, traffic/severity/protocol distributions, top sources/ports, system health. Empty state when no data exists. |
| **Live Traffic Monitor** | Flow table with search, sorting, pagination, filters (IP, port, protocol, severity, date, data source), pause/resume display updates, CSV export, and a flow inspector (metadata, features, detection, rules, explanation, related alerts, investigation steps). Pausing display updates does not stop a capture or simulation. |
| **Threat Detection** | Persistent alert feed with filters/search/sort, dedup roll-ups, alert detail with evidence, detection methods, MITRE context, triage workflow (status transitions, assignment, notes), and "create incident". |
| **Incident Center** | Incidents created from alerts; lifecycle open → investigating → contained → resolved → closed; timeline, notes, affected assets, recommendations, resolution summary. |
| **Network Topology** | Graph built from stored flows with time-range/source/severity/protocol filters, zoom/pan and node details. Simulated data is labelled. |
| **Simulation Lab** | Three tabs: synthetic traffic (bounded and continuous), live capture (passive), PCAP analysis. |
| **Model Intelligence** | Train/compare/activate/roll back models; inspect measured metrics, confusion matrices, ROC/PR curves, threshold sweep, feature importance, training history, provenance. |
| **Dataset Manager** | Generate synthetic datasets, upload CSV datasets with optional mappings, preview data, view class/missing/duplicate stats, analyze datasets, delete (admin). |
| **Reports** | Generate and download PDF/CSV reports for 8 report types; list/filter/delete. |
| **System Logs** | Audit trail, live SSE event buffer, server error log (admin). |
| **Settings** | Thresholds, risk weights, rule enable/severity/params, retention, simulation/capture preferences, users (admin). Shows runtime limits and notes. |

## 4. Operating the four modes

### A. Synthetic traffic (Simulation Lab → Synthetic traffic)
- Choose a scenario (normal browsing/DNS/file transfer, DoS-like, DDoS-like, port-scan-like, brute-force-like, SYN-flood-like, suspicious periodic, unusual outbound, unknown anomaly, mixed, guided demo), number of records (1–5,000), simulated duration, generation rate, seed and benign ratio.
- Start a bounded run, or start continuous synthetic monitoring and stop it later.
- Every synthetic record passes through the real detection pipeline. Ground truth is kept separate and used only to report synthetic TP/TN/FP/FN metrics. No packets are sent on any network.

### B. CSV dataset analysis (Dataset Manager)
- Generate a synthetic dataset or upload a CSV (CIC-IDS2017, UNSW-NB15 partial, or custom with column/label mapping). See `docs/DATASET_GUIDE.md`.
- Click **Analyze** to run the hybrid detector over stored records (row-capped) and persist flows, predictions and alerts labelled `dataset_analysis`.

### C. Offline PCAP analysis (Simulation Lab → PCAP analysis)
- Upload an authorized `.pcap`, `.pcapng` or `.cap` file (size/row/packet/flow caps apply).
- Packets are parsed safely, aggregated into bidirectional flows, converted to features and run through the detector. Packet payloads are never stored.

### D. Live capture (Simulation Lab → Live capture)
- Read `docs/LIVE_CAPTURE_GUIDE.md` first. Disabled by default; requires Npcap and explicit authorization.
- After an admin enables it in Settings, select an interface, set duration/max packets/idle timeout, confirm authorization, and start. Stop manually or wait for limits.
- Only traffic visible to the selected interface on this host is inspected.

## 5. Typical analyst workflow

1. Run a simulation or analyze a dataset/PCAP to populate flows and alerts.
2. Open **Threat Detection**, filter by severity/status, inspect an alert, read the evidence and MITRE context, move status (acknowledge/investigate/resolve/false positive), add notes.
3. Create an **Incident** from one or more related alerts; add notes, update lifecycle status, record a resolution summary.
4. Use **Reports** to export an executive summary, traffic analysis, threat report, incident report, model card, simulation evaluation, capture summary or audit activity as PDF/CSV.
5. If you find false positives, tune thresholds/rules in **Settings** (admin) or upload/retrain a model in **Model Intelligence**.

## 6. Interpreting results

- Every metric in Model Intelligence is measured on a held-out test split of a specific dataset. Synthetic-trained models are clearly labelled.
- "Confidence" is the model's predicted probability, not proof of an attack.
- Anomaly flags mean "unusual compared to the benign baseline", not confirmed zero-day attacks.
- Risk score is a heuristic 0–100 prioritisation value, with a breakdown shown in the flow inspector.
- Flow metadata cannot prove authentication failures or application-layer exploits; validate with host, web, firewall and authentication logs.

## 7. Data and retention

- Data lives in `data/` (SQLite DB, uploaded datasets, samples), models in `models/`, reports in `reports/`; all are gitignored.
- Admin Settings → Data Retention can run retention cleanup using configured day limits for flows, alerts, audit logs, simulations and reports.
- Use the Dataset Manager delete action (admin) to remove stored dataset files.

## 8. Troubleshooting

| Symptom | Action |
|---|---|
| Cannot reach backend / "Connection lost" | Ensure `start.ps1` is running and health at `http://127.0.0.1:8000/api/v1/health` returns `ok`. Check `data/backend.err.log`. |
| Login fails after backend restart | `.env` missing/secret changed. Run `setup.ps1` to create `.env`; existing sessions invalidate when the JWT secret changes. |
| No active model | Run `setup.ps1` or train and activate a model in Model Intelligence (admin). Rules/anomaly still work without a model. |
| Live capture unavailable | Npcap missing or backend not elevated. See `docs/LIVE_CAPTURE_GUIDE.md`. |
| Upload rejected | Check extension, file size, duplicate headers, row limits, and mapping JSON format. |
| Frontend build errors | Run `npm run typecheck` and `npm run lint` in `frontend/`. |
| Port 8000/5173 already in use | Stop the other process or change ports (`NIDS_PORT`, Vite `--port` and proxy target). |
