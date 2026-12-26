# Demo Script

## Three-minute demonstration

**0:00–0:20 — Start and identity**
- Show the terminal: `setup.ps1` already completed (demo dataset + active Random Forest ready); `start.ps1` starts backend (127.0.0.1:8000) and frontend (127.0.0.1:5173).
- Open the UI. Point out the sidebar (11 areas), active operational mode, backend connection status, active model badge, and tagline **Detect. Analyze. Explain. Respond.**

**0:20–0:50 — Synthetic detection (Mode A)**
- Go to **Simulation Lab → Synthetic traffic**. Choose `guided_demo` / `mixed`, 200–400 records, seed 42. Start run.
- Show live status: records generated, flows processed, benign/suspicious/malicious counts, alerts created, synthetic ground-truth metrics. State clearly: synthetic records, no packets sent, results are synthetic-only.

**0:50–1:30 — Investigate a flow and an alert**
- Open **Live Traffic Monitor**: filter by Severity = High/Critical; open a flow.
- In the flow inspector show: metadata, 23 extracted features, verdict, confidence, anomaly score, risk score breakdown, triggered rules, local explanation (top contributing features + evidence sentence), related alerts, investigation steps.
- Open **Threat Detection**, open the alert. Show severity/risk, data source (synthetic simulation), detection methods, evidence lines, MITRE ATT&CK context (e.g. Port Scan → T1046), triage workflow. Move it to Investigating and add a short note.

**1:30–2:10 — Incident and response**
- From the alert, create an **Incident**. Open it: linked alert, affected assets, recommendations.
- Change status Open → Investigating → Resolved (or Contained), add a note, show the timeline recording transitions.

**2:10–2:40 — Explainability and model intelligence**
- Go to **Model Intelligence**: show active model, test metrics (measured, clearly labelled synthetic-trained), confusion matrix, ROC/PR curves, threshold sweep, global feature importance, training history, model card (checksum, library versions, split sizes, imputation list).

**2:40–3:00 — Reports and limitations**
- Go to **Reports**. Generate an **Executive Security Summary (PDF)** and a **Threat report (CSV)**; download and open.
- Close with honest limits: the demo model is trained on synthetic data; live capture needs Npcap and authorization; risk score is heuristic; flow metadata cannot see payloads or auth logs.

## Five-minute technical explanation

1. **Problem & goal (30 s):** Original project was a Streamlit demo training on random numbers. Goal: a real local NIDS prototype that processes flows, uses genuine ML, persists alerts/incidents, explains decisions, and runs on a student laptop without paid services.
2. **Architecture (45 s):** FastAPI + SQLAlchemy/SQLite backend; React/TS/Vite frontend; SSE live updates; sources: synthetic, CSV, PCAP, passive live capture. Flow: source → flow aggregation → 23-feature extraction → preprocessing → supervised + anomaly + rules → correlation/risk → explainability → persistence → UI/reports. Mention separation of metadata, features, labels and results.
3. **Feature schema & compatibility (30 s):** Versioned schema v1.0, 23 bidirectional-flow features; raw IPs/labels never inputs; shared extraction for synthetic/PCAP/live; missing values stay NaN and are median-imputed inside the training pipeline; feature-schema checks block incompatible models; no fabricated padding.
4. **ML pipeline (45 s):** Random Forest primary + Logistic Regression baseline + Isolation Forest on benign training rows; dedup before split; stratified 60/20/20; preprocessing fitted on train only; validation for curves/threshold sweep; test evaluated once. Metrics (accuracy, balanced accuracy, macro/weighted F1, binary precision/recall/FPR/FNR, ROC-AUC, PR-AUC), measured latency. Model registry: local artifacts, SHA-256 verification, bundle validation, no model uploads.
5. **Hybrid detection & risk (30 s):** Rules: 8 configurable behavioural rules with rolling windows. Correlation combines available signals with configurable weights (0.45/0.20/0.25/0.10), re-normalised when missing. Verdict benign/suspicious/malicious; heuristic risk 0–100 with severity bands; breakdown shown.
6. **Explainability (30 s):** SHAP intentionally omitted for weight; tree models use occlusion fallback (probability drop when a feature is replaced with training median); logistic regression uses exact linear logit contributions. Deterministic evidence-based text; global vs local importance separated; limitations shown. No paid AI API.
7. **Alerting/incidents (30 s):** Dedup by source IP/category/scope within a window; evidence retained; workflow with statuses and notes; incidents with lifecycle, timeline, assets, recommendations; no automatic blocking (detection + analyst-assisted response).
8. **Modes and networking (30 s):** Synthetic (local only), CSV adapters (CIC-IDS2017, UNSW-NB15 partial, custom mapping), PCAP (magic bytes, caps, streaming, no payload retention), live capture (Scapy + Npcap, disabled by default, admin enable, explicit authorization, passive, bounded, cleanup).
9. **Security & quality (20 s):** bcrypt + JWT, RBAC, rate limiting, strict schemas, upload validation, traversal guards, security headers, audit logging, restricted CORS. Tests: 78 backend, 16 frontend, typecheck/lint/build, live E2E (46 + 6 checks), restart persistence. Live capture blocked on this machine due to missing Npcap (mocked tests only) — stated honestly.
10. **Limitations & next steps (20 s):** Synthetic metrics ≠ real-world; no SHAP; live capture needs Npcap + authorization; no browser E2E/visual review; future: real dataset evaluation, Npcap live verification, Playwright tests, TLS/reverse proxy for shared deployment.

## Demo checklist

- [ ] `setup.ps1` ran successfully; active model shown in top bar
- [ ] Simulation run completed with processed count > 0
- [ ] At least one alert exists and its data source is shown
- [ ] Flow inspector shows features, rule evidence, risk breakdown, explanation
- [ ] Incident created with linked alert and timeline
- [ ] PDF + CSV reports download and contain stored data
- [ ] Limitations stated honestly (synthetic metrics, live capture status)

## Update (2026-12-26, Phases 1–6)

- React Router upgraded 6.30.6 → 7.18.8; `npm audit --omit=dev` now 0 vulnerabilities.
- Full CIC-IDS2017 Friday benchmark completed (703,245 rows); metrics and 5 charts in `docs/benchmark/`; two models registered inactive; synthetic demo model stays active.
- Live capture runtime evidence recorded (capture `CAP-15E4A1DEFE`, Wi-Fi, 1,500 packets, 112 flows).
- Docker build/up/health/down verified on port 8001; `start.ps1 -NoBrowser -BackendOnly` smoke passed.
- `pip-audit`: only pillow 13.0.0 CVE-2026-137940 (no fix); pytest 9.2.0, setuptools 84.2.1.
- Playwright 18/18, backend 78, frontend typecheck/lint/Vitest/build all pass.
