# Interview Guide

## Project summary (30 seconds)

NIDS Sentinel is a local AI-powered network intrusion detection and threat intelligence system. It processes network flows from synthetic simulation, CSV datasets, offline PCAP files or authorized passive live capture. A hybrid engine combines Random Forest/Logistic Regression classification, Isolation Forest anomaly detection and configurable rules, then correlates them into a heuristic risk score with local explanations. Results become persistent alerts, incidents, reports and a SOC dashboard — all running on a Windows laptop with free, local tools.

## Architecture explanation

- **Frontend:** React + TypeScript + Vite + Tailwind + Recharts; consumes REST `/api/v1` and SSE `/events`; never fabricates events.
- **Backend:** FastAPI + Pydantic v2 + SQLAlchemy/SQLite; routes → services → models; audit logging; JWT auth with admin/analyst roles.
- **Detection:** shared 23-feature schema v1.0 → supervised + unsupervised + rules → correlation/risk → explainability → persistence.
- **Networking:** flow aggregator used by PCAP and live capture; Scapy parses packets, aggregates bidirectional flows, extracts features, never stores payloads.
- **ML:** scikit-learn pipelines with train-fitted imputer/scaler; leakage-safe split; Joblib model artifacts verified by SHA-256; model registry with activation/rollback and schema compatibility checks.
- **Data:** 17 SQLite tables (flows, predictions, alerts, incidents, models, datasets, training/simulation runs, reports, rules, settings, audit); forward-only migrations.

## Why these ML algorithms?

- **Random Forest:** strong baseline for tabular flow features, handles non-linear relationships and mixed scales, robust to noise, fast CPU training/inference on a student laptop, gives feature importance.
- **Logistic Regression baseline:** fast, interpretable linear comparison; shows if complexity is justified; exact additive local explanations.
- **Isolation Forest:** detects unusual behaviour without labels; trained on benign training flows only and calibrated to a benign score distribution; flags are labelled suspicious anomalies, not confirmed zero-days.
- **No deep learning/LLM:** data is tabular; no GPU; explainability and reproducibility matter more than complexity; no paid APIs.

## How the ML pipeline avoids common mistakes

- Duplicate rows removed before splitting; stratified 60/20/20 split; preprocessing fitted on train only; validation used for threshold sweep/history; test used once.
- Raw IPs, timestamps, flow IDs and labels are not features.
- Missing features stay missing; training-fitted median imputation is explicit and recorded in model metadata; no fake padding.
- Incompatible feature-schema models cannot be activated.
- Synthetic-only training is clearly labelled; synthetic metrics are never presented as real-world performance.
- Risk score documented as heuristic, not calibrated probability.

## Network monitoring explanation

- **Flow aggregation:** packets grouped by bidirectional 5-tuple; idle and active timeouts finalize flows; flow-table cap protects memory; TCP flags, byte/packet counts, inter-arrival stats, duration and packet-size stats produce features.
- **PCAP mode:** validates extension + magic bytes, caps packets/flows, parses with Scapy `PcapReader` from a temporary file that is deleted, aggregates flows, runs detection.
- **Live capture:** passive Scapy `AsyncSniffer` with `store=False`; interface list from Npcap/Scapy; requires admin-enabled setting and explicit authorization; bounded by duration, packet count, idle timeout and flow cap; releases sniffer on stop or server shutdown. Visibility is limited to the chosen interface on the host.
- **Privacy:** metadata only; no payload storage; bounded retention.

## Cybersecurity concepts demonstrated

- Defence in depth (hybrid detection), detection vs prevention, false positives/negatives, alert triage/dedup, incident response lifecycle and evidence handling.
- MITRE ATT&CK context mapping (e.g. Port Scan → T1046 Network Service Discovery; Brute Force → T1110; DoS/DDoS → T1498/T1499; C2-like beaconing → T1071) — contextual associations, not attribution.
- Authentication/authorization: bcrypt, JWT, RBAC, rate limiting, audit logging, strict input validation, secure upload handling, path traversal prevention, security headers, least-privilege analysis.
- Privacy/legal awareness: authorization for monitoring, no payload collection, no offensive tooling.
- Supply-chain/trust: checksum-verified local model artifacts, no untrusted deserialization.

## Likely questions and answers

**Q: Is this a real NIDS or a dashboard?**
A: It is a real detection pipeline. Synthetic, dataset, PCAP and live packets (when Npcap is available) become flows with real features, pass through the trained model, anomaly detector and rules, and produce stored predictions and alerts. The frontend only reads backend data. A demo model is shipped for immediate use; it is trained on synthetic data and labelled as such.

**Q: Why is live capture blocked in the delivery?**
A: The Windows laptop did not have Npcap installed, and the task rules forbid silent privileged installations. Preflight reports `available=false`; the UI explains the fix. The capture code path is covered by mocked tests, and everything else works without Npcap. On a machine with Npcap and authorization it can be verified in minutes.

**Q: How do you know the model is not overfitting or leaking data?**
A: Exact duplicates are removed first; the split is stratified 60/20/20; imputation/scaling are inside pipelines fitted on train only; the validation split is used for threshold analysis, never the test split; metrics are reported with split sizes and dataset identity. On synthetic data, 0.98 accuracy means the synthetic classes are separable — we state that explicitly.

**Q: How do you explain individual predictions?**
A: Forest predictions use an occlusion fallback: replace one feature with its training median and measure the drop in the predicted-class probability. Logistic Regression uses exact coefficient × scaled feature contributions. The UI shows top contributing features, their observed values, triggered rules, risk breakdown and a deterministic evidence sentence, with the method and its limitations. SHAP is not installed to keep the footprint small.

**Q: How is the risk score calculated?**
A: Weighted combination of normalized supervised score, anomaly score, rule score and repetition bonus (defaults 0.45, 0.20, 0.25, 0.10). Missing signals are excluded and weights renormalised. Severity bands: <25 informational, 25–49 low, 50–69 medium, 70–84 high, ≥85 critical. Alert threshold defaults to risk ≥ 40 or malicious verdict. It is heuristic, configurable by admins, and shown with a breakdown.

**Q: How do you prevent alert floods?**
A: Alerts are deduplicated by source IP + category + scope inside a configurable window; repeats increase occurrence count and merge evidence rather than creating new alerts. Alerts also have status workflows and notes for triage.

**Q: What about security of the application itself?**
A: JWT auth, bcrypt, RBAC, rate limits, strict Pydantic schemas, upload caps and magic-byte checks, path containment, security headers, audit logs, restricted CORS, no secrets in repo (`.env` generated and gitignored), no model uploads, checksum-verified model loading. Known limits: local SQLite, in-memory rate limiting/event bus, no MFA, not independently audited.

**Q: What datasets can it use?**
A: Built-in reproducible synthetic datasets, CIC-IDS2017 flow CSVs, UNSW-NB15 (partial adapter with explicit imputation), and custom labeled CSVs with column/label mapping. Large public datasets are never downloaded automatically; official links and instructions are provided.

**Q: What are the main limitations?**
A: Synthetic-trained metrics are not real-world accuracy; live capture verification needs Npcap and authorization; SHAP is not included; UNSW adapter is partial; flow metadata cannot prove auth failures/payload exploits/zero-days; risk/anomaly scores are heuristics; single-node SQLite/in-memory bus; browser E2E/visual review not automated.

**Q: What would you do next?**
A: Install Npcap and verify live capture with an authorized adapter; run a real CIC-IDS2017 evaluation with documented checksum and metrics; add Playwright E2E and accessibility checks; add SHAP or richer explanations; move to PostgreSQL/worker queue for scaling; strengthen response integrations while keeping analyst approval.

**Q: Why not automatic blocking?**
A: False positives can disrupt legitimate services; blocking requires careful authorization and change control. This system is an intrusion detection and analyst-assisted response platform: it recommends actions and records decisions but never blocks IPs, edits firewall rules, isolates hosts or sends traffic.

**Q: How is the frontend kept honest?**
A: Every value comes from stored backend records; empty states are shown when there is no data; data sources are labelled on flows, alerts and the monitoring banner; synthetic-trained models are marked; unavailable metrics show as unavailable; the UI shows limitations and risk disclaimers; no random timers or fabricated events are used for live data.

## Honest discussion points

- The original ~97% accuracy claim was fabricated; it was removed. The delivery demo model's 0.9788 accuracy is measured on its own synthetic test split and is presented with that caveat.
- Live capture is implemented but runtime-verification is blocked here (no Npcap); say this plainly.
- Tests exist and pass (78 backend, 16 frontend, typecheck/lint/build, 46+6 live E2E checks), but there is no automated browser test and the UI was not manually visual-reviewed by the coding agent.
- Not production-ready; it is a functional, explainable, testable local prototype.

## Update (2026-12-26, Phases 1–6)

- React Router upgraded to 7.18.8; `npm audit --omit=dev` now 0 vulnerabilities (6 dev-only remain, vitest toolchain).
- Full CIC-IDS2017 Friday benchmark: Random Forest accuracy 0.9982 / macro F1 0.9245 / binary F1 0.9969 on 703,245 rows; benchmark models registered inactive so the synthetic demo model stays active.
- Live capture runtime evidence recorded (Npcap installed; capture `CAP-15E4A1DEFE`).
- Docker build/up/health/down verified on port 8001; `start.ps1` smoke passed.
- `pip-audit`: only pillow 13.0.0 CVE-2026-137940 (no fix); pytest 9.2.0, setuptools 84.2.1.
- Tests: backend 78, frontend typecheck 0, lint 0, Vitest 16, build passed, Playwright 18/18, live E2E 46/46 + 6/6.
