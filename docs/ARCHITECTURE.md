# Architecture

NIDS Sentinel is a local client-server application:

- **Backend** (FastAPI, Python 3.11) owns data ingestion, flow aggregation, feature extraction, detection, persistence and reporting.
- **Frontend** (React + TypeScript + Vite) is a Security Operations Center (SOC) user interface that consumes backend REST and Server-Sent Events (SSE) only. It never generates security events or fake statistics.

## Module layout

| Path | Responsibility |
|---|---|
| `backend/app/main.py` | App factory, CORS, security headers, error handlers, routers, optional static serving of `frontend/dist` |
| `backend/app/config.py` | `NIDS_*` settings from environment/`.env`; paths; limits; ephemeral/ephemeral warning for JWT secret |
| `backend/app/api/routes/` | `/api/v1` REST endpoints and `/events` SSE stream |
| `backend/app/api/deps.py` | Auth dependencies (`CurrentUser`, `AdminUser`), DB session, client IP |
| `backend/app/core/` | Default settings/rules, in-process event bus, rate limiter, security (bcrypt/JWT), error log |
| `backend/app/database/` | SQLAlchemy models, SQLite session, forward-only migrations |
| `backend/app/detection/` | Feature schema, hybrid engine, rule engine, risk scoring, explainability, MITRE knowledge base |
| `backend/app/ml/` | Synthetic generators, dataset adapters/validation, training pipeline, model registry |
| `backend/app/traffic/` | Flow aggregator, PCAP parser, passive live capture manager |
| `backend/app/services/` | Business logic and serializers (alerts, incidents, datasets, models, reports, settings, simulation, topology, health, audit) |
| `backend/app/reporting/` | ReportLab PDF builder |
| `backend/app/schemas/` | Strict Pydantic request models (`extra="forbid"`) |
| `backend/scripts/` | `bootstrap_demo.py`, `verify_live_e2e.py` |
| `frontend/src/` | Pages, components, contexts (auth, events, theme, toast), lib helpers |

## Processing pipeline

```text
Traffic source
  → ingestion / validation
  → packet processing (PCAP / live capture) or synthetic flow generation / dataset row mapping
  → bidirectional flow aggregation (idle + active timeouts, flow cap)
  → feature extraction (versioned schema v1.0, 23 features)
  → preprocessing inside the fitted pipeline (median imputer, scaler for linear model)
  → supervised classification (Random Forest or Logistic Regression)
  → anomaly detection (Isolation Forest bundled with the active model)
  → rule engine (rolling windows, 8 configurable rules)
  → threat correlation + heuristic risk score (0–100) + severity
  → explainability (local feature contributions + deterministic evidence text)
  → persist flow + prediction (+ deduplicated alert when warranted)
  → SSE events → frontend; reports built later from stored data
```

Every flow record keeps these concepts separate: **flow metadata** (source/destination, ports, protocol, timestamps), **model input features** (23 numeric features), **ground-truth label** (synthetic simulation / labeled dataset only), and **detection results** (verdict, predicted label, confidence, anomaly score, risk, triggered rules, explanation).

## Frontend pages

Overview, Live Traffic Monitor, Threat Detection (alerts + detail), Incident Center (list + detail), Network Topology, Simulation Lab (synthetic / live capture / PCAP tabs), Model Intelligence, Dataset Manager, Reports, System Logs, Settings. Auth page handles first-run admin setup and login.

## Database schema (SQLite)

Tables created by migration `0001_baseline`, plus `0002_alert_source` (adds `alerts.source`):

- `users` — accounts, roles, bcrypt password hashes, active flag.
- `datasets` — metadata, checksum, row/label stats, mapping, validation warnings, stored file path.
- `network_flows` — persisted flow metadata, source label, features (JSON), verdict/risk/severity, optional ground truth.
- `predictions` — one per flow: model id, label, confidence, anomaly info, risk breakdown, triggered rules, explanation, top features.
- `alerts` — deduplicated alerts with `source`, severity, risk, evidence, flow ids, status, notes, occurrence count.
- `incidents`, `incident_alerts`, `incident_notes`, `incident_events` — case management and timeline.
- `detection_rules` — built-in configurable rules (params, severity, window, enabled).
- `simulation_runs` — synthetic bounded/continuous runs, counts, synthetic ground-truth metrics.
- `training_runs`, `models` — training state/logs and model registry metadata/checksum/metrics.
- `reports` — generated report metadata and files in `reports/`.
- `system_settings` — thresholds, weights, retention, simulation/capture defaults, monitoring mode, last capture summary.
- `audit_logs` — security and administrative audit trail.

Timestamps are UTC. Indexes cover flow timestamps/source/verdict, alert dedup/status, and audit actions.

## Data sources

Each flow and alert carries a source label: `synthetic_simulation`, `synthetic_monitoring`, `dataset_analysis`, `pcap_analysis`, `live_capture`, `api`. The UI shows the current monitoring mode and data source prominently.

## Feature schema v1.0 (23 features)

`flow_duration_ms`, `fwd_packet_count`, `bwd_packet_count`, `fwd_byte_count`, `bwd_byte_count`, `min_packet_length`, `max_packet_length`, `avg_packet_length`, `packet_length_std`, `packets_per_second`, `bytes_per_second`, `flow_iat_mean_ms`, `flow_iat_std_ms`, `syn_count`, `ack_count`, `fin_count`, `rst_count`, `connection_completed`, `protocol`, `dest_port_category`, `inbound_outbound_ratio`, `avg_fwd_packet_length`, `avg_bwd_packet_length`.

Raw IP addresses, flow IDs, timestamps and labels are never model inputs. Missing/unavailable values remain `None`/`NaN` and are median-imputed by the training-fitted pipeline (recorded in model metadata) rather than fabricated.

## Hybrid detection and verdicts

- **Supervised:** Random Forest (primary) or Logistic Regression baseline; probability of malicious classes is used as a score.
- **Unsupervised:** Isolation Forest trained on benign training rows only; anomaly score is a percentile rank against the benign reference distribution, with a configurable threshold (default 0.95).
- **Rules:** connection rate, port diversity, abnormal volume, SYN/ACK imbalance, incomplete connections, outbound volume, periodic behaviour, destination diversity.
- **Correlation** (`detection/risk.py`): weights supervised 0.45, anomaly 0.20, rules 0.25, repetition 0.10 (renormalised when a signal is unavailable); verdict `benign`, `suspicious`, or `malicious`; category derived from supervised prediction, rule category hint, or `Unknown Anomaly`.
- **Severity bands:** informational 0–24, low 25–49, medium 50–69, high 70–84, critical 85–100. Alert creation threshold default: risk ≥ 40 or malicious verdict.

The risk score is a heuristic prioritisation score, not a calibrated probability.

## Explainability

- Logistic Regression: exact additive logit contributions (coefficient × scaled value).
- Random Forest: occlusion fallback — drop in predicted-class probability when one feature is replaced with its training median.
- Deterministic templates summarise observed evidence (predicted class, confidence, anomaly score, triggered rules, relevant feature values) plus limitations. No generative AI service is used.

## Real-time communication

`GET /api/v1/events` streams SSE channels (`flows`, `alerts`, `capture`, `simulation`, `training`, `models`, `incidents`, `datasets`, `reports`, `settings`). The event bus uses bounded per-subscriber queues and 15 s heartbeats. The UI reconnects automatically and falls back to periodic REST polling.

## Deployment topology

- Local Windows: backend on `127.0.0.1:8000`, Vite dev server on `127.0.0.1:5173` (proxies `/api`), or built UI served by FastAPI at `127.0.0.1:8000`.
- Optional Docker: multi-stage build (Node builds frontend, Python serves API + static UI); no Docker requirement locally.
- Bind addresses, CORS origins and limits are environment-configurable via `NIDS_*` variables.

## Key design decisions

- Preserve the OpenCode implementation; repair rather than rewrite.
- Flow metadata only — no packet payload storage.
- Models are trained locally and checksum-verified; no untrusted model deserialization.
- Synthetic demo setup is idempotent and separate from the first-run administrator creation.
- Forward-only, idempotent migrations keep existing databases upgradeable.
