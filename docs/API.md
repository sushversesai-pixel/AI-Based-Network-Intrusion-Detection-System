# API Reference

Base URL: `http://127.0.0.1:8000/api/v1`

Interactive OpenAPI documentation: <http://127.0.0.1:8000/docs> (also `/redoc`, `/openapi.json`).

## Authentication

- Most endpoints require `Authorization: Bearer <access_token>`.
- Public endpoints: `GET /health`, `GET /meta`, `GET /auth/setup-status`, `POST /auth/setup`, `POST /auth/login`.
- SSE `GET /events` accepts the JWT via `?token=<jwt>` (browsers cannot set headers on EventSource).
- Tokens expire after `NIDS_ACCESS_TOKEN_EXPIRE_MINUTES` (default 720 minutes).
- Roles: `admin` and `analyst`. Admin-only endpoints return `403` for analysts.

Login or setup response:

```json
{"access_token": "...", "token_type": "bearer", "expires_at": "2026-...Z", "user": {"id": 1, "username": "admin", "role": "admin", "...": "..."}}
```

## Common behavior

- Unknown fields in JSON request bodies are rejected (`422`).
- Errors: `{"detail": "message"}`; validation errors add `errors: [{field, message}]`.
- List endpoints support pagination (`page`, `page_size`, often max 100).
- Rate limits apply to auth, training, datasets, simulation, capture, PCAP and reports (in-memory, per client; `429` when exceeded).
- Security headers (`X-Content-Type-Options`, `X-Frame-Options`, `Referrer-Policy`, `Permissions-Policy`) and `Cache-Control: no-store` on API responses are added on every response.

## Endpoints

### Auth and users

| Method | Path | Auth | Description |
|---|---|---|---|
| GET | `/auth/setup-status` | public | Whether first-run setup is required, password policy |
| POST | `/auth/setup` | public (once) | Create the first administrator (409 if already set up) |
| POST | `/auth/login` | public | Login; returns JWT |
| GET | `/auth/me` | user | Current user + password policy |
| PATCH | `/auth/me` | user | Update email/full name |
| POST | `/auth/change-password` | user | Change own password |
| GET | `/users` | admin | List users |
| POST | `/users` | admin | Create analyst/admin user |
| PATCH | `/users/{user_id}` | admin | Update role/active state/profile/password |
| GET | `/users/password-policy` | admin | Password policy object |

### Health, system, events

| Method | Path | Auth | Description |
|---|---|---|---|
| GET | `/health` | public | `{status, app, version, setup_required, model, monitoring}` |
| GET | `/meta` | public | App identity, feature schema (23 features), verdicts, severities, source labels, scenarios, statuses |
| GET | `/system/health` | user | DB status, disk, security config summary, limits, model/training/monitoring/simulation/capture status |
| GET | `/events` | token query | SSE stream (channels: flows, alerts, capture, simulation, training, models, incidents, datasets, reports, settings; heartbeat 15 s) |
| GET | `/logs/audit` | user | Audit log with filters (`search`, `action`, `user`, `level`, `hours`, pagination) |
| GET | `/logs/errors` | admin | Recent in-memory server errors |
| GET | `/knowledge` / `/knowledge/{category}` | user | MITRE-aligned threat knowledge entries |

### Dashboard, traffic, topology

| Method | Path | Auth | Description |
|---|---|---|---|
| GET | `/dashboard/overview` | user | Stored totals, verdict/severity/category/protocol breakdowns, top sources/ports, recent alerts, health |
| GET | `/dashboard/timeseries?hours=` | user | Time-bucketed flow/alert series |
| GET | `/traffic` | user | Paginated/filterable flows (search, source/destination IP, port, protocol, severity, verdict, source, time range, sort) |
| GET | `/traffic/{flow_id}` | user | Flow metadata, features, prediction, triggered rules, explanation, related alerts |
| GET | `/traffic/export` | user | CSV export (bounded by `NIDS_MAX_TRAFFIC_EXPORT_ROWS`) |
| GET | `/topology?hours=&source=` | user | Nodes/edges derived from persisted flows (bounded graph size) |

### Alerts and incidents

| Method | Path | Auth | Description |
|---|---|---|---|
| GET | `/alerts` | user | List/filter/sort alerts (status, severity, verdict, category, search, hours, open_only, sort, order) |
| GET | `/alerts/summary` | user | Counts by status/severity, open totals |
| GET | `/alerts/{id}` | user | Full alert detail: evidence, methods, flow ids, notes, knowledge, investigation steps, recent flows, linked incidents |
| PATCH | `/alerts/{id}` | user | Status transition / assignment / note |
| POST | `/alerts/{id}/notes` | user | Add alert note |
| GET | `/alerts/{id}/triage-options` | user | Allowed transitions for current status |
| GET | `/incidents` | user | List/filter incidents |
| GET | `/incidents/summary` | user | Incident counts |
| GET | `/incidents/meta` | user | Statuses/severities |
| POST | `/incidents` | user | Create incident (optional `alert_ids`) |
| GET | `/incidents/{id}` | user | Detail with alerts, notes, events, MITRE, transitions |
| PATCH | `/incidents/{id}` | user | Update title/description/severity/status/assignee/resolution/recommendations |
| DELETE | `/incidents/{id}` | user | Delete incident |
| POST | `/incidents/{id}/notes` | user | Add incident note |
| POST | `/incidents/{id}/alerts` | user | Link alerts |
| DELETE | `/incidents/{id}/alerts/{alert_id}` | user | Unlink alert |

### Datasets

| Method | Path | Auth | Description |
|---|---|---|---|
| GET | `/datasets` | user | List datasets (pagination), source types |
| POST | `/datasets/synthetic` | user | Generate synthetic dataset `{n, seed, name?, description?}` (200–200,000 rows) |
| POST | `/datasets/upload` | user | Multipart CSV upload with optional `name`, `description`, `source_type`, `label_column`, `column_mapping` (JSON), `label_mapping` (JSON) |
| GET | `/datasets/{id}` | user | Dataset metadata + trained models |
| GET | `/datasets/{id}/preview?limit=` | user | Preview columns/rows |
| POST | `/datasets/{id}/analyze` | user | Run detection pipeline over the dataset (bounded rows) |
| DELETE | `/datasets/{id}` | admin | Delete dataset and stored file |

### Models and training

| Method | Path | Auth | Description |
|---|---|---|---|
| GET | `/models` | user | Model registry, active model summary, algorithms + hyperparameter defaults |
| GET | `/models/active` | user | Active model summary |
| GET | `/models/{id}` | user | Full model detail (metrics, curves, importance, provenance, runs) |
| POST | `/models/{id}/activate` | admin | Activate compatible, checksum-valid model (also rollback) |
| DELETE | `/models/{id}` | admin | Delete non-active model and artifact |
| GET | `/training` | user | Recent training runs + state |
| GET | `/training/state` | user | Current training state |
| POST | `/training` | admin | Start training `{dataset_id, algorithm, hyperparameters}` (`random_forest` or `logistic_regression`) — 202 |
| GET | `/training/{run_id}` | user | Training run progress/logs/status |

Hyperparameters: Random Forest `n_estimators` 10–300, `max_depth` 4–40, `min_samples_leaf` 1–20; Logistic Regression `C` 0.01–100, `max_iter` 100–3000.

### Simulation, capture, PCAP

| Method | Path | Auth | Description |
|---|---|---|---|
| GET | `/simulation/scenarios` | user | Scenarios, defaults, disclaimer |
| GET | `/simulation/state` | user | Active simulation state |
| GET | `/simulation/runs?limit=` | user | Recent simulation runs |
| GET | `/simulation/runs/{run_id}` | user | Run detail (counts, synthetic ground-truth metrics) |
| POST | `/simulation/run` | user | Bounded run `{scenario, records, duration_seconds, rate_per_second, seed, benign_ratio}` — 202 |
| POST | `/simulation/monitor/start` | user | Continuous synthetic monitoring `{scenario, rate_per_second, duration_seconds, benign_ratio}` — 202 |
| POST | `/simulation/stop` | user | Stop active simulation/monitoring (409 if none) |
| GET | `/capture/status` | user | Capture status snapshot, preflight (interfaces, Npcap availability, reason), preferences, limits, last summary, monitoring mode |
| POST | `/capture/preflight?refresh=` | user | Refresh preflight/interface list |
| POST | `/capture/start` | user | Start passive capture `{interface, duration_seconds, max_packets, authorization_confirmed, idle_timeout_seconds?}` — 202; 503 if unavailable, 400 if no authorization |
| POST | `/capture/stop` | user | Stop active capture |
| POST | `/pcap/analyze` | user | Multipart `.pcap/.pcapng/.cap` upload → flows + detection results + alerts |

### Reports, settings, rules

| Method | Path | Auth | Description |
|---|---|---|---|
| GET | `/reports/meta` | user | Report types: `executive`, `traffic`, `threat`, `incidents`, `model`, `simulation`, `capture`, `audit`; formats `pdf`, `csv` |
| GET | `/reports` | user | List reports (filter by type, pagination) |
| POST | `/reports` | user | Generate report `{type, format, title?, hours}` — 201 |
| GET | `/reports/{id}/download` | user | Download file (no-store; audit event) |
| DELETE | `/reports/{id}` | admin | Delete report + file |
| GET | `/settings` | user | All settings, patchable keys/defaults, runtime limits, notes |
| PATCH | `/settings` | admin | Update patchable settings `{patch: {...}}` |
| POST | `/settings/retention/run` | admin | Apply retention policy |
| GET | `/rules` | user | Detection rules |
| PATCH | `/rules/{rule_key}` | admin | Update rule enable/severity/window/params |

## Example: login and fetch alerts (PowerShell)

```powershell
$login = Invoke-RestMethod -Method Post -Uri http://127.0.0.1:8000/api/v1/auth/login `
  -ContentType 'application/json' -Body '{"username":"admin","password":"YourPassword#1"}'
$headers = @{ Authorization = "Bearer $($login.access_token)" }
Invoke-RestMethod -Uri 'http://127.0.0.1:8000/api/v1/alerts?page_size=10' -Headers $headers
```

## Example: SSE stream

```javascript
const es = new EventSource(`/api/v1/events?token=${encodeURIComponent(token)}`);
es.onmessage = (e) => console.log(JSON.parse(e.data)); // {type, ts, data}
```
