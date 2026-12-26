"""Report generation service (PDF + CSV) grounded only in persisted data."""
from __future__ import annotations

import csv
import io
from datetime import timedelta
from pathlib import Path
from typing import Any

from sqlalchemy import func
from sqlalchemy.orm import Session

from ..config import get_settings
from ..core.defaults import SEVERITY_ORDER
from ..database.base import utcnow
from ..database.models import Alert, AuditLog, Incident, ModelRecord, NetworkFlow, Report, SimulationRun, SystemSetting
from ..detection.knowledge import get_knowledge
from ..detection.risk import RISK_DISCLAIMER
from ..detection.types import new_id
from ..reporting.pdf import build_pdf
from .alert_service import CLOSED_STATUSES, alert_counts
from .audit import audit
from .incident_service import incident_counts, incident_to_dict
from .model_service import active_model_summary, model_to_dict
from .settings_service import get_all_settings

REPORT_TYPES = ("executive", "traffic", "threat", "incidents", "model", "simulation", "capture", "audit")
REPORT_FORMATS = ("pdf", "csv")
REPORT_TITLES = {
    "executive": "Executive Security Summary",
    "traffic": "Network Traffic Analysis",
    "threat": "Alert / Threat Report",
    "incidents": "Incident Report",
    "model": "Model Card Report",
    "simulation": "Simulation Evaluation",
    "capture": "Capture Session Summary",
    "audit": "Audit Activity Report",
}


def _csv_cell(value: Any) -> str:
    """Neutralise spreadsheet formula injection in exported CSV cells."""
    if value is None:
        return ""
    if isinstance(value, bool):
        return "yes" if value else "no"
    if isinstance(value, (int, float)):
        return str(value)
    text = str(value)
    if text and text[0] in ("=", "+", "-", "@", "\t", "\r"):
        return "'" + text
    return text


def _to_csv(columns: list[str], rows: list[list[Any]]) -> bytes:
    buffer = io.StringIO()
    writer = csv.writer(buffer, lineterminator="\n")
    writer.writerow(columns)
    for row in rows:
        writer.writerow([_csv_cell(v) for v in row])
    # UTF-8 BOM so Excel opens it cleanly.
    return ("\ufeff" + buffer.getvalue()).encode("utf-8")


def report_to_dict(row: Report) -> dict[str, Any]:
    return {
        "id": row.id,
        "type": row.type,
        "type_label": REPORT_TITLES.get(row.type, row.type),
        "format": row.format,
        "title": row.title,
        "parameters": row.parameters or {},
        "time_from": row.time_from,
        "time_to": row.time_to,
        "data_source": row.data_source,
        "summary": row.summary,
        "file_size_bytes": row.file_size_bytes,
        "created_by": row.created_by,
        "created_at": row.created_at,
    }


def resolve_report_path(row: Report) -> Path:
    settings = get_settings()
    name = Path(row.file_path).name
    if name != row.file_path or ".." in row.file_path:
        raise ValueError("Invalid report file path.")
    path = (settings.reports_path / name).resolve()
    if settings.reports_path.resolve() not in path.parents:
        raise ValueError("Report path escapes the reports directory.")
    if not path.is_file():
        raise FileNotFoundError("Report file is missing from disk.")
    return path


# ---------------------------------------------------------------------------
# Data gathering
# ---------------------------------------------------------------------------
def _collect(db: Session, report_type: str, start, end) -> dict[str, Any]:
    data: dict[str, Any] = {}
    flows_q = db.query(func.count(NetworkFlow.id)).filter(NetworkFlow.timestamp >= start, NetworkFlow.timestamp <= end)
    total_flows = int(flows_q.scalar() or 0)
    verdicts = {v: 0 for v in ("benign", "suspicious", "malicious")}
    for verdict, cnt in (
        db.query(NetworkFlow.verdict, func.count(NetworkFlow.id))
        .filter(NetworkFlow.timestamp >= start, NetworkFlow.timestamp <= end)
        .group_by(NetworkFlow.verdict)
        .all()
    ):
        if verdict in verdicts:
            verdicts[verdict] = int(cnt)
    sources = [
        (src, int(cnt))
        for src, cnt in db.query(NetworkFlow.source, func.count(NetworkFlow.id))
        .filter(NetworkFlow.timestamp >= start, NetworkFlow.timestamp <= end)
        .group_by(NetworkFlow.source)
        .order_by(func.count(NetworkFlow.id).desc())
        .all()
    ]
    alerts = (
        db.query(Alert)
        .filter(Alert.last_seen_at >= start, Alert.last_seen_at <= end)
        .order_by(Alert.risk_score.desc(), Alert.last_seen_at.desc())
        .limit(300)
        .all()
    )
    incident_rows = (
        db.query(Incident)
        .filter(Incident.updated_at >= start, Incident.updated_at <= end)
        .order_by(Incident.created_at.desc())
        .limit(100)
        .all()
    )
    window_flows = db.query(NetworkFlow).filter(NetworkFlow.timestamp >= start, NetworkFlow.timestamp <= end)
    top_ports = [
        [int(port), int(cnt)]
        for port, cnt in window_flows.with_entities(NetworkFlow.dst_port, func.count(NetworkFlow.id))
        .group_by(NetworkFlow.dst_port)
        .order_by(func.count(NetworkFlow.id).desc())
        .limit(15)
        .all()
    ]
    top_sources = [
        [str(ip), int(cnt)]
        for ip, cnt in window_flows.with_entities(NetworkFlow.src_ip, func.count(NetworkFlow.id))
        .group_by(NetworkFlow.src_ip)
        .order_by(func.count(NetworkFlow.id).desc())
        .limit(15)
        .all()
    ]
    protocols = [
        [str(proto or "OTHER"), int(cnt)]
        for proto, cnt in window_flows.with_entities(NetworkFlow.protocol_name, func.count(NetworkFlow.id))
        .group_by(NetworkFlow.protocol_name)
        .order_by(func.count(NetworkFlow.id).desc())
        .limit(12)
        .all()
    ]
    sim_runs = (
        db.query(SimulationRun)
        .filter(SimulationRun.started_at >= start, SimulationRun.started_at <= end)
        .order_by(SimulationRun.started_at.desc())
        .limit(50)
        .all()
    )
    capture_logs = (
        db.query(AuditLog)
        .filter(AuditLog.timestamp >= start, AuditLog.timestamp <= end, AuditLog.action.like("capture.%"))
        .order_by(AuditLog.timestamp.desc())
        .limit(100)
        .all()
    )
    capture_summary_row = db.get(SystemSetting, "last_capture_summary")
    capture_summary = capture_summary_row.value if capture_summary_row is not None and isinstance(capture_summary_row.value, dict) else None
    data.update(
        {
            "total_flows": total_flows,
            "verdicts": verdicts,
            "sources": sources,
            "top_ports": top_ports,
            "top_sources": top_sources,
            "protocols": protocols,
            "sim_runs": sim_runs,
            "capture_logs": capture_logs,
            "capture_summary": capture_summary,
            "alerts": alerts,
            "alert_counts": alert_counts(db),
            "incidents": incident_rows,
            "incident_counts": incident_counts(db),
            "models": db.query(ModelRecord).order_by(ModelRecord.created_at.desc()).limit(10).all(),
            "active_model": active_model_summary(db),
            "settings": get_all_settings(db),
            "audit_logs": (
                db.query(AuditLog).filter(AuditLog.timestamp >= start, AuditLog.timestamp <= end).order_by(AuditLog.timestamp.desc()).limit(500).all()
                if report_type == "audit"
                else []
            ),
        }
    )
    return data


def _fmt_dt(value) -> str:
    return value.strftime("%Y-%m-%d %H:%M:%S UTC") if value else "-"


def _model_row(m: ModelRecord) -> dict[str, Any]:
    d = model_to_dict(m, full=True)
    metrics = d["metrics"] or {}
    return {
        "id": m.id,
        "name": m.name,
        "algorithm": d["algorithm_label"],
        "dataset": m.dataset_name,
        "is_synthetic": m.is_synthetic,
        "is_active": m.is_active,
        "f1_macro": metrics.get("f1_macro"),
        "accuracy": metrics.get("accuracy"),
        "balanced_accuracy": metrics.get("balanced_accuracy"),
        "precision_binary": metrics.get("precision_binary"),
        "recall_binary": metrics.get("recall_binary"),
        "f1_binary": metrics.get("f1_binary"),
        "false_positive_rate": metrics.get("false_positive_rate"),
        "roc_auc": metrics.get("roc_auc"),
        "pr_auc": metrics.get("pr_auc"),
        "sizes": metrics.get("sizes"),
        "per_class": metrics.get("per_class") or [],
        "training_duration_seconds": m.training_duration_seconds,
        "inference_latency_ms": m.inference_latency_ms,
        "feature_schema": m.feature_schema,
        "imputed_features": m.imputed_features or [],
        "notes": m.notes,
        "created_at": m.created_at,
        "created_by": m.created_by,
    }


# ---------------------------------------------------------------------------
# PDF section builders
# ---------------------------------------------------------------------------
def _exec_metric_rows(data: dict[str, Any], start, end) -> list[tuple[str, Any]]:
    v = data["verdicts"]
    ac = data["alert_counts"]
    ic = data["incident_counts"]
    monitoring = (data["settings"].get("monitoring_mode") or {}).get("label", "Unknown")
    active = data["active_model"]
    return [
        ("Report window (UTC)", f"{_fmt_dt(start)}  ->  {_fmt_dt(end)}"),
        ("Flows observed in window", f"{data['total_flows']:,}"),
        ("  Benign / Suspicious / Malicious", f"{v['benign']:,} / {v['suspicious']:,} / {v['malicious']:,}"),
        ("Data sources (flows in window)", ", ".join(f"{s}: {c}" for s, c in data["sources"]) or "No flows in window"),
        ("Alerts last seen in window", f"{len(data['alerts'])} (showing up to 300 highest-risk)"),
        ("Open alerts (all time)", f"{ac['open_total']} ; high/critical open: {ac['open_by_severity'].get('high', 0)} / {ac['open_by_severity'].get('critical', 0)}"),
        ("Open incidents (all time)", f"{ic['open_total']} (open {ic['open']}, investigating {ic['investigating']}, contained {ic['contained']})"),
        ("Monitoring mode at generation", monitoring),
        ("Active model", active.get("label") or "None active"),
    ]


def _sections_for(report_type: str, data: dict[str, Any], start, end, title: str) -> tuple[str, list[dict[str, Any]], str]:
    """Return (subtitle, sections, summary_text)."""
    settings = data["settings"]
    monitoring = settings.get("monitoring_mode") or {}
    limitations = [
        "Risk scores are transparent heuristic prioritisation scores (0-100), not calibrated probabilities of attack.",
        "Model confidence is a predicted class probability, not proof that an attack occurred.",
        "Flow-level detection does not inspect payloads, application logs or authentication telemetry.",
        "Isolation Forest anomalies indicate unusual behaviour relative to learned benign patterns, not confirmed zero-day attacks.",
    ]
    if monitoring.get("is_synthetic"):
        limitations.append("Recent monitoring activity was synthetic. Synthetic results do not establish real-world effectiveness.")
    has_real = any(s in ("live_capture", "pcap_analysis", "dataset_analysis") for s, _ in data["sources"])
    has_syn = any(s in ("synthetic_simulation", "synthetic_monitoring") for s, _ in data["sources"])
    if has_syn and not has_real:
        limitations.append("All flows in this window are synthetic simulation/monitoring traffic.")
    if has_real and has_syn:
        limitations.append("This window mixes synthetic and non-synthetic sources; see the data source breakdown.")

    if report_type == "executive":
        v = data["verdicts"]
        ac = data["alert_counts"]
        sections: list[dict[str, Any]] = [
            {"type": "heading", "text": "Scope and data sources"},
            {"type": "paragraph", "text": f"This report summarizes persisted NIDS Sentinel data between {_fmt_dt(start)} and {_fmt_dt(end)}. It was generated locally from the application database; no external telemetry was used."},
            {"type": "keyvalues", "rows": _exec_metric_rows(data, start, end)},
        ]
        cats = [[c, n] for c, n in db_group(data["alerts"], "category")]
        if cats:
            sections.append({"type": "heading", "text": "Alerts by category (in window, up to 300 sampled)"})
            sections.append({"type": "table", "columns": ["Category", "Alerts"], "rows": cats, "col_widths": [3, 1]})
        top_alerts = data["alerts"][:20]
        if top_alerts:
            sections.append({"type": "heading", "text": "Highest-risk alerts in window"})
            sections.append(
                {
                    "type": "table",
                    "columns": ["ID", "Last seen (UTC)", "Category", "Severity", "Risk", "Source IP", "Status"],
                    "rows": [[a.id, _fmt_dt(a.last_seen_at), a.category, a.severity, round(a.risk_score, 1), a.src_ip, a.status] for a in top_alerts],
                    "col_widths": [1.25, 1.55, 1.25, 0.8, 0.5, 1.2, 0.95],
                }
            )
        if data["incidents"]:
            sections.append({"type": "heading", "text": "Incidents updated in window"})
            sections.append(
                {
                    "type": "table",
                    "columns": ["ID", "Title", "Severity", "Status", "Alerts", "Assigned to", "Updated (UTC)"],
                    "rows": [[i.id, i.title, i.severity, i.status, len(i.alerts or []), i.assigned_to or "-", _fmt_dt(i.updated_at)] for i in data["incidents"][:25]],
                    "col_widths": [1.1, 2.3, 0.7, 0.85, 0.55, 0.9, 1.4],
                }
            )
        sections.append({"type": "heading", "text": "Limitations and interpretation"})
        sections.append({"type": "bullets", "items": limitations + [RISK_DISCLAIMER]})
        summary = f"Executive summary for {_fmt_dt(start)} to {_fmt_dt(end)}: {data['total_flows']} flows (benign {v['benign']}, suspicious {v['suspicious']}, malicious {v['malicious']}); {ac['open_total']} open alert(s); {data['incident_counts']['open_total']} open incident(s)."
        return "Consolidated view of detection activity, alerts and incidents for the selected period.", sections, summary

    if report_type == "threat":
        alerts = data["alerts"]
        by_sev = {s: 0 for s in SEVERITY_ORDER}
        for a in alerts:
            by_sev[a.severity] = by_sev.get(a.severity, 0) + 1
        sections = [
            {"type": "heading", "text": "Alert overview"},
            {"type": "keyvalues", "rows": [("Alerts in window (max 300)", len(alerts)), *[(f"Severity: {s}", by_sev[s]) for s in SEVERITY_ORDER], ("Open alerts (all time)", data["alert_counts"]["open_total"])]},
            {"type": "heading", "text": "Alert table"},
        ]
        if alerts:
            sections.append(
                {
                    "type": "table",
                    "columns": ["ID", "Last seen (UTC)", "Category", "Severity", "Verdict", "Risk", "Conf.", "Source -> Destination", "Status"],
                    "rows": [
                        [
                            a.id,
                            _fmt_dt(a.last_seen_at),
                            a.category,
                            a.severity,
                            a.verdict,
                            round(a.risk_score, 1),
                            f"{a.confidence:.2f}" if a.confidence is not None else "-",
                            f"{a.src_ip} -> {a.dst_ip}:{a.dst_port if a.dst_port is not None else '-'}",
                            a.status,
                        ]
                        for a in alerts[:120]
                    ],
                    "col_widths": [1.15, 1.4, 1.15, 0.7, 0.7, 0.45, 0.45, 1.9, 0.8],
                }
            )
            sections.append({"type": "heading", "text": "Evidence and detection context (top 25)"})
            for a in alerts[:25]:
                k = get_knowledge(a.category)
                sections.append({"type": "heading", "text": f"{a.id} - {a.category} ({a.severity}, risk {a.risk_score:.0f})"})
                sections.append(
                    {
                        "type": "keyvalues",
                        "rows": [
                            ("Endpoints", f"{a.src_ip} -> {a.dst_ip}:{a.dst_port if a.dst_port is not None else '-'} ({a.protocol_name or '-'})"),
                            ("Detection methods", ", ".join(a.detection_methods or []) or "-"),
                            ("Occurrences (deduplicated)", a.occurrence_count),
                            ("MITRE ATT&CK context", "; ".join(f"{t.get('id')} {t.get('name')}" for t in (k.get("mitre_techniques") or [])) or "No mapping"),
                            ("Evidence", "; ".join((a.evidence or [])[:6]) or "-"),
                        ],
                    }
                )
                sections.append({"type": "paragraph", "text": f"Assessment: {k.get('description', '')}"})
        else:
            sections.append({"type": "paragraph", "text": "No alerts were last seen inside the selected window."})
        sections.append({"type": "heading", "text": "Limitations and interpretation"})
        sections.append({"type": "bullets", "items": limitations})
        summary = f"Threat/alert report: {len(alerts)} alert(s) in window; by severity {by_sev}."
        return "Alert details with detection evidence, MITRE ATT&CK context and response guidance.", sections, summary

    if report_type == "incidents":
        incidents = data["incidents"]
        sections = [{"type": "heading", "text": "Incident overview"}]
        ic = data["incident_counts"]
        sections.append({"type": "keyvalues", "rows": [("Incidents updated in window", len(incidents)), ("All-time open", ic["open_total"]), ("All-time total", ic["total"])]})
        if incidents:
            sections.append(
                {
                    "type": "table",
                    "columns": ["ID", "Title", "Severity", "Status", "Alerts", "Assigned to", "Created (UTC)", "Updated (UTC)"],
                    "rows": [[i.id, i.title, i.severity, i.status, len(i.alerts or []), i.assigned_to or "-", _fmt_dt(i.created_at), _fmt_dt(i.updated_at)] for i in incidents[:100]],
                    "col_widths": [1.05, 2.1, 0.7, 0.8, 0.5, 0.85, 1.2, 1.2],
                }
            )
            sections.append({"type": "heading", "text": "Incident case files"})
            for inc in incidents[:25]:
                d = incident_to_dict(inc, detail=True)
                sections.append({"type": "heading", "text": f"{inc.id} - {inc.title}"})
                sections.append(
                    {
                        "type": "keyvalues",
                        "rows": [
                            ("Severity / status", f"{inc.severity} / {inc.status}"),
                            ("Assigned to", inc.assigned_to or "Unassigned"),
                            ("Affected assets", ", ".join(d["affected_assets"]) or "-"),
                            ("Linked alerts", ", ".join(a["id"] + f" ({a['category']})" for a in d["alerts"]) or "-"),
                            ("Resolution summary", inc.resolution_summary or "-"),
                        ],
                    }
                )
                if inc.description:
                    sections.append({"type": "paragraph", "text": f"Description: {inc.description}"})
                if inc.recommendations:
                    sections.append({"type": "paragraph", "text": "Recommendations:"})
                    sections.append({"type": "bullets", "items": list(inc.recommendations)[:12]})
                timeline = [f"{_fmt_dt(e.timestamp)} [{e.event_type}] {e.message} ({e.actor or 'system'})" for e in sorted(inc.events or [], key=lambda e: e.timestamp)][-15:]
                if timeline:
                    sections.append({"type": "paragraph", "text": "Recent timeline:"})
                    sections.append({"type": "bullets", "items": timeline})
                if inc.notes:
                    notes = [f"{_fmt_dt(n.created_at)} {n.author}: {n.note}" for n in sorted(inc.notes, key=lambda n: n.created_at)][-10:]
                    sections.append({"type": "paragraph", "text": "Notes:"})
                    sections.append({"type": "bullets", "items": notes})
        else:
            sections.append({"type": "paragraph", "text": "No incidents were updated inside the selected window."})
        sections.append({"type": "heading", "text": "Limitations and interpretation"})
        sections.append({"type": "bullets", "items": limitations})
        summary = f"Incident report covering {len(incidents)} incident(s) updated in window."
        return "Case files for incidents updated during the selected period, including alerts, notes and timeline.", sections, summary

    if report_type == "model":
        models = data["models"]
        active = data["active_model"]
        sections = [
            {"type": "heading", "text": "Active model"},
            {
                "type": "keyvalues",
                "rows": [
                    ("Model", active.get("label") or "None active"),
                    ("Status", active.get("status")),
                    ("Trained on synthetic data", active.get("is_synthetic")),
                    ("Feature schema", f"{active.get('feature_schema')} (application schema {active.get('schema_version')})" if active.get("id") else "-"),
                    ("Error", active.get("error") or "None"),
                ],
            },
        ]
        for m in models:
            row = _model_row(m)
            sections.append({"type": "heading", "text": f"{row['name']} ({row['id']}){' - ACTIVE' if row['is_active'] else ''}"})
            sections.append(
                {
                    "type": "keyvalues",
                    "rows": [
                        ("Algorithm", row["algorithm"]),
                        ("Dataset", row["dataset"] or "-"),
                        ("Synthetic training data", row["is_synthetic"]),
                        ("Training duration (measured)", f"{row['training_duration_seconds']:.2f} s"),
                        ("Inference latency (measured)", f"{row['inference_latency_ms']:.4f} ms/flow" if row["inference_latency_ms"] is not None else "-"),
                        ("Split sizes (train/val/test)", row["sizes"]),
                        ("Macro F1 / accuracy (test)", f"{row['f1_macro']} / {row['accuracy']}"),
                        ("Binary precision / recall / F1 (test)", f"{row['precision_binary']} / {row['recall_binary']} / {row['f1_binary']}"),
                        ("Binary ROC-AUC / PR-AUC (test)", f"{row['roc_auc']} / {row['pr_auc']}"),
                        ("Binary false positive rate (test)", row["false_positive_rate"]),
                        ("Imputed features", ", ".join(row["imputed_features"]) or "None"),
                        ("Notes", row["notes"] or "-"),
                    ],
                }
            )
            if row["per_class"]:
                sections.append(
                    {
                        "type": "table",
                        "columns": ["Class", "Precision", "Recall", "F1", "Support"],
                        "rows": [[c["label"], c["precision"], c["recall"], c["f1"], c["support"]] for c in row["per_class"]],
                        "col_widths": [2.2, 1, 1, 1, 1],
                    }
                )
        if not models:
            sections.append({"type": "paragraph", "text": "No models have been trained yet. Open Model Intelligence or run scripts/setup.ps1 to train a baseline model."})
        sections.append({"type": "heading", "text": "Interpretation notes"})
        sections.append(
            {
                "type": "bullets",
                "items": [
                    "Metrics are computed on a held-out stratified test split (20%) after removing exact duplicates before splitting.",
                    "The validation split (20%) is used for training history and threshold analysis only; the test split is never used to tune the model.",
                    "Metrics describe the training dataset only. A model trained on synthetic data does not establish real-world effectiveness.",
                    "Isolation Forest anomaly scores are percentile ranks against benign training flows; the default threshold 0.95 is a configuration choice, not a calibrated probability.",
                ]
                + [RISK_DISCLAIMER],
            }
        )
        summary = f"Model card report for {len(models)} model(s); active model: {active.get('label') or 'none'}."
        return "Measured training metrics, dataset context and interpretation notes for trained models.", sections, summary

    if report_type == "traffic":
        v = data["verdicts"]
        sections = [
            {"type": "heading", "text": "Traffic analysis scope"},
            {
                "type": "paragraph",
                "text": f"Flow metadata recorded between {_fmt_dt(start)} and {_fmt_dt(end)}. Only stored flow features are summarized; packet payloads are never retained.",
            },
            {
                "type": "keyvalues",
                "rows": [
                    ("Flows analyzed in window", f"{data['total_flows']:,}"),
                    ("Benign / Suspicious / Malicious", f"{v['benign']:,} / {v['suspicious']:,} / {v['malicious']:,}"),
                    ("Data sources", ", ".join(f"{s}: {c}" for s, c in data["sources"]) or "No flows in window"),
                ],
            },
            {"type": "heading", "text": "Protocol distribution"},
        ]
        if data["protocols"]:
            sections.append({"type": "table", "columns": ["Protocol", "Flows"], "rows": data["protocols"], "col_widths": [3, 1]})
        else:
            sections.append({"type": "paragraph", "text": "No flows were recorded in the selected window."})
        sections.append({"type": "heading", "text": "Most frequently targeted destination ports"})
        if data["top_ports"]:
            sections.append({"type": "table", "columns": ["Destination port", "Flows"], "rows": data["top_ports"], "col_widths": [3, 1]})
        else:
            sections.append({"type": "paragraph", "text": "No destination port data in the selected window."})
        sections.append({"type": "heading", "text": "Most active source IP addresses"})
        if data["top_sources"]:
            sections.append({"type": "table", "columns": ["Source IP", "Flows"], "rows": data["top_sources"], "col_widths": [3, 1]})
        else:
            sections.append({"type": "paragraph", "text": "No source IP data in the selected window."})
        sections.append({"type": "heading", "text": "Limitations and interpretation"})
        sections.append(
            {
                "type": "bullets",
                "items": limitations
                + [
                    RISK_DISCLAIMER,
                    "IP addresses are summarized from stored flow metadata only; device ownership and physical topology are not inferred.",
                ],
            }
        )
        summary = (
            f"Traffic analysis for {_fmt_dt(start)} to {_fmt_dt(end)}: {data['total_flows']} flows "
            f"(benign {v['benign']}, suspicious {v['suspicious']}, malicious {v['malicious']})."
        )
        return "Flow volume, protocol, port and source-IP distribution for the selected period.", sections, summary

    if report_type == "simulation":
        runs = data["sim_runs"]
        total_generated = sum(int(r.records_generated or 0) for r in runs)
        total_processed = sum(int(r.flows_processed or 0) for r in runs)
        total_alerts = sum(int(r.alerts_created or 0) for r in runs)
        sections = [
            {"type": "heading", "text": "Simulation evaluation overview"},
            {
                "type": "paragraph",
                "text": "Synthetic simulation runs started inside the selected window. Ground-truth labels are generated with the synthetic records and kept separate from model input features.",
            },
            {
                "type": "keyvalues",
                "rows": [
                    ("Simulation runs in window", len(runs)),
                    ("Records generated", f"{total_generated:,}"),
                    ("Flows processed", f"{total_processed:,}"),
                    ("Alerts created", f"{total_alerts:,}"),
                ],
            },
        ]
        if runs:
            sections.append({"type": "heading", "text": "Run results against synthetic ground truth"})
            sections.append(
                {
                    "type": "table",
                    "columns": ["Run", "Scenario", "Kind", "Status", "Records", "TP", "TN", "FP", "FN", "Alerts", "Started (UTC)"],
                    "rows": [
                        [
                            r.id,
                            r.scenario,
                            r.kind,
                            r.status,
                            r.records_generated,
                            r.true_positive,
                            r.true_negative,
                            r.false_positive,
                            r.false_negative,
                            r.alerts_created,
                            _fmt_dt(r.started_at),
                        ]
                        for r in runs
                    ],
                    "col_widths": [1.2, 1.0, 0.75, 0.8, 0.55, 0.45, 0.45, 0.45, 0.45, 0.55, 1.3],
                }
            )
        else:
            sections.append({"type": "paragraph", "text": "No simulation runs were started inside the selected window."})
        sections.append({"type": "heading", "text": "Limitations and interpretation"})
        sections.append(
            {
                "type": "bullets",
                "items": limitations
                + [
                    "Simulation results measure the pipeline against synthetic ground truth only; they do not establish real-world detection effectiveness.",
                    "Positive = any non-Benign synthetic scenario label; predicted positive = flow verdict suspicious or malicious.",
                ],
            }
        )
        summary = f"Simulation evaluation covering {len(runs)} run(s); flows processed {total_processed:,}; alerts created {total_alerts:,}."
        return "Synthetic run outcomes compared with synthetic ground truth, with measured counts per run.", sections, summary

    if report_type == "capture":
        cap = data.get("capture_summary") or {}
        cap_logs = data.get("capture_logs") or []
        live_flows = next((c for s, c in data["sources"] if s == "live_capture"), 0)
        sections = [
            {"type": "heading", "text": "Capture session summary"},
            {
                "type": "paragraph",
                "text": "Passive, read-only live capture sessions recorded by the application. Only flow metadata is retained; packet payloads are never stored.",
            },
            {
                "type": "keyvalues",
                "rows": [
                    ("Live-capture flows in window", f"{live_flows:,}"),
                    ("Capture audit events in window", len(cap_logs)),
                    ("Most recent session", cap.get("id") or "None recorded"),
                    ("Most recent session status", cap.get("status") or "-"),
                    ("Most recent interface", cap.get("interface") or "-"),
                    ("Most recent packets seen", f"{int(cap.get('packets_seen') or 0):,}"),
                    ("Most recent flows processed", f"{int(cap.get('flows_processed') or 0):,}"),
                    (
                        "Most recent detections (benign / suspicious / malicious)",
                        f"{int(cap.get('benign') or 0)} / {int(cap.get('suspicious') or 0)} / {int(cap.get('malicious') or 0)}",
                    ),
                    ("Most recent stop reason", cap.get("stop_reason") or "-"),
                    ("Most recent error", cap.get("error") or "None"),
                ],
            },
        ]
        if cap_logs:
            sections.append({"type": "heading", "text": "Capture audit events in window"})
            sections.append(
                {
                    "type": "table",
                    "columns": ["Timestamp (UTC)", "Action", "User", "Entity", "Level", "Detail"],
                    "rows": [
                        [
                            _fmt_dt(l.timestamp),
                            l.action,
                            l.user or "system",
                            f"{l.entity_type or '-'}:{l.entity_id or '-'}",
                            l.level,
                            "; ".join(f"{k}={v}" for k, v in list((l.detail or {}).items())[:4])[:160],
                        ]
                        for l in cap_logs
                    ],
                    "col_widths": [1.25, 1.0, 0.7, 1.3, 0.55, 2.2],
                }
            )
        else:
            sections.append({"type": "paragraph", "text": "No capture sessions were recorded in the selected window."})
        sections.append({"type": "heading", "text": "Limitations and interpretation"})
        sections.append(
            {
                "type": "bullets",
                "items": limitations
                + [
                    "Live capture observes only traffic visible to the selected interface on this host; it does not see all traffic on a switched network.",
                    "Sessions run only after explicit authorization confirmation and stop at the configured duration or packet limit.",
                ],
            }
        )
        summary = f"Capture session summary: live-capture flows in window {live_flows:,}; capture events {len(cap_logs)}; latest status {cap.get('status') or 'none'}."
        return "Summary of passive live-capture sessions, limits and live-capture flow activity.", sections, summary

    if report_type == "audit":
        logs = data["audit_logs"]
        sections = [
            {"type": "heading", "text": "Audit activity overview"},
            {"type": "keyvalues", "rows": [("Audit entries in window (max 500)", len(logs)), ("Window start (UTC)", _fmt_dt(start)), ("Window end (UTC)", _fmt_dt(end))]},
            {"type": "heading", "text": "Activity log"},
        ]
        if logs:
            sections.append(
                {
                    "type": "table",
                    "columns": ["Timestamp (UTC)", "User", "Action", "Entity", "Level", "Detail"],
                    "rows": [
                        [
                            _fmt_dt(l.timestamp),
                            l.user or "system",
                            l.action,
                            f"{l.entity_type or '-'}:{l.entity_id or '-'}",
                            l.level,
                            "; ".join(f"{k}={v}" for k, v in list((l.detail or {}).items())[:4])[:160],
                        ]
                        for l in logs[:300]
                    ],
                    "col_widths": [1.25, 0.75, 1.25, 1.25, 0.55, 2.2],
                }
            )
        else:
            sections.append({"type": "paragraph", "text": "No audit entries were recorded in the selected window."})
        summary = f"Audit report with {len(logs)} entries in window."
        return "Authentication, administrative and detection-related activity recorded in the audit log.", sections, summary

    raise ValueError(f"Unsupported report type '{report_type}'.")


def db_group(alerts: list[Alert], attr: str) -> list[tuple[str, int]]:
    counts: dict[str, int] = {}
    for a in alerts:
        key = str(getattr(a, attr) or "Unknown")
        counts[key] = counts.get(key, 0) + 1
    return sorted(counts.items(), key=lambda kv: -kv[1])


# ---------------------------------------------------------------------------
# CSV builders
# ---------------------------------------------------------------------------
def _csv_for(report_type: str, data: dict[str, Any], start, end) -> tuple[list[str], list[list[Any]], str]:
    if report_type == "executive":
        rows = [[k, str(v)] for k, v in _exec_metric_rows(data, start, end)]
        return ["metric", "value"], rows, f"Executive summary metrics for {_fmt_dt(start)} to {_fmt_dt(end)}."
    if report_type == "threat":
        rows = [
            [
                a.id,
                _fmt_dt(a.created_at),
                _fmt_dt(a.last_seen_at),
                a.category,
                a.severity,
                a.verdict,
                a.risk_score,
                a.confidence,
                a.src_ip,
                a.dst_ip,
                a.dst_port,
                a.protocol_name,
                a.status,
                a.occurrence_count,
                ", ".join(a.detection_methods or []),
            ]
            for a in data["alerts"]
        ]
        return (
            ["alert_id", "created_at_utc", "last_seen_at_utc", "category", "severity", "verdict", "risk_score", "confidence", "src_ip", "dst_ip", "dst_port", "protocol", "status", "occurrence_count", "detection_methods"],
            rows,
            f"Alert export with {len(rows)} alert(s) in window.",
        )
    if report_type == "incidents":
        rows = []
        for inc in data["incidents"]:
            d = incident_to_dict(inc, detail=True)
            rows.append(
                [
                    inc.id,
                    inc.title,
                    inc.severity,
                    inc.status,
                    inc.assigned_to or "",
                    _fmt_dt(inc.created_at),
                    _fmt_dt(inc.updated_at),
                    _fmt_dt(inc.resolved_at),
                    len(inc.alerts or []),
                    ", ".join(a["id"] for a in d["alerts"]),
                    ", ".join(d["categories"]),
                    ", ".join(d["affected_assets"]),
                    inc.description or "",
                    inc.resolution_summary or "",
                ]
            )
        return (
            ["incident_id", "title", "severity", "status", "assigned_to", "created_at_utc", "updated_at_utc", "resolved_at_utc", "alert_count", "alert_ids", "categories", "affected_assets", "description", "resolution_summary"],
            rows,
            f"Incident export with {len(rows)} incident(s) in window.",
        )
    if report_type == "model":
        rows = []
        for m in data["models"]:
            r = _model_row(m)
            rows.append(
                [
                    r["id"],
                    r["name"],
                    r["algorithm"],
                    r["dataset"] or "",
                    r["is_synthetic"],
                    r["is_active"],
                    r["f1_macro"],
                    r["accuracy"],
                    r["balanced_accuracy"],
                    r["precision_binary"],
                    r["recall_binary"],
                    r["f1_binary"],
                    r["false_positive_rate"],
                    r["roc_auc"],
                    r["pr_auc"],
                    r["training_duration_seconds"],
                    r["inference_latency_ms"],
                    _fmt_dt(r["created_at"]),
                    r["notes"] or "",
                ]
            )
        return (
            ["model_id", "name", "algorithm", "dataset", "is_synthetic", "is_active", "f1_macro", "accuracy", "balanced_accuracy", "precision_binary", "recall_binary", "f1_binary", "false_positive_rate", "roc_auc", "pr_auc", "training_duration_s", "inference_latency_ms_per_flow", "created_at_utc", "notes"],
            rows,
            f"Model metrics export for {len(rows)} model(s).",
        )
    if report_type == "audit":
        rows = [
            [_fmt_dt(l.timestamp), l.user or "system", l.action, l.entity_type or "", l.entity_id or "", l.level, "; ".join(f"{k}={v}" for k, v in (l.detail or {}).items())]
            for l in data["audit_logs"]
        ]
        return ["timestamp_utc", "user", "action", "entity_type", "entity_id", "level", "detail"], rows, f"Audit export with {len(rows)} entries in window."
    if report_type == "traffic":
        v = data["verdicts"]
        rows = [
            ["Flows total", str(data["total_flows"])],
            ["Benign flows", str(v["benign"])],
            ["Suspicious flows", str(v["suspicious"])],
            ["Malicious flows", str(v["malicious"])],
        ]
        rows.extend([f"Data source: {s}", str(c)] for s, c in data["sources"])
        rows.extend([f"Protocol: {proto}", str(c)] for proto, c in data["protocols"])
        rows.extend([f"Top destination port: {port}", str(c)] for port, c in data["top_ports"])
        rows.extend([f"Top source IP: {ip}", str(c)] for ip, c in data["top_sources"])
        return ["metric", "value"], rows, f"Traffic analysis export for {_fmt_dt(start)} to {_fmt_dt(end)}: {data['total_flows']} flows."
    if report_type == "simulation":
        rows = [
            [
                r.id,
                r.scenario,
                r.kind,
                r.status,
                r.records_generated,
                r.flows_processed,
                r.benign_count,
                r.suspicious_count,
                r.malicious_count,
                r.true_positive,
                r.true_negative,
                r.false_positive,
                r.false_negative,
                r.alerts_created,
                _fmt_dt(r.started_at),
            ]
            for r in data["sim_runs"]
        ]
        return (
            ["run_id", "scenario", "kind", "status", "records_generated", "flows_processed", "benign", "suspicious", "malicious", "true_positive", "true_negative", "false_positive", "false_negative", "alerts_created", "started_at_utc"],
            rows,
            f"Simulation evaluation export for {len(rows)} run(s) against synthetic ground truth.",
        )
    if report_type == "capture":
        rows = [
            [_fmt_dt(l.timestamp), l.action, l.user or "system", l.entity_type or "", l.entity_id or "", l.level, "; ".join(f"{k}={v}" for k, v in (l.detail or {}).items())]
            for l in data["capture_logs"]
        ]
        return ["timestamp_utc", "action", "user", "entity_type", "entity_id", "level", "detail"], rows, f"Capture session audit export with {len(rows)} event(s) in window."
    raise ValueError(f"Unsupported report type '{report_type}'.")


# ---------------------------------------------------------------------------
# Entry points
# ---------------------------------------------------------------------------
def generate_report(
    db: Session,
    *,
    report_type: str,
    fmt: str = "pdf",
    title: str | None = None,
    hours: int = 24,
    username: str | None = None,
    ip_address: str | None = None,
) -> Report:
    if report_type not in REPORT_TYPES:
        raise ValueError(f"Unknown report type '{report_type}'. Valid types: {', '.join(REPORT_TYPES)}.")
    if fmt not in REPORT_FORMATS:
        raise ValueError(f"Unknown report format '{fmt}'. Valid formats: {', '.join(REPORT_FORMATS)}.")
    if isinstance(hours, bool) or not isinstance(hours, (int, float)):
        raise ValueError("hours must be a number.")
    hours = int(hours)
    if not 1 <= hours <= 24 * 90:
        raise ValueError("hours must be between 1 and 2160.")
    end = utcnow()
    start = end - timedelta(hours=hours)
    data = _collect(db, report_type, start, end)
    settings = get_settings()
    settings.reports_path.mkdir(parents=True, exist_ok=True)
    report_id = new_id("REP")
    display_title = (title or "").strip()[:200] or REPORT_TITLES[report_type]
    filename = f"{report_id}.{fmt}"
    path = (settings.reports_path / filename).resolve()
    if settings.reports_path.resolve() not in path.parents:
        raise ValueError("Invalid report path.")
    monitoring = data["settings"].get("monitoring_mode") or {}
    data_source = " / ".join(f"{s} ({c})" for s, c in data["sources"]) or "none"
    if monitoring.get("mode") not in (None, "idle"):
        data_source += f" | mode: {monitoring.get('mode')}"

    if fmt == "pdf":
        subtitle, sections, summary = _sections_for(report_type, data, start, end, display_title)
        metadata = [
            ("Report ID", report_id),
            ("Generated at (UTC)", end.strftime("%Y-%m-%d %H:%M:%S")),
            ("Generated by", username or "system"),
            ("Data window (UTC)", f"{start.strftime('%Y-%m-%d %H:%M:%S')} to {end.strftime('%Y-%m-%d %H:%M:%S')} ({hours}h)"),
            ("Data source(s)", data_source),
            ("Application", "NIDS Sentinel 1.0.0 - local deployment"),
        ]
        build_pdf(title=display_title, subtitle=subtitle, metadata=metadata, sections=sections, output_path=str(path))
    else:
        columns, rows, summary = _csv_for(report_type, data, start, end)
        path.write_bytes(_to_csv(columns, rows))

    row = Report(
        id=report_id,
        type=report_type,
        format=fmt,
        title=display_title,
        parameters={"hours": hours, "report_type": report_type},
        time_from=start,
        time_to=end,
        data_source=data_source[:120],
        summary=summary[:2000],
        file_path=filename,
        file_size_bytes=path.stat().st_size,
        created_by=username,
        created_at=end,
    )
    db.add(row)
    audit(db, "report.generated", user=username, entity_type="report", entity_id=report_id, detail={"type": report_type, "format": fmt, "hours": hours, "size_bytes": row.file_size_bytes}, ip_address=ip_address)
    db.commit()
    db.refresh(row)
    return row


def list_reports(db: Session, *, report_type: str | None = None, page: int = 1, page_size: int = 25) -> dict[str, Any]:
    q = db.query(Report)
    if report_type:
        q = q.filter(Report.type == report_type)
    total = int(q.count())
    page = max(1, int(page))
    page_size = max(1, min(100, int(page_size)))
    rows = q.order_by(Report.created_at.desc()).offset((page - 1) * page_size).limit(page_size).all()
    return {"items": [report_to_dict(r) for r in rows], "total": total, "page": page, "page_size": page_size}


def delete_report(db: Session, row: Report, *, username: str | None, ip_address: str | None = None) -> None:
    try:
        path = resolve_report_path(row)
        path.unlink()
    except (ValueError, FileNotFoundError):
        pass
    detail = {"type": row.type, "format": row.format, "title": row.title}
    db.delete(row)
    audit(db, "report.deleted", user=username, entity_type="report", entity_id=row.id, detail=detail, ip_address=ip_address)
    db.commit()
