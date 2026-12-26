"""Dashboard aggregations computed from persisted flows, predictions, alerts and incidents."""
from __future__ import annotations

import math
from datetime import datetime, timedelta, timezone
from typing import Any

from sqlalchemy import func
from sqlalchemy.orm import Session

from ..config import get_settings
from ..database.base import utcnow
from ..database.models import Alert, Incident, ModelRecord, NetworkFlow, Prediction, SimulationRun
from .alert_service import CLOSED_STATUSES, alert_counts, alert_to_dict
from .incident_service import ACTIVE_INCIDENT_STATUSES, incident_counts
from .model_service import active_model_summary
from .settings_service import get_all_settings

MAX_TIMESERIES_ROWS = 200000


def _bucket_minutes(hours: int) -> int:
    if hours <= 1:
        return 1
    if hours <= 4:
        return 5
    if hours <= 12:
        return 10
    if hours <= 48:
        return 30
    if hours <= 168:
        return 120
    return 360


def _utc_epoch(dt: datetime) -> int:
    """Epoch seconds for a naive-UTC timestamp (``.timestamp()`` would apply the local timezone)."""
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return int(dt.timestamp())


def flows_timeseries(db: Session, hours: int = 24) -> dict[str, Any]:
    hours = max(1, min(720, int(hours)))
    now = utcnow().replace(microsecond=0)
    since = now - timedelta(hours=hours)
    step = _bucket_minutes(hours)
    step_seconds = step * 60
    start_epoch = _utc_epoch(since)
    start_epoch -= start_epoch % step_seconds
    buckets: dict[int, dict[str, int]] = {}
    t = start_epoch
    end_epoch = _utc_epoch(now)
    while t <= end_epoch:
        buckets[t] = {"benign": 0, "suspicious": 0, "malicious": 0}
        t += step_seconds

    rows = (
        db.query(NetworkFlow.timestamp, NetworkFlow.verdict)
        .filter(NetworkFlow.timestamp >= since)
        .order_by(NetworkFlow.timestamp.asc())
        .limit(MAX_TIMESERIES_ROWS)
        .all()
    )
    for ts, verdict in rows:
        key = _utc_epoch(ts)
        key -= key % step_seconds
        bucket = buckets.get(key)
        if bucket is not None and verdict in bucket:
            bucket[verdict] += 1
    points = []
    for key in sorted(buckets):
        b = buckets[key]
        points.append(
            {
                "t": datetime.fromtimestamp(key, tz=timezone.utc).isoformat(),
                "benign": b["benign"],
                "suspicious": b["suspicious"],
                "malicious": b["malicious"],
                "total": b["benign"] + b["suspicious"] + b["malicious"],
            }
        )
    return {
        "hours": hours,
        "bucket_minutes": step,
        "points": points,
        "rows_considered": len(rows),
        "truncated": len(rows) >= MAX_TIMESERIES_ROWS,
        "note": "Counts of persisted flows per time bucket in the selected window (UTC).",
    }


def get_overview(db: Session) -> dict[str, Any]:
    now = utcnow()
    since_24h = now - timedelta(hours=24)
    since_7d = now - timedelta(days=7)
    settings = get_all_settings(db)

    total_flows = int(db.query(func.count(NetworkFlow.id)).scalar() or 0)
    flows_24h = int(db.query(func.count(NetworkFlow.id)).filter(NetworkFlow.timestamp >= since_24h).scalar() or 0)
    verdict_total = {v: 0 for v in ("benign", "suspicious", "malicious")}
    for verdict, cnt in db.query(NetworkFlow.verdict, func.count(NetworkFlow.id)).group_by(NetworkFlow.verdict).all():
        if verdict in verdict_total:
            verdict_total[verdict] = int(cnt)
    verdict_24h = {v: 0 for v in ("benign", "suspicious", "malicious")}
    for verdict, cnt in (
        db.query(NetworkFlow.verdict, func.count(NetworkFlow.id)).filter(NetworkFlow.timestamp >= since_24h).group_by(NetworkFlow.verdict).all()
    ):
        if verdict in verdict_24h:
            verdict_24h[verdict] = int(cnt)

    sources = [
        {"source": src, "count": int(cnt)}
        for src, cnt in db.query(NetworkFlow.source, func.count(NetworkFlow.id)).group_by(NetworkFlow.source).order_by(func.count(NetworkFlow.id).desc()).all()
    ]

    alerts = alert_counts(db)
    new_alerts_24h = int(db.query(func.count(Alert.id)).filter(Alert.created_at >= since_24h).scalar() or 0)
    critical_high_open = int(
        db.query(func.count(Alert.id)).filter(Alert.status.notin_(CLOSED_STATUSES), Alert.severity.in_(("high", "critical"))).scalar() or 0
    )

    incidents = incident_counts(db)
    active_model = active_model_summary(db)
    monitoring_mode = settings.get("monitoring_mode") or {}
    capture_prefs = settings.get("capture_preferences") or {}

    try:
        from ..traffic.capture import capture_manager

        capture_status = capture_manager.status()
        capture = {
            "status": capture_status.get("status"),
            "id": capture_status.get("id"),
            "interface": capture_status.get("interface"),
            "packets_seen": capture_status.get("packets_seen"),
            "flows_processed": capture_status.get("flows_processed"),
            "error": capture_status.get("error"),
            "error_code": capture_status.get("error_code"),
        }
    except Exception:  # noqa: BLE001
        capture = {"status": "idle"}

    try:
        from .simulation_service import simulation_state

        sim = simulation_state()
    except Exception:  # noqa: BLE001
        sim = {"active": False}

    last_flow_at = db.query(func.max(NetworkFlow.timestamp)).scalar()
    last_alert_at = db.query(func.max(Alert.last_seen_at)).scalar()
    last_ingested_at = db.query(func.max(NetworkFlow.ingested_at)).scalar()
    latest_model = db.query(ModelRecord).order_by(ModelRecord.created_at.desc()).first()

    top_categories = [
        {"category": cat, "count": int(cnt)}
        for cat, cnt in db.query(Alert.category, func.count(Alert.id))
        .filter(Alert.last_seen_at >= since_7d)
        .group_by(Alert.category)
        .order_by(func.count(Alert.id).desc())
        .limit(6)
        .all()
    ]
    top_sources = [
        {"src_ip": ip, "alerts": int(cnt), "max_risk": round(float(max_risk or 0.0), 1)}
        for ip, cnt, max_risk in db.query(Alert.src_ip, func.count(Alert.id), func.max(Alert.risk_score))
        .filter(Alert.last_seen_at >= since_7d, Alert.src_ip != "dataset")
        .group_by(Alert.src_ip)
        .order_by(func.count(Alert.id).desc())
        .limit(6)
        .all()
    ]
    top_ports = [
        {"dst_port": int(port), "count": int(cnt)}
        for port, cnt in db.query(NetworkFlow.dst_port, func.count(NetworkFlow.id))
        .filter(NetworkFlow.timestamp >= since_24h, NetworkFlow.verdict != "benign", NetworkFlow.src_ip != "dataset")
        .group_by(NetworkFlow.dst_port)
        .order_by(func.count(NetworkFlow.id).desc())
        .limit(6)
        .all()
    ]

    latest_flow_rows = db.query(NetworkFlow).order_by(NetworkFlow.timestamp.desc()).limit(8).all()
    recent_flows = [
        {
            "id": f.id,
            "timestamp": f.timestamp,
            "source": f.source,
            "src_ip": f.src_ip,
            "dst_ip": f.dst_ip,
            "dst_port": f.dst_port,
            "protocol_name": f.protocol_name,
            "verdict": f.verdict,
            "predicted_label": f.predicted_label,
            "confidence": f.confidence,
            "risk_score": f.risk_score,
            "severity": f.severity,
        }
        for f in latest_flow_rows
    ]
    latest_alert_rows = db.query(Alert).order_by(Alert.last_seen_at.desc()).limit(6).all()
    recent_alerts = [alert_to_dict(a) for a in latest_alert_rows]

    last_sim = db.query(SimulationRun).order_by(SimulationRun.started_at.desc()).first()
    last_sim_summary = None
    if last_sim is not None:
        last_sim_summary = {
            "id": last_sim.id,
            "scenario": last_sim.scenario,
            "kind": last_sim.kind,
            "status": last_sim.status,
            "flows_processed": last_sim.flows_processed,
            "alerts_created": last_sim.alerts_created,
            "started_at": last_sim.started_at,
            "completed_at": last_sim.completed_at,
        }

    return {
        "generated_at": now,
        "data_present": total_flows > 0,
        "flows": {
            "total": total_flows,
            "last_24h": flows_24h,
            "verdict_total": verdict_total,
            "verdict_24h": verdict_24h,
            "by_source": sources,
            "last_flow_at": last_flow_at,
            "last_ingested_at": last_ingested_at,
        },
        "alerts": {
            **alerts,
            "new_24h": new_alerts_24h,
            "open_high_or_critical": critical_high_open,
            "last_alert_at": last_alert_at,
        },
        "incidents": incidents,
        "model": active_model,
        "latest_model": {
            "id": latest_model.id,
            "name": latest_model.name,
            "algorithm": latest_model.algorithm,
            "is_active": latest_model.is_active,
            "is_synthetic": latest_model.is_synthetic,
            "f1_macro": (latest_model.metrics or {}).get("f1_macro"),
            "created_at": latest_model.created_at,
        }
        if latest_model is not None
        else None,
        "monitoring_mode": monitoring_mode,
        "simulation": sim,
        "capture": capture,
        "capture_enabled_in_settings": bool(capture_prefs.get("enabled", False)),
        "last_simulation": last_sim_summary,
        "top_categories_7d": top_categories,
        "top_sources_7d": top_sources,
        "top_flagged_ports_24h": top_ports,
        "recent_flows": recent_flows,
        "recent_alerts": recent_alerts,
    }


def _json_safe(value: Any) -> Any:
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def db_counts(db: Session) -> dict[str, int]:
    tables = {
        "users": "users",
        "datasets": "datasets",
        "models": "models",
        "training_runs": "training_runs",
        "network_flows": "network_flows",
        "predictions": "predictions",
        "alerts": "alerts",
        "incidents": "incidents",
        "detection_rules": "detection_rules",
        "simulation_runs": "simulation_runs",
        "audit_logs": "audit_logs",
        "reports": "reports",
    }
    out: dict[str, int] = {}
    from sqlalchemy import text

    for name, table in tables.items():
        try:
            out[name] = int(db.execute(text(f'SELECT COUNT(*) FROM "{table}"')).scalar() or 0)
        except Exception:  # noqa: BLE001
            out[name] = 0
    return out
