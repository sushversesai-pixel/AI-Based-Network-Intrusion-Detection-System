"""Alert triage service: listing, filtering, detail enrichment and status workflow."""
from __future__ import annotations

from datetime import timedelta
from typing import Any

from sqlalchemy import String, cast, func, or_
from sqlalchemy.orm import Session

from ..core.defaults import SEVERITY_ORDER
from ..database.base import utcnow
from ..database.models import Alert, Incident, IncidentAlert, NetworkFlow, Prediction
from ..detection.knowledge import get_knowledge, investigation_steps_for
from .audit import audit

ALERT_STATUSES = ("new", "acknowledged", "investigating", "resolved", "false_positive")
CLOSED_STATUSES = ("resolved", "false_positive")
ALLOWED_TRANSITIONS: dict[str, tuple[str, ...]] = {
    "new": ("acknowledged", "investigating", "resolved", "false_positive"),
    "acknowledged": ("investigating", "resolved", "false_positive", "new"),
    "investigating": ("resolved", "false_positive", "acknowledged"),
    "resolved": ("new", "investigating"),
    "false_positive": ("new", "investigating"),
}
SORT_COLUMNS = {"last_seen_at": Alert.last_seen_at, "created_at": Alert.created_at, "risk_score": Alert.risk_score, "occurrence_count": Alert.occurrence_count}


def alert_to_dict(alert: Alert, *, detail: bool = False) -> dict[str, Any]:
    data: dict[str, Any] = {
        "id": alert.id,
        "created_at": alert.created_at,
        "last_seen_at": alert.last_seen_at,
        "updated_at": alert.updated_at,
        "source": alert.source or "api",
        "category": alert.category,
        "verdict": alert.verdict,
        "severity": alert.severity,
        "risk_score": alert.risk_score,
        "confidence": alert.confidence,
        "src_ip": alert.src_ip,
        "dst_ip": alert.dst_ip,
        "dst_port": alert.dst_port,
        "protocol_name": alert.protocol_name,
        "detection_methods": alert.detection_methods or [],
        "occurrence_count": alert.occurrence_count,
        "status": alert.status,
        "assigned_to": alert.assigned_to,
        "resolved_at": alert.resolved_at,
        "flow_count": len(alert.flow_ids or []),
    }
    if detail:
        data.update(
            {
                "dedup_key": alert.dedup_key,
                "evidence": alert.evidence or [],
                "flow_ids": alert.flow_ids or [],
                "notes": alert.notes or [],
                "knowledge": get_knowledge(alert.category),
            }
        )
    return data


def list_alerts(
    db: Session,
    *,
    status: str | None = None,
    severity: str | None = None,
    verdict: str | None = None,
    category: str | None = None,
    search: str | None = None,
    hours: int | None = None,
    page: int = 1,
    page_size: int = 25,
    sort: str = "last_seen_at",
    order: str = "desc",
    open_only: bool = False,
) -> dict[str, Any]:
    q = db.query(Alert)
    if open_only:
        q = q.filter(Alert.status.notin_(CLOSED_STATUSES))
    if status:
        q = q.filter(Alert.status == status)
    if severity:
        q = q.filter(Alert.severity == severity)
    if verdict:
        q = q.filter(Alert.verdict == verdict)
    if category:
        q = q.filter(Alert.category == category)
    if hours:
        q = q.filter(Alert.last_seen_at >= utcnow() - timedelta(hours=int(hours)))
    if search:
        like = f"%{search.strip()}%"
        q = q.filter(
            or_(
                Alert.src_ip.ilike(like),
                Alert.dst_ip.ilike(like),
                Alert.category.ilike(like),
                Alert.id.ilike(like),
                cast(Alert.dst_port, String).ilike(like),
            )
        )
    total = int(q.count())
    col = SORT_COLUMNS.get(sort, Alert.last_seen_at)
    q = q.order_by(col.asc() if order == "asc" else col.desc())
    page = max(1, int(page))
    page_size = max(1, min(100, int(page_size)))
    rows = q.offset((page - 1) * page_size).limit(page_size).all()
    return {"items": [alert_to_dict(a) for a in rows], "total": total, "page": page, "page_size": page_size}


def alert_counts(db: Session) -> dict[str, Any]:
    by_severity = {sev: 0 for sev in SEVERITY_ORDER}
    by_status = {st: 0 for st in ALERT_STATUSES}
    rows = db.query(Alert.severity, Alert.status, func.count(Alert.id)).group_by(Alert.severity, Alert.status).all()
    open_total = 0
    for sev, st, cnt in rows:
        if sev in by_severity:
            by_severity[sev] += int(cnt)
        if st in by_status:
            by_status[st] += int(cnt)
    open_rows = db.query(Alert.severity, func.count(Alert.id)).filter(Alert.status.notin_(CLOSED_STATUSES)).group_by(Alert.severity).all()
    open_by_severity = {sev: 0 for sev in SEVERITY_ORDER}
    for sev, cnt in open_rows:
        open_by_severity[sev] = int(cnt)
        open_total += int(cnt)
    return {"open_total": open_total, "open_by_severity": open_by_severity, "by_status": by_status, "total": sum(by_status.values())}


def get_alert_detail(db: Session, alert_id: str) -> dict[str, Any] | None:
    alert = db.get(Alert, alert_id)
    if alert is None:
        return None
    data = alert_to_dict(alert, detail=True)
    data["investigation_steps"] = investigation_steps_for(alert.category, [])
    incident_ids = [row[0] for row in db.query(IncidentAlert.incident_id).filter(IncidentAlert.alert_id == alert.id).all()]
    incidents = []
    if incident_ids:
        for inc in db.query(Incident).filter(Incident.id.in_(incident_ids)).all():
            incidents.append({"id": inc.id, "title": inc.title, "status": inc.status, "severity": inc.severity})
    data["incidents"] = incidents
    flow_ids = list(alert.flow_ids or [])
    recent: list[dict[str, Any]] = []
    if flow_ids:
        flow_rows = db.query(NetworkFlow, Prediction).outerjoin(Prediction, Prediction.flow_id == NetworkFlow.id).filter(NetworkFlow.id.in_(flow_ids[-20:])).order_by(NetworkFlow.timestamp.desc()).all()
        for flow, pred in flow_rows:
            recent.append(
                {
                    "flow_id": flow.id,
                    "timestamp": flow.timestamp,
                    "src_ip": flow.src_ip,
                    "dst_ip": flow.dst_ip,
                    "src_port": flow.src_port,
                    "dst_port": flow.dst_port,
                    "protocol_name": flow.protocol_name,
                    "verdict": flow.verdict,
                    "predicted_label": flow.predicted_label,
                    "confidence": flow.confidence,
                    "risk_score": flow.risk_score,
                    "severity": flow.severity,
                    "source": flow.source,
                    "prediction_id": pred.id if pred else None,
                }
            )
    data["recent_flows"] = recent
    return data


def transition_alert(
    db: Session,
    alert: Alert,
    new_status: str,
    *,
    username: str | None,
    note: str | None = None,
    assigned_to: str | None = None,
    ip_address: str | None = None,
) -> Alert:
    if new_status not in ALERT_STATUSES:
        raise ValueError(f"Unknown alert status '{new_status}'. Valid statuses: {', '.join(ALERT_STATUSES)}.")
    allowed = ALLOWED_TRANSITIONS.get(alert.status, ())
    if new_status not in allowed:
        raise ValueError(f"Cannot change alert status from '{alert.status}' to '{new_status}'.")
    if assigned_to is not None:
        assigned_to = assigned_to.strip()[:64] or None
    old_status = alert.status
    now = utcnow()
    notes = list(alert.notes or [])
    if note and note.strip():
        notes.append({"author": username or "system", "ts": now.isoformat(), "text": note.strip()[:2000], "action": f"{old_status} -> {new_status}"})
    alert.notes = notes
    alert.status = new_status
    if assigned_to is not None:
        alert.assigned_to = assigned_to
    elif new_status in ("acknowledged", "investigating") and not alert.assigned_to:
        alert.assigned_to = username
    alert.resolved_at = now if new_status in CLOSED_STATUSES else None
    alert.updated_at = now
    audit(
        db,
        "alert.status_changed",
        user=username,
        entity_type="alert",
        entity_id=alert.id,
        detail={"from": old_status, "to": new_status, "assigned_to": alert.assigned_to, "note": (note or "")[:200]},
        ip_address=ip_address,
    )
    return alert


def add_alert_note(db: Session, alert: Alert, note: str, *, username: str | None) -> Alert:
    text = (note or "").strip()
    if not text:
        raise ValueError("Note must not be empty.")
    if len(text) > 2000:
        raise ValueError("Note must be at most 2000 characters.")
    now = utcnow()
    alert.notes = [*(alert.notes or []), {"author": username or "system", "ts": now.isoformat(), "text": text, "action": "note"}]
    alert.updated_at = now
    audit(db, "alert.note_added", user=username, entity_type="alert", entity_id=alert.id, detail={"length": len(text)})
    return alert
