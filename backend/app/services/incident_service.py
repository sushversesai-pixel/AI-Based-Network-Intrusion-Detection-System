"""Incident management: case creation from alerts, workflow, notes, linking and timeline."""
from __future__ import annotations

from datetime import timedelta
from typing import Any

from sqlalchemy import func, or_
from sqlalchemy.orm import Session

from ..core.defaults import SEVERITY_ORDER
from ..database.base import utcnow
from ..database.models import Alert, Incident, IncidentAlert, IncidentEvent, IncidentNote
from ..detection.knowledge import get_knowledge, investigation_steps_for
from ..detection.types import new_id
from .alert_service import CLOSED_STATUSES, alert_to_dict
from .audit import audit

INCIDENT_STATUSES = ("open", "investigating", "contained", "resolved", "closed")
INCIDENT_SEVERITIES = ("low", "medium", "high", "critical")
ACTIVE_INCIDENT_STATUSES = ("open", "investigating", "contained")
INCIDENT_TRANSITIONS: dict[str, tuple[str, ...]] = {
    "open": ("investigating", "contained", "resolved", "closed"),
    "investigating": ("contained", "resolved", "closed", "open"),
    "contained": ("investigating", "resolved", "closed"),
    "resolved": ("investigating", "closed"),
    "closed": ("resolved", "investigating"),
}
MAX_LINKED_ALERTS = 200
MAX_NOTES = 500


def _severity_rank(sev: str) -> int:
    return SEVERITY_ORDER.index(sev) if sev in SEVERITY_ORDER else 0


def _recompute_assets(incident: Incident) -> None:
    assets: list[str] = []
    for alert in incident.alerts:
        for ip in (alert.src_ip, alert.dst_ip):
            if ip and ip not in assets and ip != "dataset":
                assets.append(ip)
    incident.affected_assets = assets[:50]


def _recommendations_for(alerts: list[Alert], existing: list[str] | None = None) -> list[str]:
    categories: list[str] = []
    for alert in alerts:
        if alert.category not in categories:
            categories.append(alert.category)
    recs = [r for r in (existing or []) if r]
    for cat in categories:
        for step in investigation_steps_for(cat, None):
            if step not in recs:
                recs.append(step)
    return recs[:15]


def incident_to_dict(incident: Incident, *, detail: bool = False) -> dict[str, Any]:
    alerts = list(incident.alerts or [])
    categories: list[str] = []
    for a in alerts:
        if a.category not in categories:
            categories.append(a.category)
    data: dict[str, Any] = {
        "id": incident.id,
        "title": incident.title,
        "description": incident.description,
        "severity": incident.severity,
        "status": incident.status,
        "assigned_to": incident.assigned_to,
        "affected_assets": incident.affected_assets or [],
        "recommendations": incident.recommendations or [],
        "resolution_summary": incident.resolution_summary,
        "created_by": incident.created_by,
        "created_at": incident.created_at,
        "updated_at": incident.updated_at,
        "resolved_at": incident.resolved_at,
        "alert_count": len(alerts),
        "categories": categories,
        "is_open": incident.status in ACTIVE_INCIDENT_STATUSES,
    }
    if detail:
        data["alerts"] = [alert_to_dict(a) for a in sorted(alerts, key=lambda a: a.last_seen_at, reverse=True)]
        data["notes"] = [
            {"id": n.id, "author": n.author, "note": n.note, "created_at": n.created_at}
            for n in sorted(incident.notes or [], key=lambda n: n.created_at)
        ]
        data["events"] = [
            {"id": e.id, "timestamp": e.timestamp, "event_type": e.event_type, "message": e.message, "actor": e.actor}
            for e in sorted(incident.events or [], key=lambda e: e.timestamp)
        ]
        mitre = []
        for cat in categories:
            k = get_knowledge(cat)
            for t in k.get("mitre_techniques") or []:
                if t not in mitre:
                    mitre.append(t)
        data["mitre_techniques"] = mitre
        data["available_transitions"] = list(INCIDENT_TRANSITIONS.get(incident.status, ()))
    return data


def _event(incident: Incident, event_type: str, message: str, actor: str | None) -> None:
    incident.events.append(IncidentEvent(timestamp=utcnow(), event_type=event_type, message=message, actor=actor))


def list_incidents(
    db: Session,
    *,
    status: str | None = None,
    severity: str | None = None,
    search: str | None = None,
    open_only: bool = False,
    page: int = 1,
    page_size: int = 25,
) -> dict[str, Any]:
    q = db.query(Incident)
    if open_only:
        q = q.filter(Incident.status.in_(ACTIVE_INCIDENT_STATUSES))
    if status:
        q = q.filter(Incident.status == status)
    if severity:
        q = q.filter(Incident.severity == severity)
    if search:
        like = f"%{search.strip()}%"
        q = q.filter(or_(Incident.title.ilike(like), Incident.description.ilike(like), Incident.id.ilike(like)))
    total = int(q.count())
    page = max(1, int(page))
    page_size = max(1, min(100, int(page_size)))
    rows = q.order_by(Incident.created_at.desc()).offset((page - 1) * page_size).limit(page_size).all()
    return {"items": [incident_to_dict(r) for r in rows], "total": total, "page": page, "page_size": page_size}


def incident_counts(db: Session) -> dict[str, Any]:
    counts = {st: 0 for st in INCIDENT_STATUSES}
    for status, cnt in db.query(Incident.status, func.count(Incident.id)).group_by(Incident.status).all():
        if status in counts:
            counts[status] = int(cnt)
    counts["open_total"] = sum(counts[s] for s in ACTIVE_INCIDENT_STATUSES)
    counts["total"] = sum(counts[s] for s in INCIDENT_STATUSES)
    return counts


def get_incident_detail(db: Session, incident_id: str) -> dict[str, Any] | None:
    incident = db.get(Incident, incident_id)
    if incident is None:
        return None
    return incident_to_dict(incident, detail=True)


def create_incident(
    db: Session,
    *,
    title: str,
    description: str | None,
    severity: str,
    alert_ids: list[str] | None,
    assigned_to: str | None,
    username: str | None,
    ip_address: str | None = None,
) -> Incident:
    clean_title = (title or "").strip()
    if len(clean_title) < 3:
        raise ValueError("Incident title must be at least 3 characters long.")
    if len(clean_title) > 200:
        raise ValueError("Incident title must be at most 200 characters long.")
    if severity not in INCIDENT_SEVERITIES:
        raise ValueError(f"Severity must be one of: {', '.join(INCIDENT_SEVERITIES)}.")
    ids = list(dict.fromkeys(alert_ids or []))
    if len(ids) > MAX_LINKED_ALERTS:
        raise ValueError(f"At most {MAX_LINKED_ALERTS} alerts can be linked to one incident.")
    alerts: list[Alert] = []
    if ids:
        alerts = db.query(Alert).filter(Alert.id.in_(ids)).all()
        missing = sorted(set(ids) - {a.id for a in alerts})
        if missing:
            raise LookupError(f"Alert(s) not found: {', '.join(missing[:5])}.")
    now = utcnow()
    incident = Incident(
        id=new_id("INC"),
        title=clean_title,
        description=(description or "").strip()[:5000] or None,
        severity=severity,
        status="open",
        assigned_to=(assigned_to or "").strip()[:64] or username,
        affected_assets=[],
        recommendations=_recommendations_for(alerts),
        created_by=username,
        created_at=now,
        updated_at=now,
    )
    for alert in alerts:
        incident.alerts.append(alert)
    _recompute_assets(incident)
    incident.events.append(
        IncidentEvent(
            timestamp=now,
            event_type="created",
            message=f"Incident created from {len(alerts)} alert(s)." if alerts else "Incident created manually.",
            actor=username,
        )
    )
    db.add(incident)
    audit(
        db,
        "incident.created",
        user=username,
        entity_type="incident",
        entity_id=incident.id,
        detail={"title": clean_title, "severity": severity, "alert_ids": ids, "affected_assets": incident.affected_assets},
        ip_address=ip_address,
    )
    return incident


def update_incident(
    db: Session,
    incident: Incident,
    patch: dict[str, Any],
    *,
    username: str | None,
    ip_address: str | None = None,
) -> Incident:
    allowed = {"title", "description", "severity", "status", "assigned_to", "resolution_summary", "recommendations"}
    unknown = set(patch) - allowed
    if unknown:
        raise ValueError(f"Unknown or read-only incident field(s): {', '.join(sorted(unknown))}.")
    if not patch:
        raise ValueError("No changes supplied.")
    now = utcnow()
    changed: list[str] = []
    old_status = incident.status

    if "title" in patch:
        title = str(patch["title"] or "").strip()
        if not 3 <= len(title) <= 200:
            raise ValueError("Incident title must be between 3 and 200 characters.")
        if title != incident.title:
            incident.title = title
            changed.append("title")
    if "description" in patch:
        desc = (str(patch["description"] or "").strip())[:5000] or None
        if desc != incident.description:
            incident.description = desc
            changed.append("description")
    if "severity" in patch:
        sev = str(patch["severity"])
        if sev not in INCIDENT_SEVERITIES:
            raise ValueError(f"Severity must be one of: {', '.join(INCIDENT_SEVERITIES)}.")
        if sev != incident.severity:
            incident.severity = sev
            changed.append("severity")
    if "assigned_to" in patch:
        assignee = (str(patch["assigned_to"] or "").strip())[:64] or None
        if assignee != incident.assigned_to:
            incident.assigned_to = assignee
            changed.append("assigned_to")
    if "recommendations" in patch:
        recs = patch["recommendations"]
        if not isinstance(recs, list) or len(recs) > 30:
            raise ValueError("recommendations must be a list of at most 30 strings.")
        clean = [str(r).strip()[:500] for r in recs if str(r).strip()]
        incident.recommendations = clean
        changed.append("recommendations")
    if "resolution_summary" in patch:
        summary = (str(patch["resolution_summary"] or "").strip())[:5000] or None
        if summary != incident.resolution_summary:
            incident.resolution_summary = summary
            changed.append("resolution_summary")

    status_changed = False
    if "status" in patch:
        new_status = str(patch["status"])
        if new_status not in INCIDENT_STATUSES:
            raise ValueError(f"Unknown incident status '{new_status}'. Valid statuses: {', '.join(INCIDENT_STATUSES)}.")
        if new_status != incident.status:
            if new_status not in INCIDENT_TRANSITIONS.get(incident.status, ()):
                raise ValueError(f"Cannot change incident status from '{incident.status}' to '{new_status}'.")
            if new_status in ("resolved", "closed") and not (incident.resolution_summary or "").strip():
                raise ValueError("Add a resolution summary before resolving or closing the incident.")
            incident.status = new_status
            incident.resolved_at = now if new_status in ("resolved", "closed") else None
            status_changed = True
            _event(incident, "status_changed", f"Status changed from '{old_status}' to '{new_status}'." + (f" Summary: {incident.resolution_summary}" if new_status in ("resolved", "closed") and incident.resolution_summary else ""), username)

    if changed:
        _event(incident, "updated", f"Updated field(s): {', '.join(changed)}.", username)
    if not changed and not status_changed:
        return incident
    incident.updated_at = now
    audit(
        db,
        "incident.updated",
        user=username,
        entity_type="incident",
        entity_id=incident.id,
        detail={"fields": changed, "status_from": old_status if status_changed else None, "status_to": incident.status if status_changed else None},
        ip_address=ip_address,
    )
    return incident


def add_incident_note(db: Session, incident: Incident, note: str, *, username: str | None, ip_address: str | None = None) -> Incident:
    text = (note or "").strip()
    if not text:
        raise ValueError("Note must not be empty.")
    if len(text) > 4000:
        raise ValueError("Note must be at most 4000 characters.")
    if len(incident.notes or []) >= MAX_NOTES:
        raise ValueError("This incident has reached the maximum number of notes.")
    now = utcnow()
    incident.notes.append(IncidentNote(author=username or "system", note=text, created_at=now))
    _event(incident, "note_added", f"Note added by {username or 'system'}.", username)
    incident.updated_at = now
    audit(db, "incident.note_added", user=username, entity_type="incident", entity_id=incident.id, detail={"length": len(text)}, ip_address=ip_address)
    return incident


def link_alerts(db: Session, incident: Incident, alert_ids: list[str], *, username: str | None, ip_address: str | None = None) -> Incident:
    ids = list(dict.fromkeys(alert_ids or []))
    if not ids:
        raise ValueError("Supply at least one alert id to link.")
    alerts = db.query(Alert).filter(Alert.id.in_(ids)).all()
    missing = sorted(set(ids) - {a.id for a in alerts})
    if missing:
        raise LookupError(f"Alert(s) not found: {', '.join(missing[:5])}.")
    existing = {a.id for a in incident.alerts}
    new_ones = [a for a in alerts if a.id not in existing]
    if len(existing) + len(new_ones) > MAX_LINKED_ALERTS:
        raise ValueError(f"At most {MAX_LINKED_ALERTS} alerts can be linked to one incident.")
    for alert in new_ones:
        incident.alerts.append(alert)
    if new_ones:
        _recompute_assets(incident)
        incident.recommendations = _recommendations_for(list(incident.alerts), incident.recommendations)
        _event(incident, "alerts_linked", f"Linked {len(new_ones)} alert(s): {', '.join(a.id for a in new_ones[:10])}.", username)
        incident.updated_at = utcnow()
        audit(db, "incident.alerts_linked", user=username, entity_type="incident", entity_id=incident.id, detail={"alert_ids": [a.id for a in new_ones]}, ip_address=ip_address)
    return incident


def unlink_alert(db: Session, incident: Incident, alert_id: str, *, username: str | None, ip_address: str | None = None) -> Incident:
    target = next((a for a in incident.alerts if a.id == alert_id), None)
    if target is None:
        raise LookupError("Alert is not linked to this incident.")
    incident.alerts.remove(target)
    _recompute_assets(incident)
    _event(incident, "alert_unlinked", f"Unlinked alert {alert_id}.", username)
    incident.updated_at = utcnow()
    audit(db, "incident.alert_unlinked", user=username, entity_type="incident", entity_id=incident.id, detail={"alert_id": alert_id}, ip_address=ip_address)
    return incident


def delete_incident(db: Session, incident: Incident, *, username: str | None, ip_address: str | None = None) -> None:
    detail = {"title": incident.title, "status": incident.status, "linked_alerts": len(incident.alerts or [])}
    db.delete(incident)
    audit(db, "incident.deleted", user=username, entity_type="incident", entity_id=incident.id, detail=detail, ip_address=ip_address)


def ensure_alert_not_closed_for_incident(db: Session, incident: Incident) -> None:  # pragma: no cover - helper retained for future policy hooks
    return None
