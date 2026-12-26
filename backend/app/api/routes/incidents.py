"""Incident management endpoints."""
from __future__ import annotations

from fastapi import APIRouter, HTTPException, Query, Request, status

from ...core.events import bus
from ...database.models import Incident
from ...schemas.requests import (
    IncidentCreateRequest,
    IncidentLinkRequest,
    IncidentNoteRequest,
    IncidentUpdateRequest,
)
from ...services.incident_service import (
    ACTIVE_INCIDENT_STATUSES,
    INCIDENT_SEVERITIES,
    add_incident_note,
    create_incident,
    delete_incident,
    get_incident_detail,
    incident_counts,
    incident_to_dict,
    link_alerts,
    list_incidents,
    unlink_alert,
    update_incident,
)
from ..deps import AdminUser, CurrentUser, DbSession, client_ip

router = APIRouter(prefix="/incidents", tags=["incidents"])


@router.get("")
def get_incidents(
    _: CurrentUser,
    db: DbSession,
    status_filter: str | None = Query(default=None, alias="status"),
    severity: str | None = None,
    search: str | None = Query(default=None, max_length=120),
    open_only: bool = False,
    page: int = Query(default=1, ge=1),
    page_size: int = Query(default=25, ge=1, le=100),
) -> dict:
    return list_incidents(db, status=status_filter or None, severity=severity or None, search=search, open_only=open_only, page=page, page_size=page_size)


@router.get("/summary")
def summary(_: CurrentUser, db: DbSession) -> dict:
    return incident_counts(db)


@router.get("/meta")
def meta(_: CurrentUser) -> dict:
    return {"statuses": list(ACTIVE_INCIDENT_STATUSES) + ["resolved", "closed"], "severities": list(INCIDENT_SEVERITIES)}


@router.post("", status_code=status.HTTP_201_CREATED)
def create(body: IncidentCreateRequest, request: Request, user: CurrentUser, db: DbSession) -> dict:
    try:
        incident = create_incident(
            db,
            title=body.title,
            description=body.description,
            severity=body.severity,
            alert_ids=body.alert_ids,
            assigned_to=body.assigned_to,
            username=user.username,
            ip_address=client_ip(request),
        )
        db.commit()
    except LookupError as exc:
        db.rollback()
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
    except ValueError as exc:
        db.rollback()
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
    db.refresh(incident)
    bus.publish("incidents", {"event": "created", "incident_id": incident.id, "severity": incident.severity})
    return {"incident": get_incident_detail(db, incident.id)}


@router.get("/{incident_id}")
def get_incident(incident_id: str, _: CurrentUser, db: DbSession) -> dict:
    data = get_incident_detail(db, incident_id)
    if data is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Incident not found.")
    return {"incident": data}


@router.patch("/{incident_id}")
def patch_incident(incident_id: str, body: IncidentUpdateRequest, request: Request, user: CurrentUser, db: DbSession) -> dict:
    incident = db.get(Incident, incident_id)
    if incident is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Incident not found.")
    patch = body.model_dump(exclude_unset=True)
    try:
        update_incident(db, incident, patch, username=user.username, ip_address=client_ip(request))
        db.commit()
    except ValueError as exc:
        db.rollback()
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
    db.refresh(incident)
    bus.publish("incidents", {"event": "updated", "incident_id": incident.id, "status": incident.status})
    return {"incident": get_incident_detail(db, incident.id)}


@router.delete("/{incident_id}")
def delete(incident_id: str, request: Request, user: CurrentUser, db: DbSession) -> dict:
    incident = db.get(Incident, incident_id)
    if incident is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Incident not found.")
    delete_incident(db, incident, username=user.username, ip_address=client_ip(request))
    db.commit()
    bus.publish("incidents", {"event": "deleted", "incident_id": incident_id})
    return {"ok": True, "deleted": incident_id}


@router.post("/{incident_id}/notes", status_code=status.HTTP_201_CREATED)
def add_note(incident_id: str, body: IncidentNoteRequest, request: Request, user: CurrentUser, db: DbSession) -> dict:
    incident = db.get(Incident, incident_id)
    if incident is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Incident not found.")
    try:
        add_incident_note(db, incident, body.note, username=user.username, ip_address=client_ip(request))
        db.commit()
    except ValueError as exc:
        db.rollback()
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
    db.refresh(incident)
    return {"incident": get_incident_detail(db, incident.id)}


@router.post("/{incident_id}/alerts")
def link(incident_id: str, body: IncidentLinkRequest, request: Request, user: CurrentUser, db: DbSession) -> dict:
    incident = db.get(Incident, incident_id)
    if incident is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Incident not found.")
    try:
        link_alerts(db, incident, body.alert_ids, username=user.username, ip_address=client_ip(request))
        db.commit()
    except LookupError as exc:
        db.rollback()
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
    except ValueError as exc:
        db.rollback()
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
    db.refresh(incident)
    bus.publish("incidents", {"event": "updated", "incident_id": incident.id, "status": incident.status})
    return {"incident": get_incident_detail(db, incident.id)}


@router.delete("/{incident_id}/alerts/{alert_id}")
def unlink(incident_id: str, alert_id: str, request: Request, user: CurrentUser, db: DbSession) -> dict:
    incident = db.get(Incident, incident_id)
    if incident is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Incident not found.")
    try:
        unlink_alert(db, incident, alert_id, username=user.username, ip_address=client_ip(request))
        db.commit()
    except LookupError as exc:
        db.rollback()
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
    db.refresh(incident)
    return {"incident": get_incident_detail(db, incident.id)}
