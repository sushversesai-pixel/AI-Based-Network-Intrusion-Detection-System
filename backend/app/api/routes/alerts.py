"""Alert listing, triage workflow and notes."""
from __future__ import annotations

from fastapi import APIRouter, HTTPException, Query, Request, status

from ...core.events import bus
from ...database.models import Alert
from ...schemas.requests import AlertNoteRequest, AlertUpdateRequest
from ...services.alert_service import (
    CLOSED_STATUSES,
    add_alert_note,
    alert_counts,
    alert_to_dict,
    get_alert_detail,
    list_alerts,
    transition_alert,
)
from ...services.audit import audit
from ..deps import CurrentUser, DbSession, client_ip

router = APIRouter(prefix="/alerts", tags=["alerts"])


@router.get("")
def get_alerts(
    _: CurrentUser,
    db: DbSession,
    status_filter: str | None = Query(default=None, alias="status"),
    severity: str | None = None,
    verdict: str | None = None,
    category: str | None = None,
    search: str | None = Query(default=None, max_length=120),
    hours: int | None = Query(default=None, ge=1, le=8760),
    open_only: bool = False,
    page: int = Query(default=1, ge=1),
    page_size: int = Query(default=25, ge=1, le=100),
    sort: str = "last_seen_at",
    order: str = "desc",
) -> dict:
    return list_alerts(
        db,
        status=status_filter or None,
        severity=severity or None,
        verdict=verdict or None,
        category=category or None,
        search=search,
        hours=hours,
        open_only=open_only,
        page=page,
        page_size=page_size,
        sort=sort,
        order=order,
    )


@router.get("/summary")
def alert_summary(_: CurrentUser, db: DbSession) -> dict:
    return alert_counts(db)


@router.get("/{alert_id}")
def get_alert(alert_id: str, _: CurrentUser, db: DbSession) -> dict:
    data = get_alert_detail(db, alert_id)
    if data is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Alert not found.")
    return data


@router.patch("/{alert_id}")
def update_alert(alert_id: str, body: AlertUpdateRequest, request: Request, user: CurrentUser, db: DbSession) -> dict:
    alert = db.get(Alert, alert_id)
    if alert is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Alert not found.")
    if body.status is None and body.note is None and body.assigned_to is None:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Supply at least one of status, note or assigned_to.")
    try:
        if body.status is not None:
            transition_alert(db, alert, body.status, username=user.username, note=body.note, assigned_to=body.assigned_to, ip_address=client_ip(request))
        else:
            if body.note:
                add_alert_note(db, alert, body.note, username=user.username)
            if body.assigned_to is not None:
                old = alert.assigned_to
                alert.assigned_to = body.assigned_to.strip()[:64] or None
                audit(db, "alert.assigned", user=user.username, entity_type="alert", entity_id=alert.id, detail={"from": old, "to": alert.assigned_to}, ip_address=client_ip(request))
        db.commit()
    except ValueError as exc:
        db.rollback()
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
    db.refresh(alert)
    bus.publish("alerts", {"updated": 1, "alert_id": alert.id, "status": alert.status})
    return {"alert": alert_to_dict(alert, detail=True)}


@router.post("/{alert_id}/notes", status_code=status.HTTP_201_CREATED)
def add_note(alert_id: str, body: AlertNoteRequest, user: CurrentUser, db: DbSession) -> dict:
    alert = db.get(Alert, alert_id)
    if alert is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Alert not found.")
    try:
        add_alert_note(db, alert, body.note, username=user.username)
        db.commit()
    except ValueError as exc:
        db.rollback()
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
    db.refresh(alert)
    return {"alert": alert_to_dict(alert, detail=True)}


@router.get("/{alert_id}/triage-options")
def triage_options(alert_id: str, _: CurrentUser, db: DbSession) -> dict:
    alert = db.get(Alert, alert_id)
    if alert is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Alert not found.")
    from ...services.alert_service import ALLOWED_TRANSITIONS

    return {"status": alert.status, "allowed": list(ALLOWED_TRANSITIONS.get(alert.status, ())), "closed_statuses": list(CLOSED_STATUSES)}
