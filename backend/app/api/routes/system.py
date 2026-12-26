"""System logs / audit trail, threat knowledge base and SSE event stream."""
from __future__ import annotations

import asyncio
import json

from fastapi import APIRouter, HTTPException, Query, Request, status
from fastapi.responses import StreamingResponse

from ...core.error_log import recent_errors
from ...core.events import bus
from ...detection.knowledge import DISCLAIMER, get_knowledge, knowledge_keys
from ...services.health_service import list_audit_logs
from ..deps import AdminUser, CurrentUser, DbSession

router = APIRouter(prefix="/logs", tags=["logs"])
knowledge_router = APIRouter(prefix="/knowledge", tags=["knowledge"])
events_router = APIRouter(tags=["events"])


@router.get("/audit")
def audit_logs(
    _: CurrentUser,
    db: DbSession,
    action: str | None = None,
    level: str | None = None,
    user: str | None = None,
    search: str | None = Query(default=None, max_length=120),
    hours: int | None = Query(default=None, ge=1, le=8760),
    page: int = Query(default=1, ge=1),
    page_size: int = Query(default=50, ge=1, le=200),
) -> dict:
    return list_audit_logs(db, action=action or None, level=level or None, user=user or None, search=search, hours=hours, page=page, page_size=page_size)


@router.get("/errors")
def error_logs(admin: AdminUser) -> dict:
    """Recent in-process error messages (admin only; contains server-side details)."""
    return {"items": recent_errors(30)}


@knowledge_router.get("")
def knowledge_list(_: CurrentUser) -> dict:
    keys = knowledge_keys()
    return {
        "items": [get_knowledge(k) for k in keys],
        "total": len(keys),
        "disclaimer": DISCLAIMER,
        "notes": [
            "Mappings are contextual associations between flow-level evidence and publicly documented ATT&CK techniques.",
            "They are not attribution and are omitted for categories where flow telemetry cannot justify a technique.",
        ],
    }


@knowledge_router.get("/{category}")
def knowledge_detail(category: str, _: CurrentUser) -> dict:
    return get_knowledge(category)


@events_router.get("/events")
async def events_stream(request: Request, token: str = Query(default="", max_length=2048)) -> StreamingResponse:
    """Server-Sent Events stream for live dashboard updates.

    EventSource cannot set an Authorization header, so the JWT access token may be
    supplied via the ``token`` query parameter (in addition to the normal header).
    """
    from ...core.security import decode_access_token
    from ...database.models import User
    from ...database.session import SessionLocal
    import jwt as _jwt

    raw_token = token
    if not raw_token:
        auth = request.headers.get("authorization", "")
        if auth.lower().startswith("bearer "):
            raw_token = auth[7:].strip()
    if not raw_token:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Authentication required for the event stream.")
    try:
        payload = decode_access_token(raw_token)
    except _jwt.PyJWTError:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Invalid or expired token.") from None
    if payload.get("type") != "access":
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Invalid token type.")
    username = payload.get("sub")
    db = SessionLocal()
    try:
        user = db.query(User).filter(User.username == username).first() if isinstance(username, str) else None
        if user is None or not user.is_active:
            raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Account is inactive or no longer exists.")
    finally:
        db.close()

    async def stream():
        yield "retry: 3000\n\n"
        try:
            yield f"event: ready\ndata: {json.dumps({'ts': payload.get('exp'), 'subscriber': True})}\n\n"
        except Exception:  # noqa: BLE001
            return
        try:
            async for event in bus.subscribe(heartbeat_seconds=15.0):
                if await request.is_disconnected():
                    break
                etype = str(event.get("type", "message"))
                yield f"event: {etype}\ndata: {json.dumps(event, default=str)}\n\n"
        except asyncio.CancelledError:  # pragma: no cover - client disconnected
            raise
        except Exception:  # noqa: BLE001 - never crash the stream loop
            return

    return StreamingResponse(
        stream(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache, no-transform",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )
