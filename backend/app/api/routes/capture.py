"""Live capture endpoints and offline PCAP upload analysis."""
from __future__ import annotations

from fastapi import APIRouter, Depends, File, HTTPException, Query, Request, UploadFile, status

from ...config import get_settings
from ...core.rate_limit import rate_limit
from ...schemas.requests import CaptureStartRequest
from ...services.analysis_service import analyze_pcap
from ...services.settings_service import get_all_settings
from ...traffic.capture import (
    CaptureAuthError,
    CaptureBusyError,
    CaptureError,
    CaptureUnavailableError,
    CaptureValidationError,
    capture_manager,
    capture_preflight,
    get_settings_max_capture_seconds,
)
from ...traffic.pcap import PcapError
from ..deps import CurrentUser, DbSession

router = APIRouter(prefix="/capture", tags=["capture"])
pcap_router = APIRouter(prefix="/pcap", tags=["pcap"])


def _public_demo_blocked() -> None:
    if get_settings().is_public_demo:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Live capture is disabled in the public demonstration. Use a local deployment with Npcap for authorized monitoring.",
        )


@router.get("/status")
def capture_status(_: CurrentUser, db: DbSession) -> dict:
    _public_demo_blocked()
    settings = get_all_settings(db)
    snapshot = capture_manager.status()
    snapshot["elapsed_seconds"] = None
    return {
        "status": snapshot,
        "preflight": capture_preflight(db),
        "preferences": settings.get("capture_preferences") or {},
        "settings": {
            "max_capture_seconds": get_settings_max_capture_seconds(settings),
            "max_packets_limit": 500000,
        },
        "last_summary": capture_manager.last_persisted_summary(db),
        "monitoring_mode": settings.get("monitoring_mode"),
    }


@router.post("/preflight")
def preflight(_: CurrentUser, db: DbSession, refresh: bool = Query(default=False)) -> dict:
    _public_demo_blocked()
    return {"preflight": capture_preflight(db, refresh_interfaces=refresh)}


@router.post("/start", status_code=status.HTTP_202_ACCEPTED, dependencies=[Depends(rate_limit("capture_start", 15, 60))])
def start(body: CaptureStartRequest, request: Request, user: CurrentUser, db: DbSession) -> dict:
    _public_demo_blocked()
    try:
        snapshot = capture_manager.start(
            db,
            interface=body.interface,
            duration_seconds=body.duration_seconds,
            max_packets=body.max_packets,
            authorization_confirmed=body.authorization_confirmed,
            username=user.username,
            idle_timeout_seconds=body.idle_timeout_seconds,
        )
    except CaptureAuthError as exc:
        db.rollback()
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
    except CaptureValidationError as exc:
        db.rollback()
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
    except CaptureBusyError as exc:
        db.rollback()
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(exc)) from exc
    except CaptureUnavailableError as exc:
        db.rollback()
        status_snapshot = capture_manager.status()
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail={"message": str(exc), "code": exc.code, "capture": {"status": status_snapshot.get("status"), "error": status_snapshot.get("error"), "error_code": status_snapshot.get("error_code")}},
        ) from exc
    except CaptureError as exc:
        db.rollback()
        raise HTTPException(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail=str(exc)) from exc
    return {"capture": snapshot}


@router.post("/stop")
def stop(_: CurrentUser) -> dict:
    _public_demo_blocked()
    try:
        snapshot = capture_manager.stop(reason="user_stopped", wait=True, timeout=8.0)
    except CaptureError as exc:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(exc)) from exc
    return {"capture": capture_manager.status()}


@pcap_router.post("/analyze", status_code=status.HTTP_201_CREATED, dependencies=[Depends(rate_limit("pcap_analyze", 10, 60))])
async def pcap_analyze(request: Request, user: CurrentUser, db: DbSession, file: UploadFile = File(...)) -> dict:
    if get_settings().is_public_demo:
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="PCAP upload analysis is disabled in the public demonstration.")
    settings = get_settings()
    max_bytes = settings.max_upload_mb * 1024 * 1024
    content = await file.read(max_bytes + 1)
    await file.close()
    if len(content) > max_bytes:
        raise HTTPException(status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE, detail=f"File exceeds the {settings.max_upload_mb} MB upload limit.")
    try:
        summary = analyze_pcap(db, filename=file.filename or "capture.pcap", content=content, username=user.username)
    except PcapError as exc:
        db.rollback()
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
    return {"analysis": summary}
