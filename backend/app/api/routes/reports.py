"""Report generation, listing, download and deletion."""
from __future__ import annotations

import re

from fastapi import APIRouter, Depends, HTTPException, Query, Request, status
from fastapi.responses import FileResponse

from ...core.rate_limit import rate_limit
from ...database.models import Report
from ...schemas.requests import ReportCreateRequest
from ...services.audit import audit
from ...services.report_service import (
    REPORT_TITLES,
    REPORT_TYPES,
    delete_report,
    generate_report,
    list_reports,
    report_to_dict,
    resolve_report_path,
)
from ..deps import AdminUser, CurrentUser, DbSession, client_ip

router = APIRouter(prefix="/reports", tags=["reports"])

TYPE_DESCRIPTIONS = {
    "executive": "Executive security summary: data-source breakdown, verdict counts, top alerts and incidents for the selected window.",
    "traffic": "Network traffic analysis: flow volume, protocol, destination-port and source-IP distribution for the selected window.",
    "threat": "Alert/threat report: alert table with evidence, detection methods and MITRE ATT&CK context.",
    "incidents": "Incident report: case summaries, linked alerts, recommendations, notes and timeline.",
    "model": "Model card report: measured test metrics, dataset context and interpretation notes.",
    "simulation": "Simulation evaluation: synthetic run outcomes compared with synthetic ground truth (TP/TN/FP/FN, alerts).",
    "capture": "Capture session summary: passive live-capture session status, limits, counts and capture audit events.",
    "audit": "Audit activity report: authentication, administrative and detection-related events.",
}


@router.get("/meta")
def meta(_: CurrentUser) -> dict:
    return {
        "types": [{"key": t, "label": REPORT_TITLES[t], "description": TYPE_DESCRIPTIONS[t]} for t in REPORT_TYPES],
        "formats": ["pdf", "csv"],
        "disclaimer": "Reports are generated locally from persisted NIDS Sentinel data. Metrics and scores are subject to the limitations described inside each report.",
    }


@router.get("")
def list_reports_endpoint(_: CurrentUser, db: DbSession, type: str | None = None, page: int = Query(default=1, ge=1), page_size: int = Query(default=20, ge=1, le=100)) -> dict:
    return list_reports(db, report_type=type or None, page=page, page_size=page_size)


@router.post("", status_code=status.HTTP_201_CREATED, dependencies=[Depends(rate_limit("reports_generate", 20, 60))])
def create(body: ReportCreateRequest, request: Request, user: CurrentUser, db: DbSession) -> dict:
    try:
        row = generate_report(db, report_type=body.type, fmt=body.format, title=body.title, hours=body.hours, username=user.username, ip_address=client_ip(request))
    except ValueError as exc:
        db.rollback()
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
    return {"report": report_to_dict(row)}


@router.get("/{report_id}/download")
def download(report_id: str, request: Request, user: CurrentUser, db: DbSession) -> FileResponse:
    row = db.get(Report, report_id)
    if row is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Report not found.")
    try:
        path = resolve_report_path(row)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
    slug = re.sub(r"[^A-Za-z0-9]+", "_", row.title).strip("_")[:40] or row.type
    filename = f"nids_{row.type}_{slug}_{row.id}.{row.format}"
    audit(db, "report.downloaded", user=user.username, entity_type="report", entity_id=row.id, detail={"format": row.format}, ip_address=client_ip(request))
    db.commit()
    media = "application/pdf" if row.format == "pdf" else "text/csv; charset=utf-8"
    return FileResponse(path=path, media_type=media, filename=filename, headers={"Cache-Control": "no-store"})


@router.delete("/{report_id}")
def delete(report_id: str, request: Request, admin: AdminUser, db: DbSession) -> dict:
    row = db.get(Report, report_id)
    if row is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Report not found.")
    delete_report(db, row, username=admin.username, ip_address=client_ip(request))
    return {"ok": True, "deleted": report_id}
