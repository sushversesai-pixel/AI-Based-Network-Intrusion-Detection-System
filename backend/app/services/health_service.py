"""System health, log queries and data-retention maintenance."""
from __future__ import annotations

import platform
import shutil
import sys
import time
from datetime import timedelta
from pathlib import Path
from typing import Any

from sqlalchemy import func, or_, text
from sqlalchemy.orm import Session

from ..config import get_settings
from ..core.error_log import recent_errors
from ..core.events import bus
from ..database.base import utcnow
from ..database.models import AuditLog, Incident, NetworkFlow, Report, SimulationRun
from .audit import audit
from .dashboard_service import db_counts
from .model_service import active_model_summary, training_state
from .settings_service import get_all_settings

STARTED_MONOTONIC = time.monotonic()


def get_health(db: Session) -> dict[str, Any]:
    settings = get_settings()
    db_ok = True
    db_error = None
    try:
        db.execute(text("SELECT 1"))
    except Exception as exc:  # noqa: BLE001
        db_ok = False
        db_error = str(exc)[:300]
    counts = db_counts(db) if db_ok else {}
    disk = None
    try:
        usage = shutil.disk_usage(settings.data_path)
        disk = {"total_bytes": usage.total, "used_bytes": usage.used, "free_bytes": usage.free, "percent_used": round(usage.used / usage.total * 100, 1) if usage.total else None}
    except Exception:  # noqa: BLE001
        disk = None

    preflight: dict[str, Any] | None = None
    capture_status: dict[str, Any] | None = None
    try:
        from ..traffic.capture import capture_manager, capture_preflight

        preflight = capture_preflight(db)
        preflight.pop("interfaces", None)
        capture_status = {k: v for k, v in capture_manager.status().items() if k in ("id", "status", "interface", "packets_seen", "flows_processed", "error", "error_code")}
    except Exception as exc:  # noqa: BLE001
        preflight = {"available": False, "reason": f"Capture module error: {exc}"}

    try:
        from .simulation_service import simulation_state

        sim = simulation_state()
    except Exception:  # noqa: BLE001
        sim = {"active": False}

    monitoring = get_all_settings(db).get("monitoring_mode") or {}
    import sklearn

    return {
        "status": "ok" if db_ok else "degraded",
        "app": {"name": settings.app_name, "version": settings.app_version, "environment": settings.environment},
        "uptime_seconds": round(time.monotonic() - STARTED_MONOTONIC, 1),
        "server_time": utcnow().isoformat(),
        "database": {
            "ok": db_ok,
            "error": db_error,
            "url_kind": settings.db_url.split(":", 1)[0],
            "path": str(settings.data_path / "nids_sentinel.db") if settings.db_url.startswith("sqlite") and not settings.database_url else None,
            "size_bytes": (settings.data_path / "nids_sentinel.db").stat().st_size if (settings.data_path / "nids_sentinel.db").is_file() else None,
            "counts": counts,
        },
        "disk": disk,
        "security": {
            "jwt_secret_configured": not settings.secret_is_ephemeral,
            "rate_limit_enabled": settings.rate_limit_enabled,
            "cors_origins": settings.cors_origin_list,
            "host": settings.host,
            "port": settings.port,
        },
        "limits": {
            "max_upload_mb": settings.max_upload_mb,
            "max_training_rows": settings.max_training_rows,
            "max_analysis_rows": settings.max_analysis_rows,
            "max_pcap_packets": settings.max_pcap_packets,
            "max_pcap_flows": settings.max_pcap_flows,
            "max_capture_seconds": settings.max_capture_seconds,
            "max_traffic_page_size": settings.max_traffic_page_size,
        },
        "model": active_model_summary(db),
        "training": training_state(),
        "monitoring_mode": monitoring,
        "simulation": sim,
        "capture": {"status_snapshot": capture_status, "preflight": preflight},
        "events": {"sse_subscribers": bus.subscriber_count},
        "errors": recent_errors(10),
        "runtime": {
            "python": sys.version.split()[0],
            "platform": platform.platform(),
            "scikit_learn": sklearn.__version__,
        },
    }


def list_audit_logs(
    db: Session,
    *,
    action: str | None = None,
    level: str | None = None,
    user: str | None = None,
    search: str | None = None,
    hours: int | None = None,
    page: int = 1,
    page_size: int = 50,
) -> dict[str, Any]:
    q = db.query(AuditLog)
    if action:
        q = q.filter(AuditLog.action.ilike(f"%{action.strip()}%"))
    if level:
        q = q.filter(AuditLog.level == level)
    if user:
        q = q.filter(AuditLog.user == user)
    if hours:
        q = q.filter(AuditLog.timestamp >= utcnow() - timedelta(hours=int(hours)))
    if search:
        like = f"%{search.strip()}%"
        q = q.filter(or_(AuditLog.action.ilike(like), AuditLog.entity_id.ilike(like), AuditLog.entity_type.ilike(like), AuditLog.user.ilike(like)))
    total = int(q.count())
    page = max(1, int(page))
    page_size = max(1, min(200, int(page_size)))
    rows = q.order_by(AuditLog.timestamp.desc()).offset((page - 1) * page_size).limit(page_size).all()
    items = [
        {
            "id": r.id,
            "timestamp": r.timestamp,
            "user": r.user,
            "action": r.action,
            "entity_type": r.entity_type,
            "entity_id": r.entity_id,
            "detail": r.detail or {},
            "level": r.level,
            "ip_address": r.ip_address,
        }
        for r in rows
    ]
    distinct_actions = [row[0] for row in db.query(AuditLog.action).distinct().order_by(AuditLog.action.asc()).limit(100).all()]
    return {"items": items, "total": total, "page": page, "page_size": page_size, "actions": distinct_actions}


def apply_retention(db: Session) -> dict[str, int]:
    """Delete data older than the configured retention windows. Returns deleted counts."""
    settings = get_all_settings(db)
    retention = settings.get("retention_days") or {}
    now = utcnow()
    removed = {"flows": 0, "alerts": 0, "audit_logs": 0, "simulations": 0, "reports": 0}
    from ..database.models import Alert

    days = int(retention.get("flows", 30))
    removed["flows"] = int(db.query(NetworkFlow).filter(NetworkFlow.timestamp < now - timedelta(days=days)).delete(synchronize_session=False))
    days = int(retention.get("alerts", 180))
    removed["alerts"] = int(db.query(Alert).filter(Alert.last_seen_at < now - timedelta(days=days)).delete(synchronize_session=False))
    days = int(retention.get("audit_logs", 90))
    removed["audit_logs"] = int(db.query(AuditLog).filter(AuditLog.timestamp < now - timedelta(days=days)).delete(synchronize_session=False))
    days = int(retention.get("simulations", 90))
    removed["simulations"] = int(db.query(SimulationRun).filter(SimulationRun.started_at < now - timedelta(days=days)).delete(synchronize_session=False))
    days = int(retention.get("reports", 90))
    cutoff = now - timedelta(days=days)
    old_reports = db.query(Report).filter(Report.created_at < cutoff).all()
    reports_dir = get_settings().reports_path.resolve()
    for row in old_reports:
        try:
            name = Path(row.file_path).name
            if name == row.file_path:
                path = (reports_dir / name).resolve()
                if reports_dir in path.parents and path.is_file():
                    path.unlink()
        except OSError:
            pass
        db.delete(row)
        removed["reports"] += 1
    total = sum(removed.values())
    if total:
        audit(
            db,
            "system.retention_cleanup",
            user="system",
            entity_type="system",
            detail={"retention_days": retention, "removed": removed},
        )
    db.commit()
    return removed
