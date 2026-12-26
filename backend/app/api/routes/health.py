"""Public liveness endpoint and authenticated system health endpoint."""
from __future__ import annotations

from fastapi import APIRouter, Request
from sqlalchemy import func

from ...config import get_settings
from ...database.models import User
from ...services.health_service import get_health
from ...services.model_service import active_model_summary
from ...services.settings_service import get_setting
from ..deps import CurrentUser, DbSession

router = APIRouter(tags=["system"])


@router.get("/health")
def health(db: DbSession) -> dict:
    """Minimal unauthenticated health probe (no sensitive details)."""
    settings = get_settings()
    users = int(db.query(func.count(User.id)).scalar() or 0)
    mode = get_setting(db, "monitoring_mode", {}) or {}
    return {
        "status": "ok",
        "app": settings.app_name,
        "version": settings.app_version,
        "setup_required": users == 0,
        "model": active_model_summary(db).get("status"),
        "monitoring": {"mode": mode.get("mode"), "is_synthetic": mode.get("is_synthetic")},
    }


@router.get("/system/health")
def system_health(_: CurrentUser, db: DbSession) -> dict:
    return get_health(db)
