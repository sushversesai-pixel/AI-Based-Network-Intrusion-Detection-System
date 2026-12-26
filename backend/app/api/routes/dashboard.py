"""Dashboard overview and timeseries endpoints."""
from __future__ import annotations

from fastapi import APIRouter, Query

from ...services.dashboard_service import flows_timeseries, get_overview
from ..deps import CurrentUser, DbSession

router = APIRouter(prefix="/dashboard", tags=["dashboard"])


@router.get("/overview")
def overview(_: CurrentUser, db: DbSession) -> dict:
    return get_overview(db)


@router.get("/timeseries")
def timeseries(_: CurrentUser, db: DbSession, hours: int = Query(default=24, ge=1, le=720)) -> dict:
    return flows_timeseries(db, hours=hours)
