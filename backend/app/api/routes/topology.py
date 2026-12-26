"""Network topology endpoint (nodes/edges from persisted flows only)."""
from __future__ import annotations

from fastapi import APIRouter, Query

from ...services.topology_service import TOPOLOGY_SOURCES, build_topology
from ..deps import CurrentUser, DbSession

router = APIRouter(prefix="/topology", tags=["topology"])


@router.get("")
def topology(_: CurrentUser, db: DbSession, hours: int = Query(default=24, ge=1, le=720), source: str | None = None) -> dict:
    data = build_topology(db, hours=hours, source=source if source in TOPOLOGY_SOURCES else None)
    data["sources"] = list(TOPOLOGY_SOURCES)
    return data
