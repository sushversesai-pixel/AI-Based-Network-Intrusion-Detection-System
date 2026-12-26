"""Audit logging helper."""
from __future__ import annotations

from typing import Any

from sqlalchemy.orm import Session

from ..database.models import AuditLog


def audit(
    db: Session,
    action: str,
    *,
    user: str | None = None,
    entity_type: str | None = None,
    entity_id: str | None = None,
    detail: dict[str, Any] | None = None,
    ip_address: str | None = None,
    level: str = "info",
) -> AuditLog:
    entry = AuditLog(
        user=user,
        action=action,
        entity_type=entity_type,
        entity_id=str(entity_id) if entity_id is not None else None,
        detail=detail or {},
        ip_address=ip_address,
        level=level,
    )
    db.add(entry)
    return entry
