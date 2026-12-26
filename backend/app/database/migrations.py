"""Lightweight forward-only migration runner.

The baseline migration creates all tables from the SQLAlchemy metadata.
Future schema changes should be added as new entries in ``MIGRATIONS`` with
idempotent DDL so existing databases upgrade in place.
"""
from __future__ import annotations

from sqlalchemy import Connection, Engine, inspect

from .base import Base, utcnow
from . import models  # noqa: F401  (ensure models are registered on Base.metadata)


def _baseline(conn: Connection) -> None:
    Base.metadata.create_all(bind=conn)


def _alert_source(conn: Connection) -> None:
    """Add the data-source column to alerts created before it existed."""
    columns = {col["name"] for col in inspect(conn).get_columns("alerts")}
    if "source" not in columns:
        conn.exec_driver_sql("ALTER TABLE alerts ADD COLUMN source VARCHAR(40) NOT NULL DEFAULT 'api'")


MIGRATIONS: list[tuple[str, object]] = [
    ("0001_baseline", _baseline),
    ("0002_alert_source", _alert_source),
]


def run_migrations(engine: Engine) -> list[str]:
    applied_now: list[str] = []
    with engine.begin() as conn:
        conn.exec_driver_sql(
            "CREATE TABLE IF NOT EXISTS schema_migrations ("
            "version VARCHAR(64) PRIMARY KEY, applied_at VARCHAR(40) NOT NULL)"
        )
        applied = {row[0] for row in conn.exec_driver_sql("SELECT version FROM schema_migrations")}
        for version, func in MIGRATIONS:
            if version in applied:
                continue
            func(conn)  # type: ignore[operator]
            conn.exec_driver_sql(
                "INSERT INTO schema_migrations (version, applied_at) VALUES (?, ?)",
                (version, utcnow().isoformat()),
            )
            applied_now.append(version)
    return applied_now
