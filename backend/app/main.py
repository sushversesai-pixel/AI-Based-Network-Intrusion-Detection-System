"""NIDS Sentinel FastAPI application entry point.

Run locally with:
    uvicorn app.main:app --host 127.0.0.1 --port 8000
from the ``backend`` directory (or use ``start.ps1`` at the project root).
"""
from __future__ import annotations

import logging
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI, Request, status
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from starlette.exceptions import HTTPException as StarletteHTTPException

from .api.routes import (
    alerts,
    auth,
    capture,
    dashboard,
    datasets,
    health,
    incidents,
    models,
    reports,
    settings as settings_routes,
    simulation,
    system,
    topology,
    traffic,
)
from .config import PROJECT_ROOT, get_settings
from .core.error_log import record_error
from .database.base import utcnow
from .database.migrations import run_migrations
from .database.models import SimulationRun, SystemSetting, TrainingRun
from .database.session import SessionLocal, engine
from .services.settings_service import ensure_default_rules, ensure_default_settings, set_setting

logger = logging.getLogger("nids")
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")

API_PREFIX = "/api/v1"


def bootstrap_database() -> None:
    """Apply migrations, seed defaults and recover state left behind by a crash."""
    run_migrations(engine)
    db = SessionLocal()
    try:
        ensure_default_settings(db)
        ensure_default_rules(db)
        now = utcnow()
        # Runs that were active when the process stopped can never resume.
        for row in db.query(SimulationRun).filter(SimulationRun.status.in_(("queued", "running"))).all():
            row.status = "interrupted"
            row.error = "The server stopped while this run was active. Start a new run."
            row.completed_at = row.completed_at or now
        for row in db.query(TrainingRun).filter(TrainingRun.status.in_(("queued", "running"))).all():
            row.status = "failed"
            row.error = "The server stopped while training was in progress. Start a new training run."
            row.completed_at = row.completed_at or now
        mode_row = db.get(SystemSetting, "monitoring_mode")
        if mode_row is not None:
            value = mode_row.value if isinstance(mode_row.value, dict) else {}
            if value.get("mode") not in (None, "idle"):
                set_setting(db, "monitoring_mode", {"mode": "idle", "label": "Idle - no data source active", "is_synthetic": False, "source": None, "updated_at": now.isoformat()}, "system")
        db.commit()
    except Exception:
        db.rollback()
        raise
    finally:
        db.close()


@asynccontextmanager
async def lifespan(app: FastAPI):  # type: ignore[no-untyped-def]
    get_settings().ensure_directories()
    bootstrap_database()
    logger.info("NIDS Sentinel started (local API on http://%s:%s%s)", get_settings().host, get_settings().port, API_PREFIX)
    yield
    # Stop background capture/simulation workers so the process can exit cleanly.
    try:
        from .traffic.capture import capture_manager

        if capture_manager.is_running:
            capture_manager.stop(reason="server_shutdown", wait=True, timeout=5.0)
    except Exception:  # noqa: BLE001
        pass
    try:
        from .services.simulation_service import is_busy, stop_simulation, wait_for_idle

        if is_busy():
            stop_simulation()
            wait_for_idle(timeout=5.0)
    except Exception:  # noqa: BLE001
        pass


def create_app() -> FastAPI:
    settings = get_settings()
    app = FastAPI(
        title=settings.app_name,
        version=settings.app_version,
        description=(
            "AI-powered network intrusion detection and threat intelligence API. "
            "Local deployment: authentication is required for all endpoints except /health and /auth/*."
        ),
        lifespan=lifespan,
        docs_url="/docs",
        redoc_url="/redoc",
        openapi_url="/openapi.json",
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origin_list,
        allow_credentials=False,
        allow_methods=["GET", "POST", "PATCH", "DELETE", "OPTIONS"],
        allow_headers=["Authorization", "Content-Type"],
        expose_headers=["Content-Disposition", "X-Export-Rows", "X-Export-Truncated"],
    )

    @app.middleware("http")
    async def security_headers_and_timing(request: Request, call_next):  # type: ignore[no-untyped-def]
        started = time.perf_counter()
        response = await call_next(request)
        response.headers.setdefault("X-Content-Type-Options", "nosniff")
        response.headers.setdefault("X-Frame-Options", "DENY")
        response.headers.setdefault("Referrer-Policy", "no-referrer")
        response.headers.setdefault("Permissions-Policy", "camera=(), microphone=(), geolocation=()")
        if request.url.path.startswith(API_PREFIX):
            response.headers.setdefault("Cache-Control", "no-store")
        response.headers["X-Process-Time-Ms"] = f"{(time.perf_counter() - started) * 1000:.1f}"
        return response

    @app.exception_handler(StarletteHTTPException)
    async def http_exception_handler(request: Request, exc: StarletteHTTPException):  # type: ignore[no-untyped-def]
        return JSONResponse(status_code=exc.status_code, content={"detail": exc.detail}, headers=getattr(exc, "headers", None))

    @app.exception_handler(RequestValidationError)
    async def validation_exception_handler(request: Request, exc: RequestValidationError):  # type: ignore[no-untyped-def]
        errors = []
        for err in exc.errors():
            loc = ".".join(str(p) for p in err.get("loc", []) if p not in ("body", "query", "path"))
            errors.append({"field": loc or "request", "message": err.get("msg", "Invalid value")})
        first = errors[0] if errors else {"field": "request", "message": "Invalid request"}
        message = f"Invalid request: {first['field']} - {first['message']}"
        if len(errors) > 1:
            message += f" (+{len(errors) - 1} more)"
        return JSONResponse(status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, content={"detail": message, "errors": errors})

    @app.exception_handler(Exception)
    async def unhandled_exception_handler(request: Request, exc: Exception):  # type: ignore[no-untyped-def]
        logger.exception("Unhandled error on %s %s", request.method, request.url.path)
        record_error(f"{request.method} {request.url.path}", f"{type(exc).__name__}: {exc}")
        return JSONResponse(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            content={"detail": "An unexpected server error occurred. Check the System Logs page or the backend console for details."},
        )

    # ------------------------------------------------------------------ routes
    app.include_router(auth.router, prefix=API_PREFIX)
    app.include_router(health.router, prefix=API_PREFIX)
    app.include_router(system.events_router, prefix=API_PREFIX)
    app.include_router(dashboard.router, prefix=API_PREFIX)
    app.include_router(traffic.router, prefix=API_PREFIX)
    app.include_router(alerts.router, prefix=API_PREFIX)
    app.include_router(incidents.router, prefix=API_PREFIX)
    app.include_router(models.router, prefix=API_PREFIX)
    app.include_router(models.training_router, prefix=API_PREFIX)
    app.include_router(datasets.router, prefix=API_PREFIX)
    app.include_router(simulation.router, prefix=API_PREFIX)
    app.include_router(capture.router, prefix=API_PREFIX)
    app.include_router(capture.pcap_router, prefix=API_PREFIX)
    app.include_router(reports.router, prefix=API_PREFIX)
    app.include_router(settings_routes.router, prefix=API_PREFIX)
    app.include_router(settings_routes.rules_router, prefix=API_PREFIX)
    app.include_router(system.router, prefix=API_PREFIX)
    app.include_router(system.knowledge_router, prefix=API_PREFIX)
    app.include_router(topology.router, prefix=API_PREFIX)

    @app.get(API_PREFIX + "/meta", tags=["system"])
    def app_meta() -> dict[str, Any]:
        """Static reference data so the UI never hard-codes labels or thresholds."""
        from .core.defaults import DEFAULT_SETTINGS
        from .detection.feature_schema import FEATURE_SCHEMA_VERSION, FEATURES
        from .detection.risk import RISK_DISCLAIMER
        from .ml.synthetic import SCENARIOS

        return {
            "deployment_mode": settings.deployment_mode,
            "public_demo": settings.is_public_demo,
            "app": {"name": settings.app_name, "version": settings.app_version, "tagline": "Detect. Analyze. Explain. Respond."},
            "feature_schema_version": FEATURE_SCHEMA_VERSION,
            "features": FEATURES,
            "risk_disclaimer": RISK_DISCLAIMER,
            "default_thresholds": {"alert_min_risk": DEFAULT_SETTINGS["alert_min_risk"], "severity": DEFAULT_SETTINGS["severity_thresholds"]},
            "verdicts": ["benign", "suspicious", "malicious"],
            "severities": ["informational", "low", "medium", "high", "critical"],
            "sources": {
                "synthetic_simulation": {"label": "Synthetic simulation", "is_synthetic": True},
                "synthetic_monitoring": {"label": "Synthetic monitoring", "is_synthetic": True},
                "dataset_analysis": {"label": "Dataset analysis", "is_synthetic": False},
                "pcap_analysis": {"label": "PCAP analysis", "is_synthetic": False},
                "live_capture": {"label": "Live capture", "is_synthetic": False},
                "api": {"label": "API", "is_synthetic": False},
            },
            "scenarios": [{"key": s["key"], "name": s["name"]} for s in SCENARIOS],
            "alert_statuses": ["new", "acknowledged", "investigating", "resolved", "false_positive"],
            "incident_statuses": ["open", "investigating", "contained", "resolved", "closed"],
            "password_policy": {"min_length": 10, "requirements": ["At least 10 characters", "At least one lowercase letter", "At least one uppercase letter", "At least one digit"]},
        }

    # ------------------------------------------------------- optional built UI
    dist = PROJECT_ROOT / "frontend" / "dist"
    if (dist / "index.html").is_file():
        assets_dir = dist / "assets"
        if assets_dir.is_dir():
            app.mount("/assets", StaticFiles(directory=str(assets_dir)), name="assets")

        @app.get("/{full_path:path}", include_in_schema=False)
        def spa_fallback(full_path: str):  # type: ignore[no-untyped-def]
            if full_path.startswith(("api/", "docs", "redoc", "openapi.json")):
                return JSONResponse(status_code=404, content={"detail": "Not Found"})
            candidate = (dist / full_path).resolve()
            if full_path and dist.resolve() in candidate.parents and candidate.is_file():
                return FileResponse(str(candidate))
            return FileResponse(str(dist / "index.html"), headers={"Cache-Control": "no-cache"})

    return app


app = create_app()
