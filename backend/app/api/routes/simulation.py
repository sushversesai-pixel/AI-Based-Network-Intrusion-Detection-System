"""Simulation Lab endpoints: bounded synthetic runs and continuous synthetic monitoring."""
from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, Query, Request, status

from ...core.events import bus
from ...core.rate_limit import rate_limit
from ...database.models import SimulationRun
from ...ml.synthetic import scenario_info
from ...schemas.requests import MonitoringStartRequest, SimulationRunRequest
from ...services.settings_service import get_all_settings
from ...services.simulation_service import (
    SimulationBusyError,
    SimulationInputError,
    simulation_run_to_dict,
    simulation_state,
    start_bounded_simulation,
    start_continuous_monitoring,
    stop_simulation,
)
from ..deps import CurrentUser, DbSession

router = APIRouter(prefix="/simulation", tags=["simulation"])


@router.get("/scenarios")
def scenarios(_: CurrentUser, db: DbSession) -> dict:
    settings = get_all_settings(db)
    return {
        "scenarios": scenario_info(),
        "defaults": settings.get("simulation_defaults"),
        "monitoring_defaults": settings.get("monitoring_defaults"),
        "disclaimer": "Scenarios generate synthetic flow telemetry locally for demonstration and testing. No packets are sent on any network and no offensive tooling is used. Results against ground truth are synthetic-only and do not establish real-world performance.",
    }


@router.get("/state")
def state(_: CurrentUser, db: DbSession) -> dict:
    current = simulation_state()
    run = None
    if current.get("run_id"):
        row = db.get(SimulationRun, current["run_id"])
        if row is not None:
            run = simulation_run_to_dict(row)
    return {"state": current, "run": run}


@router.get("/runs")
def runs(_: CurrentUser, db: DbSession, limit: int = Query(default=20, ge=1, le=100)) -> dict:
    rows = db.query(SimulationRun).order_by(SimulationRun.started_at.desc()).limit(limit).all()
    return {"items": [simulation_run_to_dict(r) for r in rows], "state": simulation_state()}


@router.post("/run", status_code=status.HTTP_202_ACCEPTED, dependencies=[Depends(rate_limit("simulation_run", 20, 60))])
def run(body: SimulationRunRequest, request: Request, user: CurrentUser, db: DbSession) -> dict:
    try:
        row = start_bounded_simulation(
            db,
            scenario=body.scenario,
            records=body.records,
            duration_seconds=body.duration_seconds,
            rate_per_second=body.rate_per_second,
            seed=body.seed,
            benign_ratio=body.benign_ratio,
            username=user.username,
        )
    except SimulationInputError as exc:
        db.rollback()
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
    except SimulationBusyError as exc:
        db.rollback()
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(exc)) from exc
    return {"run": simulation_run_to_dict(row), "state": simulation_state()}


@router.post("/monitor/start", status_code=status.HTTP_202_ACCEPTED, dependencies=[Depends(rate_limit("simulation_monitor", 20, 60))])
def monitor_start(body: MonitoringStartRequest, request: Request, user: CurrentUser, db: DbSession) -> dict:
    try:
        row = start_continuous_monitoring(
            db,
            scenario=body.scenario,
            rate_per_second=body.rate_per_second,
            duration_seconds=body.duration_seconds,
            benign_ratio=body.benign_ratio,
            username=user.username,
        )
    except SimulationInputError as exc:
        db.rollback()
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
    except SimulationBusyError as exc:
        db.rollback()
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(exc)) from exc
    return {"run": simulation_run_to_dict(row), "state": simulation_state()}


@router.post("/stop")
def stop(_: CurrentUser) -> dict:
    requested = stop_simulation()
    if not requested:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail="No simulation or synthetic monitoring run is active.")
    bus.publish("simulation", {"status": "stopping", "stage": "Stop requested"})
    return {"stop_requested": True, "state": simulation_state()}


@router.get("/runs/{run_id}")
def run_detail(run_id: str, _: CurrentUser, db: DbSession) -> dict:
    row = db.get(SimulationRun, run_id)
    if row is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Simulation run not found.")
    return {"run": simulation_run_to_dict(row)}
