"""Model registry and training endpoints."""
from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, Query, Request, status

from ...core.events import bus
from ...core.rate_limit import rate_limit
from ...database.models import ModelRecord, TrainingRun
from ...ml.registry import resolve_artifact_path, registry
from ...ml.training import ALGORITHM_LABELS, DEFAULT_HYPERPARAMS, TrainingInputError
from ...schemas.requests import TrainRequest
from ...services.audit import audit
from ...services.model_service import (
    TrainingBusyError,
    activate_model,
    active_model_summary,
    model_to_dict,
    start_training,
    training_run_to_dict,
    training_state,
)
from ..deps import AdminUser, CurrentUser, DbSession, client_ip

router = APIRouter(prefix="/models", tags=["models"])
training_router = APIRouter(prefix="/training", tags=["training"])


@router.get("")
def list_models(_: CurrentUser, db: DbSession) -> dict:
    rows = db.query(ModelRecord).order_by(ModelRecord.created_at.desc()).all()
    return {
        "items": [model_to_dict(r) for r in rows],
        "total": len(rows),
        "active": active_model_summary(db),
        "training": training_state(),
        "algorithms": [
            {"key": "random_forest", "label": ALGORITHM_LABELS["random_forest"], "hyperparameters": {k: v for k, v in DEFAULT_HYPERPARAMS["random_forest"].items() if k != "random_state"}},
            {"key": "logistic_regression", "label": ALGORITHM_LABELS["logistic_regression"], "hyperparameters": {k: v for k, v in DEFAULT_HYPERPARAMS["logistic_regression"].items() if k != "random_state"}},
        ],
    }


@router.get("/active")
def get_active(_: CurrentUser, db: DbSession) -> dict:
    return active_model_summary(db)


@router.get("/{model_id}")
def get_model(model_id: str, _: CurrentUser, db: DbSession) -> dict:
    row = db.get(ModelRecord, model_id)
    if row is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Model not found.")
    runs = db.query(TrainingRun).filter(TrainingRun.model_id == model_id).order_by(TrainingRun.started_at.desc()).limit(5).all()
    return {"model": model_to_dict(row, full=True), "runs": [training_run_to_dict(r) for r in runs]}


@router.post("/{model_id}/activate")
def activate(model_id: str, request: Request, admin: AdminUser, db: DbSession) -> dict:
    try:
        row = activate_model(db, model_id, admin.username)
    except LookupError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
    except TrainingBusyError as exc:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
    return {"model": model_to_dict(row, full=True), "active": active_model_summary(db)}


@router.delete("/{model_id}")
def delete_model(model_id: str, request: Request, admin: AdminUser, db: DbSession) -> dict:
    row = db.get(ModelRecord, model_id)
    if row is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Model not found.")
    if row.is_active:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail="Cannot delete the active model. Activate a different model first.")
    if training_state()["running"]:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail="Wait for the running training job to finish before deleting models.")
    try:
        path = resolve_artifact_path(row.artifact_path)
        if path.is_file():
            path.unlink()
    except (ValueError, OSError):
        pass
    detail = {"name": row.name, "algorithm": row.algorithm, "is_synthetic": row.is_synthetic}
    db.delete(row)
    audit(db, "model.deleted", user=admin.username, entity_type="model", entity_id=model_id, detail=detail, ip_address=client_ip(request))
    db.commit()
    registry.invalidate()
    bus.publish("models", {"event": "deleted", "model_id": model_id})
    return {"ok": True, "deleted": model_id}


# --------------------------------- training --------------------------------
@training_router.get("")
def list_training_runs(_: CurrentUser, db: DbSession, limit: int = Query(default=20, ge=1, le=100)) -> dict:
    rows = db.query(TrainingRun).order_by(TrainingRun.started_at.desc()).limit(limit).all()
    return {"items": [training_run_to_dict(r) for r in rows], "state": training_state()}


@training_router.get("/state")
def get_training_state(_: CurrentUser) -> dict:
    return training_state()


@training_router.post("", status_code=status.HTTP_202_ACCEPTED, dependencies=[Depends(rate_limit("training_start", 6, 60))])
def start(body: TrainRequest, request: Request, admin: AdminUser, db: DbSession) -> dict:
    try:
        run = start_training(db, dataset_id=body.dataset_id, algorithm=body.algorithm, hyperparams=body.hyperparameters, username=admin.username)
    except LookupError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
    except TrainingInputError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
    except TrainingBusyError as exc:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(exc)) from exc
    return {"run": training_run_to_dict(run), "state": training_state()}


@training_router.get("/{run_id}")
def get_training_run(run_id: str, _: CurrentUser, db: DbSession) -> dict:
    run = db.get(TrainingRun, run_id)
    if run is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Training run not found.")
    return {"run": training_run_to_dict(run), "state": training_state()}
