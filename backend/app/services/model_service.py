"""Model training orchestration, activation/rollback and serializers."""
from __future__ import annotations

import threading
from typing import Any

import joblib
from sqlalchemy import func
from sqlalchemy.orm import Session

from ..config import get_settings
from ..core.error_log import record_error
from ..core.events import bus
from ..database.base import utcnow
from ..database.models import Dataset, ModelRecord, TrainingRun
from ..database.session import SessionLocal
from ..detection.feature_schema import FEATURE_SCHEMA_VERSION
from ..detection.types import new_id
from ..ml.registry import registry, sha256_file
from ..ml.training import (
    ALGORITHM_LABELS,
    TrainingInputError,
    train_model,
    validate_hyperparams,
)
from .audit import audit
from .dataset_service import load_prepared_dataset

_state = {"running": False, "run_id": None}
_state_lock = threading.Lock()

CORE_METRIC_KEYS = (
    "accuracy",
    "balanced_accuracy",
    "precision_macro",
    "recall_macro",
    "f1_macro",
    "f1_weighted",
    "precision_binary",
    "recall_binary",
    "f1_binary",
    "false_positive_rate",
    "false_negative_rate",
    "roc_auc",
    "pr_auc",
    "roc_auc_ovr_macro",
    "macro_pr_auc",
)


class TrainingBusyError(RuntimeError):
    pass


def training_state() -> dict[str, Any]:
    with _state_lock:
        return dict(_state)


def model_to_dict(row: ModelRecord, *, full: bool = False) -> dict[str, Any]:
    metrics = row.metrics or {}
    if full:
        metrics_out = metrics
    else:
        metrics_out = {k: metrics.get(k) for k in CORE_METRIC_KEYS if k in metrics}
        metrics_out["binary_confusion"] = metrics.get("binary_confusion")
        metrics_out["sizes"] = metrics.get("sizes")
    return {
        "id": row.id,
        "name": row.name,
        "algorithm": row.algorithm,
        "algorithm_label": ALGORITHM_LABELS.get(row.algorithm, row.algorithm),
        "version": row.version,
        "dataset_id": row.dataset_id,
        "dataset_name": row.dataset_name,
        "feature_schema": row.feature_schema,
        "compatible": row.feature_schema == FEATURE_SCHEMA_VERSION,
        "labels": row.labels or [],
        "metrics": metrics_out,
        "hyperparameters": row.hyperparameters or {},
        "training_config": row.training_config or {},
        "imputed_features": row.imputed_features or [],
        "checksum_sha256": row.checksum_sha256,
        "status": row.status,
        "is_active": row.is_active,
        "is_synthetic": row.is_synthetic,
        "training_duration_seconds": row.training_duration_seconds,
        "inference_latency_ms": row.inference_latency_ms,
        "library_versions": row.library_versions or {},
        "notes": row.notes,
        "created_by": row.created_by,
        "created_at": row.created_at,
    }


def training_run_to_dict(run: TrainingRun) -> dict[str, Any]:
    return {
        "id": run.id,
        "model_id": run.model_id,
        "dataset_id": run.dataset_id,
        "algorithm": run.algorithm,
        "algorithm_label": ALGORITHM_LABELS.get(run.algorithm, run.algorithm),
        "status": run.status,
        "progress": run.progress,
        "stage": run.stage,
        "logs": run.logs or [],
        "config": run.config or {},
        "error": run.error,
        "started_at": run.started_at,
        "completed_at": run.completed_at,
        "duration_seconds": run.duration_seconds,
        "created_by": run.created_by,
    }


def active_model_summary(db: Session) -> dict[str, Any]:
    row = db.query(ModelRecord).filter(ModelRecord.is_active.is_(True)).order_by(ModelRecord.created_at.desc()).first()
    if row is None:
        return {"id": None, "available": False, "status": "none", "error": registry.error, "compatible": False}
    bundle = registry.get_active(db)
    return {
        "id": row.id,
        "name": row.name,
        "algorithm": row.algorithm,
        "algorithm_label": ALGORITHM_LABELS.get(row.algorithm, row.algorithm),
        "version": row.version,
        "label": f"{row.name} ({row.id})",
        "feature_schema": row.feature_schema,
        "schema_version": FEATURE_SCHEMA_VERSION,
        "compatible": row.feature_schema == FEATURE_SCHEMA_VERSION,
        "available": bundle is not None,
        "status": "active" if bundle is not None else "error",
        "is_synthetic": row.is_synthetic,
        "trained_at": row.created_at,
        "error": registry.error,
    }


def start_training(
    db: Session,
    *,
    dataset_id: str,
    algorithm: str,
    hyperparams: dict[str, Any] | None,
    username: str | None,
) -> TrainingRun:
    dataset = db.get(Dataset, dataset_id)
    if dataset is None:
        raise LookupError("Dataset not found.")
    if dataset.status != "validated":
        raise TrainingInputError("Dataset did not pass validation and cannot be used for training.")
    clean = validate_hyperparams(algorithm, hyperparams or {})
    run_id = new_id("TRN")
    model_id = new_id("MDL")
    with _state_lock:
        if _state["running"]:
            raise TrainingBusyError("A training job is already running. Wait for it to finish before starting another.")
        _state["running"] = True
        _state["run_id"] = run_id
    try:
        run = TrainingRun(
            id=run_id,
            dataset_id=dataset_id,
            algorithm=algorithm,
            status="queued",
            progress=0,
            stage="Queued",
            logs=[{"ts": utcnow().isoformat(), "message": f"Training run queued: {ALGORITHM_LABELS[algorithm]} on dataset '{dataset.name}'."}],
            config={"hyperparameters": clean, "dataset_name": dataset.name, "dataset_id": dataset_id},
            created_by=username,
            started_at=utcnow(),
        )
        db.add(run)
        audit(
            db,
            "model.training_started",
            user=username,
            entity_type="training_run",
            entity_id=run_id,
            detail={"dataset_id": dataset_id, "algorithm": algorithm, "hyperparameters": clean, "model_id": model_id},
        )
        db.commit()
    except Exception:
        with _state_lock:
            _state["running"] = False
            _state["run_id"] = None
        raise

    try:
        thread = threading.Thread(
            target=_training_worker,
            args=(run_id, model_id, dataset_id, algorithm, clean, username),
            daemon=True,
            name=f"training-{run_id}",
        )
        thread.start()
    except Exception as exc:
        with _state_lock:
            _state["running"] = False
            _state["run_id"] = None
        raise RuntimeError(f"Could not start training worker: {exc}") from exc
    return run


def _training_worker(run_id: str, model_id: str, dataset_id: str, algorithm: str, hyperparams: dict[str, Any], username: str | None) -> None:
    settings = get_settings()
    db = SessionLocal()
    artifact_path = settings.models_path / f"{model_id}.joblib"
    artifact_written = False
    try:
        run = db.get(TrainingRun, run_id)
        if run is None:
            raise RuntimeError("Training run record disappeared.")
        run.status = "running"
        run.stage = "Loading dataset"
        run.logs = [*(run.logs or []), {"ts": utcnow().isoformat(), "message": "Loading and validating dataset rows..."}]
        db.commit()

        def progress(pct: int, stage: str, message: str) -> None:
            run.progress = int(max(0, min(100, pct)))
            run.stage = stage
            run.logs = [*(run.logs or []), {"ts": utcnow().isoformat(), "message": message}][-80:]
            db.commit()
            bus.publish("training", {"run_id": run_id, "status": "running", "progress": run.progress, "stage": stage, "message": message})

        dataset = db.get(Dataset, dataset_id)
        if dataset is None:
            raise TrainingInputError("Dataset not found.")
        prepared, truncated = load_prepared_dataset(dataset, settings.max_training_rows)
        if truncated:
            progress(10, "Loading dataset", f"Dataset truncated to the first {settings.max_training_rows:,} rows (row cap).")
        result = train_model(
            prepared,
            algorithm=algorithm,
            hyperparams=hyperparams,
            model_id=model_id,
            is_synthetic=dataset.is_synthetic,
            progress=progress,
        )
        progress(98, "Saving model artifact", "Writing joblib artifact and computing checksum...")
        joblib.dump(result["bundle"], artifact_path, compress=3)
        artifact_written = True
        checksum = sha256_file(artifact_path)

        current = db.query(func.count(ModelRecord.id)).filter(ModelRecord.algorithm == algorithm).scalar() or 0
        version = int(current) + 1
        notes = ""
        if dataset.is_synthetic:
            notes = "Trained on synthetic data only. Metrics describe the synthetic distribution and do not establish real-world effectiveness."
        else:
            notes = f"Trained on dataset '{dataset.name}' ({dataset.source_type})."
        model = ModelRecord(
            id=model_id,
            name=f"{ALGORITHM_LABELS[algorithm]} v{version}",
            algorithm=algorithm,
            version=version,
            dataset_id=dataset.id,
            dataset_name=dataset.name,
            feature_schema=FEATURE_SCHEMA_VERSION,
            labels=result["classes"],
            metrics=result["metrics"],
            hyperparameters=result["hyperparameters"],
            training_config=result["training_config"],
            imputed_features=result["imputed_features"],
            artifact_path=artifact_path.name,
            checksum_sha256=checksum,
            status="ready",
            is_active=False,
            is_synthetic=dataset.is_synthetic,
            training_duration_seconds=result["training_duration_seconds"],
            inference_latency_ms=result["inference_latency_ms"],
            library_versions=result["library_versions"],
            notes=notes,
            created_by=username,
            created_at=utcnow(),
        )
        db.add(model)
        run.model_id = model_id
        run.status = "completed"
        run.progress = 100
        run.stage = "Completed"
        run.completed_at = utcnow()
        run.duration_seconds = (run.completed_at - run.started_at).total_seconds()
        run.logs = [
            *(run.logs or []),
            {
                "ts": utcnow().isoformat(),
                "message": f"Model {model.name} ({model_id}) saved and ready for activation. Test macro F1: {result['metrics']['f1_macro']:.4f}.",
            },
        ][-80:]
        audit(
            db,
            "model.trained",
            user=username,
            entity_type="model",
            entity_id=model_id,
            detail={
                "run_id": run_id,
                "algorithm": algorithm,
                "dataset_id": dataset.id,
                "is_synthetic": dataset.is_synthetic,
                "f1_macro": result["metrics"]["f1_macro"],
                "training_seconds": result["training_duration_seconds"],
            },
        )
        db.commit()
        registry.invalidate()
        bus.publish("training", {"run_id": run_id, "status": "completed", "progress": 100, "stage": "Completed", "model_id": model_id})
        bus.publish("models", {"model_id": model_id, "event": "trained"})
    except Exception as exc:  # noqa: BLE001 - every failure must be persisted
        try:
            db.rollback()
        except Exception:  # pragma: no cover
            pass
        if artifact_written and artifact_path.exists():
            try:
                artifact_path.unlink()
            except OSError:  # pragma: no cover
                pass
        message = str(exc)[:1000]
        try:
            run = db.get(TrainingRun, run_id)
            if run is not None:
                run.status = "failed"
                run.stage = "Failed"
                run.error = message
                run.completed_at = utcnow()
                run.logs = [*(run.logs or []), {"ts": utcnow().isoformat(), "message": f"Training failed: {message}"}][-80:]
                audit(db, "model.training_failed", user=username, entity_type="training_run", entity_id=run_id, detail={"error": message}, level="error")
                db.commit()
        except Exception:  # pragma: no cover
            db.rollback()
        record_error("training", f"Training run {run_id} failed: {message}")
        bus.publish("training", {"run_id": run_id, "status": "failed", "error": message, "progress": 0, "stage": "Failed"})
    finally:
        db.close()
        with _state_lock:
            _state["running"] = False
            if _state["run_id"] == run_id:
                _state["run_id"] = None


def activate_model(db: Session, model_id: str, username: str | None) -> ModelRecord:
    """Activate a validated, compatible model. Also used for rollback to an earlier model."""
    row = db.get(ModelRecord, model_id)
    if row is None:
        raise LookupError("Model not found.")
    if row.feature_schema != FEATURE_SCHEMA_VERSION:
        raise ValueError(
            f"Model was trained with feature schema {row.feature_schema}, but this application requires "
            f"{FEATURE_SCHEMA_VERSION}. Retrain the model."
        )
    try:
        registry.load_bundle(row)
    except Exception as exc:  # noqa: BLE001
        raise ValueError(f"Model cannot be activated: {exc}") from exc
    if training_state()["running"]:
        raise TrainingBusyError("Wait for the running training job to finish before changing the active model.")
    previous = db.query(ModelRecord).filter(ModelRecord.is_active.is_(True)).first()
    previous_id = previous.id if previous else None
    db.query(ModelRecord).filter(ModelRecord.is_active.is_(True)).update({ModelRecord.is_active: False, ModelRecord.status: "ready"}, synchronize_session=False)
    row = db.get(ModelRecord, model_id)
    assert row is not None
    row.is_active = True
    row.status = "active"
    audit(
        db,
        "model.activated",
        user=username,
        entity_type="model",
        entity_id=model_id,
        detail={"previous_model_id": previous_id, "name": row.name, "is_synthetic": row.is_synthetic},
    )
    db.commit()
    registry.invalidate()
    bus.publish("models", {"model_id": model_id, "active_model_id": model_id, "previous_model_id": previous_id})
    db.refresh(row)
    return row
