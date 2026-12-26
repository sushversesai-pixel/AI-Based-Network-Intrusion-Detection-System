"""Dataset management: synthetic generation, CSV upload/validation, preview, analysis, deletion."""
from __future__ import annotations

import json

from fastapi import APIRouter, Depends, File, Form, HTTPException, Query, Request, UploadFile, status

from ...config import get_settings
from ...core.events import bus
from ...core.rate_limit import rate_limit
from ...database.models import Dataset, ModelRecord
from ...schemas.requests import SyntheticDatasetRequest
from ...services.analysis_service import analyze_dataset
from ...services.audit import audit
from ...services.dataset_service import (
    ALLOWED_SOURCE_TYPES,
    dataset_preview,
    dataset_to_dict,
    delete_dataset,
    generate_synthetic_dataset,
    save_uploaded_dataset,
)
from ..deps import AdminUser, CurrentUser, DbSession, client_ip

router = APIRouter(prefix="/datasets", tags=["datasets"])

SOURCE_TYPE_INFO = [
    {"key": "auto", "label": "Auto-detect", "description": "Detect CIC-IDS2017, UNSW-NB15 or a custom CSV from column names."},
    {"key": "cicids2017", "label": "CIC-IDS2017 CSV", "description": "CICFlowMeter feature CSV (Label column)."},
    {"key": "unsw_nb15", "label": "UNSW-NB15 CSV (partial)", "description": "UNSW-NB15 flow CSV; unavailable features are median-imputed and listed."},
    {"key": "custom", "label": "Custom CSV", "description": "Map your own columns to the 23-feature schema and choose the label column."},
]


@router.get("")
def list_datasets(_: CurrentUser, db: DbSession, page: int = Query(default=1, ge=1), page_size: int = Query(default=25, ge=1, le=100)) -> dict:
    q = db.query(Dataset)
    total = int(q.count())
    rows = q.order_by(Dataset.created_at.desc()).offset((page - 1) * page_size).limit(page_size).all()
    usage: dict[str, int] = {}
    for ds in rows:
        usage[ds.id] = int(db.query(ModelRecord).filter(ModelRecord.dataset_id == ds.id).count())
    items = []
    for ds in rows:
        item = dataset_to_dict(ds)
        item["models_trained"] = usage.get(ds.id, 0)
        items.append(item)
    return {"items": items, "total": total, "page": page, "page_size": page_size, "source_types": SOURCE_TYPE_INFO}


@router.post("/synthetic", status_code=status.HTTP_201_CREATED, dependencies=[Depends(rate_limit("dataset_synthetic", 10, 60))])
def create_synthetic(body: SyntheticDatasetRequest, request: Request, user: CurrentUser, db: DbSession) -> dict:
    try:
        ds = generate_synthetic_dataset(db, n=body.n, seed=body.seed, name=body.name, description=body.description, created_by=user.username)
    except ValueError as exc:
        db.rollback()
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
    bus.publish("datasets", {"event": "created", "dataset_id": ds.id, "rows": ds.row_count})
    return {"dataset": dataset_to_dict(ds)}


@router.post("/upload", status_code=status.HTTP_201_CREATED, dependencies=[Depends(rate_limit("dataset_upload", 20, 60))])
async def upload_dataset(
    request: Request,
    user: CurrentUser,
    db: DbSession,
    file: UploadFile = File(...),
    name: str | None = Form(default=None),
    description: str | None = Form(default=None),
    source_type: str = Form(default="auto"),
    label_column: str | None = Form(default=None),
    column_mapping: str | None = Form(default=None),
    label_mapping: str | None = Form(default=None),
) -> dict:
    settings = get_settings()
    max_bytes = settings.max_upload_mb * 1024 * 1024
    content = await file.read(max_bytes + 1)
    await file.close()
    if len(content) > max_bytes:
        raise HTTPException(status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE, detail=f"File exceeds the {settings.max_upload_mb} MB upload limit.")

    def _parse_json_object(raw: str | None, field_name: str) -> dict | None:
        if raw is None or not raw.strip():
            return None
        try:
            parsed = json.loads(raw)
        except json.JSONDecodeError as exc:
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=f"{field_name} is not valid JSON.") from exc
        if not isinstance(parsed, dict):
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=f"{field_name} must be a JSON object.")
        return {str(k): str(v) for k, v in parsed.items()}

    mapping = _parse_json_object(column_mapping, "column_mapping")
    label_map = _parse_json_object(label_mapping, "label_mapping")
    if source_type not in ALLOWED_SOURCE_TYPES:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=f"source_type must be one of: {', '.join(ALLOWED_SOURCE_TYPES)}.")
    try:
        ds = save_uploaded_dataset(
            db,
            filename=file.filename or "upload.csv",
            content=content,
            name=name,
            description=description,
            source_type=source_type,
            column_mapping=mapping,
            label_column=(label_column or "").strip() or None,
            label_mapping=label_map,
            created_by=user.username,
        )
    except ValueError as exc:
        db.rollback()
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
    bus.publish("datasets", {"event": "created", "dataset_id": ds.id, "rows": ds.row_count})
    return {"dataset": dataset_to_dict(ds)}


@router.get("/{dataset_id}")
def get_dataset(dataset_id: str, _: CurrentUser, db: DbSession) -> dict:
    ds = db.get(Dataset, dataset_id)
    if ds is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Dataset not found.")
    models = [{"id": m.id, "name": m.name, "is_active": m.is_active} for m in db.query(ModelRecord).filter(ModelRecord.dataset_id == dataset_id).all()]
    return {"dataset": dataset_to_dict(ds), "models": models}


@router.get("/{dataset_id}/preview")
def preview(dataset_id: str, _: CurrentUser, db: DbSession, limit: int = Query(default=15, ge=1, le=50)) -> dict:
    ds = db.get(Dataset, dataset_id)
    if ds is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Dataset not found.")
    try:
        return {"dataset_id": ds.id, "name": ds.name, **dataset_preview(ds, limit=limit)}
    except FileNotFoundError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc


@router.post("/{dataset_id}/analyze", dependencies=[Depends(rate_limit("dataset_analyze", 10, 60))])
def analyze(dataset_id: str, request: Request, user: CurrentUser, db: DbSession) -> dict:
    ds = db.get(Dataset, dataset_id)
    if ds is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Dataset not found.")
    try:
        summary = analyze_dataset(db, ds, username=user.username)
    except ValueError as exc:
        db.rollback()
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
    except FileNotFoundError as exc:
        db.rollback()
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
    return {"analysis": summary}


@router.delete("/{dataset_id}")
def delete(dataset_id: str, request: Request, admin: AdminUser, db: DbSession) -> dict:
    ds = db.get(Dataset, dataset_id)
    if ds is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Dataset not found.")
    linked = db.query(ModelRecord).filter(ModelRecord.dataset_id == dataset_id).count()
    delete_dataset(db, ds, admin.username)
    bus.publish("datasets", {"event": "deleted", "dataset_id": dataset_id})
    return {"ok": True, "deleted": dataset_id, "models_now_unlinked": int(linked)}
