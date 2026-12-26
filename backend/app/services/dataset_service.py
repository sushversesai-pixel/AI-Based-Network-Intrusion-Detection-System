"""Dataset lifecycle service: synthetic generation, secure upload, validation, preview, deletion."""
from __future__ import annotations

import hashlib
import io
import re
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sqlalchemy.orm import Session

from ..config import get_settings
from ..database.base import utcnow
from ..database.models import Dataset
from ..detection.types import new_id
from ..ml.dataset import (
    PreparedDataset,
    dataset_summary_for_storage,
    duplicate_count,
    prepare_dataset,
    prepare_dataset_file,
    read_csv_bounded,
)
from ..ml.synthetic import generate_training_dataset
from .audit import audit

ALLOWED_SOURCE_TYPES = ("auto", "cicids2017", "unsw_nb15", "custom", "synthetic")
_SAFE_NAME = re.compile(r"[^A-Za-z0-9 _().-]+")


def safe_display_name(name: str, fallback: str = "dataset") -> str:
    cleaned = _SAFE_NAME.sub("", (name or "").strip())[:120].strip()
    return cleaned or fallback


def dataset_to_dict(row: Dataset) -> dict[str, Any]:
    return {
        "id": row.id,
        "name": row.name,
        "description": row.description,
        "source_type": row.source_type,
        "file_size_bytes": row.file_size_bytes,
        "checksum_sha256": row.checksum_sha256,
        "row_count": row.row_count,
        "feature_count": row.feature_count,
        "benign_count": row.benign_count,
        "attack_count": row.attack_count,
        "label_counts": row.label_counts or {},
        "columns": row.columns or [],
        "column_mapping": row.column_mapping or {},
        "label_column": row.label_column,
        "label_mapping": row.label_mapping or {},
        "missing_values": row.missing_values or {},
        "duplicate_count": row.duplicate_count,
        "validation_warnings": row.validation_warnings or [],
        "status": row.status,
        "is_synthetic": row.is_synthetic,
        "created_by": row.created_by,
        "created_at": row.created_at,
    }


def _sha256_bytes(content: bytes) -> str:
    return hashlib.sha256(content).hexdigest()


def _persist_dataframe(
    db: Session,
    df: pd.DataFrame,
    *,
    name: str,
    description: str | None,
    source_type: str,
    label_column: str | None,
    column_mapping: dict[str, str] | None,
    label_mapping: dict[str, str] | None,
    created_by: str | None,
    is_synthetic: bool,
    directory: Path,
) -> Dataset:
    settings = get_settings()
    dataset_id = new_id("DS")
    directory.mkdir(parents=True, exist_ok=True)
    target = (directory / f"{dataset_id}.csv").resolve()
    if directory.resolve() not in target.parents:
        raise ValueError("Invalid dataset storage path.")
    df.to_csv(target, index=False)

    prepared = prepare_dataset(
        df,
        source_type=("custom" if source_type == "synthetic" else source_type),
        column_mapping=column_mapping,
        label_column=label_column,
        label_mapping=label_mapping,
    )
    duplicates = duplicate_count(prepared.features, prepared.labels)
    content = target.read_bytes()
    summary = dataset_summary_for_storage(
        prepared,
        duplicate_rows=duplicates,
        raw_columns=[str(c) for c in df.columns],
        total_csv_rows=int(len(df)),
    )
    row = Dataset(
        id=dataset_id,
        name=name,
        description=description,
        source_type="synthetic" if is_synthetic else prepared.source_type,
        file_path=f"{directory.name}/{target.name}",
        file_size_bytes=len(content),
        checksum_sha256=_sha256_bytes(content),
        row_count=summary["row_count"],
        feature_count=summary["feature_count"],
        benign_count=summary["benign_count"],
        attack_count=summary["attack_count"],
        label_counts=summary["label_counts"],
        columns=summary["columns"],
        column_mapping=summary["column_mapping"],
        label_column=summary["label_column"],
        label_mapping=summary["label_mapping"],
        missing_values=summary["missing_values"],
        duplicate_count=summary["duplicate_count"],
        validation_warnings=summary["validation_warnings"],
        status=summary["status"],
        is_synthetic=is_synthetic,
        created_by=created_by,
        created_at=utcnow(),
    )
    db.add(row)
    audit(
        db,
        "dataset.created",
        user=created_by,
        entity_type="dataset",
        entity_id=dataset_id,
        detail={"name": name, "source_type": row.source_type, "rows": row.row_count, "status": row.status},
    )
    db.commit()
    db.refresh(row)
    return row


def generate_synthetic_dataset(
    db: Session,
    *,
    n: int = 6000,
    seed: int = 42,
    name: str | None = None,
    description: str | None = None,
    created_by: str | None = None,
) -> Dataset:
    df = generate_training_dataset(n=n, seed=seed)
    display = safe_display_name(name or f"Synthetic demo dataset (n={len(df)}, seed={seed})")
    ds = _persist_dataframe(
        db,
        df,
        name=display,
        description=description
        or "Reproducible synthetic network-flow dataset generated locally (Benign + six attack families). Synthetic only - not real traffic.",
        source_type="synthetic",
        label_column="Label",
        column_mapping=None,
        label_mapping=None,
        created_by=created_by,
        is_synthetic=True,
        directory=get_settings().data_path / "samples",
    )
    return ds


def dataset_file_path(row: Dataset) -> Path:
    settings = get_settings()
    rel = Path(row.file_path)
    allowed_roots = [(settings.data_path / "samples").resolve(), (settings.data_path / "uploads").resolve()]
    if rel.is_absolute() or ".." in rel.parts:
        raise ValueError("Invalid dataset path.")
    path = (settings.data_path / rel).resolve()
    if not any(root in path.parents for root in allowed_roots):
        raise ValueError("Dataset path escapes the data directory.")
    if not path.is_file():
        raise FileNotFoundError("Dataset file is missing from disk.")
    return path


def save_uploaded_dataset(
    db: Session,
    *,
    filename: str,
    content: bytes,
    name: str | None,
    description: str | None,
    source_type: str = "auto",
    column_mapping: dict[str, str] | None = None,
    label_column: str | None = None,
    label_mapping: dict[str, str] | None = None,
    created_by: str | None = None,
) -> Dataset:
    settings = get_settings()
    if source_type not in ALLOWED_SOURCE_TYPES:
        raise ValueError(f"Unsupported source_type '{source_type}'.")
    if len(content) == 0:
        raise ValueError("Uploaded file is empty.")
    if len(content) > settings.max_upload_mb * 1024 * 1024:
        raise ValueError(f"File exceeds the {settings.max_upload_mb} MB upload limit.")
    if b"\x00" in content[:4096]:
        raise ValueError("Uploaded file appears to be binary, not CSV text.")
    original = Path(filename or "upload.csv").name
    if not original.lower().endswith(".csv"):
        raise ValueError("Only .csv files are accepted.")
    if (column_mapping is not None and not isinstance(column_mapping, dict)) or (label_mapping is not None and not isinstance(label_mapping, dict)):
        raise ValueError("column_mapping and label_mapping must be JSON objects.")
    try:
        text = content.decode("utf-8-sig")
    except UnicodeDecodeError:
        try:
            text = content.decode("latin-1")
        except UnicodeDecodeError as exc:  # pragma: no cover
            raise ValueError("File is not valid CSV text.") from exc
    # pandas silently renames duplicate headers (a, a.1, ...), so inspect the raw header first.
    import csv as _csv

    try:
        raw_header = next(_csv.reader([text.splitlines()[0]])) if text.strip() else []
    except (_csv.Error, StopIteration):
        raw_header = []
    seen_columns: set[str] = set()
    seen_folded: set[str] = set()
    raw_dupes: list[str] = []
    for col in raw_header:
        key = col.strip()
        folded = key.lower()
        if (key in seen_columns or folded in seen_folded) and key not in raw_dupes:
            raw_dupes.append(key)
        seen_columns.add(key)
        seen_folded.add(folded)
    if raw_dupes:
        raise ValueError(
            f"CSV has duplicate column names: {', '.join(raw_dupes[:5])}. Rename them before uploading."
        )
    try:
        df = pd.read_csv(io.StringIO(text), low_memory=False)
    except pd.errors.EmptyDataError as exc:
        raise ValueError("The CSV file is empty or has no header row.") from exc
    except pd.errors.ParserError as exc:
        raise ValueError(f"The file could not be parsed as CSV: {exc}") from exc
    if df.empty:
        raise ValueError("The CSV file has no data rows.")
    if len(df) > settings.max_validation_rows:
        raise ValueError(
            f"CSV has {len(df):,} rows; the validation limit is {settings.max_validation_rows:,}. "
            "Split the file or raise NIDS_MAX_VALIDATION_ROWS."
        )
    if len(df.columns) > 500:
        raise ValueError("CSV has too many columns (limit 500).")
    if df.columns.duplicated().any():
        dupes = sorted({str(c) for c in df.columns[df.columns.duplicated()]})
        raise ValueError(f"CSV has duplicate column names: {', '.join(dupes[:5])}. Rename them before uploading.")

    display = safe_display_name(name or original, fallback="uploaded dataset")
    row = _persist_dataframe(
        db,
        df,
        name=display,
        description=description or f"Uploaded CSV: {original}",
        source_type=source_type,
        label_column=label_column,
        column_mapping=column_mapping,
        label_mapping=label_mapping,
        created_by=created_by,
        is_synthetic=False,
        directory=settings.data_path / "uploads",
    )
    return row


def load_prepared_dataset(row: Dataset, max_rows: int) -> tuple[PreparedDataset, bool]:
    path = dataset_file_path(row)
    if row.source_type == "synthetic":
        raw = read_csv_bounded(str(path), nrows=max_rows + 1)
        truncated = len(raw) > max_rows
        if truncated:
            raw = raw.iloc[:max_rows].reset_index(drop=True)
        prepared = prepare_dataset(raw, source_type="custom", label_column="Label")
        return prepared, truncated
    prepared, _, truncated = prepare_dataset_file(
        str(path),
        source_type=row.source_type if row.source_type in ("cicids2017", "unsw_nb15") else "custom",
        column_mapping=(row.column_mapping or None) if row.source_type == "custom" else None,
        label_column=row.label_column,
        label_mapping=(row.label_mapping or None) if row.source_type == "custom" else None,
        max_rows=max_rows,
    )
    return prepared, truncated


def dataset_preview(row: Dataset, limit: int = 20) -> dict[str, Any]:
    path = dataset_file_path(row)
    try:
        df = read_csv_bounded(str(path), nrows=limit)
    except ValueError:
        raise
    clean = df.astype(object).where(pd.notna(df), None)
    rows = []
    for record in clean.to_dict(orient="records"):
        rows.append({str(k): _json_safe(v) for k, v in record.items()})
    return {"columns": [str(c) for c in df.columns], "rows": rows, "preview_rows": len(rows), "total_rows": row.row_count}


def _json_safe(value: Any) -> Any:
    if value is None:
        return None
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        f = float(value)
        return f if np.isfinite(f) else None
    if isinstance(value, float):
        return value if np.isfinite(value) else None
    if isinstance(value, (np.bool_,)):
        return bool(value)
    if isinstance(value, (str, int, bool)):
        return value
    return str(value)


def delete_dataset(db: Session, row: Dataset, username: str | None) -> None:
    path: Path | None = None
    try:
        path = dataset_file_path(row)
    except (ValueError, FileNotFoundError):
        path = None
    if path is not None and path.is_file():
        path.unlink()
    detail = {"name": row.name, "rows": row.row_count}
    db.delete(row)
    audit(db, "dataset.deleted", user=username, entity_type="dataset", entity_id=row.id, detail=detail)
    db.commit()
