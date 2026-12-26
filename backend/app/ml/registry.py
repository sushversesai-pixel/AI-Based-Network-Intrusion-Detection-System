"""Model registry: loads and verifies locally generated Joblib artifacts.

Trust boundary: only artifacts produced by NIDS Sentinel's own training
pipeline are loaded, stored inside the configured models directory, and
verified by SHA-256 checksum (recorded at training time) before deserialisation.
Never upload or point the application at third-party Joblib/Pickle files.
"""
from __future__ import annotations

import hashlib
import logging
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import joblib
from sqlalchemy.orm import Session

from ..config import get_settings
from ..core.error_log import record_error
from ..database.models import ModelRecord
from ..detection.feature_schema import FEATURE_NAMES, FEATURE_SCHEMA_VERSION

logger = logging.getLogger("nids.registry")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def resolve_artifact_path(artifact_path: str) -> Path:
    """Resolve an artifact filename inside the models directory (no traversal)."""
    name = str(artifact_path)
    if not name or name != Path(name).name or "/" in name or "\\" in name or ".." in name:
        raise ValueError("Invalid model artifact path.")
    path = (get_settings().models_path / name).resolve()
    models_dir = get_settings().models_path.resolve()
    if models_dir not in path.parents:
        raise ValueError("Model artifact path escapes the models directory.")
    return path


@dataclass
class ModelBundle:
    model_id: str
    algorithm: str
    pipeline: Any
    classes: list[str]
    feature_names: list[str]
    feature_schema: str
    anomaly_pipeline: Any | None
    anomaly_quantiles: list[float] | None
    training_medians: dict[str, float] = field(default_factory=dict)
    imputed_features: list[str] = field(default_factory=list)
    global_importance: dict[str, float] = field(default_factory=dict)
    explainer_kind: str = "occlusion"
    is_synthetic: bool = False

    @property
    def benign_index(self) -> int:
        return self.classes.index("Benign")

    @property
    def has_anomaly(self) -> bool:
        return self.anomaly_pipeline is not None and bool(self.anomaly_quantiles)


class ModelRegistry:
    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._bundle: ModelBundle | None = None
        self._cached_model_id: str | None = None
        self._error: str | None = None
        self._error_model_id: str | None = None

    def invalidate(self) -> None:
        with self._lock:
            self._bundle = None
            self._cached_model_id = None
            self._error = None
            self._error_model_id = None

    @property
    def error(self) -> str | None:
        with self._lock:
            return self._error

    def load_bundle(self, row: ModelRecord) -> ModelBundle:
        path = resolve_artifact_path(row.artifact_path)
        if not path.is_file():
            raise FileNotFoundError(f"Model artifact not found: {row.artifact_path}")
        actual = sha256_file(path)
        if actual != row.checksum_sha256:
            raise ValueError("Model artifact checksum mismatch - refusing to load the file.")
        data = joblib.load(path)
        if not isinstance(data, dict) or data.get("format") != 1:
            raise ValueError("Unsupported model artifact format.")
        if data.get("feature_schema") != FEATURE_SCHEMA_VERSION:
            raise ValueError(
                f"Model feature schema {data.get('feature_schema')!r} is incompatible with "
                f"application schema {FEATURE_SCHEMA_VERSION!r}."
            )
        if list(data.get("feature_names", [])) != FEATURE_NAMES:
            raise ValueError("Model feature list does not match the application feature schema.")
        pipeline = data.get("pipeline")
        if pipeline is None or not hasattr(pipeline, "predict_proba"):
            raise ValueError("Model artifact does not contain a usable classifier pipeline.")
        classes = [str(c) for c in data.get("classes", [])]
        if "Benign" not in classes:
            raise ValueError("Model classes must include 'Benign'.")
        return ModelBundle(
            model_id=row.id,
            algorithm=row.algorithm,
            pipeline=pipeline,
            classes=classes,
            feature_names=list(data["feature_names"]),
            feature_schema=data["feature_schema"],
            anomaly_pipeline=data.get("anomaly_pipeline"),
            anomaly_quantiles=data.get("anomaly_quantiles"),
            training_medians={k: float(v) for k, v in (data.get("training_medians") or {}).items()},
            imputed_features=list(data.get("imputed_features") or []),
            global_importance={k: float(v) for k, v in (data.get("global_importance") or {}).items()},
            explainer_kind=str(data.get("explainer_kind") or "occlusion"),
            is_synthetic=bool(row.is_synthetic),
        )

    def get_active(self, db: Session) -> ModelBundle | None:
        with self._lock:
            row = (
                db.query(ModelRecord)
                .filter(ModelRecord.is_active.is_(True))
                .order_by(ModelRecord.created_at.desc())
                .first()
            )
            if row is None:
                self._bundle = None
                self._cached_model_id = None
                self._error = None
                self._error_model_id = None
                return None
            if self._error_model_id == row.id and self._bundle is None and self._error:
                return None
            if self._bundle is not None and self._cached_model_id == row.id:
                return self._bundle
            try:
                bundle = self.load_bundle(row)
            except Exception as exc:  # noqa: BLE001 - surface any load failure gracefully
                self._bundle = None
                self._cached_model_id = None
                self._error = f"Active model {row.id} could not be loaded: {exc}"
                self._error_model_id = row.id
                record_error("model_registry", self._error)
                logger.error(self._error)
                return None
            self._bundle = bundle
            self._cached_model_id = row.id
            self._error = None
            self._error_model_id = None
            return bundle


registry = ModelRegistry()
