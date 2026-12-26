"""Application configuration for NIDS Sentinel.

All settings can be overridden with environment variables prefixed with ``NIDS_``
or via a ``.env`` file in the project root. Local development binds to 127.0.0.1
by default and never ships production credentials.
"""
from __future__ import annotations

import logging
import secrets
from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parents[2]
_EPHEMERAL_SECRET = secrets.token_urlsafe(48)
logger = logging.getLogger("nids.config")


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="NIDS_",
        env_file=str(PROJECT_ROOT / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    app_name: str = "NIDS Sentinel"
    app_version: str = "1.0.0"
    environment: str = "development"
    deployment_mode: str = "standard"
    host: str = "127.0.0.1"
    port: int = 8000
    debug: bool = False

    database_url: str = ""
    data_dir: str = ""
    models_dir: str = ""
    reports_dir: str = ""

    jwt_secret: str = ""
    jwt_algorithm: str = "HS256"
    access_token_expire_minutes: int = 720

    cors_origins: str = (
        "http://localhost:5173,http://127.0.0.1:5173,"
        "http://localhost:4173,http://127.0.0.1:4173"
    )

    max_upload_mb: int = 50
    max_training_rows: int = 50000
    max_analysis_rows: int = 20000
    max_validation_rows: int = 100000
    max_pcap_packets: int = 100000
    max_pcap_flows: int = 5000
    max_capture_seconds: int = 300
    max_traffic_export_rows: int = 50000
    max_traffic_page_size: int = 200

    # Disable only inside isolated test runs.
    rate_limit_enabled: bool = True

    @property
    def data_path(self) -> Path:
        return Path(self.data_dir).expanduser().resolve() if self.data_dir else PROJECT_ROOT / "data"

    @property
    def models_path(self) -> Path:
        return Path(self.models_dir).expanduser().resolve() if self.models_dir else PROJECT_ROOT / "models"

    @property
    def reports_path(self) -> Path:
        return Path(self.reports_dir).expanduser().resolve() if self.reports_dir else PROJECT_ROOT / "reports"

    @property
    def db_url(self) -> str:
        if self.database_url:
            return self.database_url
        db_file = (self.data_path / "nids_sentinel.db").as_posix()
        return f"sqlite:///{db_file}"

    @property
    def secret_key(self) -> str:
        if self.jwt_secret:
            return self.jwt_secret
        return _EPHEMERAL_SECRET

    @property
    def secret_is_ephemeral(self) -> bool:
        return not bool(self.jwt_secret)

    @property
    def is_public_demo(self) -> bool:
        return str(self.deployment_mode).strip().lower() in ("public_demo", "public", "demo")

    @property
    def cors_origin_list(self) -> list[str]:
        return [o.strip() for o in self.cors_origins.split(",") if o.strip()]

    def ensure_directories(self) -> None:
        for path in (
            self.data_path,
            self.data_path / "samples",
            self.data_path / "raw",
            self.data_path / "processed",
            self.data_path / "uploads",
            self.models_path,
            self.reports_path,
        ):
            path.mkdir(parents=True, exist_ok=True)


@lru_cache
def get_settings() -> Settings:
    settings = Settings()
    settings.ensure_directories()
    if settings.secret_is_ephemeral:
        logger.warning(
            "NIDS_JWT_SECRET is not configured; using an ephemeral secret. "
            "Sessions will be invalidated on restart. Run setup.ps1 or create .env."
        )
    return settings
