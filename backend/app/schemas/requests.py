"""Strict request-body models. Unknown fields are rejected (extra='forbid')."""
from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


# ----------------------------- auth ----------------------------------------
class SetupRequest(StrictModel):
    username: str = Field(min_length=3, max_length=32, pattern=r"^[A-Za-z0-9_.-]+$")
    password: str = Field(min_length=1, max_length=128)
    email: str | None = Field(default=None, max_length=255)
    full_name: str | None = Field(default=None, max_length=120)


class LoginRequest(StrictModel):
    username: str = Field(min_length=1, max_length=64)
    password: str = Field(min_length=1, max_length=256)


class ChangePasswordRequest(StrictModel):
    current_password: str = Field(min_length=1, max_length=256)
    new_password: str = Field(min_length=1, max_length=128)


class CreateUserRequest(StrictModel):
    username: str = Field(min_length=3, max_length=32, pattern=r"^[A-Za-z0-9_.-]+$")
    password: str = Field(min_length=1, max_length=128)
    role: Literal["admin", "analyst"] = "analyst"
    email: str | None = Field(default=None, max_length=255)
    full_name: str | None = Field(default=None, max_length=120)


class UpdateUserRequest(StrictModel):
    role: Literal["admin", "analyst"] | None = None
    is_active: bool | None = None
    password: str | None = Field(default=None, max_length=128)
    email: str | None = Field(default=None, max_length=255)
    full_name: str | None = Field(default=None, max_length=120)


class ProfileUpdateRequest(StrictModel):
    email: str | None = Field(default=None, max_length=255)
    full_name: str | None = Field(default=None, max_length=120)


# ----------------------------- datasets ------------------------------------
class SyntheticDatasetRequest(StrictModel):
    n: int = Field(default=6000, ge=200, le=200000)
    seed: int = Field(default=42, ge=0, le=2**31 - 1)
    name: str | None = Field(default=None, max_length=120)
    description: str | None = Field(default=None, max_length=1000)


class DatasetAnalyzeRequest(StrictModel):
    pass


# ----------------------------- simulation ----------------------------------
class SimulationRunRequest(StrictModel):
    scenario: str = Field(min_length=1, max_length=48)
    records: int = Field(default=600, ge=1, le=5000)
    duration_seconds: float = Field(default=120, ge=1, le=3600)
    rate_per_second: float = Field(default=5, ge=0.1, le=200)
    seed: int = Field(default=42, ge=0, le=2**31 - 1)
    benign_ratio: float = Field(default=0.6, ge=0.05, le=0.95)


class MonitoringStartRequest(StrictModel):
    scenario: str = Field(min_length=1, max_length=48)
    rate_per_second: float = Field(default=3, ge=0.1, le=50)
    duration_seconds: int = Field(default=0, ge=0, le=86400)
    benign_ratio: float = Field(default=0.6, ge=0.05, le=0.95)


# ----------------------------- models --------------------------------------
class TrainRequest(StrictModel):
    dataset_id: str = Field(min_length=3, max_length=40)
    algorithm: Literal["random_forest", "logistic_regression"] = "random_forest"
    hyperparameters: dict[str, Any] = Field(default_factory=dict)


# ----------------------------- alerts --------------------------------------
class AlertUpdateRequest(StrictModel):
    status: Literal["new", "acknowledged", "investigating", "resolved", "false_positive"] | None = None
    note: str | None = Field(default=None, max_length=2000)
    assigned_to: str | None = Field(default=None, max_length=64)


class AlertNoteRequest(StrictModel):
    note: str = Field(min_length=1, max_length=2000)


# ----------------------------- incidents -----------------------------------
class IncidentCreateRequest(StrictModel):
    title: str = Field(min_length=3, max_length=200)
    description: str | None = Field(default=None, max_length=5000)
    severity: Literal["low", "medium", "high", "critical"] = "medium"
    alert_ids: list[str] = Field(default_factory=list, max_length=200)
    assigned_to: str | None = Field(default=None, max_length=64)


class IncidentUpdateRequest(StrictModel):
    title: str | None = Field(default=None, max_length=200)
    description: str | None = Field(default=None, max_length=5000)
    severity: Literal["low", "medium", "high", "critical"] | None = None
    status: Literal["open", "investigating", "contained", "resolved", "closed"] | None = None
    assigned_to: str | None = Field(default=None, max_length=64)
    resolution_summary: str | None = Field(default=None, max_length=5000)
    recommendations: list[str] | None = Field(default=None, max_length=30)


class IncidentNoteRequest(StrictModel):
    note: str = Field(min_length=1, max_length=4000)


class IncidentLinkRequest(StrictModel):
    alert_ids: list[str] = Field(min_length=1, max_length=200)


# ----------------------------- reports -------------------------------------
class ReportCreateRequest(StrictModel):
    type: Literal["executive", "traffic", "threat", "incidents", "model", "simulation", "capture", "audit"]
    format: Literal["pdf", "csv"] = "pdf"
    title: str | None = Field(default=None, max_length=200)
    hours: int = Field(default=24, ge=1, le=2160)


# ----------------------------- settings ------------------------------------
class SettingsUpdateRequest(StrictModel):
    patch: dict[str, Any]


class RuleUpdateRequest(StrictModel):
    name: str | None = Field(default=None, max_length=160)
    description: str | None = Field(default=None, max_length=1000)
    enabled: bool | None = None
    severity: Literal["informational", "low", "medium", "high", "critical"] | None = None
    window_seconds: int | None = Field(default=None, ge=0, le=3600)
    params: dict[str, Any] | None = None


# ----------------------------- capture -------------------------------------
class CaptureStartRequest(StrictModel):
    interface: str = Field(min_length=1, max_length=200)
    duration_seconds: int = Field(default=60, ge=1, le=300)
    max_packets: int = Field(default=20000, ge=10, le=500000)
    authorization_confirmed: bool = False
    idle_timeout_seconds: int | None = Field(default=None, ge=2, le=300)
