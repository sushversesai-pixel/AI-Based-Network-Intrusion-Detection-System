"""Shared datatypes for flow records and detection results."""
from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any


def new_flow_id() -> str:
    return "FLW-" + uuid.uuid4().hex[:12].upper()


def new_id(prefix: str, length: int = 10) -> str:
    return f"{prefix}-" + uuid.uuid4().hex[:length].upper()


@dataclass
class FlowRecord:
    """A single bidirectional network flow ready for detection."""

    flow_id: str
    timestamp: datetime
    src_ip: str
    dst_ip: str
    src_port: int
    dst_port: int
    protocol: int
    features: dict[str, float | None]
    packet_count: int = 0
    byte_count: int = 0
    duration_ms: float = 0.0
    source: str = "api"
    simulation_run_id: str | None = None
    dataset_id: str | None = None
    ground_truth: str | None = None  # kept separate from inference features
    meta: dict[str, Any] = field(default_factory=dict)

    def to_row(self) -> dict[str, Any]:
        return {
            "flow_id": self.flow_id,
            "timestamp": self.timestamp,
            "src_ip": self.src_ip,
            "dst_ip": self.dst_ip,
            "src_port": self.src_port,
            "dst_port": self.dst_port,
            "protocol": self.protocol,
            "features": self.features,
        }


def ensure_utc(value: datetime | None) -> datetime:
    if value is None:
        return datetime.now(timezone.utc)
    if value.tzinfo is None:
        return value.replace(tzinfo=timezone.utc)
    return value.astimezone(timezone.utc)
