"""System settings and configurable detection rules."""
from __future__ import annotations

from typing import Any

from fastapi import APIRouter, HTTPException, Request, status

from ...config import get_settings
from ...core.defaults import DEFAULT_RULES, DEFAULT_SETTINGS, RULE_WEIGHT_BY_SEVERITY, SEVERITY_ORDER
from ...core.events import bus
from ...database.base import utcnow
from ...database.models import DetectionRule
from ...schemas.requests import RuleUpdateRequest, SettingsUpdateRequest
from ...services.audit import audit
from ...services.settings_service import (
    PATCHABLE_KEYS,
    get_all_settings,
    update_settings,
)
from ..deps import AdminUser, CurrentUser, DbSession, client_ip

router = APIRouter(prefix="/settings", tags=["settings"])
rules_router = APIRouter(prefix="/rules", tags=["rules"])

_DEFAULT_PARAM_SPECS = {r["rule_key"]: r["params"] for r in DEFAULT_RULES}

# Per-parameter validity bounds (inclusive). Keys are validated against DEFAULT_RULES.
_PARAM_BOUNDS: dict[str, tuple[float, float, bool]] = {
    "min_connections": (1, 100000, True),
    "min_distinct_ports": (2, 65535, True),
    "min_bytes_per_second": (1000, 1e10, False),
    "min_total_bytes": (1000, 1e11, False),
    "min_syn_packets": (1, 100000, True),
    "min_syn_ack_ratio": (1.0, 1000.0, False),
    "min_incomplete_ratio": (0.01, 1.0, False),
    "min_window_outbound_bytes": (1000, 1e12, False),
    "min_single_flow_bytes": (1000, 1e10, False),
    "max_inbound_outbound_ratio": (0.0, 1.0, False),
    "max_interval_cv": (0.0, 5.0, False),
    "min_distinct_destinations": (2, 100000, True),
}


def rule_to_dict(row: DetectionRule) -> dict[str, Any]:
    return {
        "id": row.id,
        "rule_key": row.rule_key,
        "name": row.name,
        "description": row.description,
        "category_hint": row.category_hint,
        "severity": row.severity,
        "enabled": bool(row.enabled),
        "window_seconds": int(row.window_seconds),
        "params": row.params or {},
        "builtin": bool(row.builtin),
        "weight": RULE_WEIGHT_BY_SEVERITY.get(row.severity, 0.45),
        "updated_at": row.updated_at,
    }


def _validate_rule_params(rule_key: str, incoming: Any) -> dict[str, Any]:
    if not isinstance(incoming, dict):
        raise ValueError("params must be an object.")
    defaults = _DEFAULT_PARAM_SPECS.get(rule_key, {})
    unknown = set(incoming) - set(defaults)
    if unknown:
        raise ValueError(f"Unknown parameter(s) for rule '{rule_key}': {', '.join(sorted(unknown))}.")
    out: dict[str, Any] = {}
    for key, raw in incoming.items():
        if key not in _PARAM_BOUNDS:
            raise ValueError(f"Parameter '{key}' is not editable.")
        lo, hi, is_int = _PARAM_BOUNDS[key]
        if isinstance(raw, bool) or not isinstance(raw, (int, float)):
            raise ValueError(f"Parameter '{key}' must be a number.")
        if is_int and not (isinstance(raw, int) or (isinstance(raw, float) and raw.is_integer())):
            raise ValueError(f"Parameter '{key}' must be an integer.")
        value = int(raw) if is_int else float(raw)
        if not (lo <= value <= hi):
            raise ValueError(f"Parameter '{key}' must be between {lo:g} and {hi:g}.")
        out[key] = value
    return out


@router.get("")
def get_settings_endpoint(_: CurrentUser, db: DbSession) -> dict:
    values = get_all_settings(db)
    patchable = {k: values.get(k) for k in sorted(PATCHABLE_KEYS)}
    runtime = get_settings()
    return {
        "settings": values,
        "patchable": patchable,
        "patchable_keys": sorted(PATCHABLE_KEYS),
        "defaults": {k: DEFAULT_SETTINGS[k] for k in sorted(PATCHABLE_KEYS)},
        "rule_weights_by_severity": RULE_WEIGHT_BY_SEVERITY,
        "severity_order": SEVERITY_ORDER,
        "runtime": {
            "app_version": runtime.app_version,
            "environment": runtime.environment,
            "jwt_secret_configured": not runtime.secret_is_ephemeral,
            "rate_limit_enabled": runtime.rate_limit_enabled,
            "cors_origins": runtime.cors_origin_list,
            "limits": {
                "max_upload_mb": runtime.max_upload_mb,
                "max_training_rows": runtime.max_training_rows,
                "max_analysis_rows": runtime.max_analysis_rows,
                "max_validation_rows": runtime.max_validation_rows,
                "max_pcap_packets": runtime.max_pcap_packets,
                "max_pcap_flows": runtime.max_pcap_flows,
                "max_capture_seconds": runtime.max_capture_seconds,
                "max_traffic_export_rows": runtime.max_traffic_export_rows,
                "max_traffic_page_size": runtime.max_traffic_page_size,
            },
        },
        "notes": {
            "monitoring_mode": "Read-only. Managed automatically by simulations and live capture.",
            "risk_weights": "Relative weights for supervised, anomaly, rules and repetition signals. Signals that are unavailable are excluded and the remaining weights are renormalised.",
            "capture_preferences": "Live capture is disabled by default. Enabling requires a working Npcap installation and an administrator.",
            "trained_from_env": "JWT secret, CORS origins, rate limiting and size limits come from environment variables / .env and cannot be changed here.",
        },
    }


@router.patch("")
def patch_settings_endpoint(body: SettingsUpdateRequest, request: Request, admin: AdminUser, db: DbSession) -> dict:
    try:
        values = update_settings(db, body.patch, admin.username)
    except ValueError as exc:
        db.rollback()
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
    audit(
        db,
        "settings.updated",
        user=admin.username,
        entity_type="settings",
        entity_id="system",
        detail={"keys": sorted(body.patch.keys()), "values": {k: body.patch[k] for k in body.patch if k not in ("risk_weights", "severity_thresholds", "capture_preferences")}},
        ip_address=client_ip(request),
    )
    db.commit()
    bus.publish("settings", {"keys": sorted(body.patch.keys()), "updated_by": admin.username})
    return {"settings": values, "updated": sorted(body.patch.keys())}


@router.post("/retention/run")
def run_retention(request: Request, admin: AdminUser, db: DbSession) -> dict:
    from ...services.health_service import apply_retention

    removed = apply_retention(db)
    return {"removed": removed, "total": sum(removed.values())}


# ---------------------------------------------------------------------------
# Detection rules
# ---------------------------------------------------------------------------
@rules_router.get("")
def list_rules(_: CurrentUser, db: DbSession) -> dict:
    rows = db.query(DetectionRule).order_by(DetectionRule.id.asc()).all()
    return {
        "items": [rule_to_dict(r) for r in rows],
        "total": len(rows),
        "notes": [
            "Rules are defensive and only evaluate flow telemetry. They never send traffic or take blocking actions.",
            "Per-flow rules (window_seconds = 0) also work on CSV datasets without timing context; windowed rules are skipped for such data.",
            "A rule suppresses the alert only when it would otherwise fire; disabling a rule lowers the rules risk signal.",
        ],
    }


@rules_router.patch("/{rule_key}")
def patch_rule(rule_key: str, body: RuleUpdateRequest, request: Request, admin: AdminUser, db: DbSession) -> dict:
    row = db.query(DetectionRule).filter(DetectionRule.rule_key == rule_key).first()
    if row is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Detection rule not found.")
    changes = body.model_dump(exclude_unset=True)
    if not changes:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="No changes supplied.")
    detail: dict[str, Any] = {}
    try:
        if "name" in changes and changes["name"] is not None:
            name = changes["name"].strip()
            if not 3 <= len(name) <= 160:
                raise ValueError("Rule name must be between 3 and 160 characters.")
            row.name = name
            detail["name"] = name
        if "description" in changes and changes["description"] is not None:
            row.description = changes["description"].strip()[:1000]
            detail["description_changed"] = True
        if "enabled" in changes and changes["enabled"] is not None:
            row.enabled = bool(changes["enabled"])
            detail["enabled"] = row.enabled
        if "severity" in changes and changes["severity"] is not None:
            if changes["severity"] not in SEVERITY_ORDER or changes["severity"] == "informational" and row.rule_key not in ("custom",):
                raise ValueError(f"severity must be one of: {', '.join(s for s in SEVERITY_ORDER if s != 'informational')}.")
            row.severity = changes["severity"]
            detail["severity"] = row.severity
        if "window_seconds" in changes and changes["window_seconds"] is not None:
            window = int(changes["window_seconds"])
            defaults = _DEFAULT_PARAM_SPECS.get(row.rule_key, {})
            is_per_flow = row.rule_key in ("abnormal_volume", "syn_ack_imbalance")
            if is_per_flow and window != 0:
                raise ValueError("This is a per-flow rule; window_seconds must stay 0.")
            if not is_per_flow and not 10 <= window <= 3600:
                raise ValueError("Windowed rules require window_seconds between 10 and 3600.")
            row.window_seconds = window
            detail["window_seconds"] = window
        if "params" in changes and changes["params"] is not None:
            merged = {**(row.params or {}), **_validate_rule_params(row.rule_key, changes["params"])}
            # Cross-parameter checks.
            if row.rule_key == "outbound_volume" and merged.get("min_single_flow_bytes", 0) > merged.get("min_window_outbound_bytes", 0):
                raise ValueError("min_single_flow_bytes should not exceed min_window_outbound_bytes.")
            row.params = merged
            detail["params"] = merged
    except ValueError as exc:
        db.rollback()
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
    if not detail:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="No effective changes supplied.")
    row.updated_at = utcnow()
    audit(db, "rule.updated", user=admin.username, entity_type="detection_rule", entity_id=row.rule_key, detail=detail, ip_address=client_ip(request))
    db.commit()
    db.refresh(row)
    bus.publish("rules", {"rule_key": row.rule_key, "enabled": row.enabled, "severity": row.severity})
    return {"rule": rule_to_dict(row)}
