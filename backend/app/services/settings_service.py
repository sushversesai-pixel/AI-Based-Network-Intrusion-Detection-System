"""Persistent system settings with validation and default seeding."""
from __future__ import annotations

import copy
import ipaddress
from typing import Any

from sqlalchemy.orm import Session

from ..core.defaults import DEFAULT_SETTINGS
from ..database.base import utcnow
from ..database.models import SystemSetting

PATCHABLE_KEYS = {
    "risk_weights",
    "severity_thresholds",
    "alert_min_risk",
    "alert_dedup_window_seconds",
    "anomaly_score_threshold",
    "repetition_window_seconds",
    "asset_criticality_bonus",
    "critical_assets",
    "retention_days",
    "simulation_defaults",
    "monitoring_defaults",
    "capture_preferences",
}


def ensure_default_settings(db: Session) -> None:
    existing = {row.key for row in db.query(SystemSetting.key).all()}
    changed = False
    for key, value in DEFAULT_SETTINGS.items():
        if key not in existing:
            db.add(SystemSetting(key=key, value=copy.deepcopy(value), updated_by="system"))
            changed = True
    if changed:
        db.commit()


def ensure_default_rules(db: Session) -> None:
    """Insert any built-in detection rules that are missing from the database."""
    from ..core.defaults import DEFAULT_RULES
    from ..database.models import DetectionRule

    existing = {row.rule_key for row in db.query(DetectionRule.rule_key).all()}
    changed = False
    for spec in DEFAULT_RULES:
        if spec["rule_key"] in existing:
            continue
        db.add(
            DetectionRule(
                rule_key=spec["rule_key"],
                name=spec["name"],
                description=spec["description"],
                category_hint=spec["category_hint"],
                severity=spec["severity"],
                enabled=True,
                window_seconds=int(spec["window_seconds"]),
                params=copy.deepcopy(spec["params"]),
                builtin=True,
                updated_at=utcnow(),
            )
        )
        changed = True
    if changed:
        db.commit()


def get_all_settings(db: Session) -> dict[str, Any]:
    rows = db.query(SystemSetting).all()
    values = {row.key: row.value for row in rows}
    for key, default in DEFAULT_SETTINGS.items():
        if key not in values:
            values[key] = copy.deepcopy(default)
    return values


def get_setting(db: Session, key: str, default: Any = None) -> Any:
    row = db.get(SystemSetting, key)
    if row is not None:
        return row.value
    return copy.deepcopy(DEFAULT_SETTINGS.get(key, default))


def set_setting(db: Session, key: str, value: Any, username: str | None = None) -> None:
    row = db.get(SystemSetting, key)
    if row is None:
        db.add(SystemSetting(key=key, value=value, updated_by=username))
    else:
        row.value = value
        row.updated_by = username
        row.updated_at = utcnow()


def _number(value: Any, name: str, lo: float, hi: float) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a number.")
    if value < lo or value > hi:
        raise ValueError(f"{name} must be between {lo} and {hi}.")
    return float(value)


def _integer(value: Any, name: str, lo: int, hi: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        if isinstance(value, float) and value.is_integer():
            value = int(value)
        else:
            raise ValueError(f"{name} must be an integer.")
    if value < lo or value > hi:
        raise ValueError(f"{name} must be between {lo} and {hi}.")
    return int(value)


def validate_settings_patch(current: dict[str, Any], patch: dict[str, Any]) -> dict[str, Any]:
    """Validate a partial settings patch and return the normalised merged values."""
    if not isinstance(patch, dict) or not patch:
        raise ValueError("Settings patch must be a non-empty object.")
    unknown = set(patch) - PATCHABLE_KEYS
    if unknown:
        raise ValueError(f"Unknown or read-only setting(s): {', '.join(sorted(unknown))}.")

    merged: dict[str, Any] = {}

    if "risk_weights" in patch:
        incoming = patch["risk_weights"]
        if not isinstance(incoming, dict):
            raise ValueError("risk_weights must be an object.")
        base = {**DEFAULT_SETTINGS["risk_weights"], **(current.get("risk_weights") or {})}
        out = dict(base)
        for key, val in incoming.items():
            if key not in DEFAULT_SETTINGS["risk_weights"]:
                raise ValueError(f"Unknown risk weight '{key}'.")
            out[key] = _number(val, f"risk_weights.{key}", 0.0, 1.0)
        total = sum(out.values())
        if total <= 0:
            raise ValueError("At least one risk weight must be greater than zero.")
        if total > 1.5:
            raise ValueError("Risk weights should sum to about 1.0 (maximum total 1.5).")
        merged["risk_weights"] = out

    if "severity_thresholds" in patch:
        incoming = patch["severity_thresholds"]
        if not isinstance(incoming, dict):
            raise ValueError("severity_thresholds must be an object.")
        base = {**DEFAULT_SETTINGS["severity_thresholds"], **(current.get("severity_thresholds") or {})}
        out = dict(base)
        for key, val in incoming.items():
            if key not in DEFAULT_SETTINGS["severity_thresholds"]:
                raise ValueError(f"Unknown severity threshold '{key}'.")
            out[key] = _number(val, f"severity_thresholds.{key}", 1.0, 100.0)
        if not (0 < out["low"] < out["medium"] < out["high"] < out["critical"] <= 100):
            raise ValueError("Severity thresholds must satisfy 0 < low < medium < high < critical <= 100.")
        merged["severity_thresholds"] = out

    if "alert_min_risk" in patch:
        merged["alert_min_risk"] = _number(patch["alert_min_risk"], "alert_min_risk", 0.0, 100.0)
    if "alert_dedup_window_seconds" in patch:
        merged["alert_dedup_window_seconds"] = _integer(patch["alert_dedup_window_seconds"], "alert_dedup_window_seconds", 10, 86400)
    if "anomaly_score_threshold" in patch:
        merged["anomaly_score_threshold"] = _number(patch["anomaly_score_threshold"], "anomaly_score_threshold", 0.5, 0.9999)
    if "repetition_window_seconds" in patch:
        merged["repetition_window_seconds"] = _integer(patch["repetition_window_seconds"], "repetition_window_seconds", 10, 86400)
    if "asset_criticality_bonus" in patch:
        merged["asset_criticality_bonus"] = _number(patch["asset_criticality_bonus"], "asset_criticality_bonus", 0.0, 30.0)

    if "critical_assets" in patch:
        assets = patch["critical_assets"]
        if not isinstance(assets, list) or len(assets) > 200:
            raise ValueError("critical_assets must be a list of at most 200 IP addresses.")
        cleaned: list[str] = []
        for item in assets:
            try:
                ip = str(ipaddress.ip_address(str(item).strip()))
            except ValueError as exc:
                raise ValueError(f"Invalid IP address in critical_assets: {item!r}") from exc
            if ip not in cleaned:
                cleaned.append(ip)
        merged["critical_assets"] = cleaned

    if "retention_days" in patch:
        incoming = patch["retention_days"]
        if not isinstance(incoming, dict):
            raise ValueError("retention_days must be an object.")
        base = {**DEFAULT_SETTINGS["retention_days"], **(current.get("retention_days") or {})}
        out = dict(base)
        for key, val in incoming.items():
            if key not in DEFAULT_SETTINGS["retention_days"]:
                raise ValueError(f"Unknown retention category '{key}'.")
            out[key] = _integer(val, f"retention_days.{key}", 1, 3650)
        merged["retention_days"] = out

    if "simulation_defaults" in patch:
        from ..ml.synthetic import SCENARIO_KEYS  # local import to avoid cycles

        incoming = patch["simulation_defaults"]
        if not isinstance(incoming, dict):
            raise ValueError("simulation_defaults must be an object.")
        base = {**DEFAULT_SETTINGS["simulation_defaults"], **(current.get("simulation_defaults") or {})}
        out = dict(base)
        if "scenario" in incoming:
            if incoming["scenario"] not in SCENARIO_KEYS:
                raise ValueError(f"Unknown scenario '{incoming['scenario']}'.")
            out["scenario"] = incoming["scenario"]
        if "records" in incoming:
            out["records"] = _integer(incoming["records"], "simulation_defaults.records", 10, 5000)
        if "duration_seconds" in incoming:
            out["duration_seconds"] = _integer(incoming["duration_seconds"], "simulation_defaults.duration_seconds", 1, 3600)
        if "rate_per_second" in incoming:
            out["rate_per_second"] = _number(incoming["rate_per_second"], "simulation_defaults.rate_per_second", 0.1, 200.0)
        if "seed" in incoming:
            out["seed"] = _integer(incoming["seed"], "simulation_defaults.seed", 0, 2**31 - 1)
        if "benign_ratio" in incoming:
            out["benign_ratio"] = _number(incoming["benign_ratio"], "simulation_defaults.benign_ratio", 0.05, 0.95)
        merged["simulation_defaults"] = out

    if "monitoring_defaults" in patch:
        from ..ml.synthetic import SCENARIO_KEYS

        incoming = patch["monitoring_defaults"]
        if not isinstance(incoming, dict):
            raise ValueError("monitoring_defaults must be an object.")
        base = {**DEFAULT_SETTINGS["monitoring_defaults"], **(current.get("monitoring_defaults") or {})}
        out = dict(base)
        if "scenario" in incoming:
            if incoming["scenario"] not in SCENARIO_KEYS or incoming["scenario"] == "guided_demo":
                raise ValueError("monitoring_defaults.scenario must be a continuous-friendly scenario.")
            out["scenario"] = incoming["scenario"]
        if "rate_per_second" in incoming:
            out["rate_per_second"] = _number(incoming["rate_per_second"], "monitoring_defaults.rate_per_second", 0.1, 50.0)
        if "duration_seconds" in incoming:
            out["duration_seconds"] = _integer(incoming["duration_seconds"], "monitoring_defaults.duration_seconds", 0, 86400)
        merged["monitoring_defaults"] = out

    if "capture_preferences" in patch:
        incoming = patch["capture_preferences"]
        if not isinstance(incoming, dict):
            raise ValueError("capture_preferences must be an object.")
        base = {**DEFAULT_SETTINGS["capture_preferences"], **(current.get("capture_preferences") or {})}
        out = dict(base)
        if "enabled" in incoming:
            if not isinstance(incoming["enabled"], bool):
                raise ValueError("capture_preferences.enabled must be a boolean.")
            out["enabled"] = incoming["enabled"]
        if "default_duration_seconds" in incoming:
            out["default_duration_seconds"] = _integer(incoming["default_duration_seconds"], "capture_preferences.default_duration_seconds", 5, 300)
        if "max_duration_seconds" in incoming:
            out["max_duration_seconds"] = _integer(incoming["max_duration_seconds"], "capture_preferences.max_duration_seconds", 5, 300)
        if "idle_timeout_seconds" in incoming:
            out["idle_timeout_seconds"] = _integer(incoming["idle_timeout_seconds"], "capture_preferences.idle_timeout_seconds", 2, 300)
        if "max_packets" in incoming:
            out["max_packets"] = _integer(incoming["max_packets"], "capture_preferences.max_packets", 100, 500000)
        merged["capture_preferences"] = out

    return merged


def update_settings(db: Session, patch: dict[str, Any], username: str | None) -> dict[str, Any]:
    current = get_all_settings(db)
    merged = validate_settings_patch(current, patch)
    for key, value in merged.items():
        set_setting(db, key, value, username)
    db.commit()
    return get_all_settings(db)


def set_monitoring_mode(db: Session, mode: str, label: str, *, is_synthetic: bool, source: str | None) -> None:
    set_setting(
        db,
        "monitoring_mode",
        {"mode": mode, "label": label, "is_synthetic": is_synthetic, "source": source, "updated_at": utcnow().isoformat()},
        "system",
    )
