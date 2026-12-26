"""Default system settings and built-in detection rules.

These defaults are persisted into the database on first start and can be
changed by administrators through the Settings page / API.
"""
from __future__ import annotations

DEFAULT_SETTINGS: dict = {
    "risk_weights": {"supervised": 0.45, "anomaly": 0.20, "rules": 0.25, "repetition": 0.10},
    "severity_thresholds": {"low": 25, "medium": 50, "high": 70, "critical": 85},
    "alert_min_risk": 40,
    "alert_dedup_window_seconds": 300,
    "anomaly_score_threshold": 0.95,
    "repetition_window_seconds": 300,
    "asset_criticality_bonus": 10,
    "critical_assets": [],
    "retention_days": {"flows": 30, "alerts": 180, "audit_logs": 90, "simulations": 90, "reports": 90},
    "simulation_defaults": {
        "scenario": "mixed",
        "records": 600,
        "duration_seconds": 120,
        "rate_per_second": 5,
        "seed": 42,
        "benign_ratio": 0.6,
    },
    "monitoring_defaults": {"scenario": "mixed", "rate_per_second": 3, "duration_seconds": 0},
    "capture_preferences": {
        "enabled": False,
        "default_duration_seconds": 60,
        "max_duration_seconds": 300,
        "idle_timeout_seconds": 15,
        "max_packets": 20000,
    },
    "monitoring_mode": {
        "mode": "idle",
        "label": "Idle - no data source active",
        "is_synthetic": False,
        "source": None,
        "updated_at": None,
    },
}

# Rule weights are derived from severity inside the risk engine; params are editable.
DEFAULT_RULES: list[dict] = [
    {
        "rule_key": "connection_rate",
        "name": "Unusual connection rate",
        "description": "Triggers when one source IP opens an unusually high number of flows inside a short rolling window.",
        "category_hint": "Suspicious Activity",
        "severity": "medium",
        "window_seconds": 60,
        "params": {"min_connections": 30},
    },
    {
        "rule_key": "port_diversity",
        "name": "Excessive destination-port diversity",
        "description": "Triggers when one source IP contacts many distinct destination ports in the observation window.",
        "category_hint": "Port Scan",
        "severity": "high",
        "window_seconds": 300,
        "params": {"min_distinct_ports": 15},
    },
    {
        "rule_key": "abnormal_volume",
        "name": "Abnormal traffic volume",
        "description": "Per-flow rule: triggers on very high byte rates or very large single flows.",
        "category_hint": "DoS",
        "severity": "medium",
        "window_seconds": 0,
        "params": {"min_bytes_per_second": 1000000, "min_total_bytes": 2000000},
    },
    {
        "rule_key": "syn_ack_imbalance",
        "name": "High SYN-to-ACK imbalance",
        "description": "Per-flow rule: many SYN packets with very few ACK packets, typical of SYN floods or half-open scans.",
        "category_hint": "DoS",
        "severity": "high",
        "window_seconds": 0,
        "params": {"min_syn_packets": 5, "min_syn_ack_ratio": 5.0},
    },
    {
        "rule_key": "incomplete_connections",
        "name": "Excessive incomplete connections",
        "description": "Triggers when most flows from one source in the window never complete a TCP handshake/teardown.",
        "category_hint": "Suspicious Activity",
        "severity": "medium",
        "window_seconds": 120,
        "params": {"min_connections": 10, "min_incomplete_ratio": 0.7},
    },
    {
        "rule_key": "outbound_volume",
        "name": "Unusual outbound byte volume",
        "description": "Triggers on large outbound transfers with little inbound response, either in one flow or across a window.",
        "category_hint": "Suspicious Activity",
        "severity": "high",
        "window_seconds": 300,
        "params": {
            "min_window_outbound_bytes": 50000000,
            "min_single_flow_bytes": 5000000,
            "max_inbound_outbound_ratio": 0.05,
        },
    },
    {
        "rule_key": "periodic_behavior",
        "name": "Suspicious periodic connection behavior",
        "description": "Triggers when a source repeatedly contacts the same destination service at a near-constant interval (possible beaconing).",
        "category_hint": "Botnet",
        "severity": "medium",
        "window_seconds": 600,
        "params": {"min_connections": 8, "max_interval_cv": 0.25},
    },
    {
        "rule_key": "destination_diversity",
        "name": "High destination-IP diversity",
        "description": "Triggers when one source IP contacts many distinct destination hosts in the window.",
        "category_hint": "Reconnaissance",
        "severity": "medium",
        "window_seconds": 300,
        "params": {"min_distinct_destinations": 20},
    },
]

RULE_WEIGHT_BY_SEVERITY = {"informational": 0.1, "low": 0.25, "medium": 0.45, "high": 0.65, "critical": 0.85}
SEVERITY_ORDER = ["informational", "low", "medium", "high", "critical"]
