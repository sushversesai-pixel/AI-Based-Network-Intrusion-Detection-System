"""Unit tests for the dependency-free detection building blocks."""
from __future__ import annotations

import math
from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd
import pytest

from app.core.defaults import DEFAULT_RULES, DEFAULT_SETTINGS, RULE_WEIGHT_BY_SEVERITY
from app.detection.feature_schema import (
    FEATURE_NAMES,
    FEATURE_SCHEMA_VERSION,
    derive_flow_features,
    dest_port_category,
    format_feature_value,
    protocol_name,
    protocol_to_number,
    safe_float,
    sanitize_features,
)
from app.detection.risk import (
    compute_risk,
    derive_category,
    derive_verdict,
    max_severity,
    score_rules,
    severity_from_risk,
)
from app.detection.rules import RuleEngine, RuleState
from app.detection.types import FlowRecord
from app.ml.synthetic import (
    FAMILY_LABELS,
    SCENARIO_KEYS,
    TRAINING_CLASS_WEIGHTS,
    generate_scenario_flows,
    generate_training_dataset,
    scenario_info,
)

# ---------------------------------------------------------------------------
# Feature schema
# ---------------------------------------------------------------------------
def test_feature_schema_is_versioned_and_unique():
    assert FEATURE_SCHEMA_VERSION == "1.0"
    assert len(FEATURE_NAMES) == 23
    assert len(set(FEATURE_NAMES)) == len(FEATURE_NAMES)
    assert "Label" not in FEATURE_NAMES and "label" not in FEATURE_NAMES


def test_dest_port_category_mapping():
    assert dest_port_category(443) == 1
    assert dest_port_category(8080) == 1
    assert dest_port_category(22) == 2
    assert dest_port_category(53) == 3
    assert dest_port_category(25) == 4
    assert dest_port_category(445) == 5
    assert dest_port_category(3306) == 6
    assert dest_port_category(179) == 0  # other well-known
    assert dest_port_category(49152) == 7
    assert dest_port_category("not-a-port") == 0
    assert dest_port_category(None) == 0


def test_protocol_helpers():
    assert protocol_to_number("TCP") == 6
    assert protocol_to_number("udp") == 17
    assert protocol_to_number("17") == 17
    assert protocol_to_number(6.0) == 6
    assert protocol_to_number(float("nan")) == 0
    assert protocol_to_number("unknown") == 0
    assert protocol_to_number(999) == 0
    assert protocol_name(6) == "TCP"
    assert protocol_name(17) == "UDP"
    assert protocol_name(1) == "ICMP"
    assert protocol_name(200) == "OTHER(200)"
    assert protocol_name("x") == "OTHER"


def test_safe_float_and_sanitize_features():
    assert safe_float("1.5") == 1.5
    assert safe_float(float("nan")) is None
    assert safe_float(float("inf")) is None
    assert safe_float("abc") is None
    assert safe_float(True) == 1.0

    cleaned = sanitize_features({"flow_duration_ms": float("nan"), "protocol": 999, "dest_port_category": 42, "bogus": 1, "syn_count": 3})
    assert set(cleaned) == set(FEATURE_NAMES)
    assert cleaned["flow_duration_ms"] is None
    assert cleaned["protocol"] == 0.0
    assert cleaned["dest_port_category"] == 0.0
    assert cleaned["syn_count"] == 3.0
    assert "bogus" not in cleaned
    # Missing keys are kept as None, never invented.
    assert cleaned["ack_count"] is None


def test_derive_flow_features_semantics():
    features, cat, pkts, nbytes = derive_flow_features(
        fwd_packet_count=4,
        bwd_packet_count=4,
        fwd_byte_count=400,
        bwd_byte_count=2000,
        flow_duration_ms=1000.0,
        min_packet_length=60,
        max_packet_length=500,
        packet_length_std=100,
        flow_iat_mean_ms=120,
        flow_iat_std_ms=30,
        syn_count=1,
        ack_count=6,
        fin_count=1,
        rst_count=0,
        protocol=6,
        dest_port=443,
    )
    assert cat == 1
    assert pkts == 8 and nbytes == 2400
    assert features["packets_per_second"] == pytest.approx(8.0)
    assert features["bytes_per_second"] == pytest.approx(2400.0)
    assert features["avg_packet_length"] == pytest.approx(300.0)
    assert features["inbound_outbound_ratio"] == pytest.approx(2000 / 401)
    assert features["avg_fwd_packet_length"] == pytest.approx(100.0)
    assert features["avg_bwd_packet_length"] == pytest.approx(500.0)
    assert features["connection_completed"] == 1.0
    assert features["dest_port_category"] == 1.0
    assert all(v is not None and math.isfinite(v) for v in features.values())


def test_derive_flow_features_zero_duration_is_finite():
    features, *_ = derive_flow_features(
        fwd_packet_count=1, bwd_packet_count=0, fwd_byte_count=60, bwd_byte_count=0, flow_duration_ms=0.0,
        min_packet_length=60, max_packet_length=60, packet_length_std=0.0, flow_iat_mean_ms=0.0, flow_iat_std_ms=0.0,
        syn_count=1, ack_count=0, fin_count=0, rst_count=0, protocol=6, dest_port=22,
    )
    assert features["connection_completed"] == 0.0
    assert all(v is not None and math.isfinite(v) for v in features.values())
    assert features["packets_per_second"] == pytest.approx(1e6)


def test_format_feature_value():
    assert format_feature_value("syn_count", None) == "Unavailable"
    assert format_feature_value("syn_count", 12.0) == "12 packets"
    assert format_feature_value("flow_duration_ms", 1500.0).startswith("1,500.0")
    assert format_feature_value("bytes_per_second", 2500.0).startswith("2,500.0")
    assert format_feature_value("connection_completed", 1.0) == "1"


# ---------------------------------------------------------------------------
# Risk & verdicts
# ---------------------------------------------------------------------------
def test_severity_thresholds():
    t = DEFAULT_SETTINGS["severity_thresholds"]
    assert severity_from_risk(0, t) == "informational"
    assert severity_from_risk(24.9, t) == "informational"
    assert severity_from_risk(25, t) == "low"
    assert severity_from_risk(50, t) == "medium"
    assert severity_from_risk(70, t) == "high"
    assert severity_from_risk(85, t) == "critical"
    assert severity_from_risk(100, t) == "critical"
    assert max_severity("low", "high", "medium") == "high"
    assert max_severity("informational", "low") == "low"


def test_compute_risk_renormalises_when_signals_missing():
    out = compute_risk(
        supervised={"available": True, "raw": 0.8, "detail": "p_mal 0.8"},
        anomaly={"available": False, "raw": None, "reason": "no model"},
        rules={"available": True, "raw": 0.5, "triggered": [{"rule_key": "x"}]},
        repetition={"available": False, "raw": None, "reason": "no window context"},
        asset={"available": True, "bonus": 10.0, "matched_assets": ["10.0.0.5"]},
        weights=DEFAULT_SETTINGS["risk_weights"],
        thresholds=DEFAULT_SETTINGS["severity_thresholds"],
    )
    risk, severity, breakdown = out
    # available weights: supervised .45 + rules .25 = .70 -> 0.8*.45/.7*100 + 0.5*.25/.7*100 + 10 = 51.43 + 17.86 + 10
    assert risk == pytest.approx(79.3, abs=0.05)
    assert severity == "high"
    assert breakdown["available_weight_total"] == pytest.approx(0.70)
    assert breakdown["components"]["anomaly"]["available"] is False
    assert breakdown["components"]["supervised"]["effective_weight"] == pytest.approx(0.6429, abs=0.001)
    assert breakdown["components"]["rules"]["triggered"] == [{"rule_key": "x"}]
    assert breakdown["is_heuristic"] is True
    assert "not a calibrated probability" in breakdown["disclaimer"]


def test_compute_risk_with_no_signals_is_zero():
    risk, severity, breakdown = compute_risk(
        supervised={"available": False, "raw": None},
        anomaly={"available": False, "raw": None},
        rules={"available": False, "raw": None},
        repetition={"available": False, "raw": None},
        asset={"available": False, "bonus": 0.0},
        weights=DEFAULT_SETTINGS["risk_weights"],
        thresholds=DEFAULT_SETTINGS["severity_thresholds"],
    )
    assert risk == 0.0
    assert severity == "informational"
    assert breakdown["available_weight_total"] == 0.0


def test_score_rules_and_verdict_correlation():
    score, max_w, enriched = score_rules(
        [
            {"rule_key": "a", "severity": "high", "weight": RULE_WEIGHT_BY_SEVERITY["high"]},
            {"rule_key": "b", "severity": "medium", "weight": RULE_WEIGHT_BY_SEVERITY["medium"]},
        ]
    )
    assert max_w == pytest.approx(0.65)
    assert score == pytest.approx(min(1.0, 0.65 + 0.1))
    assert [e["weight"] for e in enriched] == [pytest.approx(0.65), pytest.approx(0.45)]
    assert score_rules([]) == (0.0, 0.0, [])


def test_derive_verdict_and_category_rules():
    sup_attack = {"available": True, "malicious_score": 0.9}
    sup_benign = {"available": True, "malicious_score": 0.05}
    no_anomaly = {"available": False}
    flagged_anomaly = {"available": True, "flagged": True}

    assert derive_verdict(supervised=sup_attack, anomaly=no_anomaly, triggered_rules=[], rule_score=0.0, risk=80, predicted_label="DoS", confidence=0.9) == "malicious"
    assert derive_verdict(supervised=sup_benign, anomaly=no_anomaly, triggered_rules=[], rule_score=0.0, risk=10, predicted_label="Benign", confidence=0.95) == "benign"
    # Anomaly flags override a benign supervised result.
    assert derive_verdict(supervised=sup_benign, anomaly=flagged_anomaly, triggered_rules=[], rule_score=0.0, risk=20, predicted_label="Benign", confidence=0.95) == "suspicious"
    # Rules override a benign supervised result.
    assert derive_verdict(supervised=sup_benign, anomaly=no_anomaly, triggered_rules=[{"rule_key": "x"}], rule_score=0.45, risk=20, predicted_label="Benign", confidence=0.95) == "suspicious"
    # Without a supervised model, strong rule evidence can still yield malicious.
    assert derive_verdict(supervised={"available": False}, anomaly=no_anomaly, triggered_rules=[{"rule_key": "x"}], rule_score=0.85, risk=72, predicted_label="Unscored", confidence=None) == "malicious"
    assert derive_verdict(supervised={"available": False}, anomaly=no_anomaly, triggered_rules=[], rule_score=0.0, risk=0, predicted_label="Unscored", confidence=None) == "benign"

    assert derive_category(verdict="benign", predicted_label="Benign", supervised=sup_benign, anomaly=no_anomaly, triggered_rules=[]) == "Benign"
    assert derive_category(verdict="malicious", predicted_label="Port Scan", supervised=sup_attack, anomaly=no_anomaly, triggered_rules=[]) == "Port Scan"
    # Anomaly-only detection with a benign supervised result falls back to rule hint or Unknown Anomaly.
    assert derive_category(verdict="suspicious", predicted_label="Benign", supervised=sup_benign, anomaly=flagged_anomaly, triggered_rules=[]) == "Unknown Anomaly"
    assert (
        derive_category(
            verdict="suspicious", predicted_label="Benign", supervised=sup_benign, anomaly=flagged_anomaly,
            triggered_rules=[{"category_hint": "Port Scan", "weight": 0.65}],
        )
        == "Port Scan"
    )


# ---------------------------------------------------------------------------
# Rules
# ---------------------------------------------------------------------------
def _rule_set() -> list[dict]:
    return [
        {
            "rule_key": r["rule_key"],
            "name": r["name"],
            "category_hint": r["category_hint"],
            "severity": r["severity"],
            "window_seconds": r["window_seconds"],
            "params": dict(r["params"]),
            "weight": RULE_WEIGHT_BY_SEVERITY[r["severity"]],
            "enabled": True,
        }
        for r in DEFAULT_RULES
    ]


def _flow(
    *,
    ts: datetime,
    src: str = "203.0.113.50",
    dst: str = "192.168.10.10",
    dport: int = 80,
    fwd_bytes: float = 500,
    bwd_bytes: float = 500,
    completed: float = 1.0,
    **overrides,
) -> FlowRecord:
    features = sanitize_features(
        {
            "fwd_byte_count": fwd_bytes,
            "bwd_byte_count": bwd_bytes,
            "connection_completed": completed,
            "bytes_per_second": 100.0,
            "syn_count": 1,
            "ack_count": 4,
            "inbound_outbound_ratio": bwd_bytes / (fwd_bytes + 1.0),
        }
    )
    features.update(overrides)
    return FlowRecord(
        flow_id="FLW-TEST",
        timestamp=ts,
        src_ip=src,
        dst_ip=dst,
        src_port=51000,
        dst_port=dport,
        protocol=6,
        features=features,
    )


def test_port_diversity_rule_requires_window_context():
    base = datetime(2026, 1, 1, 12, 0, 0, tzinfo=timezone.utc)
    engine = RuleEngine(_rule_set(), window_context=True)
    triggered_keys: list[str] = []
    for i in range(15):
        flow = _flow(ts=base + timedelta(seconds=i), dport=1000 + i)
        res = engine.evaluate(flow, flow.features)
        triggered_keys = [t["rule_key"] for t in res]
    assert "port_diversity" in triggered_keys
    assert "connection_rate" not in triggered_keys  # only 15 connections < 30
    evidence = next(t for t in res if t["rule_key"] == "port_diversity")["evidence"]
    assert "15 distinct destination ports" in evidence

    # Without timing context the windowed rule is skipped entirely.
    no_ctx = RuleEngine(_rule_set(), window_context=False)
    for i in range(20):
        flow = _flow(ts=base + timedelta(seconds=i), dport=1000 + i)
        assert no_ctx.evaluate(flow, flow.features) == []


def test_per_flow_rules_trigger_without_window_context():
    base = datetime(2026, 1, 1, 12, 0, 0, tzinfo=timezone.utc)
    engine = RuleEngine(_rule_set(), window_context=False)
    flow = _flow(ts=base, bytes_per_second=2_500_000.0, syn_count=12.0, ack_count=1.0)
    keys = {t["rule_key"] for t in engine.evaluate(flow, flow.features)}
    assert {"abnormal_volume", "syn_ack_imbalance"} <= keys

    benign = _flow(ts=base)
    assert engine.evaluate(benign, benign.features) == []


def test_connection_rate_and_incomplete_and_periodic_rules():
    base = datetime(2026, 1, 1, 12, 0, 0, tzinfo=timezone.utc)
    engine = RuleEngine(_rule_set(), window_context=True)
    result: list[dict] = []
    for i in range(30):
        flow = _flow(ts=base + timedelta(seconds=i), dport=22, completed=0.0)
        result = engine.evaluate(flow, flow.features)
    keys = {t["rule_key"] for t in result}
    assert "connection_rate" in keys
    assert "incomplete_connections" in keys

    # Periodic beaconing: 8 connections at a constant 5s interval to the same service.
    engine2 = RuleEngine(_rule_set(), window_context=True)
    for i in range(8):
        flow = _flow(ts=base + timedelta(seconds=5 * i), dst="203.0.113.66", dport=8080)
        result2 = engine2.evaluate(flow, flow.features)
    assert any(t["rule_key"] == "periodic_behavior" for t in result2)


def test_outbound_volume_and_destination_diversity_rules():
    base = datetime(2026, 1, 1, 12, 0, 0, tzinfo=timezone.utc)
    engine = RuleEngine(_rule_set(), window_context=True)
    flow = _flow(ts=base, fwd_bytes=6_000_000, bwd_bytes=100)
    keys = {t["rule_key"] for t in engine.evaluate(flow, flow.features)}
    assert "outbound_volume" in keys

    engine2 = RuleEngine(_rule_set(), window_context=True)
    result: list[dict] = []
    for i in range(20):
        f = _flow(ts=base + timedelta(seconds=i), dst=f"192.168.10.{10 + i}")
        result = engine2.evaluate(f, f.features)
    assert any(t["rule_key"] == "destination_diversity" for t in result)


def test_rule_state_is_shared_across_engine_instances():
    base = datetime(2026, 1, 1, 12, 0, 0, tzinfo=timezone.utc)
    state = RuleState()
    for i in range(14):
        engine = RuleEngine(_rule_set(), window_context=True, state=state)
        flow = _flow(ts=base + timedelta(seconds=i), dport=2000 + i)
        engine.evaluate(flow, flow.features)
    engine = RuleEngine(_rule_set(), window_context=True, state=state)
    flow = _flow(ts=base + timedelta(seconds=14), dport=2014)
    assert any(t["rule_key"] == "port_diversity" for t in engine.evaluate(flow, flow.features))


def test_repetition_tracking_saturates():
    base = datetime(2026, 1, 1, 12, 0, 0, tzinfo=timezone.utc)
    engine = RuleEngine(_rule_set(), window_context=True)
    raw, count, _ = engine.repetition_raw("10.0.0.1", base.timestamp(), True, 300)
    assert count == 1 and raw == pytest.approx(0.2)
    for i in range(1, 7):
        engine.register_flagged("10.0.0.1", base.timestamp() + i)
    raw, count, _ = engine.repetition_raw("10.0.0.1", base.timestamp() + 10, True, 300)
    assert count == 7 and raw == 1.0
    # Outside the window the prior flags expire.
    raw, count, _ = engine.repetition_raw("10.0.0.1", base.timestamp() + 1000, True, 300)
    assert count == 1


# ---------------------------------------------------------------------------
# Synthetic data
# ---------------------------------------------------------------------------
def test_training_dataset_is_reproducible_and_label_separated():
    df1 = generate_training_dataset(n=420, seed=5)
    df2 = generate_training_dataset(n=420, seed=5)
    assert list(df1.columns) == FEATURE_NAMES + ["Label"]
    assert df1.equals(df2)
    assert len(df1) == 420
    assert not df1[FEATURE_NAMES].isna().any().any()
    expected_labels = {label for label, _ in TRAINING_CLASS_WEIGHTS}
    assert set(df1["Label"].unique()) == expected_labels
    assert len(expected_labels) == 7
    assert set(df1["Label"].unique()).isdisjoint({"Unknown Anomaly", "Suspicious Activity"})
    # Different seed -> different values.
    df3 = generate_training_dataset(n=420, seed=6)
    assert not df1[FEATURE_NAMES].equals(df3[FEATURE_NAMES])
    assert np.isfinite(df1[FEATURE_NAMES].to_numpy(dtype=float)).all()


def test_training_dataset_rejects_absurd_sizes():
    with pytest.raises(ValueError):
        generate_training_dataset(n=200_001)
    # Tiny requests still guarantee every class has enough rows.
    tiny = generate_training_dataset(n=20, seed=1)
    assert len(tiny) >= 21
    assert {label for label, _ in TRAINING_CLASS_WEIGHTS} <= set(tiny["Label"].unique())


def test_scenario_flows_use_safe_ip_ranges_and_no_label_leakage():
    now = datetime(2026, 1, 1, 12, 0, 0, tzinfo=timezone.utc)
    assert "guided_demo" in SCENARIO_KEYS and len(scenario_info()) == len(SCENARIO_KEYS)
    for scenario in ("mixed", "guided_demo", "port_scan_like", "normal_browsing", "unknown_anomaly"):
        flows = generate_scenario_flows(scenario, n=40, duration_seconds=60, seed=3, now=now)
        assert len(flows) == 40
        assert all(f.source == "synthetic_simulation" for f in flows)
        assert [f.timestamp for f in flows] == sorted(f.timestamp for f in flows)
        for f in flows:
            assert f.ground_truth in set(FAMILY_LABELS.values())
            assert "Label" not in f.features and "ground_truth" not in f.features
            assert set(f.features) == set(FEATURE_NAMES)
            for ip in (f.src_ip, f.dst_ip):
                assert ip.startswith(("10.10.", "192.168.10.", "203.0.113.", "198.51.100.")), ip
            assert f.timestamp <= now and f.timestamp >= now - timedelta(seconds=61)
    mixed = generate_scenario_flows("mixed", n=100, seed=4, now=now)
    labels = {f.ground_truth for f in mixed}
    assert "Benign" in labels and len(labels) > 2


def test_scenario_unknown_raises():
    with pytest.raises(ValueError):
        generate_scenario_flows("does_not_exist", n=5)
