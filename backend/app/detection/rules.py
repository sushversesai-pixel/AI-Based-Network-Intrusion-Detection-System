"""Configurable defensive rule engine with rolling time windows.

Rules only use flow telemetry (never payloads) and never execute any response
action. Per-flow rules (``window_seconds == 0``) also work for CSV datasets that
lack timestamps; windowed rules require timing context and are skipped (and
reported as unavailable) otherwise.
"""
from __future__ import annotations

from collections import defaultdict, deque
from dataclasses import dataclass
from typing import Any

import numpy as np
from sqlalchemy.orm import Session

from ..core.defaults import RULE_WEIGHT_BY_SEVERITY
from ..database.models import DetectionRule
from .types import FlowRecord


def load_rules(db: Session, *, enabled_only: bool = True) -> list[dict[str, Any]]:
    query = db.query(DetectionRule).order_by(DetectionRule.id.asc())
    rows = query.all()
    rules = []
    for row in rows:
        if enabled_only and not row.enabled:
            continue
        rules.append(
            {
                "rule_key": row.rule_key,
                "name": row.name,
                "description": row.description,
                "category_hint": row.category_hint,
                "severity": row.severity,
                "weight": RULE_WEIGHT_BY_SEVERITY.get(row.severity, 0.45),
                "enabled": row.enabled,
                "window_seconds": row.window_seconds,
                "params": dict(row.params or {}),
            }
        )
    return rules


@dataclass
class RuleState:
    """Per-ingestion-session rolling state (kept separate per simulation run)."""

    history: dict[str, deque] = None  # type: ignore[assignment]
    repetition: dict[str, deque] = None  # type: ignore[assignment]

    def __post_init__(self) -> None:
        if self.history is None:
            self.history = defaultdict(deque)
        if self.repetition is None:
            self.repetition = defaultdict(deque)


class RuleEngine:
    def __init__(self, rules: list[dict[str, Any]], *, window_context: bool = True, state: RuleState | None = None):
        self.rules = [r for r in rules if r.get("enabled", True)]
        self.window_context = window_context
        self.state = state or RuleState()
        windows = [r.get("window_seconds", 0) for r in self.rules]
        self.max_window = max([w for w in windows if w and w > 0] + [600])

    # ---- window helpers -------------------------------------------------
    @staticmethod
    def _as_entry(flow: FlowRecord) -> dict[str, Any]:
        f = flow.features
        return {
            "ts": flow.timestamp.timestamp(),
            "dst_ip": flow.dst_ip,
            "dst_port": flow.dst_port,
            "fwd_bytes": float(f.get("fwd_byte_count") or 0.0),
            "bwd_bytes": float(f.get("bwd_byte_count") or 0.0),
            "completed": bool((f.get("connection_completed") or 0.0) >= 0.5),
        }

    def _add_history(self, flow: FlowRecord) -> None:
        hist = self.state.history[flow.src_ip]
        hist.append(self._as_entry(flow))
        cutoff = flow.timestamp.timestamp() - self.max_window
        while hist and hist[0]["ts"] < cutoff:
            hist.popleft()

    def _window(self, src_ip: str, ts: float, window_seconds: int) -> list[dict[str, Any]]:
        hist = self.state.history.get(src_ip)
        if not hist:
            return []
        cutoff = ts - window_seconds
        return [e for e in hist if cutoff <= e["ts"] <= ts + 1e-6]

    # ---- evaluation -----------------------------------------------------
    def evaluate(self, flow: FlowRecord, features: dict[str, float | None]) -> list[dict[str, Any]]:
        if self.window_context:
            self._add_history(flow)
        ts = flow.timestamp.timestamp()
        triggered: list[dict[str, Any]] = []
        for rule in self.rules:
            window = int(rule.get("window_seconds") or 0)
            if window > 0 and not self.window_context:
                continue
            evidence = self._evaluate_rule(rule, window, flow, features, ts)
            if evidence:
                triggered.append(
                    {
                        "rule_key": rule["rule_key"],
                        "name": rule["name"],
                        "category_hint": rule["category_hint"],
                        "severity": rule["severity"],
                        "window_seconds": window,
                        "weight": rule["weight"],
                        "evidence": evidence,
                    }
                )
        return triggered

    def _evaluate_rule(self, rule: dict[str, Any], window: int, flow: FlowRecord, f: dict[str, float | None], ts: float) -> str | None:
        key = rule["rule_key"]
        p = rule.get("params") or {}
        entries = self._window(flow.src_ip, ts, window) if window > 0 else []

        if key == "connection_rate":
            threshold = int(p.get("min_connections", 30))
            count = len(entries)
            if count >= threshold:
                return f"{count} connections from {flow.src_ip} within {window}s (threshold {threshold})"
            return None

        if key == "port_diversity":
            threshold = int(p.get("min_distinct_ports", 15))
            ports = {e["dst_port"] for e in entries}
            if len(ports) >= threshold:
                return f"{len(ports)} distinct destination ports contacted by {flow.src_ip} within {window}s (threshold {threshold})"
            return None

        if key == "abnormal_volume":
            min_bps = float(p.get("min_bytes_per_second", 1_000_000))
            min_total = float(p.get("min_total_bytes", 2_000_000))
            bps = float(f.get("bytes_per_second") or 0.0)
            total = float(f.get("fwd_byte_count") or 0.0) + float(f.get("bwd_byte_count") or 0.0)
            if bps >= min_bps or total >= min_total:
                return f"flow volume {total:,.0f} bytes at {bps:,.0f} bytes/s (thresholds {min_total:,.0f} bytes or {min_bps:,.0f} bytes/s)"
            return None

        if key == "syn_ack_imbalance":
            min_syn = float(p.get("min_syn_packets", 5))
            min_ratio = float(p.get("min_syn_ack_ratio", 5.0))
            syn = float(f.get("syn_count") or 0.0)
            ack = float(f.get("ack_count") or 0.0)
            ratio = syn / max(ack, 1.0)
            if syn >= min_syn and ratio >= min_ratio:
                return f"{int(syn)} SYN packets with {int(ack)} ACK packets (SYN/ACK ratio {ratio:.1f}, threshold >= {min_ratio:g})"
            return None

        if key == "incomplete_connections":
            min_conn = int(p.get("min_connections", 10))
            min_ratio = float(p.get("min_incomplete_ratio", 0.7))
            count = len(entries)
            if count < min_conn:
                return None
            incomplete = sum(1 for e in entries if not e["completed"])
            ratio = incomplete / count if count else 0.0
            if ratio >= min_ratio:
                return f"{incomplete} of {count} connections from {flow.src_ip} in {window}s were incomplete ({ratio * 100:.0f}%, threshold {min_ratio * 100:.0f}%)"
            return None

        if key == "outbound_volume":
            min_win = float(p.get("min_window_outbound_bytes", 50_000_000))
            min_single = float(p.get("min_single_flow_bytes", 5_000_000))
            max_ratio = float(p.get("max_inbound_outbound_ratio", 0.05))
            fwd = float(f.get("fwd_byte_count") or 0.0)
            ratio = float(f.get("inbound_outbound_ratio") or 0.0)
            window_sum = sum(e["fwd_bytes"] for e in entries)
            if fwd >= min_single and ratio <= max_ratio:
                return f"single flow sent {fwd:,.0f} outbound bytes with inbound/outbound ratio {ratio:.3f} (threshold >= {min_single:,.0f} bytes, ratio <= {max_ratio:g})"
            if window_sum >= min_win:
                return f"{window_sum:,.0f} outbound bytes from {flow.src_ip} within {window}s (threshold {min_win:,.0f})"
            return None

        if key == "periodic_behavior":
            min_conn = int(p.get("min_connections", 8))
            max_cv = float(p.get("max_interval_cv", 0.25))
            groups: dict[tuple[str, int], list[float]] = defaultdict(list)
            for e in entries:
                groups[(e["dst_ip"], e["dst_port"])].append(e["ts"])
            for (dst_ip, dst_port), times in groups.items():
                if len(times) < min_conn:
                    continue
                times.sort()
                diffs = np.diff(np.array(times, dtype=float))
                mean = float(diffs.mean())
                if mean <= 0:
                    continue
                cv = float(diffs.std() / mean)
                if cv <= max_cv:
                    return (
                        f"{len(times)} connections from {flow.src_ip} to {dst_ip}:{dst_port} in {window}s with "
                        f"mean interval {mean:.2f}s and coefficient of variation {cv:.3f} (threshold <= {max_cv:g})"
                    )
            return None

        if key == "destination_diversity":
            threshold = int(p.get("min_distinct_destinations", 20))
            dests = {e["dst_ip"] for e in entries}
            if len(dests) >= threshold:
                return f"{len(dests)} distinct destination hosts contacted by {flow.src_ip} within {window}s (threshold {threshold})"
            return None

        return None

    # ---- repetition tracking -------------------------------------------
    def repetition_raw(self, src_ip: str, ts: float, flagged: bool, window_seconds: int, saturation: int = 5) -> tuple[float, int, list[float]]:
        """Return (raw 0..1, count of flagged flows in window including current, prior timestamps)."""
        if not self.window_context:
            return 0.0, 0, []
        bucket = self.state.repetition[src_ip]
        cutoff = ts - window_seconds
        while bucket and bucket[0] < cutoff:
            bucket.popleft()
        prior = len(bucket)
        if not flagged:
            return 0.0, prior, list(bucket)
        count = prior + 1
        return min(1.0, count / float(saturation)), count, list(bucket)

    def register_flagged(self, src_ip: str, ts: float) -> None:
        if self.window_context:
            self.state.repetition[src_ip].append(ts)

    def window_rule_keys(self) -> list[str]:
        return [r["rule_key"] for r in self.rules if int(r.get("window_seconds") or 0) > 0]
