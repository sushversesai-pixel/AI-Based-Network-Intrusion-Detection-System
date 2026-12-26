"""Synthetic network-flow generators.

Two purposes:
1. ``generate_training_dataset`` produces a reproducible, labeled synthetic
   dataset for demonstration and tests (Benign + six attack families).
2. ``generate_scenario_flows`` produces FlowRecord objects for the Simulation
   Lab. Everything here is pure local computation - no packets are ever sent to
   any network target and no offensive tooling is implemented.

All endpoints use RFC 5737 documentation ranges (192.0.2.0/24, 198.51.100.0/24,
203.0.113.0/24) or RFC 1918 private ranges (10.10.0.0/16, 192.168.10.0/24).
"""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
from typing import Any

import numpy as np
import pandas as pd

from ..detection.feature_schema import FEATURE_NAMES, dest_port_category, sanitize_features
from ..detection.types import FlowRecord, new_flow_id

TRAINING_CLASS_WEIGHTS: list[tuple[str, float]] = [
    ("Benign", 0.36),
    ("DoS", 0.12),
    ("DDoS", 0.10),
    ("Port Scan", 0.11),
    ("Brute Force", 0.10),
    ("Botnet", 0.10),
    ("Web Attack", 0.11),
]

BENIGN_FAMILIES = ["browsing", "dns", "file"]
FAMILY_LABELS = {
    "browsing": "Benign",
    "dns": "Benign",
    "file": "Benign",
    "dos": "DoS",
    "syn_flood": "DoS",
    "ddos": "DDoS",
    "port_scan": "Port Scan",
    "brute_force": "Brute Force",
    "botnet": "Botnet",
    "web_attack": "Web Attack",
    "unknown_anomaly": "Unknown Anomaly",
    "unusual_outbound": "Suspicious Activity",
}

SCENARIOS: list[dict[str, Any]] = [
    {"key": "normal_browsing", "name": "Normal web browsing", "group": "normal", "description": "Benign HTTP/HTTPS-like browsing flows from internal clients.", "expected": "benign"},
    {"key": "normal_dns", "name": "Normal DNS activity", "group": "normal", "description": "Benign short UDP/53 request/response flows.", "expected": "benign"},
    {"key": "normal_file_transfer", "name": "Normal file transfer", "group": "normal", "description": "Benign inbound file-transfer flows (large responder byte counts).", "expected": "benign"},
    {"key": "dos_like", "name": "DoS-like traffic patterns", "group": "malicious", "description": "High packet-rate flows with incomplete handshakes from a small source set (synthetic only).", "expected": "malicious"},
    {"key": "ddos_like", "name": "DDoS-like traffic patterns", "group": "malicious", "description": "Flood-like flows spread across many synthetic external sources.", "expected": "malicious"},
    {"key": "port_scan_like", "name": "Port-scan-like patterns", "group": "malicious", "description": "Many short SYN-only flows to distinct destination ports (synthetic only).", "expected": "malicious"},
    {"key": "brute_force_like", "name": "Brute-force-like patterns", "group": "malicious", "description": "Repeated short login-style flows to remote-access services (synthetic only).", "expected": "malicious"},
    {"key": "syn_flood_like", "name": "SYN-flood-like patterns", "group": "malicious", "description": "TCP flows dominated by SYN packets with almost no ACKs.", "expected": "malicious"},
    {"key": "suspicious_periodic", "name": "Suspicious periodic communication", "group": "malicious", "description": "Beacon-like flows to one external service at near-constant intervals.", "expected": "malicious"},
    {"key": "unusual_outbound_volume", "name": "Unusual outbound data volume", "group": "malicious", "description": "Large outbound transfers with almost no inbound response.", "expected": "malicious"},
    {"key": "unknown_anomaly", "name": "Unknown anomalous behavior", "group": "malicious", "description": "Unusual high-port, large-packet flows outside learned benign patterns.", "expected": "malicious"},
    {"key": "mixed", "name": "Mixed benign and suspicious traffic", "group": "mixed", "description": "A configurable mix of benign and suspicious scenarios.", "expected": "mixed"},
    {"key": "guided_demo", "name": "Guided demo", "group": "mixed", "description": "Curated mix for a short end-to-end demonstration of the SOC workflow.", "expected": "mixed"},
]
SCENARIO_KEYS = {s["key"] for s in SCENARIOS}

_MIXED_ATTACK_WEIGHTS = {
    "dos": 0.16,
    "ddos": 0.12,
    "port_scan": 0.22,
    "brute_force": 0.14,
    "botnet": 0.15,
    "web_attack": 0.15,
    "unknown_anomaly": 0.06,
}
_GUIDED_ATTACK_WEIGHTS = {
    "dos": 0.08,
    "ddos": 0.05,
    "port_scan": 0.24,
    "brute_force": 0.18,
    "botnet": 0.17,
    "web_attack": 0.16,
    "unknown_anomaly": 0.12,
}


# ---------------------------------------------------------------------------
# Feature samplers (vectorised)
# ---------------------------------------------------------------------------
def _frame(
    n: int,
    *,
    fwd_pkts: Any,
    bwd_pkts: Any,
    fwd_bytes: Any,
    bwd_bytes: Any,
    duration_ms: Any,
    proto: Any,
    dst_ports: Any,
    syn: Any,
    ack: Any,
    fin: Any,
    rst: Any,
    completed: Any,
    pkt_cv: Any,
    iat_mean_factor: Any = 1.0,
    iat_std_factor: Any = 0.5,
) -> tuple[dict[str, np.ndarray], np.ndarray]:
    fwd_pkts = np.asarray(fwd_pkts, dtype=float)
    bwd_pkts = np.asarray(bwd_pkts, dtype=float)
    fwd_bytes = np.asarray(fwd_bytes, dtype=float)
    bwd_bytes = np.asarray(bwd_bytes, dtype=float)
    dst_ports = np.asarray(dst_ports, dtype=int)

    duration_ms = np.clip(np.asarray(duration_ms, dtype=float), 0.01, 3_600_000.0)
    total_pkts = np.maximum(fwd_pkts + bwd_pkts, 1.0)
    total_bytes = np.maximum(fwd_bytes + bwd_bytes, 0.0)
    avg_len = total_bytes / total_pkts
    pkt_cv = np.asarray(pkt_cv, dtype=float)
    std = avg_len * pkt_cv
    min_len = np.clip(avg_len - 1.4 * std, 40.0, None)
    max_len = avg_len + 1.6 * std
    dur_s = np.maximum(duration_ms / 1000.0, 1e-6)
    iat_mean = duration_ms / np.maximum(total_pkts - 1.0, 1.0) * np.asarray(iat_mean_factor, dtype=float)
    iat_std = iat_mean * np.asarray(iat_std_factor, dtype=float)
    proto_arr = np.broadcast_to(np.asarray(proto, dtype=float), (n,)).astype(float)

    arrays = {
        "flow_duration_ms": duration_ms,
        "fwd_packet_count": fwd_pkts,
        "bwd_packet_count": bwd_pkts,
        "fwd_byte_count": fwd_bytes,
        "bwd_byte_count": bwd_bytes,
        "min_packet_length": min_len,
        "max_packet_length": max_len,
        "avg_packet_length": avg_len,
        "packet_length_std": std,
        "packets_per_second": total_pkts / dur_s,
        "bytes_per_second": total_bytes / dur_s,
        "flow_iat_mean_ms": np.maximum(iat_mean, 0.0),
        "flow_iat_std_ms": np.maximum(iat_std, 0.0),
        "syn_count": np.asarray(syn, dtype=float),
        "ack_count": np.asarray(ack, dtype=float),
        "fin_count": np.asarray(fin, dtype=float),
        "rst_count": np.asarray(rst, dtype=float),
        "connection_completed": np.asarray(completed, dtype=float),
        "protocol": proto_arr,
        "dest_port_category": np.array([dest_port_category(int(p)) for p in dst_ports], dtype=float),
        "inbound_outbound_ratio": bwd_bytes / (fwd_bytes + 1.0),
        "avg_fwd_packet_length": fwd_bytes / np.maximum(fwd_pkts, 1.0),
        "avg_bwd_packet_length": bwd_bytes / np.maximum(bwd_pkts, 1.0),
    }
    return arrays, dst_ports


def _sample_browsing(rng: np.random.Generator, n: int):
    dst_ports = rng.choice(np.array([443, 80, 8080, 8443]), size=n, p=[0.50, 0.25, 0.15, 0.10])
    fwd_pkts = rng.integers(4, 22, n).astype(float)
    bwd_pkts = np.maximum(np.round(fwd_pkts * rng.uniform(0.8, 2.2, n)), 2.0)
    duration_ms = np.clip(rng.lognormal(mean=7.0, sigma=1.0, size=n), 120, 60000)
    fwd_bytes = fwd_pkts * rng.uniform(380, 900, n)
    bwd_bytes = bwd_pkts * rng.uniform(420, 1350, n)
    total = fwd_pkts + bwd_pkts
    syn = np.ones(n)
    fin = np.where(rng.random(n) < 0.9, 1.0, 0.0)
    ack = np.maximum(total - syn - fin, 1.0)
    rst = (rng.random(n) < 0.04).astype(float)
    return _frame(
        n, fwd_pkts=fwd_pkts, bwd_pkts=bwd_pkts, fwd_bytes=fwd_bytes, bwd_bytes=bwd_bytes,
        duration_ms=duration_ms, proto=6, dst_ports=dst_ports, syn=syn, ack=ack, fin=fin, rst=rst,
        completed=np.ones(n), pkt_cv=rng.uniform(0.3, 0.6, n), iat_std_factor=rng.uniform(0.25, 0.85, n),
    )


def _sample_dns(rng: np.random.Generator, n: int):
    dst_ports = np.full(n, 53)
    has_resp = rng.random(n) < 0.92
    fwd_pkts = np.ones(n)
    bwd_pkts = has_resp.astype(float)
    duration_ms = np.clip(rng.lognormal(mean=2.6, sigma=1.0, size=n), 0.4, 400)
    fwd_bytes = fwd_pkts * rng.uniform(62, 92, n)
    bwd_bytes = bwd_pkts * rng.uniform(95, 520, n)
    zeros = np.zeros(n)
    return _frame(
        n, fwd_pkts=fwd_pkts, bwd_pkts=bwd_pkts, fwd_bytes=fwd_bytes, bwd_bytes=bwd_bytes,
        duration_ms=duration_ms, proto=17, dst_ports=dst_ports, syn=zeros, ack=zeros, fin=zeros, rst=zeros,
        completed=has_resp.astype(float), pkt_cv=rng.uniform(0.05, 0.3, n),
        iat_std_factor=np.where(has_resp, 0.2, 0.0),
    )


def _sample_file(rng: np.random.Generator, n: int):
    dst_ports = rng.choice(np.array([445, 21, 548, 22]), size=n, p=[0.50, 0.20, 0.15, 0.15])
    fwd_pkts = rng.integers(1, 10, n).astype(float)
    bwd_pkts = rng.integers(15, 140, n).astype(float)
    duration_ms = np.clip(rng.lognormal(mean=8.0, sigma=0.9, size=n), 250, 60000)
    fwd_bytes = fwd_pkts * rng.uniform(55, 160, n)
    bwd_bytes = bwd_pkts * rng.uniform(900, 1460, n)
    syn = np.ones(n)
    fin = np.ones(n)
    ack = np.maximum(fwd_pkts + bwd_pkts - 2.0, 1.0)
    zeros = np.zeros(n)
    return _frame(
        n, fwd_pkts=fwd_pkts, bwd_pkts=bwd_pkts, fwd_bytes=fwd_bytes, bwd_bytes=bwd_bytes,
        duration_ms=duration_ms, proto=6, dst_ports=dst_ports, syn=syn, ack=ack, fin=fin, rst=zeros,
        completed=np.ones(n), pkt_cv=rng.uniform(0.35, 0.6, n), iat_std_factor=rng.uniform(0.3, 0.8, n),
    )


def _sample_dos(rng: np.random.Generator, n: int):
    is_tcp = rng.random(n) < 0.85
    proto = np.where(is_tcp, 6, 17)
    dst_ports = rng.choice(np.array([80, 443]), size=n, p=[0.6, 0.4])
    fwd_pkts = rng.integers(140, 1100, n).astype(float)
    bwd_pkts = rng.integers(0, 6, n).astype(float)
    duration_ms = rng.uniform(40, 750, n)
    fwd_bytes = fwd_pkts * rng.uniform(54, 110, n)
    bwd_bytes = bwd_pkts * rng.uniform(54, 100, n)
    syn = np.where(is_tcp, np.maximum(np.round(fwd_pkts * rng.uniform(0.6, 1.0, n)), 1.0), 0.0)
    ack = np.where(is_tcp, rng.integers(0, 5, n).astype(float), 0.0)
    zeros = np.zeros(n)
    return _frame(
        n, fwd_pkts=fwd_pkts, bwd_pkts=bwd_pkts, fwd_bytes=fwd_bytes, bwd_bytes=bwd_bytes,
        duration_ms=duration_ms, proto=proto, dst_ports=dst_ports, syn=syn, ack=ack, fin=zeros, rst=zeros,
        completed=zeros, pkt_cv=rng.uniform(0.05, 0.3, n), iat_mean_factor=rng.uniform(0.7, 1.0, n),
        iat_std_factor=rng.uniform(0.1, 0.5, n),
    )


def _sample_syn_flood(rng: np.random.Generator, n: int):
    dst_ports = rng.choice(np.array([80, 443]), size=n, p=[0.65, 0.35])
    fwd_pkts = rng.integers(200, 1500, n).astype(float)
    bwd_pkts = rng.integers(0, 3, n).astype(float)
    duration_ms = rng.uniform(30, 500, n)
    fwd_bytes = fwd_pkts * rng.uniform(54, 70, n)
    bwd_bytes = bwd_pkts * rng.uniform(54, 70, n)
    syn = fwd_pkts.copy()
    ack = rng.integers(0, 3, n).astype(float)
    zeros = np.zeros(n)
    return _frame(
        n, fwd_pkts=fwd_pkts, bwd_pkts=bwd_pkts, fwd_bytes=fwd_bytes, bwd_bytes=bwd_bytes,
        duration_ms=duration_ms, proto=6, dst_ports=dst_ports, syn=syn, ack=ack, fin=zeros, rst=zeros,
        completed=zeros, pkt_cv=rng.uniform(0.02, 0.15, n), iat_mean_factor=rng.uniform(0.8, 1.0, n),
        iat_std_factor=rng.uniform(0.05, 0.25, n),
    )


def _sample_ddos(rng: np.random.Generator, n: int):
    is_tcp = rng.random(n) < 0.9
    proto = np.where(is_tcp, 6, 17)
    dst_ports = rng.choice(np.array([80, 443]), size=n, p=[0.55, 0.45])
    fwd_pkts = rng.integers(90, 650, n).astype(float)
    bwd_pkts = rng.integers(0, 5, n).astype(float)
    duration_ms = rng.uniform(30, 500, n)
    fwd_bytes = fwd_pkts * rng.uniform(54, 92, n)
    bwd_bytes = bwd_pkts * rng.uniform(54, 80, n)
    syn = np.where(is_tcp, np.maximum(np.round(fwd_pkts * rng.uniform(0.7, 1.0, n)), 1.0), 0.0)
    ack = np.where(is_tcp, rng.integers(0, 4, n).astype(float), 0.0)
    zeros = np.zeros(n)
    return _frame(
        n, fwd_pkts=fwd_pkts, bwd_pkts=bwd_pkts, fwd_bytes=fwd_bytes, bwd_bytes=bwd_bytes,
        duration_ms=duration_ms, proto=proto, dst_ports=dst_ports, syn=syn, ack=ack, fin=zeros, rst=zeros,
        completed=zeros, pkt_cv=rng.uniform(0.05, 0.28, n), iat_mean_factor=rng.uniform(0.7, 1.0, n),
        iat_std_factor=rng.uniform(0.08, 0.4, n),
    )


def _sample_port_scan(rng: np.random.Generator, n: int):
    dst_ports = rng.integers(1, 10001, n)
    fwd_pkts = rng.choice(np.array([1.0, 2.0]), size=n, p=[0.8, 0.2])
    bwd_pkts = (rng.random(n) < 0.15).astype(float)
    duration_ms = np.clip(rng.lognormal(mean=0.8, sigma=0.8, size=n), 0.05, 30)
    fwd_bytes = fwd_pkts * rng.uniform(54, 74, n)
    bwd_bytes = bwd_pkts * rng.uniform(54, 70, n)
    zeros = np.zeros(n)
    return _frame(
        n, fwd_pkts=fwd_pkts, bwd_pkts=bwd_pkts, fwd_bytes=fwd_bytes, bwd_bytes=bwd_bytes,
        duration_ms=duration_ms, proto=6, dst_ports=dst_ports, syn=np.ones(n), ack=bwd_pkts.copy(), fin=zeros,
        rst=(rng.random(n) < 0.1).astype(float), completed=zeros,
        pkt_cv=rng.uniform(0.02, 0.15, n), iat_std_factor=rng.uniform(0.1, 0.5, n),
    )


def _sample_brute_force(rng: np.random.Generator, n: int):
    dst_ports = rng.choice(np.array([22, 3389, 21, 23, 3306, 1433]), size=n, p=[0.40, 0.20, 0.15, 0.10, 0.10, 0.05])
    fwd_pkts = rng.integers(5, 24, n).astype(float)
    bwd_pkts = rng.integers(4, 22, n).astype(float)
    duration_ms = rng.uniform(50, 1800, n)
    fwd_bytes = fwd_pkts * rng.uniform(55, 170, n)
    bwd_bytes = bwd_pkts * rng.uniform(55, 240, n)
    syn = np.ones(n)
    fin = (rng.random(n) < 0.85).astype(float)
    rst = ((rng.random(n) < 0.10) & (fin == 0)).astype(float)
    ack = np.maximum(fwd_pkts + bwd_pkts - syn - fin, 1.0)
    completed = ((fin > 0) | (rst > 0)).astype(float)
    return _frame(
        n, fwd_pkts=fwd_pkts, bwd_pkts=bwd_pkts, fwd_bytes=fwd_bytes, bwd_bytes=bwd_bytes,
        duration_ms=duration_ms, proto=6, dst_ports=dst_ports, syn=syn, ack=ack, fin=fin, rst=rst,
        completed=completed, pkt_cv=rng.uniform(0.2, 0.5, n), iat_std_factor=rng.uniform(0.3, 0.8, n),
    )


def _sample_botnet(rng: np.random.Generator, n: int):
    is_tcp = rng.random(n) < 0.7
    proto = np.where(is_tcp, 6, 17)
    dst_ports = rng.choice(np.array([8080, 4443, 6667, 8443, 1080, 4444]), size=n)
    fwd_pkts = rng.integers(2, 8, n).astype(float)
    bwd_pkts = rng.integers(1, 6, n).astype(float)
    duration_ms = rng.uniform(80, 2200, n)
    fwd_bytes = fwd_pkts * rng.uniform(90, 300, n)
    bwd_bytes = bwd_pkts * rng.uniform(90, 380, n)
    syn = is_tcp.astype(float)
    ack = np.where(is_tcp, np.maximum(fwd_pkts + bwd_pkts - 2.0, 1.0), 0.0)
    fin = np.where(is_tcp, 1.0, 0.0)
    zeros = np.zeros(n)
    completed = np.where(is_tcp, 1.0, (bwd_pkts > 0).astype(float))
    return _frame(
        n, fwd_pkts=fwd_pkts, bwd_pkts=bwd_pkts, fwd_bytes=fwd_bytes, bwd_bytes=bwd_bytes,
        duration_ms=duration_ms, proto=proto, dst_ports=dst_ports, syn=syn, ack=ack, fin=fin, rst=zeros,
        completed=completed, pkt_cv=rng.uniform(0.15, 0.4, n), iat_std_factor=rng.uniform(0.03, 0.16, n),
    )


def _sample_web_attack(rng: np.random.Generator, n: int):
    dst_ports = rng.choice(np.array([80, 443, 8080, 8443]), size=n, p=[0.45, 0.35, 0.10, 0.10])
    fwd_pkts = rng.integers(2, 9, n).astype(float)
    bwd_pkts = rng.integers(2, 10, n).astype(float)
    duration_ms = rng.uniform(15, 1500, n)
    fwd_bytes = fwd_pkts * rng.uniform(500, 1250, n)
    bwd_bytes = bwd_pkts * rng.uniform(160, 620, n)
    syn = np.ones(n)
    fin = (rng.random(n) < 0.92).astype(float)
    rst = ((rng.random(n) < 0.12) & (fin == 0)).astype(float)
    ack = np.maximum(fwd_pkts + bwd_pkts - 2.0, 1.0)
    completed = ((fin > 0) | (rst > 0)).astype(float)
    return _frame(
        n, fwd_pkts=fwd_pkts, bwd_pkts=bwd_pkts, fwd_bytes=fwd_bytes, bwd_bytes=bwd_bytes,
        duration_ms=duration_ms, proto=6, dst_ports=dst_ports, syn=syn, ack=ack, fin=fin, rst=rst,
        completed=completed, pkt_cv=rng.uniform(0.25, 0.55, n), iat_std_factor=rng.uniform(0.25, 0.8, n),
    )


def _sample_unknown_anomaly(rng: np.random.Generator, n: int):
    dst_ports = rng.integers(20000, 60000, n)
    proto = rng.choice(np.array([17, 1, 6]), size=n, p=[0.5, 0.3, 0.2])
    fwd_pkts = rng.integers(10, 42, n).astype(float)
    bwd_pkts = rng.integers(0, 3, n).astype(float)
    duration_ms = rng.uniform(1.5, 40, n)
    fwd_bytes = fwd_pkts * rng.uniform(650, 1300, n)
    bwd_bytes = bwd_pkts * rng.uniform(650, 1300, n)
    syn = np.where(proto == 6, rng.integers(1, 4, n).astype(float), 0.0)
    zeros = np.zeros(n)
    return _frame(
        n, fwd_pkts=fwd_pkts, bwd_pkts=bwd_pkts, fwd_bytes=fwd_bytes, bwd_bytes=bwd_bytes,
        duration_ms=duration_ms, proto=proto, dst_ports=dst_ports, syn=syn, ack=zeros, fin=zeros, rst=zeros,
        completed=zeros, pkt_cv=rng.uniform(0.15, 0.45, n), iat_std_factor=rng.uniform(0.3, 0.9, n),
    )


def _sample_unusual_outbound(rng: np.random.Generator, n: int):
    dst_ports = rng.choice(np.array([443, 8443, 21, 22]), size=n, p=[0.40, 0.30, 0.20, 0.10])
    fwd_pkts = rng.integers(3000, 8000, n).astype(float)
    bwd_pkts = rng.integers(0, 5, n).astype(float)
    duration_ms = rng.uniform(6000, 45000, n)
    fwd_bytes = fwd_pkts * rng.uniform(1150, 1450, n)
    bwd_bytes = bwd_pkts * rng.uniform(60, 140, n)
    syn = np.ones(n)
    fin = np.ones(n)
    ack = np.maximum(np.round(fwd_pkts * 0.6), 1.0)
    zeros = np.zeros(n)
    return _frame(
        n, fwd_pkts=fwd_pkts, bwd_pkts=bwd_pkts, fwd_bytes=fwd_bytes, bwd_bytes=bwd_bytes,
        duration_ms=duration_ms, proto=6, dst_ports=dst_ports, syn=syn, ack=ack, fin=fin, rst=zeros,
        completed=np.ones(n), pkt_cv=rng.uniform(0.08, 0.2, n), iat_std_factor=rng.uniform(0.3, 0.8, n),
    )


_SAMPLERS = {
    "browsing": _sample_browsing,
    "dns": _sample_dns,
    "file": _sample_file,
    "dos": _sample_dos,
    "syn_flood": _sample_syn_flood,
    "ddos": _sample_ddos,
    "port_scan": _sample_port_scan,
    "brute_force": _sample_brute_force,
    "botnet": _sample_botnet,
    "web_attack": _sample_web_attack,
    "unknown_anomaly": _sample_unknown_anomaly,
    "unusual_outbound": _sample_unusual_outbound,
}


# ---------------------------------------------------------------------------
# Synthetic training dataset
# ---------------------------------------------------------------------------
def _allocate(n: int, weights: dict[str, float]) -> dict[str, int]:
    keys = list(weights)
    values = np.array([weights[k] for k in keys], dtype=float)
    values = values / values.sum()
    raw = values * n
    counts = np.floor(raw).astype(int)
    remainder = n - int(counts.sum())
    if remainder > 0:
        order = np.argsort(-(raw - counts))
        for idx in order[:remainder]:
            counts[idx] += 1
    return {k: int(c) for k, c in zip(keys, counts) if c > 0}


def generate_training_dataset(n: int = 6000, seed: int = 42) -> pd.DataFrame:
    """Reproducible labeled synthetic dataset with FEATURE_NAMES + Label columns."""
    n = max(int(n), 20)
    if n > 200000:
        raise ValueError("Synthetic dataset size is capped at 200,000 rows to protect student laptops.")
    rng = np.random.default_rng(seed)
    counts = _allocate(n, dict(TRAINING_CLASS_WEIGHTS))
    # Guarantee every class has enough rows for a stratified 3-way split.
    for label, _ in TRAINING_CLASS_WEIGHTS:
        counts[label] = max(counts.get(label, 0), 3)
    frames = []
    sampler_by_label = {
        "Benign": lambda r, m: _sample_mixed_benign(r, m),
        "DoS": _sample_dos,
        "DDoS": _sample_ddos,
        "Port Scan": _sample_port_scan,
        "Brute Force": _sample_brute_force,
        "Botnet": _sample_botnet,
        "Web Attack": _sample_web_attack,
    }
    for label, count in counts.items():
        arrays, _ = sampler_by_label[label](rng, count)
        frame = pd.DataFrame({name: arrays[name] for name in FEATURE_NAMES})
        frame["Label"] = label
        frames.append(frame)
    out = pd.concat(frames, ignore_index=True)
    perm = rng.permutation(len(out))
    out = out.iloc[perm].reset_index(drop=True)
    return out


def _sample_mixed_benign(rng: np.random.Generator, n: int):
    counts = _allocate(n, {"browsing": 0.55, "dns": 0.25, "file": 0.20})
    arrays_parts = []
    ports_parts = []
    for family, count in counts.items():
        arrays, ports = _SAMPLERS[family](rng, count)
        arrays_parts.append(arrays)
        ports_parts.append(ports)
    merged = {name: np.concatenate([a[name] for a in arrays_parts]) for name in FEATURE_NAMES}
    return merged, np.concatenate(ports_parts)


# ---------------------------------------------------------------------------
# Simulation scenarios
# ---------------------------------------------------------------------------
def _internal_clients(rng: np.random.Generator, n: int) -> list[str]:
    octet_a = rng.integers(1, 5, n)
    octet_b = rng.integers(2, 61, n)
    return [f"10.10.{int(a)}.{int(b)}" for a, b in zip(octet_a, octet_b)]


def _plan_families(scenario: str, n: int, rng: np.random.Generator, benign_ratio: float) -> list[tuple[str, int]]:
    pure_benign = {"normal_browsing": "browsing", "normal_dns": "dns", "normal_file_transfer": "file"}
    pure_attack = {
        "dos_like": "dos",
        "syn_flood_like": "syn_flood",
        "ddos_like": "ddos",
        "port_scan_like": "port_scan",
        "brute_force_like": "brute_force",
        "suspicious_periodic": "botnet",
        "unusual_outbound_volume": "unusual_outbound",
        "unknown_anomaly": "unknown_anomaly",
    }
    if scenario in pure_benign:
        return [(pure_benign[scenario], n)]
    if scenario in pure_attack:
        return [(pure_attack[scenario], n)]
    if scenario not in ("mixed", "guided_demo"):
        raise ValueError(f"Unknown scenario: {scenario}")
    if n < 2:
        return [("browsing", n)]
    benign_total = int(np.clip(round(n * benign_ratio), 1, n - 1))
    attack_total = n - benign_total
    plan: list[tuple[str, int]] = []
    for family, count in _allocate(benign_total, {"browsing": 0.50, "dns": 0.25, "file": 0.25}).items():
        plan.append((family, count))
    weights = _GUIDED_ATTACK_WEIGHTS if scenario == "guided_demo" else _MIXED_ATTACK_WEIGHTS
    for family, count in _allocate(attack_total, weights).items():
        plan.append((family, count))
    return plan


def _endpoints_for_family(family: str, n: int, rng: np.random.Generator, dst_ports: np.ndarray) -> tuple[list[str], list[str], np.ndarray]:
    """Return (src_ips, dst_ips, dst_ports) for a family, using safe reserved ranges."""
    if family == "browsing":
        src = _internal_clients(rng, n)
        dst = [str(x) for x in rng.choice(np.array(["192.168.10.10", "203.0.113.80", "198.51.100.80"]), size=n, p=[0.6, 0.25, 0.15])]
        return src, dst, dst_ports
    if family == "dns":
        src = _internal_clients(rng, n)
        dst = [str(x) for x in rng.choice(np.array(["192.168.10.15", "203.0.113.53"]), size=n, p=[0.8, 0.2])]
        return src, dst, dst_ports
    if family == "file":
        return _internal_clients(rng, n), ["192.168.10.20"] * n, dst_ports
    if family in ("dos", "syn_flood"):
        src = [str(x) for x in rng.choice(np.array(["203.0.113.2", "203.0.113.3"]), size=n, p=[0.7, 0.3])]
        return src, ["192.168.10.10"] * n, dst_ports
    if family == "ddos":
        half = n // 2
        a = rng.integers(2, 250, n)
        src = [f"203.0.113.{int(x)}" if i < half else f"198.51.100.{int(x)}" for i, x in enumerate(a)]
        return src, ["192.168.10.10"] * n, dst_ports
    if family == "port_scan":
        scanner = str(rng.choice(np.array(["203.0.113.50", "203.0.113.51"])))
        dst = [str(x) for x in rng.choice(np.array(["192.168.10.10", "192.168.10.15", "192.168.10.20", "192.168.10.25", "192.168.10.30"]), size=n)]
        return [scanner] * n, dst, dst_ports
    if family == "brute_force":
        src = [str(x) for x in rng.choice(np.array(["198.51.100.77", "198.51.100.78"]), size=n, p=[0.7, 0.3])]
        return src, ["192.168.10.25"] * n, dst_ports
    if family == "botnet":
        src_choice = str(rng.choice(np.array(["10.10.2.33", "10.10.3.41"])))
        dst_choice, port = [("203.0.113.66", 8080), ("198.51.100.66", 4443), ("203.0.113.67", 6667)][int(rng.integers(0, 3))]
        return [src_choice] * n, [dst_choice] * n, np.full(n, port, dtype=int)
    if family == "web_attack":
        src = [f"198.51.100.{int(x)}" for x in rng.integers(10, 60, n)]
        return src, ["192.168.10.10"] * n, dst_ports
    if family == "unknown_anomaly":
        src = [f"203.0.113.{int(x)}" for x in rng.integers(100, 200, n)]
        return src, ["192.168.10.40"] * n, dst_ports
    if family == "unusual_outbound":
        src = [str(x) for x in rng.choice(np.array(["10.10.2.33", "10.10.4.12"]), size=n)]
        dst = [f"203.0.113.{int(x)}" for x in rng.integers(70, 95, n)]
        return src, dst, dst_ports
    raise ValueError(f"Unknown family: {family}")


def scenario_info() -> list[dict[str, Any]]:
    return [dict(s) for s in SCENARIOS]


def generate_scenario_flows(
    scenario: str,
    n: int = 200,
    duration_seconds: float = 60.0,
    seed: int = 42,
    benign_ratio: float = 0.6,
    *,
    now: datetime | None = None,
) -> list[FlowRecord]:
    """Generate synthetic FlowRecords for a scenario, sorted chronologically.

    Ground-truth labels are kept in ``FlowRecord.ground_truth`` and never placed
    inside the feature dictionary used for inference.
    """
    if scenario not in SCENARIO_KEYS:
        raise ValueError(f"Unknown scenario: {scenario}")
    n = int(np.clip(n, 1, 5000))
    duration_seconds = float(np.clip(duration_seconds, 1.0, 3600.0))
    benign_ratio = float(np.clip(benign_ratio, 0.05, 0.95))
    rng = np.random.default_rng(int(seed) & 0xFFFFFFFF)
    now = now or datetime.now(timezone.utc)
    if now.tzinfo is None:
        now = now.replace(tzinfo=timezone.utc)
    start = now - timedelta(seconds=duration_seconds)

    plan = _plan_families(scenario, n, rng, benign_ratio)
    flows: list[FlowRecord] = []
    for family, count in plan:
        if count <= 0:
            continue
        arrays, dst_ports_raw = _SAMPLERS[family](rng, count)
        dst_ports = np.asarray(dst_ports_raw, dtype=int)
        src_ips, dst_ips, dst_ports = _endpoints_for_family(family, count, rng, dst_ports.copy())
        src_ports = rng.integers(49152, 65000, count)

        if family == "botnet":
            interval = duration_seconds / max(count, 1)
            offsets = (np.arange(count) + 0.5) * interval + rng.uniform(-0.04, 0.04, count) * interval
            offsets = np.clip(offsets, 0.0, duration_seconds)
        else:
            offsets = rng.uniform(0.0, duration_seconds, count)
        offsets = np.sort(offsets)

        label = FAMILY_LABELS[family]
        for i in range(count):
            features = sanitize_features({name: float(arrays[name][i]) for name in FEATURE_NAMES})
            dst_port = int(dst_ports[i])
            fwd = float(arrays["fwd_packet_count"][i])
            bwd = float(arrays["bwd_packet_count"][i])
            fwd_b = float(arrays["fwd_byte_count"][i])
            bwd_b = float(arrays["bwd_byte_count"][i])
            flows.append(
                FlowRecord(
                    flow_id=new_flow_id(),
                    timestamp=start + timedelta(seconds=float(offsets[i])),
                    src_ip=src_ips[i],
                    dst_ip=dst_ips[i],
                    src_port=int(src_ports[i]),
                    dst_port=dst_port,
                    protocol=int(round(float(arrays["protocol"][i]))),
                    features=features,
                    packet_count=int(round(fwd + bwd)),
                    byte_count=int(round(fwd_b + bwd_b)),
                    duration_ms=float(arrays["flow_duration_ms"][i]),
                    source="synthetic_simulation",
                    ground_truth=label,
                    meta={"synthetic": True, "scenario": scenario, "family": family},
                )
            )
    flows.sort(key=lambda f: f.timestamp)
    return flows
