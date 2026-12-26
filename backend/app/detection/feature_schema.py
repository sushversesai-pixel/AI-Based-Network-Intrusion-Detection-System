"""Versioned flow-feature schema shared by training, simulation, PCAP and inference.

Every feature is computed from a bidirectional flow record. Raw IP addresses,
flow identifiers, timestamps and labels are never model inputs. Features that
cannot be computed from a given data source are stored as ``None`` / ``NaN`` and
handled explicitly (median imputation inside the fitted pipeline, recorded in
model metadata) rather than being silently fabricated.
"""
from __future__ import annotations

import math
from typing import Any

FEATURE_SCHEMA_VERSION = "1.0"

# Each spec: name, label, unit, description, group, integer flag.
FEATURES: list[dict[str, Any]] = [
    {"name": "flow_duration_ms", "label": "Flow duration", "unit": "ms", "group": "timing", "integer": False,
     "description": "Lifetime of the flow from first to last packet."},
    {"name": "fwd_packet_count", "label": "Forward packets", "unit": "packets", "group": "volume", "integer": False,
     "description": "Packets sent by the flow initiator."},
    {"name": "bwd_packet_count", "label": "Backward packets", "unit": "packets", "group": "volume", "integer": False,
     "description": "Packets sent by the responder."},
    {"name": "fwd_byte_count", "label": "Forward bytes", "unit": "bytes", "group": "volume", "integer": False,
     "description": "Payload + header bytes sent by the initiator."},
    {"name": "bwd_byte_count", "label": "Backward bytes", "unit": "bytes", "group": "volume", "integer": False,
     "description": "Payload + header bytes sent by the responder."},
    {"name": "min_packet_length", "label": "Minimum packet length", "unit": "bytes", "group": "packet_size", "integer": False,
     "description": "Smallest observed packet in the flow."},
    {"name": "max_packet_length", "label": "Maximum packet length", "unit": "bytes", "group": "packet_size", "integer": False,
     "description": "Largest observed packet in the flow."},
    {"name": "avg_packet_length", "label": "Average packet length", "unit": "bytes", "group": "packet_size", "integer": False,
     "description": "Mean packet size across both directions."},
    {"name": "packet_length_std", "label": "Packet length std. dev.", "unit": "bytes", "group": "packet_size", "integer": False,
     "description": "Standard deviation of packet sizes."},
    {"name": "packets_per_second", "label": "Packets per second", "unit": "pkt/s", "group": "rate", "integer": False,
     "description": "Total packets divided by flow duration (seconds)."},
    {"name": "bytes_per_second", "label": "Bytes per second", "unit": "B/s", "group": "rate", "integer": False,
     "description": "Total bytes divided by flow duration (seconds)."},
    {"name": "flow_iat_mean_ms", "label": "Inter-arrival time mean", "unit": "ms", "group": "timing", "integer": False,
     "description": "Mean time between consecutive packets in the flow."},
    {"name": "flow_iat_std_ms", "label": "Inter-arrival time std. dev.", "unit": "ms", "group": "timing", "integer": False,
     "description": "Standard deviation of packet inter-arrival times."},
    {"name": "syn_count", "label": "TCP SYN packets", "unit": "packets", "group": "tcp_flags", "integer": False,
     "description": "Number of TCP SYN flag observations."},
    {"name": "ack_count", "label": "TCP ACK packets", "unit": "packets", "group": "tcp_flags", "integer": False,
     "description": "Number of TCP ACK flag observations."},
    {"name": "fin_count", "label": "TCP FIN packets", "unit": "packets", "group": "tcp_flags", "integer": False,
     "description": "Number of TCP FIN flag observations."},
    {"name": "rst_count", "label": "TCP RST packets", "unit": "packets", "group": "tcp_flags", "integer": False,
     "description": "Number of TCP RST flag observations."},
    {"name": "connection_completed", "label": "Connection completed", "unit": "0/1", "group": "tcp_flags", "integer": True,
     "description": "1 when the flow shows FIN/RST teardown with ACKs (or a UDP/ICMP response), else 0."},
    {"name": "protocol", "label": "Protocol number", "unit": "IANA", "group": "categorical", "integer": True,
     "description": "Transport protocol number (6=TCP, 17=UDP, 1=ICMP, 0=other/unknown)."},
    {"name": "dest_port_category", "label": "Destination port category", "unit": "code 0-7", "group": "categorical", "integer": True,
     "description": "Encoded service class of the destination port (web, remote access, DNS, mail, file transfer, database, other)."},
    {"name": "inbound_outbound_ratio", "label": "Inbound / outbound byte ratio", "unit": "ratio", "group": "asymmetry", "integer": False,
     "description": "Backward bytes divided by (forward bytes + 1)."},
    {"name": "avg_fwd_packet_length", "label": "Average forward packet length", "unit": "bytes", "group": "packet_size", "integer": False,
     "description": "Forward bytes divided by forward packets."},
    {"name": "avg_bwd_packet_length", "label": "Average backward packet length", "unit": "bytes", "group": "packet_size", "integer": False,
     "description": "Backward bytes divided by backward packets."},
]

FEATURE_NAMES: list[str] = [f["name"] for f in FEATURES]
FEATURE_BY_NAME: dict[str, dict[str, Any]] = {f["name"]: f for f in FEATURES}
LABELS = ["Benign"]  # placeholder to keep label helpers together

PORT_CATEGORY_NAMES = {
    0: "other well-known",
    1: "web",
    2: "remote access",
    3: "dns",
    4: "mail",
    5: "file transfer",
    6: "database",
    7: "registered / ephemeral",
}

_WEB_PORTS = {80, 443, 8000, 8008, 8080, 8443, 8888}
_REMOTE_PORTS = {22, 23, 3389, 5900, 5985, 5986}
_DNS_PORTS = {53, 5353, 5355}
_MAIL_PORTS = {25, 110, 143, 465, 587, 993, 995}
_FILE_PORTS = {20, 21, 69, 137, 138, 139, 445, 548}
_DB_PORTS = {1433, 1521, 3306, 5432, 6379, 9200, 27017}

_PROTOCOL_ALIASES = {
    "tcp": 6, "6": 6, "udp": 17, "17": 17, "icmp": 1, "1": 1, "icmpv6": 58, "58": 58,
    "igmp": 2, "gre": 47, "esp": 50, "ah": 51, "sctp": 132, "ospf": 89,
}
_PROTOCOL_NAMES = {6: "TCP", 17: "UDP", 1: "ICMP", 58: "ICMPv6", 47: "GRE", 132: "SCTP", 2: "IGMP", 0: "OTHER"}


def dest_port_category(port: Any) -> int:
    try:
        p = int(port)
    except (TypeError, ValueError):
        return 0
    if p in _WEB_PORTS:
        return 1
    if p in _REMOTE_PORTS:
        return 2
    if p in _DNS_PORTS:
        return 3
    if p in _MAIL_PORTS:
        return 4
    if p in _FILE_PORTS:
        return 5
    if p in _DB_PORTS:
        return 6
    if 0 < p < 1024:
        return 0
    if p >= 1024:
        return 7
    return 0


def protocol_to_number(value: Any) -> int:
    if value is None:
        return 0
    if isinstance(value, (int, float)):
        try:
            if math.isnan(float(value)):
                return 0
        except (TypeError, ValueError):
            pass
        return int(value) if 0 <= int(value) <= 255 else 0
    text = str(value).strip().lower()
    if text in _PROTOCOL_ALIASES:
        return _PROTOCOL_ALIASES[text]
    try:
        num = int(float(text))
        return num if 0 <= num <= 255 else 0
    except (TypeError, ValueError):
        return 0


def protocol_name(number: Any) -> str:
    try:
        num = int(number)
    except (TypeError, ValueError):
        return "OTHER"
    return _PROTOCOL_NAMES.get(num, f"OTHER({num})")


def safe_float(value: Any, *, allow_none: bool = True) -> float | None:
    """Convert to a finite float. Returns None for NaN/inf/unparseable values."""
    if value is None:
        return None
    if isinstance(value, bool):
        return float(int(value))
    try:
        result = float(value)
    except (TypeError, ValueError):
        return None
    if math.isnan(result) or math.isinf(result):
        return None
    return result


def sanitize_features(raw: dict[str, Any] | None) -> dict[str, float | None]:
    """Return a dict with exactly FEATURE_NAMES keys, finite floats or None.

    Missing / invalid values stay ``None`` (rendered as ``NaN`` for the model
    pipeline so the training-fitted imputer handles them explicitly).
    """
    raw = raw or {}
    result: dict[str, float | None] = {}
    for name in FEATURE_NAMES:
        value = safe_float(raw.get(name))
        if value is not None:
            # Bound absurd values so JSON storage and scaling remain safe.
            value = max(min(value, 1e15), -1e15)
        result[name] = value
    # Normalise protocol to a valid IANA number when present.
    if result["protocol"] is not None:
        num = int(result["protocol"])
        result["protocol"] = float(num if 0 <= num <= 255 else 0)
    if result["dest_port_category"] is not None:
        code = int(result["dest_port_category"])
        result["dest_port_category"] = float(code if 0 <= code <= 7 else 0)
    return result


def feature_label(name: str) -> str:
    spec = FEATURE_BY_NAME.get(name)
    return spec["label"] if spec else name


def format_feature_value(name: str, value: float | None) -> str:
    if value is None:
        return "Unavailable"
    spec = FEATURE_BY_NAME.get(name, {})
    unit = spec.get("unit", "")
    if spec.get("integer"):
        return f"{int(round(value)):,}"
    if unit == "packets" or (unit == "bytes" and float(value).is_integer()):
        return f"{int(round(value)):,} {unit}"
    if abs(value) >= 1000:
        return f"{value:,.1f} {unit}".strip()
    if abs(value) >= 1:
        return f"{value:.2f} {unit}".strip()
    return f"{value:.4f} {unit}".strip()


def derive_flow_features(
    *,
    fwd_packet_count: float,
    bwd_packet_count: float,
    fwd_byte_count: float,
    bwd_byte_count: float,
    flow_duration_ms: float,
    min_packet_length: float,
    max_packet_length: float,
    packet_length_std: float,
    flow_iat_mean_ms: float,
    flow_iat_std_ms: float,
    syn_count: float,
    ack_count: float,
    fin_count: float,
    rst_count: float,
    protocol: int,
    dest_port: int,
) -> tuple[dict[str, float | None], int, int, int]:
    """Assemble the full feature schema from primary flow measurements.

    Shared by the synthetic generator and PCAP flow aggregator so both produce
    identical feature semantics. Returns ``(features, dst_port_category, packet_count, byte_count)``.
    """
    total_pkts = max(fwd_packet_count + bwd_packet_count, 0.0)
    total_bytes = max(fwd_byte_count + bwd_byte_count, 0.0)
    duration_ms = max(flow_duration_ms, 0.0)
    duration_s = duration_ms / 1000.0
    safe_dur = max(duration_s, 1e-6)
    min_len = max(min_packet_length, 0.0)
    max_len = max(max_packet_length, min_len)
    avg_len = total_bytes / total_pkts if total_pkts > 0 else max(min_len, 0.0)
    completed = 1.0 if (fin_count > 0 and ack_count > 0) else 0.0
    if protocol == 17 and bwd_packet_count > 0:
        completed = 1.0
    elif protocol not in (6, 17) and total_pkts > 0:
        completed = 1.0
    raw = {
        "flow_duration_ms": duration_ms,
        "fwd_packet_count": fwd_packet_count,
        "bwd_packet_count": bwd_packet_count,
        "fwd_byte_count": fwd_byte_count,
        "bwd_byte_count": bwd_byte_count,
        "min_packet_length": min_len,
        "max_packet_length": max_len,
        "avg_packet_length": avg_len,
        "packet_length_std": max(packet_length_std, 0.0),
        "packets_per_second": total_pkts / safe_dur,
        "bytes_per_second": total_bytes / safe_dur,
        "flow_iat_mean_ms": max(flow_iat_mean_ms, 0.0),
        "flow_iat_std_ms": max(flow_iat_std_ms, 0.0),
        "syn_count": syn_count,
        "ack_count": ack_count,
        "fin_count": fin_count,
        "rst_count": rst_count,
        "connection_completed": completed,
        "protocol": protocol,
        "dest_port_category": dest_port_category(dest_port),
        "inbound_outbound_ratio": bwd_byte_count / (fwd_byte_count + 1.0),
        "avg_fwd_packet_length": fwd_byte_count / fwd_packet_count if fwd_packet_count > 0 else 0.0,
        "avg_bwd_packet_length": bwd_byte_count / bwd_packet_count if bwd_packet_count > 0 else 0.0,
    }
    return sanitize_features(raw), dest_port_category(dest_port), int(round(total_pkts)), int(round(total_bytes))
