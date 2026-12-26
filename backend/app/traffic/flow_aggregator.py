"""Bidirectional flow aggregation from packets (Scapy packet objects).

Used by both offline PCAP analysis and optional live capture so feature
extraction is identical in both modes. Only packet headers and lengths are
inspected; payloads are never stored, logged or persisted.
"""
from __future__ import annotations

import math
import time
from collections import OrderedDict, deque
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any

from ..detection.feature_schema import derive_flow_features
from ..detection.types import FlowRecord, new_flow_id

try:  # Scapy is a hard dependency of the backend requirements, imported lazily for clarity.
    from scapy.layers.inet import ICMP, IP, TCP, UDP
    from scapy.layers.inet6 import ICMPv6Unknown, IPv6

    _SCAPY_READY = True
except Exception:  # pragma: no cover - allows backend to start even if scapy import fails
    ICMP = IP = TCP = UDP = IPv6 = ICMPv6Unknown = None  # type: ignore[assignment]
    _SCAPY_READY = False


def _welford(count: int, mean: float, m2: float, value: float) -> tuple[int, float, float]:
    count += 1
    delta = value - mean
    mean += delta / count
    delta2 = value - mean
    m2 += delta * delta2
    return count, mean, m2


@dataclass
class _FlowState:
    initiator: tuple[str, int]
    responder: tuple[str, int]
    protocol: int
    start_ts: float
    last_ts: float
    src_ip: str
    dst_ip: str
    src_port: int
    dst_port: int
    fwd_packets: int = 0
    bwd_packets: int = 0
    fwd_bytes: int = 0
    bwd_bytes: int = 0
    min_len: float = field(default_factory=lambda: float("inf"))
    max_len: float = 0.0
    pkt_count: int = 0
    pkt_mean: float = 0.0
    pkt_m2: float = 0.0
    iat_count: int = 0
    iat_mean: float = 0.0
    iat_m2: float = 0.0
    syn: int = 0
    ack: int = 0
    fin: int = 0
    rst: int = 0


class FlowAggregator:
    """Aggregates packets into bidirectional flows keyed by endpoints + protocol.

    * Flows expire after ``idle_timeout`` seconds without packets or after
      ``active_timeout`` seconds in total.
    * ``max_flows`` bounds memory: the least-recently-used flow is flushed first.
    * The initiator is the sender of the first observed packet of a flow.
    """

    def __init__(
        self,
        *,
        idle_timeout: float = 60.0,
        active_timeout: float = 600.0,
        max_flows: int = 5000,
        max_packets: int | None = None,
    ) -> None:
        self.idle_timeout = float(idle_timeout)
        self.active_timeout = float(active_timeout)
        self.max_flows = int(max_flows)
        self.max_packets = max_packets
        self.flows: OrderedDict[tuple, _FlowState] = OrderedDict()
        self.ready: deque[FlowRecord] = deque()
        self.packets_seen = 0
        self.packets_ignored = 0
        self.flows_evicted_by_limit = 0
        self.truncated = False

    # ------------------------------------------------------------------
    @staticmethod
    def _extract(pkt: Any) -> dict[str, Any] | None:
        """Extract header metadata from a Scapy packet. Returns None for non-IP frames."""
        getlayer = getattr(pkt, "getlayer", None)
        if getlayer is None or not _SCAPY_READY:
            return None
        haslayer = getattr(pkt, "haslayer")
        ip = getlayer(IP)
        ipv6 = None if ip is not None else getlayer(IPv6)
        if ip is None and ipv6 is None:
            return None

        proto = 0
        sport = 0
        dport = 0
        flags = 0
        if haslayer(TCP):
            tcp = getlayer(TCP)
            proto, sport, dport = 6, int(tcp.sport), int(tcp.dport)
            try:
                flags = int(tcp.flags)
            except (TypeError, ValueError):
                flags = 0
        elif haslayer(UDP):
            udp = getlayer(UDP)
            proto, sport, dport = 17, int(udp.sport), int(udp.dport)
        elif haslayer(ICMP):
            proto = 1
        elif ICMPv6Unknown is not None and haslayer(ICMPv6Unknown):
            proto = 58
        elif ip is not None:
            proto = int(getattr(ip, "proto", 0) or 0)
        else:
            proto = int(getattr(ipv6, "nh", 0) or 0)

        if ip is not None:
            src_ip, dst_ip = str(ip.src), str(ip.dst)
            total_len = int(getattr(ip, "len", 0) or 0)
            if total_len <= 0:
                try:
                    total_len = len(bytes(ip))
                except Exception:  # noqa: BLE001
                    total_len = 0
        else:
            src_ip, dst_ip = str(ipv6.src), str(ipv6.dst)
            plen = int(getattr(ipv6, "plen", 0) or 0)
            total_len = 40 + plen if plen > 0 else len(bytes(ipv6))

        if total_len <= 0:
            try:
                total_len = len(bytes(pkt))
            except Exception:  # noqa: BLE001
                total_len = 0
        try:
            ts = float(getattr(pkt, "time", time.time()))
        except (TypeError, ValueError):
            ts = time.time()
        return {
            "ts": ts,
            "src_ip": src_ip,
            "dst_ip": dst_ip,
            "src_port": sport,
            "dst_port": dport,
            "protocol": proto,
            "length": float(max(total_len, 0)),
            "flags": flags,
        }

    # ------------------------------------------------------------------
    def add_packet(self, pkt: Any) -> bool:
        meta = self._extract(pkt)
        if meta is None:
            self.packets_ignored += 1
            return False
        self.packets_seen += 1
        ts = meta["ts"]
        src = (meta["src_ip"], meta["src_port"])
        dst = (meta["dst_ip"], meta["dst_port"])
        proto = meta["protocol"]
        key = ((src, dst, proto) if src <= dst else (dst, src, proto))

        state = self.flows.get(key)
        if state is not None:
            if ts - state.last_ts > self.idle_timeout or ts - state.start_ts > self.active_timeout:
                self._finalize(key)
                state = None
            elif self.max_packets is not None and state.fwd_packets + state.bwd_packets >= self.max_packets:
                self._finalize(key)
                state = None
        if state is None:
            while len(self.flows) >= self.max_flows:
                oldest_key = next(iter(self.flows))
                self._finalize(oldest_key)
                self.flows_evicted_by_limit += 1
                self.truncated = True
            state = _FlowState(
                initiator=src,
                responder=dst,
                protocol=proto,
                start_ts=ts,
                last_ts=ts,
                src_ip=meta["src_ip"],
                dst_ip=meta["dst_ip"],
                src_port=meta["src_port"],
                dst_port=meta["dst_port"],
            )
            self.flows[key] = state

        length = meta["length"]
        if src == state.initiator:
            state.fwd_packets += 1
            state.fwd_bytes += int(round(length))
        else:
            state.bwd_packets += 1
            state.bwd_bytes += int(round(length))

        state.pkt_count, state.pkt_mean, state.pkt_m2 = _welford(state.pkt_count, state.pkt_mean, state.pkt_m2, length)
        state.min_len = min(state.min_len, length)
        state.max_len = max(state.max_len, length)

        gap = ts - state.last_ts
        if state.fwd_packets + state.bwd_packets > 1 and gap >= 0:
            state.iat_count, state.iat_mean, state.iat_m2 = _welford(state.iat_count, state.iat_mean, state.iat_m2, gap)
        if gap < 0:
            state.start_ts = min(state.start_ts, ts)
        state.last_ts = max(state.last_ts, ts)

        flags = meta["flags"]
        if flags:
            if flags & 0x02:
                state.syn += 1
            if flags & 0x10:
                state.ack += 1
            if flags & 0x01:
                state.fin += 1
            if flags & 0x04:
                state.rst += 1
        self.flows.move_to_end(key)
        return True

    # ------------------------------------------------------------------
    def _finalize(self, key: tuple) -> None:
        state = self.flows.pop(key, None)
        if state is None:
            return
        duration_ms = max((state.last_ts - state.start_ts) * 1000.0, 0.0)
        pkt_std = math.sqrt(state.pkt_m2 / state.pkt_count) if state.pkt_count > 1 else 0.0
        iat_mean_ms = state.iat_mean * 1000.0 if state.iat_count > 0 else 0.0
        iat_std_ms = math.sqrt(state.iat_m2 / state.iat_count) * 1000.0 if state.iat_count > 1 else 0.0
        min_len = 0.0 if not math.isfinite(state.min_len) else state.min_len
        features, _, packet_count, byte_count = derive_flow_features(
            fwd_packet_count=float(state.fwd_packets),
            bwd_packet_count=float(state.bwd_packets),
            fwd_byte_count=float(state.fwd_bytes),
            bwd_byte_count=float(state.bwd_bytes),
            flow_duration_ms=duration_ms,
            min_packet_length=min_len,
            max_packet_length=state.max_len,
            packet_length_std=pkt_std,
            flow_iat_mean_ms=iat_mean_ms,
            flow_iat_std_ms=iat_std_ms,
            syn_count=float(state.syn),
            ack_count=float(state.ack),
            fin_count=float(state.fin),
            rst_count=float(state.rst),
            protocol=state.protocol,
            dest_port=state.dst_port,
        )
        self.ready.append(
            FlowRecord(
                flow_id=new_flow_id(),
                timestamp=datetime.fromtimestamp(state.start_ts, tz=timezone.utc),
                src_ip=state.src_ip,
                dst_ip=state.dst_ip,
                src_port=state.src_port,
                dst_port=state.dst_port,
                protocol=state.protocol,
                features=features,
                packet_count=packet_count,
                byte_count=byte_count,
                duration_ms=round(duration_ms, 4),
                meta={"packet_derived": True, "first_packet_ts": state.start_ts, "last_packet_ts": state.last_ts},
            )
        )

    def expire(self, now_ts: float | None = None) -> int:
        """Finalize flows idle longer than the idle timeout (or past the active timeout)."""
        now = time.time() if now_ts is None else now_ts
        before = len(self.flows)
        for key, state in list(self.flows.items()):
            if now - state.last_ts > self.idle_timeout or now - state.start_ts > self.active_timeout:
                self._finalize(key)
        return before - len(self.flows)

    def flush_all(self) -> int:
        count = len(self.flows)
        for key in list(self.flows.keys()):
            self._finalize(key)
        return count

    def drain_ready(self, source: str) -> list[FlowRecord]:
        flows = list(self.ready)
        self.ready.clear()
        for flow in flows:
            flow.source = source
        return flows

    @property
    def active_flow_count(self) -> int:
        return len(self.flows)
