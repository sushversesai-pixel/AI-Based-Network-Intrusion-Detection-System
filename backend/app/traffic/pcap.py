"""Offline PCAP / PCAPNG parsing using Scapy (streaming, bounded, no payload retention)."""
from __future__ import annotations

import logging
import os
import tempfile
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator

from ..detection.types import FlowRecord
from .flow_aggregator import FlowAggregator

logger = logging.getLogger("nids.pcap")

ALLOWED_EXTENSIONS = {".pcap", ".pcapng", ".cap"}
PCAP_MAGIC = {
    b"\xd4\xc3\xb2\xa1",  # classic pcap, little endian, microsecond
    b"\xa1\xb2\xc3\xd4",  # classic pcap, big endian
    b"\x4d\x3c\xb2\xa1",  # classic pcap, little endian, nanosecond
    b"\xa1\xb2\x3c\x4d",  # classic pcap, big endian, nanosecond
    b"\x0a\x0d\x0d\x0a",  # pcapng section header block
}


class PcapError(ValueError):
    """User-facing PCAP validation / parsing error."""


def validate_pcap_header(filename: str, content: bytes) -> str:
    """Validate extension and magic bytes; returns the normalized extension."""
    ext = Path(filename or "").suffix.lower()
    if ext not in ALLOWED_EXTENSIONS:
        raise PcapError("Unsupported capture file type. Upload a .pcap, .pcapng or .cap file.")
    if len(content) < 24:
        raise PcapError("The capture file is too small to be a valid PCAP/PCAPNG file.")
    if content[:4] not in PCAP_MAGIC:
        raise PcapError("File content is not a valid PCAP or PCAPNG capture (magic bytes do not match).")
    return ext


def parse_pcap_bytes(
    content: bytes,
    *,
    filename: str,
    max_packets: int = 100000,
    max_flows: int = 5000,
    idle_timeout: float = 60.0,
    active_timeout: float = 600.0,
) -> dict[str, Any]:
    """Parse an uploaded capture in memory-bounded streaming fashion.

    The raw bytes are written to a temporary file that is always deleted after
    parsing; packet payloads are never persisted or returned.
    """
    ext = validate_pcap_header(filename, content)
    try:
        from scapy.utils import PcapReader
    except Exception as exc:  # pragma: no cover - dependency guard
        raise PcapError("Scapy is not available in this environment; PCAP parsing is disabled.") from exc

    started = time.perf_counter()
    aggregator = FlowAggregator(idle_timeout=idle_timeout, active_timeout=active_timeout, max_flows=max_flows)
    packets_read = 0
    truncated_packets = False
    temp_path: str | None = None
    try:
        fd, temp_path = tempfile.mkstemp(prefix="nids_pcap_", suffix=ext, dir=str(Path(tempfile.gettempdir())))
        with os.fdopen(fd, "wb") as fh:
            fh.write(content)
        with PcapReader(temp_path) as reader:
            for pkt in reader:
                if packets_read >= max_packets:
                    truncated_packets = True
                    break
                packets_read += 1
                aggregator.add_packet(pkt)
                if packets_read % 2000 == 0:
                    aggregator.expire(getattr(pkt, "time", None))
    except PcapError:
        raise
    except Exception as exc:  # noqa: BLE001 - corrupt uploads must never crash the API
        logger.warning("PCAP parsing failed: %s", exc)
        raise PcapError(f"The capture file could not be parsed: {str(exc)[:200]}") from exc
    finally:
        if temp_path:
            try:
                os.unlink(temp_path)
            except OSError:  # pragma: no cover
                pass

    aggregator.flush_all()
    flows: list[FlowRecord] = aggregator.drain_ready("pcap_analysis")
    flows.sort(key=lambda f: f.timestamp)
    return {
        "flows": flows,
        "packets_read": packets_read,
        "packets_ignored_non_ip": aggregator.packets_ignored,
        "flows_extracted": len(flows),
        "truncated_packets": truncated_packets,
        "truncated_flows": aggregator.truncated,
        "max_packets": max_packets,
        "max_flows": max_flows,
        "parse_seconds": round(time.perf_counter() - started, 3),
    }
