"""Optional passive live network capture (Scapy + Npcap on Windows).

Safety properties:
- Disabled by default (``capture_preferences.enabled`` must be switched on by
  an administrator in Settings).
- Requires an explicit ``authorized`` confirmation and an authenticated admin
  or analyst account; every start/stop is written to the audit log.
- Passive capture only: packets are never transmitted by this module.
- Only packet headers/lengths are aggregated into flows; packet payloads are
  never stored, logged or persisted.
- Bounded by a duration limit, a packet limit and a flow-table cap.
- If Npcap (Windows) / libpcap is unavailable, or permissions are missing, the
  UI receives a clear, actionable error and everything else keeps working.

Test seam: ``LiveCaptureManager.start(..., _sniffer_factory=..., _skip_preflight=...)``
is used only by the automated tests to inject real Scapy packet objects without
requiring a capture driver.
"""
from __future__ import annotations

import ctypes
import logging
import os
import platform
import sys
import threading
import time
from pathlib import Path
from typing import Any, Callable

from sqlalchemy.orm import Session

from ..core.error_log import record_error
from ..core.events import bus
from ..database.base import utcnow
from ..database.models import SystemSetting
from ..database.session import SessionLocal
from ..detection.engine import engine as detection_engine
from ..detection.rules import RuleState
from ..detection.types import FlowRecord, new_id
from ..services.audit import audit
from ..services.settings_service import get_all_settings, set_monitoring_mode, set_setting
from .flow_aggregator import FlowAggregator

logger = logging.getLogger("nids.capture")

ACTIVE_STATUSES = ("starting", "running", "stopping")
NPACK_GUIDANCE = (
    "Live capture needs the Npcap driver on Windows. Install Npcap from https://npcap.com/ "
    "(enable 'WinPcap API-compatible Mode'; 'Support raw 802.11 traffic' is not required), then restart "
    "the NIDS Sentinel backend. On Windows, capturing usually requires running the backend from an "
    "elevated (Administrator) terminal, or reinstalling Npcap with the 'Allow non-admin users to use "
    "Npcap' option. Packet capture is passive and read-only."
)


class CaptureError(RuntimeError):
    """Base error for capture failures with a machine-readable code."""

    code = "capture_error"


class CaptureUnavailableError(CaptureError):
    code = "capture_unavailable"


class CaptureAuthError(CaptureError):
    code = "authorization_required"


class CaptureBusyError(CaptureError):
    code = "capture_busy"


class CaptureValidationError(CaptureError):
    code = "invalid_request"


# ---------------------------------------------------------------------------
# Environment probing
# ---------------------------------------------------------------------------
def is_admin() -> bool:
    try:
        if os.name == "nt":
            return bool(ctypes.windll.shell32.IsUserAnAdmin())  # type: ignore[attr-defined]
        return hasattr(os, "geteuid") and os.geteuid() == 0
    except Exception:  # noqa: BLE001
        return False


def _npcap_dll_present() -> bool:
    candidates = [
        Path(os.environ.get("SystemRoot", r"C:\Windows")) / "System32" / "Npcap" / "wpcap.dll",
        Path(os.environ.get("SystemRoot", r"C:\Windows")) / "System32" / "wpcap.dll",
        Path(r"C:\Program Files\Npcap\wpcap.dll"),
    ]
    return any(p.is_file() for p in candidates)


def _scapy_status() -> dict[str, Any]:
    info: dict[str, Any] = {"scapy_available": False, "use_pcap": False, "use_bpf": False, "scapy_error": None}
    try:
        from scapy.all import conf  # type: ignore

        info["scapy_available"] = True
        info["use_pcap"] = bool(getattr(conf, "use_pcap", False))
        info["use_bpf"] = bool(getattr(conf, "use_bpf", False))
    except Exception as exc:  # noqa: BLE001
        info["scapy_error"] = str(exc)[:300]
    return info


def list_interfaces(refresh: bool = False) -> list[dict[str, Any]]:
    """Best-effort list of capture interfaces. Names are passed to Scapy ``iface``."""
    global _interface_cache
    with _iface_lock:
        if _interface_cache is not None and not refresh:
            return [dict(i) for i in _interface_cache]
    interfaces: list[dict[str, Any]] = []
    try:
        if os.name == "nt":
            try:
                from scapy.arch.windows import get_windows_if_list  # type: ignore

                for entry in get_windows_if_list():
                    name = str(entry.get("name") or entry.get("description") or "").strip()
                    if not name:
                        continue
                    ips = entry.get("ips") or []
                    ipv4 = [ip for ip in ips if ":" not in str(ip) and not str(ip).startswith("169.254.")]
                    interfaces.append(
                        {
                            "name": name,
                            "description": str(entry.get("description") or name),
                            "ips": [str(ip) for ip in ipv4][:4],
                            "mac": str(entry.get("mac") or ""),
                            "loopback": "loopback" in name.lower() or "loopback" in str(entry.get("description", "")).lower(),
                        }
                    )
            except Exception:  # noqa: BLE001 - fall through to generic listing
                interfaces = []
        if not interfaces:
            try:
                from scapy.all import get_if_list  # type: ignore

                for name in get_if_list():
                    text = str(name)
                    interfaces.append(
                        {
                            "name": text,
                            "description": text,
                            "ips": [],
                            "mac": "",
                            "loopback": "loopback" in text.lower(),
                        }
                    )
            except Exception:  # noqa: BLE001
                interfaces = []
    except Exception:  # noqa: BLE001 - interface enumeration must never crash the API
        interfaces = []
    with _iface_lock:
        _interface_cache = interfaces
    return [dict(i) for i in interfaces]


_interface_cache: list[dict[str, Any]] | None = None
_iface_lock = threading.Lock()


def capture_preflight(db: Session | None = None, *, refresh_interfaces: bool = False) -> dict[str, Any]:
    """Report whether live capture is possible on this machine and why not."""
    scapy_info = _scapy_status()
    admin = is_admin()
    npcap_installed: bool | None = None
    reason: str | None = None
    if os.name == "nt":
        npcap_installed = _npcap_dll_present() or scapy_info["use_pcap"]
        if not scapy_info["scapy_available"]:
            reason = f"Scapy could not be imported: {scapy_info['scapy_error']}"
        elif not npcap_installed or not scapy_info["use_pcap"]:
            reason = "Npcap is not installed (or Scapy did not detect it). " + NPACK_GUIDANCE
        else:
            reason = None
    else:
        if not scapy_info["scapy_available"]:
            reason = f"Scapy could not be imported: {scapy_info['scapy_error']}"
        elif not (scapy_info["use_pcap"] or scapy_info["use_bpf"] or hasattr(os, "geteuid")):
            reason = "No packet capture backend (libpcap) was detected. Install libpcap or grant CAP_NET_RAW."
    enabled = False
    if db is not None:
        try:
            enabled = bool((get_all_settings(db).get("capture_preferences") or {}).get("enabled", False))
        except Exception:  # noqa: BLE001
            enabled = False
    available = reason is None
    return {
        "available": available,
        "platform": platform.system(),
        "python": sys.version.split()[0],
        "npcap_installed": npcap_installed,
        "use_pcap": scapy_info["use_pcap"],
        "use_bpf": scapy_info["use_bpf"],
        "scapy_available": scapy_info["scapy_available"],
        "is_admin": admin,
        "enabled_in_settings": enabled,
        "admin_recommended": os.name == "nt",
        "reason": reason,
        "guidance": NPACK_GUIDANCE if os.name == "nt" else None,
        "interfaces": list_interfaces(refresh=refresh_interfaces),
        "checked_at": utcnow().isoformat(),
        "checked_epoch": time.time(),
    }


def _friendly_capture_error(exc: BaseException) -> str:
    text = str(exc) or exc.__class__.__name__
    low = text.lower()
    if isinstance(exc, PermissionError) or "winerror 5" in low or "access is denied" in low or "permission" in low:
        return "Capture permission denied. " + NPACK_GUIDANCE
    if "winpcap" in low or "npcap" in low or "layer 2" in low or "pcap" in low:
        return "Packet capture driver unavailable. " + NPACK_GUIDANCE
    if "no such device" in low or "not found" in low or "does not exist" in low or "interface" in low:
        return f"The selected interface could not be opened ({text[:200]}). Refresh the interface list and choose an active adapter."
    return f"Live capture failed: {text[:300]}"


# ---------------------------------------------------------------------------
# Packet -> flow -> detection pipeline (shared with tests)
# ---------------------------------------------------------------------------
class CapturePipeline:
    """Incrementally aggregates captured packets and runs the hybrid detector."""

    def __init__(self, *, idle_timeout: float = 15.0, active_timeout: float = 300.0, max_flows: int = 5000) -> None:
        self._lock = threading.Lock()
        self.aggregator = FlowAggregator(idle_timeout=idle_timeout, active_timeout=active_timeout, max_flows=max_flows)
        self.rule_state = RuleState()
        self.decision_latencies: list[float] = []
        self.finalize_waits: list[float] = []
        self.inference_batch_ms: list[float] = []
        self.last_flow_at: float | None = None

    def ingest(self, pkt: Any) -> bool:
        with self._lock:
            return self.aggregator.add_packet(pkt)

    @property
    def packets_seen(self) -> int:
        with self._lock:
            return self.aggregator.packets_seen

    def _take_ready(self, now_ts: float) -> list[tuple[FlowRecord, float]]:
        with self._lock:
            expired = self.aggregator.expire(now_ts)
            flows = self.aggregator.drain_ready("live_capture")
        finalized_at = time.time()
        out: list[tuple[FlowRecord, float]] = []
        for flow in flows:
            last_ts = float((flow.meta or {}).get("last_packet_ts", finalized_at))
            out.append((flow, max(finalized_at - last_ts, 0.0)))
        return out

    def _process(self, db: Session, ready: list[tuple[FlowRecord, float]]) -> dict[str, int]:
        if not ready:
            return {"flows": 0, "benign": 0, "suspicious": 0, "malicious": 0, "alerts_new": 0, "alerts_updated": 0}
        flows = [f for f, _ in ready]
        t0 = time.perf_counter()
        batch = detection_engine.process(
            db,
            flows,
            source="live_capture",
            window_context=True,
            rule_state=self.rule_state,
            persist=True,
            alert_scope="live",
        )
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        self.inference_batch_ms.append(elapsed_ms)
        decided_at = time.time()
        counts = {"benign": 0, "suspicious": 0, "malicious": 0}
        for (flow, wait_s), result in zip(ready, batch.results):
            self.finalize_waits.append(wait_s)
            last_ts = float((flow.meta or {}).get("last_packet_ts", decided_at))
            self.decision_latencies.append(max(decided_at - last_ts, 0.0))
            counts[result.verdict] = counts.get(result.verdict, 0) + 1
        self.last_flow_at = decided_at
        # Bound memory on very long sessions while keeping recent latency statistics.
        if len(self.decision_latencies) > 20000:
            self.decision_latencies = self.decision_latencies[-10000:]
        if len(self.finalize_waits) > 20000:
            self.finalize_waits = self.finalize_waits[-10000:]
        if len(self.inference_batch_ms) > 2000:
            self.inference_batch_ms = self.inference_batch_ms[-1000:]
        return {
            "flows": len(flows),
            **counts,
            "alerts_new": len(set(batch.new_alert_ids)),
            "alerts_updated": len(set(batch.updated_alert_ids)),
        }

    def pump(self, db: Session, now_ts: float | None = None) -> dict[str, int]:
        """Expire idle flows and run detection on any newly finalized flows."""
        ready = self._take_ready(time.time() if now_ts is None else now_ts)
        return self._process(db, ready)

    def flush(self, db: Session) -> dict[str, int]:
        """Finalize every open flow (end of capture) and run detection on them."""
        with self._lock:
            self.aggregator.flush_all()
            flows = self.aggregator.drain_ready("live_capture")
        finalized_at = time.time()
        ready = [(f, max(finalized_at - float((f.meta or {}).get("last_packet_ts", finalized_at)), 0.0)) for f in flows]
        return self._process(db, ready)


def _latency_summary(samples: list[float]) -> dict[str, Any]:
    if not samples:
        return {"samples": 0, "last_ms": None, "avg_ms": None, "max_ms": None, "p50_ms": None, "p95_ms": None}
    ordered = sorted(samples)
    n = len(ordered)

    def pct(p: float) -> float:
        idx = min(n - 1, max(0, int(round(p * (n - 1)))))
        return ordered[idx] * 1000.0

    return {
        "samples": n,
        "last_ms": round(samples[-1] * 1000.0, 2),
        "avg_ms": round(sum(samples) / n * 1000.0, 2),
        "max_ms": round(ordered[-1] * 1000.0, 2),
        "p50_ms": round(pct(0.50), 2),
        "p95_ms": round(pct(0.95), 2),
    }


# ---------------------------------------------------------------------------
# Manager
# ---------------------------------------------------------------------------
class LiveCaptureManager:
    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._stop_event: threading.Event | None = None
        self._thread: threading.Thread | None = None
        self._session: dict[str, Any] = self._idle_snapshot()

    @staticmethod
    def _idle_snapshot() -> dict[str, Any]:
        return {
            "id": None,
            "status": "idle",
            "interface": None,
            "started_at": None,
            "started_epoch": None,
            "stopped_at": None,
            "ended_epoch": None,
            "duration_seconds": None,
            "max_packets": None,
            "idle_timeout_seconds": None,
            "packets_seen": 0,
            "packets_ignored": 0,
            "flows_finalized": 0,
            "flows_processed": 0,
            "benign": 0,
            "suspicious": 0,
            "malicious": 0,
            "alerts_new": 0,
            "alerts_updated": 0,
            "error": None,
            "error_code": None,
            "stop_reason": None,
            "limits_hit": [],
            "truncated_flows": False,
            "latency": {
                "decision_after_finalization": _latency_summary([]),
                "inference_batch_ms": {"batches": 0, "avg_ms": None, "max_ms": None},
                "note": "Decision latency = time from the last packet of a finalized flow being observed to its detection result being committed. Flows are finalized when idle_timeout elapses after their last packet, on the active_timeout, or when capture stops.",
            },
            "last_event_at": None,
            "persisted_summary": False,
        }

    # ------------------------------------------------------------------
    def status(self) -> dict[str, Any]:
        with self._lock:
            snap = dict(self._session)
            snap["latency"] = dict(self._session.get("latency") or {})
            return snap

    @property
    def is_running(self) -> bool:
        with self._lock:
            return self._session.get("status") in ACTIVE_STATUSES

    def last_persisted_summary(self, db: Session) -> dict[str, Any] | None:
        row = db.get(SystemSetting, "last_capture_summary")
        return row.value if row is not None and isinstance(row.value, dict) else None

    # ------------------------------------------------------------------
    def start(
        self,
        db: Session,
        *,
        interface: str,
        duration_seconds: int,
        max_packets: int,
        authorization_confirmed: bool,
        username: str | None,
        idle_timeout_seconds: int | None = None,
        _sniffer_factory: Callable[..., Any] | None = None,
        _skip_preflight: bool = False,
    ) -> dict[str, Any]:
        if authorization_confirmed is not True:
            raise CaptureAuthError(
                "You must confirm that you are authorized to monitor traffic on the selected interface before starting capture."
            )
        settings = get_all_settings(db)
        prefs = dict(settings.get("capture_preferences") or {})
        if not _skip_preflight:
            if not bool(prefs.get("enabled", False)):
                raise CaptureUnavailableError(
                    "Live capture is disabled by default. An administrator must enable it in Settings > Live Capture "
                    "after installing/verifying Npcap. Offline PCAP analysis and simulation work without it."
                )
            preflight = capture_preflight(db)
            if not preflight["available"]:
                raise CaptureUnavailableError(preflight["reason"] or "Live capture is unavailable on this machine.")
        max_duration = int(get_settings_max_capture_seconds(settings))
        if isinstance(duration_seconds, bool) or not isinstance(duration_seconds, int):
            raise CaptureValidationError("duration_seconds must be an integer.")
        if not 1 <= duration_seconds <= max_duration:
            raise CaptureValidationError(f"duration_seconds must be between 1 and {max_duration} seconds.")
        if isinstance(max_packets, bool) or not isinstance(max_packets, int):
            raise CaptureValidationError("max_packets must be an integer.")
        if not 10 <= max_packets <= 500000:
            raise CaptureValidationError("max_packets must be between 10 and 500000.")
        interface = (interface or "").strip()
        if not interface or len(interface) > 200:
            raise CaptureValidationError("Select a valid network interface.")
        if not _skip_preflight and _sniffer_factory is None:
            known = {i["name"] for i in list_interfaces()}
            if known and interface not in known:
                raise CaptureValidationError("Unknown interface. Refresh the interface list and select one of the listed adapters.")

        # Cross-module coordination: one active data source at a time.
        from ..services.simulation_service import is_busy as simulation_busy

        if simulation_busy():
            raise CaptureBusyError("A synthetic simulation or monitoring run is active. Stop it before starting live capture.")
        if idle_timeout_seconds is None:
            idle_timeout_seconds = int(prefs.get("idle_timeout_seconds", 15))
        idle_timeout_seconds = int(max(2, min(300, idle_timeout_seconds)))

        capture_id = new_id("CAP")
        stop_event = threading.Event()
        with self._lock:
            if self._session.get("status") in ACTIVE_STATUSES:
                raise CaptureBusyError("A live capture session is already running. Stop it before starting another.")
            now_dt = utcnow()
            self._stop_event = stop_event
            self._session = {
                **self._idle_snapshot(),
                "id": capture_id,
                "status": "starting",
                "interface": interface,
                "started_at": now_dt.isoformat(),
                "started_epoch": now_dt.timestamp(),
                "duration_seconds": duration_seconds,
                "max_packets": max_packets,
                "idle_timeout_seconds": idle_timeout_seconds,
                "latency": self._idle_snapshot()["latency"],
                "last_event_at": now_dt.isoformat(),
            }
            snap = dict(self._session)

        try:
            audit(
                db,
                "capture.started",
                user=username,
                entity_type="capture",
                entity_id=capture_id,
                detail={
                    "interface": interface,
                    "authorization_confirmed": True,
                    "duration_seconds": duration_seconds,
                    "max_packets": max_packets,
                    "idle_timeout_seconds": idle_timeout_seconds,
                    "passive": True,
                    "test_harness": bool(_skip_preflight),
                },
            )
            set_monitoring_mode(db, "live", f"Live capture - {interface}", is_synthetic=False, source="live_capture")
            db.commit()
        except Exception:
            db.rollback()
            with self._lock:
                self._session = self._idle_snapshot()
                self._stop_event = None
            raise

        thread = threading.Thread(
            target=self._run,
            kwargs={
                "capture_id": capture_id,
                "interface": interface,
                "duration_seconds": duration_seconds,
                "max_packets": max_packets,
                "idle_timeout_seconds": idle_timeout_seconds,
                "stop_event": stop_event,
                "username": username,
                "sniffer_factory": _sniffer_factory,
            },
            daemon=True,
            name=f"capture-{capture_id}",
        )
        with self._lock:
            self._thread = thread
        thread.start()
        self._publish(snap, "capture_started")
        # Give the sniffer thread a brief moment to fail fast so start() can report
        # a blocked driver instead of pretending the session is healthy.
        time.sleep(0.15)
        current = self.status()
        if current.get("status") == "failed":
            raise CaptureUnavailableError(current.get("error") or "Live capture could not be started on this interface.")
        return current

    # ------------------------------------------------------------------
    def _update(self, **changes: Any) -> None:
        with self._lock:
            self._session.update(changes)
            self._session["last_event_at"] = utcnow().isoformat()

    def _publish(self, snap: dict[str, Any], event: str, **extra: Any) -> None:
        bus.publish(
            "capture",
            {
                "event": event,
                "capture": {
                    "id": snap.get("id"),
                    "status": snap.get("status"),
                    "interface": snap.get("interface"),
                    "packets_seen": snap.get("packets_seen"),
                    "flows_processed": snap.get("flows_processed"),
                    "benign": snap.get("benign"),
                    "suspicious": snap.get("suspicious"),
                    "malicious": snap.get("malicious"),
                    "alerts_new": snap.get("alerts_new"),
                    "error": snap.get("error"),
                    "error_code": snap.get("error_code"),
                    "stop_reason": snap.get("stop_reason"),
                },
                **extra,
            },
        )

    def _run(
        self,
        *,
        capture_id: str,
        interface: str,
        duration_seconds: int,
        max_packets: int,
        idle_timeout_seconds: int,
        stop_event: threading.Event,
        username: str | None,
        sniffer_factory: Callable[..., Any] | None,
    ) -> None:
        db = SessionLocal()
        pipeline = CapturePipeline(idle_timeout=float(idle_timeout_seconds), active_timeout=float(max(duration_seconds, idle_timeout_seconds)), max_flows=5000)
        sniffer: Any = None
        stop_reason: str | None = None
        error: BaseException | None = None
        counts = {"flows": 0, "benign": 0, "suspicious": 0, "malicious": 0, "alerts_new": 0, "alerts_updated": 0}
        start_mono = time.monotonic()
        started_at: float | None = None

        def on_packet(pkt: Any) -> None:
            nonlocal stop_reason
            try:
                pipeline.ingest(pkt)
                seen = pipeline.packets_seen
                with self._lock:
                    self._session["packets_seen"] = seen
                    self._session["packets_ignored"] = pipeline.aggregator.packets_ignored
                if seen >= max_packets and not stop_event.is_set():
                    stop_reason = "packet_limit"
                    stop_event.set()
            except Exception as exc:  # noqa: BLE001 - callback must never kill the capture thread silently
                record_error("capture", f"Packet callback error: {exc}")

        try:
            if not stop_event.is_set():
                if sniffer_factory is not None:
                    sniffer = sniffer_factory(iface=interface, prn=on_packet, store=False)
                else:
                    from scapy.all import AsyncSniffer  # type: ignore

                    sniffer = AsyncSniffer(iface=interface, prn=on_packet, store=False)
                sniffer.start()
            started_at = time.time()
            self._update(status="running", started_epoch=started_at)

            last_pump = time.monotonic()
            last_publish = 0.0
            deadline = start_mono + float(duration_seconds)

            def publish_progress(force: bool = False) -> None:
                nonlocal last_publish
                now_m = time.monotonic()
                if not force and now_m - last_publish < 0.75:
                    return
                last_publish = now_m
                snap = self.status()
                snap["elapsed_seconds"] = round(now_m - start_mono, 2)
                self._publish(snap, "capture_progress")

            while True:
                if stop_event.is_set():
                    break
                if time.monotonic() >= deadline:
                    stop_reason = "duration_limit"
                    break
                if pipeline.packets_seen >= max_packets:
                    stop_reason = "packet_limit"
                    break
                exc = getattr(sniffer, "exception", None)
                if exc is not None:
                    raise exc
                thread_obj = getattr(sniffer, "thread", None)
                if sniffer is not None and thread_obj is not None and not thread_obj.is_alive() and getattr(sniffer, "exception", None) is None:
                    # Sniffer ended unexpectedly without an exception (e.g. device removed).
                    if not stop_event.is_set():
                        stop_reason = "sniffer_stopped"
                    break
                # Wait briefly, then expire idle flows and process whatever was finalized.
                if stop_event.wait(0.2):
                    if stop_reason is None:
                        stop_reason = "user_stopped"
                    break
                if time.monotonic() - last_pump >= 0.5:
                    last_pump = time.monotonic()
                    result = pipeline.pump(db, time.time())
                    if result["flows"]:
                        for k in counts:
                            counts[k] += result[k]
                        with self._lock:
                            self._session.update(
                                {
                                    "benign": counts["benign"],
                                    "suspicious": counts["suspicious"],
                                    "malicious": counts["malicious"],
                                    "alerts_new": counts["alerts_new"],
                                    "alerts_updated": counts["alerts_updated"],
                                    "flows_processed": counts["flows"],
                                }
                            )
                    publish_progress()

            if stop_reason is None:
                stop_reason = "user_stopped" if stop_event.is_set() else "duration_limit"
            self._update(status="stopping", stop_reason=stop_reason, elapsed_seconds=round(time.monotonic() - start_mono, 2))
            try:
                if sniffer is not None:
                    sniffer.stop()
                    exc = getattr(sniffer, "exception", None)
                    if exc is not None:
                        raise exc
            except BaseException as exc:  # noqa: BLE001 - report errors from the sniffer thread
                error = exc

            # Process flows already finalized and then flush every remaining open flow.
            result = pipeline.pump(db, time.time())
            if result["flows"]:
                for k in counts:
                    counts[k] += result[k]
            flushed = pipeline.flush(db)
            if flushed["flows"]:
                for k in counts:
                    counts[k] += flushed[k]

            ended = time.time()
            latency = {
                "decision_after_finalization": _latency_summary(pipeline.decision_latencies),
                "flow_finalize_wait": _latency_summary(pipeline.finalize_waits),
                "inference_batch_ms": {
                    "batches": len(pipeline.inference_batch_ms),
                    "avg_ms": round(sum(pipeline.inference_batch_ms) / len(pipeline.inference_batch_ms), 2) if pipeline.inference_batch_ms else None,
                    "max_ms": round(max(pipeline.inference_batch_ms), 2) if pipeline.inference_batch_ms else None,
                },
                "note": (
                    "decision_after_finalization = time from the last packet of a finalized flow to its detection result being "
                    "committed. flow_finalize_wait is the delay between a flow's last packet and finalization (idle_timeout, "
                    "active_timeout or capture stop) and is not inference time."
                ),
            }
            final_status = "completed"
            final_error = None
            error_code = None
            if error is not None:
                final_status = "failed" if pipeline.packets_seen == 0 else "completed"
                final_error = _friendly_capture_error(error)
                error_code = "capture_permission" if isinstance(error, PermissionError) or "permission" in str(error).lower() or "winerror 5" in str(error).lower() else "capture_runtime_error"
            else:
                final_error = None
            limits_hit = [r for r in ("duration_limit", "packet_limit") if r == stop_reason]
            summary = {
                "id": capture_id,
                "status": final_status,
                "interface": interface,
                "stop_reason": stop_reason,
                "packets_seen": pipeline.packets_seen,
                "packets_ignored": pipeline.aggregator.packets_ignored,
                "flows_processed": counts["flows"],
                "benign": counts["benign"],
                "suspicious": counts["suspicious"],
                "malicious": counts["malicious"],
                "alerts_new": counts["alerts_new"],
                "alerts_updated": counts["alerts_updated"],
                "duration_seconds": round(ended - started_at, 3) if started_at is not None else None,
                "error": final_error,
                "error_code": error_code,
                "latency": latency,
                "raw_packets_stored": False,
            }
            self._update(
                status=final_status,
                stopped_at=utcnow().isoformat(),
                ended_epoch=ended,
                packets_seen=pipeline.packets_seen,
                packets_ignored=pipeline.aggregator.packets_ignored,
                flows_processed=counts["flows"],
                benign=counts["benign"],
                suspicious=counts["suspicious"],
                malicious=counts["malicious"],
                alerts_new=counts["alerts_new"],
                alerts_updated=counts["alerts_updated"],
                error=final_error,
                error_code=error_code,
                stop_reason=stop_reason,
                limits_hit=limits_hit,
                truncated_flows=pipeline.aggregator.truncated,
                latency=latency,
                elapsed_seconds=round(ended - start_mono, 2),
            )
            try:
                set_setting(db, "last_capture_summary", summary, "system")
                audit(
                    db,
                    "capture.completed" if final_status == "completed" else "capture.failed",
                    user=username,
                    entity_type="capture",
                    entity_id=capture_id,
                    level="info" if final_status == "completed" else "warning",
                    detail={k: summary[k] for k in ("status", "interface", "stop_reason", "packets_seen", "flows_processed", "benign", "suspicious", "malicious", "alerts_new", "error")},
                )
                db.commit()
                self._update(persisted_summary=True)
            except Exception:  # noqa: BLE001
                db.rollback()
            if error is not None:
                record_error("capture", f"Capture {capture_id}: {final_error}")
            self._publish(self.status(), "capture_finished")
        except BaseException as exc:  # noqa: BLE001 - driver failures must be surfaced clearly
            message = _friendly_capture_error(exc)
            logger.warning("Live capture %s failed: %s (%s)", capture_id, exc, message)
            try:
                if sniffer is not None:
                    sniffer.stop()
            except Exception:  # noqa: BLE001
                pass
            error_code = "capture_permission" if isinstance(exc, PermissionError) or "permission" in str(exc).lower() or "winerror 5" in str(exc).lower() or "winpcap" in str(exc).lower() or "layer 2" in str(exc).lower() else "capture_runtime_error"
            self._update(
                status="failed",
                stopped_at=utcnow().isoformat(),
                ended_epoch=time.time(),
                error=message,
                error_code=error_code,
                stop_reason="error",
                packets_seen=pipeline.packets_seen,
            )
            record_error("capture", f"Capture {capture_id} failed: {message}")
            summary = {
                "id": capture_id,
                "status": "failed",
                "interface": interface,
                "stop_reason": "error",
                "packets_seen": pipeline.packets_seen,
                "flows_processed": 0,
                "error": message,
                "error_code": error_code,
            }
            try:
                db.rollback()
                set_setting(db, "last_capture_summary", summary, "system")
                audit(db, "capture.failed", user=username, entity_type="capture", entity_id=capture_id, level="warning", detail=summary)
                db.commit()
            except Exception:  # noqa: BLE001
                db.rollback()
            self._publish(self.status(), "capture_finished")
        finally:
            try:
                set_monitoring_mode(db, "idle", "Idle - no data source active", is_synthetic=False, source=None)
                db.commit()
            except Exception:  # noqa: BLE001
                db.rollback()
            db.close()
            with self._lock:
                if self._stop_event is stop_event:
                    self._stop_event = None

    # ------------------------------------------------------------------
    def stop(self, *, reason: str = "user_stopped", wait: bool = False, timeout: float = 10.0) -> dict[str, Any]:
        with self._lock:
            if self._session.get("status") not in ACTIVE_STATUSES:
                raise CaptureError("No live capture session is currently running.")
            if self._session.get("status") == "running":
                self._session["status"] = "stopping"
                self._session["stop_reason"] = reason
            if self._stop_event is not None:
                self._stop_event.set()
            thread = self._thread
        if wait and thread is not None and thread is not threading.current_thread():
            thread.join(timeout=timeout)
        return self.status()


def get_settings_max_capture_seconds(settings: dict[str, Any]) -> int:
    from ..config import get_settings

    configured = get_settings().max_capture_seconds
    prefs = settings.get("capture_preferences") or {}
    try:
        pref_max = int(prefs.get("max_duration_seconds", configured))
    except (TypeError, ValueError):
        pref_max = configured
    return max(1, min(configured, pref_max))


capture_manager = LiveCaptureManager()
