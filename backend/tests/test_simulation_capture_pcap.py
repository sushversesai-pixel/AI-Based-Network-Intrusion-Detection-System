"""Simulation, offline PCAP analysis and live-capture pipeline tests.

Live capture on the test machine may lack Npcap; the end-to-end capture tests
therefore inject *real Scapy packet objects* through the documented test seam
(``LiveCaptureManager.start(..., _sniffer_factory=..., _skip_preflight=True)``)
so that packet parsing, flow aggregation, feature extraction, model inference,
rule evaluation, alert creation, persistence, latency measurement and the API
all run for real. The only thing replaced is the OS packet source.
"""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import pytest
from scapy.all import ARP, Ether, IP, TCP, UDP, Raw, wrpcap

from app.config import get_settings
from app.core.events import bus
from app.database.models import Alert, NetworkFlow, Prediction
from app.database.session import SessionLocal
from app.traffic.capture import (
    CaptureAuthError,
    CaptureBusyError,
    CapturePipeline,
    CaptureUnavailableError,
    CaptureValidationError,
    capture_manager,
    capture_preflight,
)
from app.traffic.pcap import parse_pcap_bytes
from tests.conftest import API, TMP_ROOT
from tests.helpers import wait_for

CAPTURED: list[tuple[str, dict[str, Any]]] = []


@pytest.fixture(autouse=True, scope="module")
def _collect_events():
    """Record published SSE bus events for the capture/simulation tests in this module."""
    CAPTURED.clear()
    original = bus.publish

    def spy(event_type: str, data: dict[str, Any]) -> None:
        if event_type in ("capture", "simulation", "flows", "alerts"):
            CAPTURED.append((event_type, data))
        original(event_type, data)

    bus.publish = spy  # type: ignore[method-assign]
    try:
        yield
    finally:
        bus.publish = original  # type: ignore[method-assign]


# ---------------------------------------------------------------------------
# Packet helpers
# ---------------------------------------------------------------------------
def tcp_packet(
    src: str,
    dst: str,
    sport: int,
    dport: int,
    flags: str,
    *,
    ts: float | None = None,
    payload: bytes = b"",
    seq: int = 1,
    ack: int = 0,
) -> Any:
    pkt = Ether() / IP(src=src, dst=dst) / TCP(sport=sport, dport=dport, flags=flags, seq=seq, ack=ack)
    if payload:
        pkt = pkt / Raw(load=payload)
    if ts is not None:
        pkt.time = ts
    return pkt


def udp_packet(src: str, dst: str, sport: int, dport: int, *, ts: float, payload: bytes) -> Any:
    pkt = Ether() / IP(src=src, dst=dst) / UDP(sport=sport, dport=dport) / Raw(load=payload)
    pkt.time = ts
    return pkt


def write_pcap(pkts: list[Any], name: str) -> bytes:
    path = TMP_ROOT / name
    wrpcap(str(path), pkts)
    return Path(path).read_bytes()


# ---------------------------------------------------------------------------
# Simulation Lab
# ---------------------------------------------------------------------------
def test_simulation_scenarios_and_validation(client, admin):
    headers = admin["headers"]
    resp = client.get(f"{API}/simulation/scenarios", headers=headers)
    assert resp.status_code == 200, resp.text
    data = resp.json()
    keys = [s["key"] for s in data["scenarios"]]
    assert len(keys) >= 10 and len(set(keys)) == len(keys)
    assert {"normal_browsing", "port_scan_like", "guided_demo", "mixed"} <= set(keys)
    assert data["defaults"]["records"] >= 1
    assert "synthetic" in data["disclaimer"].lower()
    assert "No packets are sent" in data["disclaimer"]

    # Unknown scenario -> domain 400.
    bad = client.post(f"{API}/simulation/run", headers=headers, json={"scenario": "not-a-scenario", "records": 10})
    assert bad.status_code == 400 and "Unknown scenario" in bad.json()["detail"]
    # Schema validation -> 422.
    assert client.post(f"{API}/simulation/run", headers=headers, json={"scenario": "mixed", "records": 0}).status_code == 422
    assert client.post(f"{API}/simulation/run", headers=headers, json={"scenario": "mixed", "records": 10, "rate_per_second": 999}).status_code == 422
    # Guided demo is bounded-only.
    continuous = client.post(f"{API}/simulation/monitor/start", headers=headers, json={"scenario": "guided_demo"})
    assert continuous.status_code == 400 and "guided demo" in continuous.json()["detail"].lower()
    # Nothing active -> stop is a conflict; state is idle; missing run -> 404.
    assert client.get(f"{API}/simulation/state", headers=headers).json()["state"]["active"] is False
    assert client.post(f"{API}/simulation/stop", headers=headers).status_code == 409
    assert client.get(f"{API}/simulation/runs/SIM-does-not-exist", headers=headers).status_code == 404


def test_bounded_simulation_runs_through_real_pipeline(client, admin, analyst, trained_model):
    headers = admin["headers"]
    CAPTURED.clear()
    resp = client.post(
        f"{API}/simulation/run",
        headers=headers,
        json={"scenario": "guided_demo", "records": 50, "duration_seconds": 5, "rate_per_second": 20, "seed": 7, "benign_ratio": 0.6},
    )
    assert resp.status_code == 202, resp.text
    body = resp.json()
    run_id = body["run"]["id"]
    assert run_id.startswith("SIM-")
    assert body["run"]["status"] in ("queued", "running")
    assert body["run"]["is_synthetic"] is True
    assert body["state"]["active"] is True and body["state"]["kind"] == "bounded"

    # Only one data source at a time: another bounded run, continuous monitoring and
    # live capture must all be refused while this run is active.
    conflict = client.post(f"{API}/simulation/run", headers=headers, json={"scenario": "mixed", "records": 10, "duration_seconds": 2, "rate_per_second": 5})
    assert conflict.status_code == 409 and "already running" in conflict.json()["detail"].lower()
    conflict2 = client.post(f"{API}/simulation/monitor/start", headers=headers, json={"scenario": "mixed", "rate_per_second": 1})
    assert conflict2.status_code == 409
    db = SessionLocal()
    try:
        with pytest.raises(CaptureBusyError):
            capture_manager.start(
                db,
                interface="pytest-iface",
                duration_seconds=5,
                max_packets=100,
                authorization_confirmed=True,
                username="analyst1",
                _skip_preflight=True,
                _sniffer_factory=lambda **kw: None,
            )
    finally:
        db.close()

    wait_for(
        lambda: (lambda d: d if d["state"]["active"] is False else None)(client.get(f"{API}/simulation/state", headers=headers).json()),
        timeout=90.0,
        interval=0.2,
        message="bounded simulation to finish",
    )
    final_state = client.get(f"{API}/simulation/state", headers=headers).json()
    assert final_state["run"] is None  # no active run once idle
    run = client.get(f"{API}/simulation/runs/{run_id}", headers=headers).json()["run"]
    assert run["status"] == "completed", run
    assert run["scenario"] == "guided_demo" and run["scenario_name"] == "Guided demo"
    assert run["kind"] == "bounded" and run["is_synthetic"] is True
    assert run["records_generated"] == 50 and run["flows_processed"] == 50
    assert run["benign_count"] + run["suspicious_count"] + run["malicious_count"] == 50
    assert run["alerts_created"] >= 0
    gt = run["metrics"]["ground_truth"]
    assert gt["flows_evaluated"] == 50
    assert gt["true_positive"] + gt["true_negative"] + gt["false_positive"] + gt["false_negative"] == 50
    assert gt["true_positive"] == run["true_positive"] and gt["false_negative"] == run["false_negative"]
    assert "synthetic" in gt["definition"].lower() and "real-world" in gt["definition"].lower()
    assert run["metrics"]["simulated_span_seconds"] == 5.0
    assert run["metrics"]["real_duration_seconds"] > 0
    assert run["completed_at"] is not None

    # Flows were persisted with real source labels and ground truth kept separate from features.
    flows = client.get(f"{API}/traffic", headers=headers, params={"simulation_run_id": run_id, "page_size": 100}).json()
    assert flows["total"] == 50
    for item in flows["items"]:
        assert item["source"] == "synthetic_simulation"
        assert item["simulation_run_id"] == run_id
        assert item["ground_truth"] is not None
        assert item["verdict"] in ("benign", "suspicious", "malicious")
    flagged = [f for f in flows["items"] if f["verdict"] != "benign"]
    if flagged:
        detail = client.get(f"{API}/traffic/{flagged[0]['id']}", headers=headers)
        assert detail.status_code == 200, detail.text
        d = detail.json()
        assert d["flow"]["ground_truth"] is not None
        assert d["prediction"] is not None and d["prediction"]["model_id"] == trained_model["id"]
        assert set(d["prediction"]["risk_breakdown"]["components"]) == {"supervised", "anomaly", "rules", "repetition"}
        assert "ground_truth" not in (d["prediction"]["explanation"] or {})

    # Monitoring mode returns to idle after the run and the run is archived.
    settings = client.get(f"{API}/settings", headers=headers).json()["settings"]
    assert settings["monitoring_mode"]["mode"] == "idle"
    runs = client.get(f"{API}/simulation/runs", headers=headers).json()
    assert any(r["id"] == run_id for r in runs["items"])
    assert runs["state"]["active"] is False

    logs = client.get(f"{API}/logs/audit", headers=headers, params={"search": run_id, "page_size": 50}).json()
    assert {"simulation.started", "simulation.completed"} <= {item["action"] for item in logs["items"]}

    # Streaming: the run published start, progress and completion events on the bus.
    sim_events = [data for et, data in CAPTURED if et == "simulation" and data.get("run_id") == run_id]
    statuses = [e.get("status") for e in sim_events]
    assert "running" in statuses and "completed" in statuses
    assert any("flows" in et for et, _ in CAPTURED)


def test_continuous_monitoring_is_paced_and_stops_cleanly(client, admin):
    headers = admin["headers"]
    rate = 8.0
    resp = client.post(
        f"{API}/simulation/monitor/start",
        headers=headers,
        json={"scenario": "mixed", "rate_per_second": rate, "duration_seconds": 0, "benign_ratio": 0.6},
    )
    assert resp.status_code == 202, resp.text
    run_id = resp.json()["run"]["id"]
    assert resp.json()["state"]["kind"] == "continuous"

    # The worker commits progress every other tick; wait until at least 2 flows exist.
    def progressed() -> Any:
        data = client.get(f"{API}/simulation/state", headers=headers).json()
        run = data.get("run")
        return data if (run and (run.get("flows_processed") or 0) >= 2) else None

    started_wall = time.monotonic()
    state = wait_for(progressed, timeout=20.0, interval=0.15, message="continuous monitoring to process flows")
    elapsed_first = time.monotonic() - started_wall
    # Pacing check: 2 flows at 8/s should not appear in a tight loop (they need >= ~0.25s).
    assert elapsed_first >= 0.2, f"monitoring produced flows too quickly ({elapsed_first:.3f}s for 2 flows at 8/s)"
    settings = client.get(f"{API}/settings", headers=headers).json()["settings"]
    assert settings["monitoring_mode"]["mode"] == "synthetic"
    assert settings["monitoring_mode"]["is_synthetic"] is True

    stopped = client.post(f"{API}/simulation/stop", headers=headers)
    assert stopped.status_code == 200 and stopped.json()["stop_requested"] is True
    idle = wait_for(
        lambda: (lambda d: d if d["state"]["active"] is False else None)(client.get(f"{API}/simulation/state", headers=headers).json()),
        timeout=20.0,
        interval=0.1,
        message="continuous monitoring to stop",
    )
    run = client.get(f"{API}/simulation/runs/{run_id}", headers=headers).json()["run"]
    assert run["status"] == "stopped" and run["kind"] == "continuous"
    processed = run["flows_processed"]
    assert processed >= 2
    # Rate is bounded: a 20s window at this rate could never legitimately produce hundreds of flows.
    assert processed <= int(rate * 0.5) + 40
    assert run["benign_count"] + run["suspicious_count"] + run["malicious_count"] == processed
    gt = run["metrics"]["ground_truth"]
    assert gt["flows_evaluated"] == processed
    assert run["metrics"]["stopped_by_user"] is True
    assert run["completed_at"] is not None

    flows = client.get(f"{API}/traffic", headers=headers, params={"simulation_run_id": run_id, "page_size": 1}).json()
    assert flows["total"] == processed
    assert flows["items"][0]["source"] == "synthetic_monitoring"
    settings = client.get(f"{API}/settings", headers=headers).json()["settings"]
    assert settings["monitoring_mode"]["mode"] == "idle"
    assert idle["state"]["active"] is False

    logs = client.get(f"{API}/logs/audit", headers=headers, params={"search": run_id, "page_size": 50}).json()
    actions = {item["action"] for item in logs["items"]}
    assert {"monitoring.started", "monitoring.stopped"} <= actions


# ---------------------------------------------------------------------------
# Offline PCAP analysis
# ---------------------------------------------------------------------------
def _build_scan_pcap() -> tuple[bytes, int, int, int]:
    """A real PCAP: 30 SYN-only flows from one source (4 rules), a web session, DNS and an ARP frame."""
    base = 1_700_000_000.0
    pkts: list[Any] = []
    scan_src = "198.51.100.23"
    for i in range(30):
        dst = f"203.0.113.{100 + (i % 25)}"  # 25 distinct destinations
        pkts.append(tcp_packet(scan_src, dst, 40000 + i, 20 + i, "S", ts=base + i * 0.4, seq=1000 + i))
    web_client, web_server = "192.168.10.20", "203.0.113.10"
    t0 = base + 15.0
    pkts += [
        tcp_packet(web_client, web_server, 51000, 443, "S", ts=t0, seq=10),
        tcp_packet(web_server, web_client, 443, 51000, "SA", ts=t0 + 0.002, seq=90, ack=11),
        tcp_packet(web_client, web_server, 51000, 443, "A", ts=t0 + 0.004, seq=11, ack=91),
        tcp_packet(web_client, web_server, 51000, 443, "PA", ts=t0 + 0.006, seq=11, ack=91, payload=b"GET /index.html HTTP/1.1\r\nHost: example\r\n\r\n"),
        tcp_packet(web_server, web_client, 443, 51000, "PA", ts=t0 + 0.010, seq=91, ack=50, payload=b"HTTP/1.1 200 OK\r\n\r\n" + b"A" * 900),
        tcp_packet(web_client, web_server, 51000, 443, "FA", ts=t0 + 0.012, seq=50, ack=940),
    ]
    pkts.append(udp_packet("192.168.10.30", "198.51.100.53", 53000, 53, ts=base + 16.0, payload=b"dns-query-bytes"))
    pkts.append(udp_packet("198.51.100.53", "192.168.10.30", 53, 53000, ts=base + 16.01, payload=b"B" * 120))
    pkts.append(Ether() / ARP())  # non-IP frame -> ignored
    data = write_pcap(pkts, "pytest_scan.pcap")
    return data, len(pkts), 32, 1


def test_pcap_parse_streaming_and_caps():
    data, n_packets, n_flows, n_ignored = _build_scan_pcap()
    parsed = parse_pcap_bytes(data, filename="scan.pcap", max_packets=1000, max_flows=5000, idle_timeout=15.0)
    assert parsed["packets_read"] == n_packets and parsed["packets_ignored_non_ip"] == n_ignored
    assert parsed["flows_extracted"] == n_flows
    assert parsed["truncated_packets"] is False and parsed["truncated_flows"] is False
    web = next(f for f in parsed["flows"] if f.src_ip == "192.168.10.20")
    assert web.dst_port == 443 and web.packet_count == 6
    assert web.features["fwd_packet_count"] == 4.0 and web.features["bwd_packet_count"] == 2.0
    assert web.features["connection_completed"] == 1.0
    dns = next(f for f in parsed["flows"] if f.protocol == 17)
    assert dns.src_port == 53000 and dns.dst_port == 53 and dns.packet_count == 2
    assert dns.features["connection_completed"] == 1.0
    scan = [f for f in parsed["flows"] if f.src_ip == "198.51.100.23"]
    assert len(scan) == 30 and all(f.features["syn_count"] == 1.0 and f.features["connection_completed"] == 0.0 for f in scan)

    capped = parse_pcap_bytes(data, filename="scan.pcap", max_packets=5, max_flows=5000)
    assert capped["packets_read"] == 5 and capped["truncated_packets"] is True
    assert capped["flows_extracted"] == 5


def test_pcap_analyze_upload_persists_flows_and_alerts(client, admin, trained_model):
    headers = admin["headers"]
    data, n_packets, n_flows, n_ignored = _build_scan_pcap()
    resp = client.post(f"{API}/pcap/analyze", headers=headers, files={"file": ("scan.pcap", data, "application/vnd.tcpdump.pcap")})
    assert resp.status_code == 201, resp.text
    s = resp.json()["analysis"]
    assert s["analysis_id"].startswith("PCAP-")
    assert s["filename"] == "scan.pcap" and s["file_size_bytes"] == len(data)
    assert s["packets_read"] == n_packets
    assert s["packets_ignored_non_ip"] == n_ignored
    assert s["flows_extracted"] == n_flows
    assert sum(s["verdicts"].values()) == n_flows
    assert s["window_context"] is True and s["raw_payloads_stored"] is False
    assert s["model"]["id"] == trained_model["id"]
    assert s["timing"]["total_seconds"] > 0 and s["timing"]["parse_seconds"] >= 0
    assert s["timing"]["latency"]["samples"] == n_flows and s["timing"]["latency"]["avg_ms"] > 0
    assert any("non-IP frame" in w for w in s["warnings"])
    assert s["created_by"] == admin["username"]

    # Flows are persisted under the pcap_analysis source with packet-derived features.
    flows = client.get(f"{API}/traffic", headers=headers, params={"source": "pcap_analysis", "search": "198.51.100.23", "page_size": 100}).json()
    assert flows["total"] == 30
    first = flows["items"][0]
    assert first["source"] == "pcap_analysis" and first["protocol_name"] == "TCP"
    assert first["packet_count"] == 1 and first["ground_truth"] is None
    detail = client.get(f"{API}/traffic/{first['id']}", headers=headers).json()
    assert detail["prediction"] is not None
    feats = {row["name"]: row["value"] for row in detail["features"]}
    assert feats["syn_count"] == 1.0 and feats["ack_count"] == 0.0 and feats["connection_completed"] == 0.0

    # Windowed rules ran with real timing context on the scan burst.
    scan_alert_list = client.get(f"{API}/alerts", headers=headers, params={"search": "198.51.100.23", "page_size": 10}).json()
    flagged_scan = [f for f in flows["items"] if f["verdict"] != "benign"]
    assert flagged_scan, "expected the scan burst to be flagged by rules/model"
    assert scan_alert_list["total"] >= 1, "expected at least one alert for the scan source"
    assert s["alerts_created"] >= 1
    alert_id = scan_alert_list["items"][0]["id"]
    alert = client.get(f"{API}/alerts/{alert_id}", headers=headers).json()
    assert alert["dedup_key"].startswith("198.51.100.23|") and alert["dedup_key"].endswith(f"|pcap:{s['analysis_id']}")
    assert alert["src_ip"] == "198.51.100.23"
    methods = alert["detection_methods"]
    rules_method_text = " ".join(m for m in methods if m.startswith("rules:"))
    assert "rules:" in rules_method_text and "port_diversity" in rules_method_text
    assert any(m.startswith("supervised:") for m in methods)
    evidence_text = " | ".join(alert["evidence"])
    assert "Excessive destination-port diversity" in evidence_text
    assert alert["knowledge"]["category"] == alert["category"]
    assert alert["knowledge"]["mitre_techniques"]
    assert len(alert["flow_ids"]) >= 1
    assert len(alert["recent_flows"]) >= 1

    # Raw payload bytes never reach the database (main DB and WAL files).
    settings = get_settings()
    db_file = settings.data_path / "nids_sentinel.db"
    for candidate in (db_file, db_file.with_name(db_file.name + "-wal")):
        if candidate.is_file():
            blob = candidate.read_bytes()
            assert b"GET /index.html" not in blob
            assert b"dns-query-bytes" not in blob

    logs = client.get(f"{API}/logs/audit", headers=headers, params={"search": s["analysis_id"], "page_size": 20}).json()
    assert "pcap.analyzed" in {item["action"] for item in logs["items"]}


def test_pcap_analyze_rejects_invalid_uploads(client, admin, analyst):
    headers = analyst["headers"]
    valid, _, _, _ = _build_scan_pcap()

    wrong_ext = client.post(f"{API}/pcap/analyze", headers=headers, files={"file": ("capture.txt", valid, "text/plain")})
    assert wrong_ext.status_code == 400 and "Unsupported capture file type" in wrong_ext.json()["detail"]

    tiny = client.post(f"{API}/pcap/analyze", headers=headers, files={"file": ("tiny.pcap", b"\xd4\xc3\xb2\xa1" + b"\x00" * 4, "application/octet-stream")})
    assert tiny.status_code == 400 and "too small" in tiny.json()["detail"]

    garbage = client.post(f"{API}/pcap/analyze", headers=headers, files={"file": ("fake.pcap", b"this is definitely not a pcap file at all" * 2, "application/octet-stream")})
    assert garbage.status_code == 400 and "magic bytes" in garbage.json()["detail"]

    missing = client.post(f"{API}/pcap/analyze", headers=headers)
    assert missing.status_code == 422
    assert client.post(f"{API}/pcap/analyze", files={"file": ("scan.pcap", valid, "application/octet-stream")}).status_code == 401

    # A structurally valid PCAP with no IP packets is accepted but yields zero flows and a warning.
    arp_only = write_pcap([Ether() / ARP(), Ether() / ARP()], "pytest_arp_only.pcap")
    empty = client.post(f"{API}/pcap/analyze", headers=headers, files={"file": ("arp_only.pcap", arp_only, "application/octet-stream")})
    assert empty.status_code == 201, empty.text
    summary = empty.json()["analysis"]
    assert summary["flows_extracted"] == 0 and sum(summary["verdicts"].values()) == 0
    assert summary["packets_ignored_non_ip"] == 2
    assert any("No IP flows" in w for w in summary["warnings"])
    assert summary["timing"]["latency"]["avg_ms"] is None


# ---------------------------------------------------------------------------
# Live capture pipeline (packet -> flow -> features -> inference -> alert -> DB)
# ---------------------------------------------------------------------------
def test_capture_pipeline_aggregates_packets_into_real_flows(client, admin, trained_model):
    base = time.time() - 120.0
    marker = "SECRET-PAYLOAD-MARKER-DO-NOT-STORE"
    client_ip, server_ip = "192.168.77.10", "203.0.113.55"
    sport, dport = 51515, 443
    pkts: list[Any] = [
        tcp_packet(client_ip, server_ip, sport, dport, "S", ts=base, seq=100),
        tcp_packet(server_ip, client_ip, dport, sport, "SA", ts=base + 0.002, seq=500, ack=101),
        tcp_packet(client_ip, server_ip, sport, dport, "A", ts=base + 0.004, seq=101, ack=501),
        tcp_packet(client_ip, server_ip, sport, dport, "PA", ts=base + 0.006, seq=101, ack=501, payload=marker.encode()),
        tcp_packet(server_ip, client_ip, dport, sport, "PA", ts=base + 0.008, seq=501, ack=101 + len(marker), payload=b"X" * 300),
        tcp_packet(client_ip, server_ip, sport, dport, "FA", ts=base + 0.010, seq=101 + len(marker), ack=501 + 300),
    ]
    scan_ip = "198.51.100.201"
    for i in range(5):
        pkts.append(tcp_packet(scan_ip, "203.0.113.56", 41000 + i, 22 + i, "S", ts=base + 1.0 + i * 0.1))
    pkts.append(Ether() / ARP())  # non-IP frame

    pipeline = CapturePipeline(idle_timeout=5.0, active_timeout=60.0)
    for pkt in pkts:
        pipeline.ingest(pkt)
    assert pipeline.packets_seen == 11
    assert pipeline.aggregator.packets_ignored == 1
    assert pipeline.aggregator.active_flow_count == 6

    db = SessionLocal()
    try:
        # Flows are not decided before they are finalized.
        assert pipeline.pump(db, base + 1.6)["flows"] == 0
        result = pipeline.pump(db, base + 200.0)
        assert result["flows"] == 6
        assert result["benign"] + result["suspicious"] + result["malicious"] == 6
        # Alerts are deduplicated per src/category/scope, so several flagged flows from the
        # same source can roll up into one alert (each create/update is counted once).
        noisy_flows = result["suspicious"] + result["malicious"]
        alert_events = result["alerts_new"] + result["alerts_updated"]
        assert 1 <= alert_events <= noisy_flows, result
        # Second pump has nothing left to finalize.
        assert pipeline.pump(db, base + 300.0)["flows"] == 0
        assert len(pipeline.decision_latencies) == 6
        assert len(pipeline.finalize_waits) == 6
        assert len(pipeline.inference_batch_ms) == 1 and pipeline.inference_batch_ms[0] > 0

        # Flush finalizes an open flow without waiting for the idle timeout.
        pipeline.ingest(tcp_packet("192.168.77.99", "203.0.113.99", 55000, 8080, "S", ts=time.time()))
        assert pipeline.aggregator.active_flow_count == 1
        flushed = pipeline.flush(db)
        assert flushed["flows"] == 1
        assert pipeline.flush(db)["flows"] == 0

        flow = db.query(NetworkFlow).filter(NetworkFlow.source == "live_capture", NetworkFlow.src_ip == client_ip).one()
        assert flow.dst_ip == server_ip and flow.dst_port == dport and flow.protocol == 6 and flow.protocol_name == "TCP"
        assert flow.packet_count == 6
        assert flow.features["fwd_packet_count"] == 4.0 and flow.features["bwd_packet_count"] == 2.0
        assert flow.features["syn_count"] == 2.0 and flow.features["ack_count"] == 5.0 and flow.features["fin_count"] == 1.0
        assert flow.features["connection_completed"] == 1.0
        assert flow.ground_truth is None  # never fabricated for captured traffic
        assert flow.meta["packet_derived"] is True

        pred = db.query(Prediction).filter(Prediction.flow_id == flow.id).one()
        assert pred.model_id == trained_model["id"]
        assert pred.predicted_label in trained_model["labels"]
        assert pred.verdict in ("benign", "suspicious", "malicious")
        assert pred.risk_breakdown["is_heuristic"] is True
        assert pred.risk_breakdown["components"]["supervised"]["available"] is True
        assert pred.risk_breakdown["components"]["anomaly"]["available"] is True
        assert isinstance(pred.explanation, dict) and pred.explanation.get("summary")

        # Payload bytes were used for nothing: only headers/lengths were aggregated.
        stored = json.dumps([flow.features, flow.meta, pred.explanation, pred.risk_breakdown, pred.triggered_rules, pred.top_features], default=str)
        assert marker not in stored
        settings = get_settings()
        db_file = settings.data_path / "nids_sentinel.db"
        for candidate in (db_file, db_file.with_name(db_file.name + "-wal")):
            if candidate.is_file():
                assert marker.encode() not in candidate.read_bytes()
    finally:
        db.close()


class _FakeSniffer:
    """Stands in for scapy.all.AsyncSniffer and feeds real Scapy packets to the callback."""

    def __init__(self, packets: list[Any], *, iface=None, prn=None, store=False, delay: float = 0.001):
        self.packets = packets
        self.prn = prn
        self.store = store
        self.delay = delay
        self.iface = iface
        self.exception: BaseException | None = None

    def start(self) -> None:
        for pkt in self.packets:
            if self.delay:
                time.sleep(self.delay)
            self.prn(pkt)

    def stop(self) -> None:
        return None


class _FailingSniffer:
    def __init__(self, exc: BaseException, **kwargs):
        self.exc = exc
        self.exception: BaseException | None = None

    def start(self) -> None:
        raise self.exc

    def stop(self) -> None:
        return None


def _live_packets() -> list[Any]:
    base = time.time()
    pkts: list[Any] = []
    web_client, web_server = "192.168.50.10", "203.0.113.20"
    t0 = base - 0.05
    pkts += [
        tcp_packet(web_client, web_server, 52000, 80, "S", ts=t0, seq=1),
        tcp_packet(web_server, web_client, 80, 52000, "SA", ts=t0 + 0.002, seq=900, ack=2),
        tcp_packet(web_client, web_server, 52000, 80, "A", ts=t0 + 0.004, seq=2, ack=901),
        tcp_packet(web_client, web_server, 52000, 80, "PA", ts=t0 + 0.006, seq=2, ack=901, payload=b"GET / HTTP/1.1\r\n\r\n"),
        tcp_packet(web_server, web_client, 80, 52000, "PA", ts=t0 + 0.010, seq=901, ack=20, payload=b"HTTP/1.1 200 OK\r\n\r\n" + b"B" * 500),
        tcp_packet(web_client, web_server, 52000, 80, "FA", ts=t0 + 0.014, seq=20, ack=1420),
    ]
    scan_src = "192.168.50.99"
    for i in range(30):
        dst = f"203.0.113.{30 + (i % 25)}"
        pkts.append(tcp_packet(scan_src, dst, 43000 + i, 20 + i, "S", ts=base - 0.04 + i * 0.001, seq=500 + i))
    pkts.append(Ether() / ARP())
    return pkts


def test_live_capture_api_preflight_errors_and_routes(client, admin, analyst, monkeypatch):
    headers = admin["headers"]
    status_resp = client.get(f"{API}/capture/status", headers=headers)
    assert status_resp.status_code == 200, status_resp.text
    body = status_resp.json()
    assert body["status"]["status"] == "idle" and body["status"]["id"] is None
    assert body["preferences"]["enabled"] is False  # disabled by default
    pre = body["preflight"]
    assert {"available", "npcap_installed", "use_pcap", "is_admin", "enabled_in_settings", "reason", "guidance", "interfaces"} <= set(pre)
    assert pre["enabled_in_settings"] is False
    assert body["settings"]["max_capture_seconds"] >= 1

    pre_resp = client.post(f"{API}/capture/preflight", headers=headers)
    assert pre_resp.status_code == 200 and "preflight" in pre_resp.json()
    assert client.get(f"{API}/capture/status").status_code == 401

    # Authorization is mandatory.
    no_auth = client.post(f"{API}/capture/start", headers=headers, json={"interface": "Wi-Fi", "authorization_confirmed": False})
    assert no_auth.status_code == 400 and "authorized" in no_auth.json()["detail"].lower()
    # Still disabled by default even with authorization.
    disabled = client.post(f"{API}/capture/start", headers=headers, json={"interface": "Wi-Fi", "authorization_confirmed": True})
    assert disabled.status_code == 503, disabled.text
    detail = disabled.json()["detail"]
    assert detail["code"] == "capture_unavailable" and "disabled by default" in detail["message"].lower()
    assert detail["capture"]["status"] in (None, "idle", "failed")
    # Validation errors from the schema.
    assert client.post(f"{API}/capture/start", headers=headers, json={"interface": "", "authorization_confirmed": True}).status_code == 422
    assert client.post(f"{API}/capture/start", headers=headers, json={"interface": "Wi-Fi", "authorization_confirmed": True, "max_packets": 1}).status_code == 422
    assert client.post(f"{API}/capture/stop", headers=headers).status_code == 409

    # Administrators can enable the feature; the start attempt then reports the real
    # environment: unknown interface (400) or the preflight/driver failure (503).
    enabled = client.patch(f"{API}/settings", headers=headers, json={"patch": {"capture_preferences": {"enabled": True}}})
    assert enabled.status_code == 200, enabled.text
    assert enabled.json()["settings"]["capture_preferences"]["enabled"] is True
    try:
        attempt = client.post(f"{API}/capture/start", headers=headers, json={"interface": "definitely-not-an-interface-xyz", "authorization_confirmed": True})
        assert attempt.status_code in (400, 503), attempt.text
        if attempt.status_code == 503:
            assert attempt.json()["detail"]["code"] in ("capture_unavailable", "capture_runtime_error", "capture_permission")
        else:
            assert "interface" in attempt.json()["detail"].lower()
        # Analyst (non-admin) cannot change capture settings.
        denied = client.patch(f"{API}/settings", headers=analyst["headers"], json={"patch": {"capture_preferences": {"enabled": True}}})
        assert denied.status_code == 403
    finally:
        restored = client.patch(f"{API}/settings", headers=headers, json={"patch": {"capture_preferences": {"enabled": False}}})
        assert restored.status_code == 200
    assert client.get(f"{API}/capture/status", headers=headers).json()["status"]["status"] in ("idle", "failed")

    # Error -> HTTP status mapping used by the frontend.
    def raise_busy(*args, **kwargs):
        raise CaptureBusyError("A live capture session is already running.")

    def raise_unavailable(*args, **kwargs):
        raise CaptureUnavailableError("Npcap is not installed.")

    def raise_invalid(*args, **kwargs):
        raise CaptureValidationError("Unknown interface.")

    monkeypatch.setattr(capture_manager, "start", raise_busy)
    busy = client.post(f"{API}/capture/start", headers=headers, json={"interface": "Wi-Fi", "authorization_confirmed": True})
    assert busy.status_code == 409 and "already running" in busy.json()["detail"]
    monkeypatch.setattr(capture_manager, "start", raise_unavailable)
    unavailable = client.post(f"{API}/capture/start", headers=headers, json={"interface": "Wi-Fi", "authorization_confirmed": True})
    assert unavailable.status_code == 503
    assert unavailable.json()["detail"]["code"] == "capture_unavailable" and unavailable.json()["detail"]["message"] == "Npcap is not installed."
    monkeypatch.setattr(capture_manager, "start", raise_invalid)
    invalid = client.post(f"{API}/capture/start", headers=headers, json={"interface": "Wi-Fi", "authorization_confirmed": True})
    assert invalid.status_code == 400 and invalid.json()["detail"] == "Unknown interface."
    monkeypatch.undo()
    # Clean the failed-session snapshot if the real attempt above left one behind.
    if capture_manager.status().get("status") == "failed":
        with capture_manager._lock:  # noqa: SLF001 - test cleanup only
            capture_manager._session = capture_manager._idle_snapshot()  # noqa: SLF001


def test_live_capture_pipeline_end_to_end_with_injected_real_packets(client, admin, analyst, trained_model):
    headers = analyst["headers"]
    db = SessionLocal()
    try:
        # Authorization is enforced even on the test seam.
        with pytest.raises(CaptureAuthError):
            capture_manager.start(
                db,
                interface="pytest-injected",
                duration_seconds=10,
                max_packets=500,
                authorization_confirmed=False,
                username=analyst["username"],
                _skip_preflight=True,
                _sniffer_factory=lambda **kw: _FakeSniffer([], **kw),
            )
        # Validation is enforced too.
        with pytest.raises(CaptureValidationError):
            capture_manager.start(
                db,
                interface="pytest-injected",
                duration_seconds=10,
                max_packets=5,  # below the minimum of 10
                authorization_confirmed=True,
                username=analyst["username"],
                _skip_preflight=True,
                _sniffer_factory=lambda **kw: _FakeSniffer([], **kw),
            )

        CAPTURED.clear()
        packets = _live_packets()
        raw_packets = len(packets)  # 6 web + 30 SYN + 1 ARP = 37
        n_packets = 36  # IP packets counted as seen; ARP frames are counted as ignored
        n_flows = 31  # 1 web flow + 30 SYN-only flows
        assert raw_packets == 37

        snap = capture_manager.start(
            db,
            interface="pytest-injected",
            duration_seconds=12,
            max_packets=500,
            authorization_confirmed=True,
            username=analyst["username"],
            idle_timeout_seconds=2,
            _skip_preflight=True,
            _sniffer_factory=lambda **kw: _FakeSniffer(packets, delay=0.001, **kw),
        )
        assert snap["id"].startswith("CAP-")
        assert snap["status"] in ("starting", "running"), snap
        assert snap["interface"] == "pytest-injected" and snap["max_packets"] == 500

        # A second capture cannot start while this one is active.
        with pytest.raises(CaptureBusyError):
            capture_manager.start(
                db,
                interface="pytest-injected",
                duration_seconds=5,
                max_packets=100,
                authorization_confirmed=True,
                username=analyst["username"],
                _skip_preflight=True,
                _sniffer_factory=lambda **kw: _FakeSniffer([], **kw),
            )

        wait_for(lambda: capture_manager.status()["packets_seen"] == n_packets, timeout=10.0, interval=0.05, message="all injected packets to be ingested")
        live = client.get(f"{API}/capture/status", headers=headers).json()
        assert live["status"]["status"] in ("running", "stopping")
        assert live["status"]["packets_seen"] == n_packets
        assert live["status"]["packets_ignored"] == 1
        assert live["monitoring_mode"]["mode"] == "live"

        final = capture_manager.stop(reason="user_stopped", wait=True, timeout=15.0)
        assert final["status"] == "completed", final
        assert final["stop_reason"] in ("user_stopped", "sniffer_stopped")
        assert final["packets_seen"] == n_packets and final["packets_ignored"] == 1
        assert final["flows_processed"] == n_flows
        assert final["benign"] + final["suspicious"] + final["malicious"] == n_flows
        assert final["alerts_new"] >= 1, "the 30-flow SYN burst must raise at least one rule-driven alert"
        assert final["truncated_flows"] is False and final["limits_hit"] == []
        assert final["error"] is None and final["error_code"] is None
        assert final["persisted_summary"] is True

        # Latency measurements are real samples recorded by this run.
        lat = final["latency"]
        assert lat["decision_after_finalization"]["samples"] == n_flows
        assert lat["decision_after_finalization"]["avg_ms"] is not None and lat["decision_after_finalization"]["avg_ms"] >= 0
        assert lat["decision_after_finalization"]["p95_ms"] is not None
        assert lat["flow_finalize_wait"]["samples"] == n_flows
        assert lat["inference_batch_ms"]["batches"] >= 1 and lat["inference_batch_ms"]["max_ms"] > 0
        # Packets were observed ~0.05-0.1s before the capture was stopped, so the measured
        # decision latency for this run must be small (well under 10 seconds).
        assert lat["decision_after_finalization"]["max_ms"] < 10000.0

        # Persisted summary is exposed through the API.
        after = client.get(f"{API}/capture/status", headers=headers).json()
        summary = after["last_summary"]
        assert summary["id"] == final["id"] and summary["status"] == "completed"
        assert summary["packets_seen"] == n_packets and summary["flows_processed"] == n_flows
        assert summary["raw_packets_stored"] is False and summary["alerts_new"] == final["alerts_new"]
        assert summary["latency"]["decision_after_finalization"]["samples"] == n_flows
        assert after["monitoring_mode"]["mode"] == "idle"
        assert after["status"]["status"] == "completed"

        # Capture lifecycle is audited and streamed.
        logs = client.get(f"{API}/logs/audit", headers=headers, params={"search": final["id"], "page_size": 20}).json()
        actions = {item["action"] for item in logs["items"]}
        assert {"capture.started", "capture.completed"} <= actions
        cap_events = [data for et, data in CAPTURED if et == "capture"]
        names = [e.get("event") for e in cap_events]
        assert "capture_started" in names and "capture_finished" in names
        finished_evt = next(e for e in cap_events if e.get("event") == "capture_finished")
        assert finished_evt["capture"]["id"] == final["id"] and finished_evt["capture"]["status"] == "completed"

        # Persisted flows: 30 SYN-only flows from the scan source + 1 web flow, all "live_capture".
        scan = client.get(f"{API}/traffic", headers=headers, params={"source": "live_capture", "search": "192.168.50.99", "page_size": 50}).json()
        assert scan["total"] == 30
        ports = sorted(item["dst_port"] for item in scan["items"])
        assert len(set(ports)) == 30 and ports[0] == 20 and ports[-1] == 49
        assert all(item["protocol_name"] == "TCP" and item["packet_count"] == 1 and item["ground_truth"] is None for item in scan["items"])
        assert all(item["simulation_run_id"] is None and item["dataset_id"] is None for item in scan["items"])
        web = client.get(f"{API}/traffic", headers=headers, params={"source": "live_capture", "search": "192.168.50.10", "page_size": 10}).json()
        assert web["total"] == 1 and web["items"][0]["packet_count"] == 6 and web["items"][0]["byte_count"] > 500

        # Evidence-based alert from the live burst with rule + model attribution.
        alerts = client.get(f"{API}/alerts", headers=headers, params={"search": "192.168.50.99", "page_size": 10}).json()
        assert alerts["total"] >= 1
        top = max(alerts["items"], key=lambda a: a["risk_score"])
        detail = client.get(f"{API}/alerts/{top['id']}", headers=headers).json()
        assert detail["src_ip"] == "192.168.50.99" and detail["status"] == "new"
        assert detail["dedup_key"].startswith("192.168.50.99|") and detail["dedup_key"].endswith("|live")
        methods = detail["detection_methods"]
        rules_method = ",".join(m for m in methods if m.startswith("rules:"))
        assert "rules:" in rules_method and "port_diversity" in rules_method
        assert "incomplete_connections" in rules_method
        evidence_text = " | ".join(detail["evidence"])
        assert "Excessive destination-port diversity" in evidence_text
        assert any("Supervised model" in e for e in detail["evidence"])
        assert detail["knowledge"]["mitre_techniques"], "Port Scan alerts should map to MITRE ATT&CK context"
        assert detail["flow_ids"], "alert must reference the flow evidence"
        assert final["alerts_new"] >= len(alerts["items"])

        # Flow inspector: stored prediction, rule triggers and (after clearing) on-demand explanation.
        flow_id = detail["flow_ids"][-1]
        inspector = client.get(f"{API}/traffic/{flow_id}", headers=headers)
        assert inspector.status_code == 200, inspector.text
        data = inspector.json()
        assert data["flow"]["source"] == "live_capture" and data["flow"]["src_ip"] == "192.168.50.99"
        assert data["prediction"] is not None
        assert data["prediction"]["model_id"] == trained_model["id"]
        assert data["prediction"]["top_features"], "flagged flows receive a local explanation during ingestion"
        assert len(data["features"]) == 23
        assert data["alerts"], "the flow inspector must show the alerts linked to this flow"
        assert data["category"] and data["knowledge"]["category"] == data["category"]

        clear_db = SessionLocal()
        try:
            pred_row = clear_db.query(Prediction).filter(Prediction.flow_id == flow_id).one()
            pred_row.top_features = None
            pred_row.explanation_method = None
            pred_row.explanation = {**(pred_row.explanation or {}), "top_features": []}
            clear_db.commit()
        finally:
            clear_db.close()
        on_demand = client.get(f"{API}/traffic/{flow_id}", headers=headers)
        assert on_demand.status_code == 200, on_demand.text
        od = on_demand.json()["prediction"]
        assert od["top_features"] and len(od["top_features"]) >= 1
        assert od["explanation_method"] in ("occlusion_probability_drop", "linear_logit_contribution")
        assert od["explanation"].get("on_demand") is True
        assert od["explanation"]["top_features"] == od["top_features"]
        assert {"feature", "label", "value", "display_value", "contribution", "direction"} <= set(od["top_features"][0])
        assert od["explanation"]["limitations"]

        # The captured flows show up on the dashboard and topology built from real rows.
        dash = client.get(f"{API}/dashboard/overview", headers=headers).json()
        sources = {s["source"]: s["count"] for s in dash["flows"]["by_source"]}
        assert sources.get("live_capture", 0) >= n_flows
        topo = client.get(f"{API}/topology", headers=headers, params={"hours": 1, "source": "live_capture"}).json()
        node_ids = {n["id"] for n in topo["nodes"]}
        assert "192.168.50.99" in node_ids and "203.0.113.30" in node_ids
        assert any(e["source"] == "192.168.50.99" for e in topo["edges"])
        assert topo["sources"] and "live_capture" in topo["sources"]
    finally:
        db.close()
        if capture_manager.is_running:  # pragma: no cover - safety net
            capture_manager.stop(wait=True, timeout=5.0)


def test_live_capture_driver_failure_is_reported_cleanly(client, admin):
    headers = admin["headers"]
    db = SessionLocal()
    try:
        def factory(**kwargs):
            return _FailingSniffer(RuntimeError("winpcap is not installed"), **kwargs)

        with pytest.raises(CaptureUnavailableError) as exc_info:
            capture_manager.start(
                db,
                interface="pytest-no-driver",
                duration_seconds=5,
                max_packets=100,
                authorization_confirmed=True,
                username=admin["username"],
                _skip_preflight=True,
                _sniffer_factory=factory,
            )
        assert exc_info.value.code == "capture_unavailable"
        assert "Npcap" in str(exc_info.value)
        snap = capture_manager.status()
        assert snap["status"] == "failed" and snap["error_code"] == "capture_permission"
        assert "Packet capture driver unavailable" in snap["error"]
        assert snap["packets_seen"] == 0
        # Monitoring mode is not left stuck on "live" after a failed start.
        assert client.get(f"{API}/settings", headers=headers).json()["settings"]["monitoring_mode"]["mode"] == "idle"
        logs = client.get(f"{API}/logs/audit", headers=headers, params={"search": snap["id"], "page_size": 20}).json()
        assert "capture.failed" in {item["action"] for item in logs["items"]}
        summary = client.get(f"{API}/capture/status", headers=headers).json()["last_summary"]
        assert summary["status"] == "failed" and summary["error_code"] == "capture_permission"

        # PermissionError gets the permission-specific, actionable message.
        def perm_factory(**kwargs):
            return _FailingSniffer(PermissionError("[WinError 10013] An attempt was made to access a socket in a way forbidden"), **kwargs)

        with pytest.raises(CaptureUnavailableError) as exc_perm:
            capture_manager.start(
                db,
                interface="pytest-no-perm",
                duration_seconds=5,
                max_packets=100,
                authorization_confirmed=True,
                username=admin["username"],
                _skip_preflight=True,
                _sniffer_factory=perm_factory,
            )
        assert "permission denied" in str(exc_perm.value).lower() and "Npcap" in str(exc_perm.value)
    finally:
        db.close()
        if capture_manager.is_running:  # pragma: no cover - safety net
            capture_manager.stop(wait=True, timeout=5.0)


def test_live_capture_packet_limit_stops_capture(client, admin):
    db = SessionLocal()
    try:
        packets = [tcp_packet("192.168.60.5", f"203.0.113.{60 + i}", 46000 + i, 1000 + i, "S", ts=time.time()) for i in range(12)]
        snap = capture_manager.start(
            db,
            interface="pytest-packet-limit",
            duration_seconds=30,
            max_packets=10,
            authorization_confirmed=True,
            username=admin["username"],
            idle_timeout_seconds=5,
            _skip_preflight=True,
            _sniffer_factory=lambda **kw: _FakeSniffer(packets, delay=0.0, **kw),
        )
        assert snap["status"] in ("starting", "running", "stopping", "completed")
        final = wait_for(
            lambda: (lambda s: s if s["status"] not in ("starting", "running", "stopping") else None)(capture_manager.status()),
            timeout=15.0,
            interval=0.1,
            message="packet-limited capture to finish",
        )
        assert final["status"] == "completed", final
        assert final["stop_reason"] == "packet_limit"
        assert final["limits_hit"] == ["packet_limit"]
        assert final["packets_seen"] >= 10
        assert final["flows_processed"] == final["packets_seen"] >= 10
        assert final["latency"]["decision_after_finalization"]["samples"] == final["flows_processed"]
        assert final["persisted_summary"] is True
    finally:
        db.close()
        if capture_manager.is_running:  # pragma: no cover - safety net
            capture_manager.stop(wait=True, timeout=5.0)


def test_capture_preflight_reports_environment_honestly(client, admin):
    """The preflight result must match the machine's real capabilities (never hard-coded)."""
    pre = capture_preflight(None)
    assert isinstance(pre["available"], bool)
    assert isinstance(pre["interfaces"], list)
    if pre["available"]:
        assert pre["reason"] is None
    else:
        assert pre["reason"], "an unavailable capture backend must explain why"
    body = client.get(f"{API}/capture/status", headers=admin["headers"]).json()
    assert body["last_summary"] is None or isinstance(body["last_summary"], dict)
