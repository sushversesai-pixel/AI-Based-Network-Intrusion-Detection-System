"""Live end-to-end verification against a running NIDS Sentinel backend.

This script drives the real HTTP API on a temporary/isolated backend instance:
authentication, dataset creation, training, activation, simulation, alerts,
incident lifecycle, report downloads, PCAP analysis, and role restrictions.

Usage:
    set NIDS_E2E_BASE=http://127.0.0.1:8010/api/v1
    python backend/scripts/verify_live_e2e.py --phase full
    # restart the server with the same data directory, then:
    python backend/scripts/verify_live_e2e.py --phase persistence

The script needs httpx and scapy (both already required by the backend).
Exit code 0 means every check passed.
"""
from __future__ import annotations

import argparse
import os
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import httpx

BASE = os.environ.get("NIDS_E2E_BASE", "http://127.0.0.1:8010/api/v1").rstrip("/")
ADMIN_USER = "e2e_admin"
ADMIN_PASS = "E2eSentinel#2026"
ANALYST_USER = "e2e_analyst"
ANALYST_PASS = "E2eAnalyst#2026"
INCIDENT_TITLE = "E2E verification incident"

failures: list[str] = []


def check(cond: bool, label: str, extra: str = "") -> bool:
    status = "PASS" if cond else "FAIL"
    print(f"[{status}] {label}" + (f" -- {extra}" if extra and not cond else ""))
    if not cond:
        failures.append(label)
    return cond


def wait_for_health(client: httpx.Client, timeout: float = 60.0) -> None:
    deadline = time.time() + timeout
    last_error = ""
    while time.time() < deadline:
        try:
            r = client.get(f"{BASE}/health")
            if r.status_code == 200:
                return
            last_error = f"HTTP {r.status_code}"
        except httpx.HTTPError as exc:
            last_error = str(exc)
        time.sleep(0.5)
    raise RuntimeError(f"Backend did not become healthy at {BASE}: {last_error}")


def login(client: httpx.Client, username: str, password: str) -> dict[str, Any]:
    r = client.post(f"{BASE}/auth/login", json={"username": username, "password": password})
    if r.status_code != 200:
        raise RuntimeError(f"Login failed for {username}: {r.status_code} {r.text}")
    data = r.json()
    data["headers"] = {"Authorization": f"Bearer {data['access_token']}"}
    return data


def ensure_admin(client: httpx.Client) -> dict[str, Any]:
    status = client.get(f"{BASE}/auth/setup-status").json()
    if status.get("setup_required"):
        r = client.post(
            f"{BASE}/auth/setup",
            json={"username": ADMIN_USER, "password": ADMIN_PASS, "email": "admin@example.local", "full_name": "E2E Administrator"},
        )
        if r.status_code != 201:
            raise RuntimeError(f"Setup failed: {r.status_code} {r.text}")
    return login(client, ADMIN_USER, ADMIN_PASS)


def build_scan_pcap() -> bytes:
    from scapy.all import ARP, Ether, IP, TCP, wrpcap

    base_ts = time.time() - 120.0
    pkts: list[Any] = []
    src = "192.168.10.50"
    dst = "203.0.113.20"
    for i in range(24):
        pkt = Ether() / IP(src=src, dst=dst) / TCP(sport=40000 + i, dport=20 + i, flags="S", seq=100 + i)
        pkt.time = base_ts + i * 0.05
        pkts.append(pkt)
    # One normal completed web flow.
    t0 = base_ts + 20.0
    flow = [
        (src, dst, 51000, 443, "S", 0.0, 10, 0),
        (dst, src, 443, 51000, "SA", 0.002, 90, 11),
        (src, dst, 51000, 443, "A", 0.004, 11, 91),
        (src, dst, 51000, 443, "PA", 0.006, 11, 91),
        (dst, src, 443, 51000, "PA", 0.010, 91, 50),
        (src, dst, 51000, 443, "FA", 0.012, 50, 940),
    ]
    for s, d, sp, dp, flags, off, seq, ack in flow:
        pkt = Ether() / IP(src=s, dst=d) / TCP(sport=sp, dport=dp, flags=flags, seq=seq, ack=ack)
        pkt.time = t0 + off
        pkts.append(pkt)
    arp = Ether() / ARP()
    arp.time = base_ts + 21.0
    pkts.append(arp)
    fd, path = tempfile.mkstemp(prefix="nids_e2e_", suffix=".pcap")
    os.close(fd)
    try:
        wrpcap(path, pkts)
        return Path(path).read_bytes()
    finally:
        try:
            os.unlink(path)
        except OSError:
            pass


def phase_full(client: httpx.Client) -> None:
    wait_for_health(client)

    # ---------------------------------------------------------------- health/meta
    health = client.get(f"{BASE}/health")
    check(health.status_code == 200 and health.json().get("status") == "ok", "health endpoint is public and OK")
    check(health.json().get("setup_required") is True, "fresh instance reports first-run setup required")
    meta = client.get(f"{BASE}/meta")
    check(meta.status_code == 200 and len(meta.json().get("features", [])) == 23, "meta exposes 23-feature schema")

    # ------------------------------------------------------------------ auth/RBAC
    check(client.get(f"{BASE}/traffic").status_code == 401, "unauthenticated traffic request is rejected (401)")
    admin = ensure_admin(client)
    headers = admin["headers"]
    check(admin["user"]["role"] == "admin", "first-run admin setup and login work")

    created = client.post(
        f"{BASE}/users",
        headers=headers,
        json={"username": ANALYST_USER, "password": ANALYST_PASS, "role": "analyst", "full_name": "E2E Analyst"},
    )
    check(created.status_code in (201, 409), "admin can create an analyst user", created.text)
    analyst = login(client, ANALYST_USER, ANALYST_PASS)
    check(analyst["user"]["role"] == "analyst", "analyst login works")
    denied = client.patch(
        f"{BASE}/settings",
        headers=analyst["headers"],
        json={"patch": {"alert_min_risk": 10}},
    )
    check(denied.status_code == 403, "analyst cannot change system settings (admin-only action rejected)", f"{denied.status_code} {denied.text}")

    # -------------------------------------------------------------------- dataset
    ds_resp = client.post(
        f"{BASE}/datasets/synthetic",
        headers=headers,
        json={"n": 900, "seed": 7, "name": "E2E synthetic dataset", "description": "Created by verify_live_e2e.py"},
    )
    check(ds_resp.status_code == 201, "synthetic dataset creation works", ds_resp.text)
    dataset = ds_resp.json()["dataset"]
    check(dataset["row_count"] == 900 and dataset["feature_count"] == 23, "dataset validated with expected rows/features", str(dataset)[:300])
    denied_train = client.post(
        f"{BASE}/training",
        headers=analyst["headers"],
        json={"dataset_id": dataset["id"], "algorithm": "random_forest", "hyperparameters": {}},
    )
    check(denied_train.status_code == 403, "analyst cannot start model training (admin-only action rejected)", f"{denied_train.status_code} {denied_train.text}")
    denied_delete = client.delete(f"{BASE}/datasets/{dataset['id']}", headers=analyst["headers"])
    check(denied_delete.status_code == 403, "analyst cannot delete datasets (admin-only action rejected)", f"{denied_delete.status_code} {denied_delete.text}")

    # --------------------------------------------------------- training/activation
    train_resp = client.post(
        f"{BASE}/training",
        headers=headers,
        json={
            "dataset_id": dataset["id"],
            "algorithm": "random_forest",
            "hyperparameters": {"n_estimators": 30, "max_depth": 14, "min_samples_leaf": 1},
        },
    )
    check(train_resp.status_code == 202, "training job accepted (202)", train_resp.text)
    run_id = train_resp.json()["run"]["id"]
    deadline = time.time() + 240
    run: dict[str, Any] = {}
    while time.time() < deadline:
        run = client.get(f"{BASE}/training/{run_id}", headers=headers).json()["run"]
        if run["status"] in ("completed", "failed"):
            break
        time.sleep(0.5)
    check(run.get("status") == "completed", "training completes with a real model", str(run)[:400])
    model_id = run.get("model_id")
    detail = client.get(f"{BASE}/models/{model_id}", headers=headers)
    model = detail.json()["model"]
    metrics = model["metrics"]
    check(
        all(isinstance(metrics.get(k), (int, float)) and 0.0 <= metrics[k] <= 1.0 for k in ("accuracy", "f1_macro", "recall_binary", "false_positive_rate")),
        "model has measured test metrics in [0,1]",
        str(metrics)[:300],
    )
    check(model.get("inference_latency_ms", 0) > 0 and model.get("training_duration_seconds", 0) > 0, "latency and training duration are measured")
    act = client.post(f"{BASE}/models/{model_id}/activate", headers=headers)
    check(act.status_code == 200 and act.json()["model"]["is_active"] is True, "model activation works", act.text)

    # ----------------------------------------------------------------- simulation
    sim_resp = client.post(
        f"{BASE}/simulation/run",
        headers=headers,
        json={"scenario": "guided_demo", "records": 90, "duration_seconds": 20, "rate_per_second": 60, "seed": 42, "benign_ratio": 0.6},
    )
    check(sim_resp.status_code == 202, "bounded synthetic simulation accepted", sim_resp.text)
    sim_id = sim_resp.json()["run"]["id"]
    deadline = time.time() + 90
    sim: dict[str, Any] = {}
    while time.time() < deadline:
        sim = client.get(f"{BASE}/simulation/runs/{sim_id}", headers=headers).json()["run"]
        if sim["status"] in ("completed", "failed"):
            break
        time.sleep(0.5)
    check(sim.get("status") == "completed", "simulation run completes", str(sim)[:400])
    check(sim.get("flows_processed", 0) == 90, "all simulated records were processed by the detection pipeline", str(sim.get("flows_processed")))
    check(sim.get("benign_count", 0) > 0 and (sim.get("suspicious_count", 0) + sim.get("malicious_count", 0)) > 0, "simulation produced benign and suspicious/malicious detections")

    # ------------------------------------------------------- flows/alerts/dashboard
    alerts_resp = client.get(f"{BASE}/alerts", headers=headers, params={"page_size": 50})
    alerts = alerts_resp.json().get("items", [])
    check(alerts_resp.status_code == 200 and len(alerts) > 0, "alerts were generated and persisted from detections")
    check(all(a.get("source") == "synthetic_simulation" for a in alerts), "alerts carry the synthetic_simulation source label")

    traffic = client.get(f"{BASE}/traffic", headers=headers, params={"page_size": 5}).json()
    check(traffic.get("total", 0) >= 90, "persisted flows are queryable via /traffic")
    overview = client.get(f"{BASE}/dashboard/overview", headers=headers)
    check(overview.status_code == 200 and overview.json().get("flows", {}).get("total", 0) >= 90, "dashboard overview reports stored flow totals", str(overview.text)[:300])

    # ----------------------------------------------------------- alert triage
    if alerts:
        alert_id = alerts[0]["id"]
        upd = client.patch(f"{BASE}/alerts/{alert_id}", headers=headers, json={"status": "investigating"})
        check(upd.status_code == 200, "alert status update works", upd.text)
        note = client.post(f"{BASE}/alerts/{alert_id}/notes", headers=headers, json={"note": "E2E triage note"})
        check(note.status_code == 201, "alert note is stored", note.text)

        # --------------------------------------------------------------- incident
        inc_resp = client.post(
            f"{BASE}/incidents",
            headers=headers,
            json={"title": INCIDENT_TITLE, "description": "Created by verify_live_e2e.py", "severity": "medium", "alert_ids": [alert_id]},
        )
        check(inc_resp.status_code == 201, "incident can be created from an alert", inc_resp.text)
        incident = inc_resp.json()["incident"]
        inc_id = incident["id"]
        check(any(a["id"] == alert_id for a in incident.get("alerts", [])), "incident links the selected alert")
        patched = client.patch(f"{BASE}/incidents/{inc_id}", headers=headers, json={"status": "investigating"})
        check(patched.status_code == 200 and patched.json()["incident"]["status"] == "investigating", "incident status transition works", patched.text)
        inc_note = client.post(f"{BASE}/incidents/{inc_id}/notes", headers=headers, json={"note": "Investigated E2E alert; evidence reviewed."})
        check(inc_note.status_code == 201, "incident note is stored", inc_note.text)
        inc_detail = client.get(f"{BASE}/incidents/{inc_id}", headers=headers).json()["incident"]
        check(any(e.get("event_type") == "status_changed" for e in inc_detail.get("events", [])), "incident timeline records the transition")

    # -------------------------------------------------------------------- reports
    pdf_resp = client.post(f"{BASE}/reports", headers=headers, json={"type": "executive", "format": "pdf", "hours": 24})
    check(pdf_resp.status_code == 201, "PDF report generated", pdf_resp.text)
    pdf_id = pdf_resp.json()["report"]["id"]
    pdf_dl = client.get(f"{BASE}/reports/{pdf_id}/download", headers=headers)
    check(pdf_dl.status_code == 200 and pdf_dl.content[:4] == b"%PDF", "PDF report downloads with valid PDF header")
    csv_resp = client.post(f"{BASE}/reports", headers=headers, json={"type": "threat", "format": "csv", "hours": 24})
    check(csv_resp.status_code == 201, "CSV report generated", csv_resp.text)
    csv_id = csv_resp.json()["report"]["id"]
    csv_dl = client.get(f"{BASE}/reports/{csv_id}/download", headers=headers)
    check(csv_dl.status_code == 200 and "text/csv" in csv_dl.headers.get("content-type", "") and len(csv_dl.content) > 20, "CSV report downloads")
    for extra_type in ("traffic", "simulation", "capture"):
        extra_resp = client.post(f"{BASE}/reports", headers=headers, json={"type": extra_type, "format": "pdf", "hours": 24})
        extra_ok = extra_resp.status_code == 201
        if extra_ok:
            extra_id = extra_resp.json()["report"]["id"]
            extra_dl = client.get(f"{BASE}/reports/{extra_id}/download", headers=headers)
            extra_ok = extra_dl.status_code == 200 and extra_dl.content[:4] == b"%PDF"
        check(extra_ok, f"{extra_type} PDF report generated and downloadable", extra_resp.text[:200])

    # ----------------------------------------------------------------------- PCAP
    pcap_bytes = build_scan_pcap()
    pcap_resp = client.post(
        f"{BASE}/pcap/analyze",
        headers=headers,
        files={"file": ("e2e_scan.pcap", pcap_bytes, "application/vnd.tcpdump.pcap")},
    )
    check(pcap_resp.status_code == 201, "PCAP analysis accepted", pcap_resp.text)
    analysis = pcap_resp.json().get("analysis", {})
    verdict_total = sum((analysis.get("verdicts") or {}).values())
    check(analysis.get("flows_extracted", 0) >= 2 and verdict_total >= 2, "PCAP packets aggregated into flows and processed", str(analysis)[:400])
    pcap_alerts = client.get(f"{BASE}/alerts", headers=headers, params={"page_size": 100}).json().get("items", [])
    check(any(a.get("source") == "pcap_analysis" for a in pcap_alerts), "PCAP analysis alerts carry the pcap_analysis source label")
    bad_pcap = client.post(
        f"{BASE}/pcap/analyze",
        headers=headers,
        files={"file": ("broken.pcap", b"not a pcap file at all", "application/octet-stream")},
    )
    check(bad_pcap.status_code == 400, "invalid PCAP upload fails gracefully with 400")

    # ----------------------------------------------------- live capture preflight
    cap = client.get(f"{BASE}/capture/status", headers=headers)
    check(cap.status_code == 200 and "preflight" in cap.json(), "capture status/preflight endpoint responds")
    pref = cap.json().get("preflight", {})
    print(f"[info] live capture preflight: available={pref.get('available')} npcap_installed={pref.get('npcap_installed')} reason={pref.get('reason')}")

    # --------------------------------------------------------------- health/audit
    sys_health = client.get(f"{BASE}/system/health", headers=headers)
    check(sys_health.status_code == 200 and sys_health.json().get("database", {}).get("ok") is True, "system health reports database connectivity")
    logs = client.get(f"{BASE}/logs/audit", headers=headers)
    check(logs.status_code == 200 and logs.json().get("total", 0) > 0, "audit log records activity")


def phase_persistence(client: httpx.Client) -> None:
    wait_for_health(client)
    admin = login(client, ADMIN_USER, ADMIN_PASS)
    headers = admin["headers"]
    check(admin["user"]["role"] == "admin", "admin account persists across server restart")
    listing = client.get(f"{BASE}/incidents", headers=headers, params={"search": INCIDENT_TITLE}).json()
    items = listing.get("items", [])
    check(len(items) >= 1 and items[0]["title"] == INCIDENT_TITLE, "incident persists across server restart", str(listing)[:300])
    if items:
        detail = client.get(f"{BASE}/incidents/{items[0]['id']}", headers=headers).json()["incident"]
        check(detail.get("status") == "investigating", "incident status persists across server restart", str(detail.get("status")))
        notes = detail.get("notes", [])
        check(any("Investigated E2E alert" in str(n.get("note", "")) for n in notes), "incident notes persist across server restart")
    models = client.get(f"{BASE}/models", headers=headers).json()
    check(bool(models.get("active", {}).get("available")), "active model persists across server restart")
    alerts = client.get(f"{BASE}/alerts", headers=headers, params={"page_size": 1}).json()
    check(alerts.get("total", 0) > 0, "alerts persist across server restart")


def main() -> int:
    parser = argparse.ArgumentParser(description="NIDS Sentinel live end-to-end verification")
    parser.add_argument("--phase", choices=("full", "persistence"), default="full")
    args = parser.parse_args()
    with httpx.Client(timeout=60.0) as client:
        if args.phase == "full":
            phase_full(client)
        else:
            phase_persistence(client)
    print()
    if failures:
        print(f"RESULT: FAILED ({len(failures)} check(s)): " + "; ".join(failures))
        return 1
    print(f"RESULT: ALL CHECKS PASSED ({args.phase} phase)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
