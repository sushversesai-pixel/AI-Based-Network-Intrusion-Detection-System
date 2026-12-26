"""Dashboard, topology and report-generation tests backed by persisted analysis data."""
from __future__ import annotations

import csv
import io

from tests.conftest import API


# ---------------------------------------------------------------------------
# Dashboard
# ---------------------------------------------------------------------------
def test_dashboard_overview_reflects_persisted_data(client, admin, trained_model, synthetic_analysis):
    headers = admin["headers"]
    resp = client.get(f"{API}/dashboard/overview", headers=headers)
    assert resp.status_code == 200, resp.text
    d = resp.json()

    flows = d["flows"]
    assert d["data_present"] is True
    assert flows["total"] >= 900
    assert sum(flows["verdict_total"].values()) == flows["total"]
    assert sum(flows["verdict_24h"].values()) == flows["last_24h"] <= flows["total"]
    sources = {s["source"]: s["count"] for s in flows["by_source"]}
    assert sources.get("dataset_analysis", 0) >= 900
    assert "illegal" not in sources
    assert flows["last_flow_at"] is not None

    alerts = d["alerts"]
    assert alerts["total"] == sum(alerts["by_status"].values())
    assert alerts["open_total"] == sum(alerts["open_by_severity"].values())
    assert alerts["total"] >= 1 and alerts["last_alert_at"] is not None
    assert alerts["open_high_or_critical"] <= alerts["open_total"]

    assert d["incidents"]["total"] == sum(d["incidents"][s] for s in ("open", "investigating", "contained", "resolved", "closed"))
    assert d["model"]["id"] == trained_model["id"]
    assert d["latest_model"]["id"] == trained_model["id"] and d["latest_model"]["is_active"] is True
    assert d["monitoring_mode"]["mode"] == "idle"
    assert d["simulation"]["active"] is False
    assert d["capture"]["status"] in ("idle", "completed", "failed")
    assert isinstance(d["capture_enabled_in_settings"], bool)

    # Charts/lists contain only persisted data shapes.
    assert isinstance(d["recent_flows"], list) and 1 <= len(d["recent_flows"]) <= 8
    rf = d["recent_flows"][0]
    assert {"id", "timestamp", "source", "src_ip", "dst_ip", "verdict", "risk_score"} <= set(rf)
    assert isinstance(d["recent_alerts"], list) and 1 <= len(d["recent_alerts"]) <= 6
    assert isinstance(d["top_categories_7d"], list)
    assert all({"category", "count"} <= set(c) for c in d["top_categories_7d"])
    # Dataset placeholder rows never appear as a "source host" or "flagged port" statistic.
    assert all(s["src_ip"] != "dataset" for s in d["top_sources_7d"])
    assert all(p["dst_port"] != 0 for p in d["top_flagged_ports_24h"])

    # Unauthenticated access is refused; analysts may read the dashboard.
    assert client.get(f"{API}/dashboard/overview").status_code == 401


def test_dashboard_timeseries_buckets_sum_to_rows(client, admin, synthetic_analysis):
    headers = admin["headers"]
    resp = client.get(f"{API}/dashboard/timeseries", headers=headers, params={"hours": 24})
    assert resp.status_code == 200, resp.text
    ts = resp.json()
    assert ts["hours"] == 24 and ts["bucket_minutes"] == 30
    assert ts["rows_considered"] >= 900
    assert ts["truncated"] is False
    points = ts["points"]
    assert len(points) >= 48
    assert sum(p["total"] for p in points) == ts["rows_considered"]
    for p in points:
        assert p["total"] == p["benign"] + p["suspicious"] + p["malicious"]
        assert p["t"].endswith("+00:00")
    # Recent dataset-analysis flows are inside the current buckets, not offset by the local timezone.
    assert any(p["total"] > 0 for p in points[-3:]), "recent flows must fall into the latest time buckets"

    one = client.get(f"{API}/dashboard/timeseries", headers=headers, params={"hours": 1}).json()
    assert one["bucket_minutes"] == 1 and len(one["points"]) <= 62
    week = client.get(f"{API}/dashboard/timeseries", headers=headers, params={"hours": 168}).json()
    assert week["bucket_minutes"] == 120

    assert client.get(f"{API}/dashboard/timeseries", headers=headers, params={"hours": 0}).status_code == 422
    assert client.get(f"{API}/dashboard/timeseries", headers=headers, params={"hours": 721}).status_code == 422
    assert client.get(f"{API}/dashboard/timeseries").status_code == 401


# ---------------------------------------------------------------------------
# Topology
# ---------------------------------------------------------------------------
def test_topology_only_uses_real_persisted_endpoints(client, admin):
    headers = admin["headers"]
    resp = client.get(f"{API}/topology", headers=headers, params={"hours": 24})
    assert resp.status_code == 200, resp.text
    topo = resp.json()
    assert {"nodes", "edges", "stats", "sources", "sources_included", "excluded_sources_note"} <= set(topo)
    assert topo["window_hours"] == 24 and topo["source_filter"] is None
    assert "live_capture" in topo["sources"]
    stats = topo["stats"]
    assert stats["nodes"] == len(topo["nodes"]) and stats["edges"] == len(topo["edges"])
    assert stats["flows_considered"] == sum(n["inbound_flows"] for n in topo["nodes"])
    # CSV/dataset placeholder rows ("dataset" -> "dataset") are never plotted.
    ids = {n["id"] for n in topo["nodes"]}
    assert "dataset" not in ids
    assert all(n["id"] for n in topo["nodes"])
    for node in topo["nodes"]:
        assert node["role"] in ("internal", "external", "loopback")
        assert node["flows"] == node["outbound_flows"] + node["inbound_flows"]
        assert node["flows"] == node["benign"] + node["suspicious"] + node["malicious"]
    for edge in topo["edges"]:
        assert edge["source"] in ids and edge["target"] in ids
        assert edge["flows"] == edge["benign"] + edge["suspicious"] + edge["malicious"] >= 1
        assert isinstance(edge["protocols"], list) and isinstance(edge["sources"], list)
        assert stats["flows_considered"] >= edge["flows"]

    # Unknown filters fall back to "all sources"; invalid windows are rejected.
    fallback = client.get(f"{API}/topology", headers=headers, params={"source": "not-a-source"}).json()
    assert fallback["source_filter"] is None
    assert client.get(f"{API}/topology", headers=headers, params={"hours": 0}).status_code == 422
    assert client.get(f"{API}/topology", headers=headers, params={"hours": 721}).status_code == 422
    # Dataset analysis flows alone produce no topology nodes; the empty state is honest.
    only_dataset = client.get(f"{API}/topology", headers=headers, params={"source": "synthetic_simulation"}).json()
    assert only_dataset["source_filter"] == "synthetic_simulation"
    assert all(e["sources"] == ["synthetic_simulation"] for e in only_dataset["edges"])
    assert client.get(f"{API}/topology").status_code == 401


# ---------------------------------------------------------------------------
# Reports
# ---------------------------------------------------------------------------
def test_reports_generate_all_types_download_and_delete(client, admin, analyst, trained_model, synthetic_analysis):
    headers = admin["headers"]
    meta = client.get(f"{API}/reports/meta", headers=headers)
    assert meta.status_code == 200
    meta_data = meta.json()
    assert [t["key"] for t in meta_data["types"]] == ["executive", "traffic", "threat", "incidents", "model", "simulation", "capture", "audit"]
    assert meta_data["formats"] == ["pdf", "csv"]
    assert all(t["label"] and t["description"] for t in meta_data["types"])
    assert "locally" in meta_data["disclaimer"]

    # Validation errors.
    assert client.post(f"{API}/reports", headers=headers, json={"type": "bogus"}).status_code == 422
    assert client.post(f"{API}/reports", headers=headers, json={"type": "executive", "format": "docx"}).status_code == 422
    assert client.post(f"{API}/reports", headers=headers, json={"type": "executive", "hours": 0}).status_code == 422
    assert client.post(f"{API}/reports", headers=headers, json={"type": "executive", "hours": 5000}).status_code == 422
    assert client.post(f"{API}/reports", json={"type": "executive"}).status_code == 401

    created: list[dict] = []
    # Every report type works as CSV (fast, deterministic content).
    for report_type in ("executive", "traffic", "threat", "incidents", "model", "simulation", "capture", "audit"):
        resp = client.post(f"{API}/reports", headers=headers, json={"type": report_type, "format": "csv", "hours": 24})
        assert resp.status_code == 201, (report_type, resp.text)
        rep = resp.json()["report"]
        assert rep["id"].startswith("REP-") and rep["type"] == report_type and rep["format"] == "csv"
        assert rep["file_size_bytes"] > 20 and rep["summary"]
        assert rep["parameters"]["hours"] == 24
        assert rep["created_by"] == admin["username"]
        assert rep["time_from"] and rep["time_to"] and rep["time_from"] < rep["time_to"]
        assert "file_path" not in rep
        created.append(rep)

    # PDFs exercise the ReportLab renderer for a data-heavy and a model-focused report.
    for report_type in ("executive", "model"):
        resp = client.post(
            f"{API}/reports",
            headers=analyst["headers"],
            json={"type": report_type, "format": "pdf", "hours": 24, "title": f"  Analyst {report_type} brief  "},
        )
        assert resp.status_code == 201, (report_type, resp.text)
        rep = resp.json()["report"]
        assert rep["format"] == "pdf" and rep["title"] == f"Analyst {report_type} brief"
        assert rep["file_size_bytes"] > 1500, "PDF should contain a real rendered document"
        assert rep["created_by"] == analyst["username"]
        created.append(rep)

    # CSV download content: BOM + header + real rows from the synthetic analysis.
    threat = next(r for r in created if r["type"] == "threat" and r["format"] == "csv")
    dl = client.get(f"{API}/reports/{threat['id']}/download", headers=analyst["headers"])
    assert dl.status_code == 200, dl.text
    assert dl.headers["content-type"].startswith("text/csv")
    assert "attachment" in dl.headers["content-disposition"] and threat["id"] in dl.headers["content-disposition"]
    assert dl.headers["cache-control"] == "no-store"
    assert dl.content.startswith(b"\xef\xbb\xbf")
    rows = list(csv.reader(io.StringIO(dl.content.decode("utf-8-sig"))))
    assert rows[0][0] == "alert_id" and "risk_score" in rows[0]
    assert len(rows) >= 2, "threat CSV should list the persisted alerts"
    assert any(r[0].startswith("ALT-") for r in rows[1:])
    assert dl.headers.get("content-length") == str(threat["file_size_bytes"])

    model_csv = next(r for r in created if r["type"] == "model" and r["format"] == "csv")
    model_rows = list(csv.reader(io.StringIO(client.get(f"{API}/reports/{model_csv['id']}/download", headers=headers).content.decode("utf-8-sig"))))
    assert model_rows[0][0] == "model_id" and len(model_rows) >= 2
    assert model_rows[0][7] == "accuracy"

    exec_csv = next(r for r in created if r["type"] == "executive" and r["format"] == "csv")
    exec_rows = list(csv.reader(io.StringIO(client.get(f"{API}/reports/{exec_csv['id']}/download", headers=headers).content.decode("utf-8-sig"))))
    assert exec_rows[0] == ["metric", "value"] and len(exec_rows) > 5

    # PDF download content.
    pdf = next(r for r in created if r["type"] == "executive" and r["format"] == "pdf")
    pdf_dl = client.get(f"{API}/reports/{pdf['id']}/download", headers=headers)
    assert pdf_dl.status_code == 200
    assert pdf_dl.headers["content-type"] == "application/pdf"
    assert ".pdf" in pdf_dl.headers["content-disposition"]
    assert pdf_dl.content.startswith(b"%PDF-") and b"%%EOF" in pdf_dl.content[-2048:]
    assert len(pdf_dl.content) == pdf["file_size_bytes"]

    # Listing supports type filtering and pagination.
    listing = client.get(f"{API}/reports", headers=headers, params={"page_size": 100}).json()
    ids = {r["id"] for r in listing["items"]}
    assert {r["id"] for r in created} <= ids
    assert listing["total"] >= len(created)
    only_pdf = client.get(f"{API}/reports", headers=headers, params={"type": "model", "page_size": 100}).json()
    assert only_pdf["total"] >= 1 and all(r["type"] == "model" for r in only_pdf["items"])
    assert client.get(f"{API}/reports", headers=headers, params={"page_size": 0}).status_code == 422
    assert client.get(f"{API}/reports/REP-missing/download", headers=headers).status_code == 404
    assert client.get(f"{API}/reports/REP-missing/download").status_code == 401

    # Audit trail of report actions.
    logs = client.get(f"{API}/logs/audit", headers=headers, params={"search": threat["id"], "page_size": 50}).json()
    actions = {item["action"] for item in logs["items"]}
    assert {"report.generated", "report.downloaded"} <= actions

    # Deletion is admin-only and removes both the record and the file.
    assert client.delete(f"{API}/reports/{threat['id']}", headers=analyst["headers"]).status_code == 403
    assert client.delete(f"{API}/reports/{threat['id']}", headers=headers).status_code == 200
    assert client.delete(f"{API}/reports/{threat['id']}", headers=headers).status_code == 404
    assert client.get(f"{API}/reports/{threat['id']}/download", headers=headers).status_code == 404
    logs = client.get(f"{API}/logs/audit", headers=headers, params={"search": threat["id"], "page_size": 50}).json()
    assert "report.deleted" in {item["action"] for item in logs["items"]}

    # Clean up the remaining generated reports.
    for rep in created:
        if rep["id"] != threat["id"]:
            assert client.delete(f"{API}/reports/{rep['id']}", headers=headers).status_code == 200
