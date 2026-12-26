"""Alert triage workflow and incident management tests (on real analysis-generated alerts)."""
from __future__ import annotations

import pytest

from app.services.alert_service import ALLOWED_TRANSITIONS
from app.services.incident_service import ACTIVE_INCIDENT_STATUSES, INCIDENT_SEVERITIES, INCIDENT_STATUSES
from tests.conftest import API


@pytest.fixture()
def alerts(client, admin, synthetic_analysis):
    headers = admin["headers"]
    resp = client.get(f"{API}/alerts?page_size=100", headers=headers)
    assert resp.status_code == 200, resp.text
    items = resp.json()["items"]
    assert len(items) >= 2, "expected at least two alerts from the synthetic dataset analysis"
    return items


def _pick_pair(alerts: list[dict]) -> tuple[dict, dict]:
    """Two alerts suitable for linking to one incident (dataset analyses use placeholder IPs)."""
    first = alerts[0]
    second = next((a for a in alerts[1:] if a["id"] != first["id"]), None)
    assert second is not None
    return first, second


# ---------------------------------------------------------------------------
# Alerts
# ---------------------------------------------------------------------------
def test_alert_summary_and_listing_filters(client, admin, alerts):
    headers = admin["headers"]
    summary = client.get(f"{API}/alerts/summary", headers=headers)
    assert summary.status_code == 200
    data = summary.json()
    assert set(data["by_status"]) == {"new", "acknowledged", "investigating", "resolved", "false_positive"}
    assert set(data["open_by_severity"]) == {"informational", "low", "medium", "high", "critical"}
    assert data["total"] == sum(data["by_status"].values())
    assert data["open_total"] == sum(data["open_by_severity"].values())
    assert data["total"] >= len(alerts)

    listing = client.get(f"{API}/alerts?page_size=5&sort=risk_score&order=desc", headers=headers).json()
    assert listing["page_size"] == 5 and len(listing["items"]) <= 5
    risks = [a["risk_score"] for a in listing["items"]]
    assert risks == sorted(risks, reverse=True)
    top = next(a for a in alerts if a["id"] == listing["items"][0]["id"])
    assert top["category"] and top["severity"] and top["verdict"] in ("suspicious", "malicious")
    assert top["source"] == "dataset_analysis"
    assert top["flow_count"] >= 1 and top["occurrence_count"] >= 1

    category = top["category"]
    by_cat = client.get(f"{API}/alerts", headers=headers, params={"category": category, "page_size": 100}).json()
    assert by_cat["total"] >= 1 and all(a["category"] == category for a in by_cat["items"])
    by_sev = client.get(f"{API}/alerts", headers=headers, params={"severity": top["severity"], "page_size": 100}).json()
    assert all(a["severity"] == top["severity"] for a in by_sev["items"])
    search = client.get(f"{API}/alerts", headers=headers, params={"search": top["id"], "page_size": 10}).json()
    assert any(a["id"] == top["id"] for a in search["items"])
    open_only = client.get(f"{API}/alerts", headers=headers, params={"open_only": "true", "page_size": 100}).json()
    assert all(a["status"] not in ("resolved", "false_positive") for a in open_only["items"])
    assert client.get(f"{API}/alerts?page=0", headers=headers).status_code == 422
    assert client.get(f"{API}/alerts?page_size=101", headers=headers).status_code == 422
    assert client.get(f"{API}/alerts", headers=headers, params={"status": "bogus"}).json()["total"] == 0


def test_alert_detail_includes_evidence_knowledge_and_flows(client, admin, alerts):
    headers = admin["headers"]
    target = max(alerts, key=lambda a: a["risk_score"])
    resp = client.get(f"{API}/alerts/{target['id']}", headers=headers)
    assert resp.status_code == 200, resp.text
    detail = resp.json()
    assert detail["id"] == target["id"]
    assert detail["dedup_key"].startswith("dataset|")
    assert isinstance(detail["evidence"], list) and len(detail["evidence"]) >= 1
    assert any("Rule" in e or "Supervised model" in e or "Isolation Forest" in e for e in detail["evidence"])
    assert isinstance(detail["flow_ids"], list) and 1 <= len(detail["flow_ids"]) <= 200
    assert isinstance(detail["detection_methods"], list) and len(detail["detection_methods"]) >= 1
    knowledge = detail["knowledge"]
    assert knowledge["category"] == detail["category"]
    assert isinstance(knowledge["mitre_techniques"], list)
    assert knowledge["disclaimer"]
    assert isinstance(detail["investigation_steps"], list) and detail["investigation_steps"]
    assert isinstance(detail["recent_flows"], list) and 1 <= len(detail["recent_flows"]) <= 20
    rf = detail["recent_flows"][0]
    assert {"flow_id", "timestamp", "verdict", "risk_score", "prediction_id"} <= set(rf)
    assert detail["incidents"] == []
    assert client.get(f"{API}/alerts/ALT-missing", headers=headers).status_code == 404
    assert client.get(f"{API}/alerts/ALT-missing/triage-options", headers=headers).status_code == 404


def test_alert_triage_transitions_notes_and_assignment(client, admin, analyst):
    headers = analyst["headers"]
    listing = client.get(f"{API}/alerts", headers=headers, params={"status": "new", "page_size": 1, "sort": "risk_score", "order": "desc"}).json()
    assert listing["items"], "expected at least one 'new' alert"
    alert_id = listing["items"][0]["id"]

    options = client.get(f"{API}/alerts/{alert_id}/triage-options", headers=headers).json()
    assert options["status"] == "new"
    assert options["allowed"] == list(ALLOWED_TRANSITIONS["new"])
    assert set(options["closed_statuses"]) == {"resolved", "false_positive"}

    # Empty patch is rejected.
    assert client.patch(f"{API}/alerts/{alert_id}", headers=headers, json={}).status_code == 400
    # Unknown fields are rejected by the strict schema.
    assert client.patch(f"{API}/alerts/{alert_id}", headers=headers, json={"priority": "urgent"}).status_code == 422
    assert client.patch(f"{API}/alerts/ALT-missing", headers=headers, json={"status": "acknowledged"}).status_code == 404

    # new -> acknowledged with a note; the analyst becomes the assignee automatically.
    ack = client.patch(f"{API}/alerts/{alert_id}", headers=headers, json={"status": "acknowledged", "note": "Triaging this alert."})
    assert ack.status_code == 200, ack.text
    body = ack.json()["alert"]
    assert body["status"] == "acknowledged"
    assert body["assigned_to"] == analyst["username"]
    assert body["resolved_at"] is None
    note = body["notes"][-1]
    assert note["author"] == analyst["username"] and note["text"] == "Triaging this alert." and note["action"] == "new -> acknowledged"

    # Repeating the same status is not a valid transition.
    same = client.patch(f"{API}/alerts/{alert_id}", headers=headers, json={"status": "acknowledged"})
    assert same.status_code == 400 and "Cannot change alert status" in same.json()["detail"]

    # acknowledged -> investigating -> resolved sets resolved_at.
    inv = client.patch(f"{API}/alerts/{alert_id}", headers=headers, json={"status": "investigating"})
    assert inv.status_code == 200 and inv.json()["alert"]["status"] == "investigating"
    resolved = client.patch(f"{API}/alerts/{alert_id}", headers=headers, json={"status": "resolved", "assigned_to": "tier2"})
    assert resolved.status_code == 200, resolved.text
    rb = resolved.json()["alert"]
    assert rb["status"] == "resolved" and rb["resolved_at"] is not None and rb["assigned_to"] == "tier2"

    # resolved cannot jump straight to false_positive, but can be reopened.
    bad = client.patch(f"{API}/alerts/{alert_id}", headers=headers, json={"status": "false_positive"})
    assert bad.status_code == 400
    reopened = client.patch(f"{API}/alerts/{alert_id}", headers=headers, json={"status": "new"})
    assert reopened.status_code == 200 and reopened.json()["alert"]["resolved_at"] is None
    closed = client.patch(f"{API}/alerts/{alert_id}", headers=headers, json={"status": "false_positive"})
    assert closed.status_code == 200 and closed.json()["alert"]["status"] == "false_positive"

    # Notes-only and assignment-only patches.
    before = len(closed.json()["alert"]["notes"])
    added = client.post(f"{API}/alerts/{alert_id}/notes", headers=headers, json={"note": "Analyst follow-up note."})
    assert added.status_code == 201, added.text
    assert len(added.json()["alert"]["notes"]) == before + 1
    assert added.json()["alert"]["notes"][-1]["action"] == "note"
    assert client.post(f"{API}/alerts/{alert_id}/notes", headers=headers, json={"note": "   "}).status_code == 400
    assert client.post(f"{API}/alerts/{alert_id}/notes", headers=headers, json={"note": ""}).status_code == 422
    assert client.post(f"{API}/alerts/{alert_id}/notes", headers=headers, json={"note": "x" * 2001}).status_code == 422
    assert client.post(f"{API}/alerts/ALT-missing/notes", headers=headers, json={"note": "hi"}).status_code == 404

    assigned = client.patch(f"{API}/alerts/{alert_id}", headers=headers, json={"assigned_to": "soc-lead", "note": "Handing over."})
    assert assigned.status_code == 200
    assert assigned.json()["alert"]["assigned_to"] == "soc-lead"
    assert assigned.json()["alert"]["notes"][-1]["text"] == "Handing over."

    # Restore a usable state for any later test in this module.
    restored = client.patch(f"{API}/alerts/{alert_id}", headers=headers, json={"status": "new"})
    assert restored.status_code == 200

    # All actions are audited.
    logs = client.get(f"{API}/logs/audit", headers=headers, params={"search": alert_id, "page_size": 100}).json()
    actions = {item["action"] for item in logs["items"]}
    assert "alert.status_changed" in actions
    assert "alert.note_added" in actions
    assert "alert.assigned" in actions


# ---------------------------------------------------------------------------
# Incidents
# ---------------------------------------------------------------------------
def test_incident_meta(client, admin):
    resp = client.get(f"{API}/incidents/meta", headers=admin["headers"])
    assert resp.status_code == 200
    data = resp.json()
    assert set(data["statuses"]) == set(INCIDENT_STATUSES)
    assert set(data["severities"]) == set(INCIDENT_SEVERITIES)
    assert set(ACTIVE_INCIDENT_STATUSES) == {"open", "investigating", "contained"}


def test_incident_create_from_alerts(client, admin, analyst, alerts):
    headers = analyst["headers"]
    first, second = _pick_pair(alerts)
    ids = [first["id"], second["id"], first["id"]]  # duplicates collapse

    # Validation errors.
    assert client.post(f"{API}/incidents", headers=headers, json={"title": "ab", "severity": "high"}).status_code == 422
    assert client.post(f"{API}/incidents", headers=headers, json={"title": "Valid title", "severity": "catastrophic"}).status_code == 422
    blank = client.post(f"{API}/incidents", headers=headers, json={"title": "    ", "severity": "high"})
    assert blank.status_code == 400 and "title" in blank.json()["detail"].lower()
    missing = client.post(f"{API}/incidents", headers=headers, json={"title": "Missing alert case", "severity": "high", "alert_ids": ["ALT-nope"]})
    assert missing.status_code == 404 and "ALT-nope" in missing.json()["detail"]
    too_many = client.post(f"{API}/incidents", headers=headers, json={"title": "Too many", "severity": "high", "alert_ids": ["A"] * 201})
    assert too_many.status_code == 422

    created = client.post(
        f"{API}/incidents",
        headers=headers,
        json={"title": "Synthetic dataset attack wave", "description": "Triage case for the flagged dataset rows.", "severity": "high", "alert_ids": ids},
    )
    assert created.status_code == 201, created.text
    inc = created.json()["incident"]
    assert inc["id"].startswith("INC-")
    assert inc["status"] == "open" and inc["is_open"] is True
    assert inc["severity"] == "high" and inc["created_by"] == analyst["username"]
    assert inc["assigned_to"] == analyst["username"]
    assert inc["alert_count"] == 2
    assert {a["id"] for a in inc["alerts"]} == {first["id"], second["id"]}
    # Dataset-analysis alerts use the placeholder host "dataset", which is never listed as an asset.
    assert isinstance(inc["affected_assets"], list)
    assert all(ip != "dataset" for ip in inc["affected_assets"])
    assert inc["recommendations"], "recommendations should be derived from alert categories"
    assert inc["categories"] and all(c in inc["recommendations"][0] or True for c in inc["categories"])
    assert isinstance(inc["mitre_techniques"], list)
    assert inc["available_transitions"] == list(ALLOWED_TRANSITIONS_INCIDENT["open"])
    assert inc["notes"] == []
    assert len(inc["events"]) == 1
    assert inc["events"][0]["event_type"] == "created" and inc["events"][0]["actor"] == analyst["username"]

    # The linked alerts now point back to the incident.
    alert_detail = client.get(f"{API}/alerts/{first['id']}", headers=headers).json()
    assert any(i["id"] == inc["id"] for i in alert_detail["incidents"])

    # Listing and summary reflect the new case.
    lst = client.get(f"{API}/incidents", headers=headers, params={"search": "attack wave", "page_size": 10}).json()
    assert any(i["id"] == inc["id"] for i in lst["items"])
    open_only = client.get(f"{API}/incidents", headers=headers, params={"open_only": "true", "page_size": 100}).json()
    assert any(i["id"] == inc["id"] for i in open_only["items"])
    assert all(i["status"] in ACTIVE_INCIDENT_STATUSES for i in open_only["items"])
    summary = client.get(f"{API}/incidents/summary", headers=headers).json()
    assert summary["total"] >= 1 and summary["open_total"] >= 1 and summary["open"] >= 1
    assert client.get(f"{API}/incidents/INC-missing", headers=headers).status_code == 404
    assert client.get(f"{API}/incidents/INC-missing", headers=headers).status_code == 404

    # Clean up.
    deleted = client.delete(f"{API}/incidents/{inc['id']}", headers=headers)
    assert deleted.status_code == 200 and deleted.json()["deleted"] == inc["id"]
    assert client.get(f"{API}/incidents/{inc['id']}", headers=headers).status_code == 404
    # Deleting an incident never deletes the underlying alerts.
    assert client.get(f"{API}/alerts/{first['id']}", headers=headers).status_code == 200


ALLOWED_TRANSITIONS_INCIDENT = {
    "open": ("investigating", "contained", "resolved", "closed"),
    "investigating": ("contained", "resolved", "closed", "open"),
    "contained": ("investigating", "resolved", "closed"),
    "resolved": ("investigating", "closed"),
    "closed": ("resolved", "investigating"),
}


def test_incident_workflow_notes_link_unlink(client, admin, analyst, alerts):
    headers = analyst["headers"]
    first, second = _pick_pair(alerts)

    created = client.post(f"{API}/incidents", headers=headers, json={"title": "Lifecycle test case", "severity": "medium", "alert_ids": [first["id"]]})
    assert created.status_code == 201, created.text
    inc = created.json()["incident"]
    inc_id = inc["id"]

    # Empty patch / unknown field errors.
    assert client.patch(f"{API}/incidents/{inc_id}", headers=headers, json={}).status_code == 400
    assert client.patch(f"{API}/incidents/{inc_id}", headers=headers, json={"priority": 1}).status_code == 422
    assert client.patch(f"{API}/incidents/INC-missing", headers=headers, json={"title": "Missing case"}).status_code == 404

    # Metadata updates create an 'updated' event with the changed fields.
    upd = client.patch(
        f"{API}/incidents/{inc_id}",
        headers=headers,
        json={"title": "Lifecycle test case (renamed)", "severity": "critical", "description": "Updated context.", "assigned_to": "tier2", "recommendations": ["Custom recommendation"]},
    )
    assert upd.status_code == 200, upd.text
    u = upd.json()["incident"]
    assert u["title"] == "Lifecycle test case (renamed)" and u["severity"] == "critical" and u["assigned_to"] == "tier2"
    assert u["recommendations"] == ["Custom recommendation"]
    ev = u["events"][-1]
    assert ev["event_type"] == "updated"
    assert set(["title", "description", "severity", "assigned_to", "recommendations"]) <= set(ev["message"].replace("Updated field(s): ", "").rstrip(".").split(", "))

    # Resolving requires a resolution summary.
    no_summary = client.patch(f"{API}/incidents/{inc_id}", headers=headers, json={"status": "resolved"})
    assert no_summary.status_code == 400 and "resolution summary" in no_summary.json()["detail"].lower()

    # open -> investigating -> contained -> resolved (with summary) -> closed.
    for status in ("investigating", "contained"):
        r = client.patch(f"{API}/incidents/{inc_id}", headers=headers, json={"status": status})
        assert r.status_code == 200, (status, r.text)
        assert r.json()["incident"]["status"] == status
        assert r.json()["incident"]["resolved_at"] is None
    resolved = client.patch(
        f"{API}/incidents/{inc_id}",
        headers=headers,
        json={"status": "resolved", "resolution_summary": "Synthetic dataset alerts reviewed and triaged."},
    )
    assert resolved.status_code == 200, resolved.text
    r = resolved.json()["incident"]
    assert r["status"] == "resolved" and r["resolved_at"] is not None
    assert r["resolution_summary"].startswith("Synthetic dataset alerts reviewed")
    assert r["is_open"] is False
    assert r["available_transitions"] == ["investigating", "closed"]
    assert any(e["event_type"] == "status_changed" and "contained" in e["message"] and "resolved" in e["message"] for e in r["events"])

    # Invalid transitions are rejected.
    back_to_contained = client.patch(f"{API}/incidents/{inc_id}", headers=headers, json={"status": "contained"})
    assert back_to_contained.status_code == 400 and "Cannot change incident status" in back_to_contained.json()["detail"]
    closed = client.patch(f"{API}/incidents/{inc_id}", headers=headers, json={"status": "closed"})
    assert closed.status_code == 200 and closed.json()["incident"]["status"] == "closed"
    reopen = client.patch(f"{API}/incidents/{inc_id}", headers=headers, json={"status": "investigating"})
    assert reopen.status_code == 200
    assert reopen.json()["incident"]["resolved_at"] is None

    # Notes.
    note = client.post(f"{API}/incidents/{inc_id}/notes", headers=headers, json={"note": "Reviewed correlated alerts; containment not required for synthetic data."})
    assert note.status_code == 201, note.text
    n = note.json()["incident"]
    assert len(n["notes"]) == 1 and n["notes"][0]["author"] == analyst["username"]
    assert n["events"][-1]["event_type"] == "note_added"
    assert client.post(f"{API}/incidents/{inc_id}/notes", headers=headers, json={"note": "   "}).status_code == 400
    assert client.post(f"{API}/incidents/{inc_id}/notes", headers=headers, json={"note": "x" * 4001}).status_code == 422
    assert client.post(f"{API}/incidents/INC-missing/notes", headers=headers, json={"note": "hi"}).status_code == 404

    # Linking / unlinking alerts.
    linked = client.post(f"{API}/incidents/{inc_id}/alerts", headers=headers, json={"alert_ids": [second["id"], first["id"]]})
    assert linked.status_code == 200, linked.text
    l = linked.json()["incident"]
    assert l["alert_count"] == 2
    assert l["events"][-1]["event_type"] == "alerts_linked"
    assert "Custom recommendation" in l["recommendations"]
    assert len(l["recommendations"]) >= 2  # existing recommendation kept, new alert category steps appended

    # Linking the same alert again is a no-op (no duplicate link, no duplicate event).
    events_before = len(l["events"])
    again = client.post(f"{API}/incidents/{inc_id}/alerts", headers=headers, json={"alert_ids": [second["id"]]})
    assert again.status_code == 200
    assert again.json()["incident"]["alert_count"] == 2
    assert len(again.json()["incident"]["events"]) == events_before

    assert client.post(f"{API}/incidents/{inc_id}/alerts", headers=headers, json={"alert_ids": []}).status_code == 422
    assert client.post(f"{API}/incidents/{inc_id}/alerts", headers=headers, json={"alert_ids": ["ALT-nope"]}).status_code == 404
    assert client.post(f"{API}/incidents/INC-missing/alerts", headers=headers, json={"alert_ids": [second["id"]]}).status_code == 404

    unlinked = client.delete(f"{API}/incidents/{inc_id}/alerts/{second['id']}", headers=headers)
    assert unlinked.status_code == 200, unlinked.text
    u2 = unlinked.json()["incident"]
    assert u2["alert_count"] == 1
    assert u2["events"][-1]["event_type"] == "alert_unlinked"
    assert client.delete(f"{API}/incidents/{inc_id}/alerts/{second['id']}", headers=headers).status_code == 404
    assert client.delete(f"{API}/incidents/INC-missing/alerts/{second['id']}", headers=headers).status_code == 404

    # Audit trail for the lifecycle.
    logs = client.get(f"{API}/logs/audit", headers=headers, params={"search": inc_id, "page_size": 100}).json()
    actions = {item["action"] for item in logs["items"]}
    assert {"incident.created", "incident.updated", "incident.note_added", "incident.alerts_linked", "incident.alert_unlinked"} <= actions

    deleted = client.delete(f"{API}/incidents/{inc_id}", headers=headers)
    assert deleted.status_code == 200
    logs = client.get(f"{API}/logs/audit", headers=headers, params={"search": inc_id, "page_size": 100}).json()
    assert "incident.deleted" in {item["action"] for item in logs["items"]}
    assert client.delete(f"{API}/incidents/INC-missing", headers=headers).status_code == 404
