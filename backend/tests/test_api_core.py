"""API tests for authentication, RBAC, security headers, settings, rules, logs."""
from __future__ import annotations

import time

from app.config import get_settings
from app.core.rate_limit import limiter
from app.core.security import create_access_token
from tests.conftest import ADMIN_PASSWORD, ADMIN_USERNAME, API, ANALYST_PASSWORD, ANALYST_USERNAME


# ---------------------------------------------------------------------------
# Authentication
# ---------------------------------------------------------------------------
def test_setup_status_after_bootstrap(client, admin):
    resp = client.get(f"{API}/auth/setup-status")
    data = resp.json()
    assert data["setup_required"] is False
    assert data["user_count"] >= 1
    assert data["password_policy"]["min_length"] == 10


def test_setup_cannot_run_twice(client):
    resp = client.post(f"{API}/auth/setup", json={"username": "intruder", "password": "Another#Passw0rd9"})
    assert resp.status_code == 409


def test_login_me_and_errors(client, admin):
    me = client.get(f"{API}/auth/me", headers=admin["headers"])
    assert me.status_code == 200
    assert me.json()["user"]["username"] == ADMIN_USERNAME
    assert me.json()["user"]["role"] == "admin"
    assert me.json()["user"]["is_admin"] is True

    bad = client.post(f"{API}/auth/login", json={"username": ADMIN_USERNAME, "password": "wrong-password"})
    assert bad.status_code == 401
    unknown = client.post(f"{API}/auth/login", json={"username": "no-such-user", "password": "wrong-password"})
    assert unknown.status_code == 401
    # Unknown fields in request bodies are rejected.
    extra = client.post(f"{API}/auth/login", json={"username": ADMIN_USERNAME, "password": ADMIN_PASSWORD, "is_admin": True})
    assert extra.status_code == 422


def test_profile_update_and_password_lifecycle(client, admin):
    created = client.post(
        f"{API}/users",
        headers=admin["headers"],
        json={"username": "tempuser", "password": "Temp#Passw0rd1", "role": "analyst"},
    )
    assert created.status_code == 201, created.text
    user_id = created.json()["user"]["id"]
    # Duplicate usernames (case-insensitive) are rejected.
    dup = client.post(f"{API}/users", headers=admin["headers"], json={"username": "TempUser", "password": "Temp#Passw0rd1", "role": "analyst"})
    assert dup.status_code == 409
    # Weak passwords are rejected.
    weak = client.post(f"{API}/users", headers=admin["headers"], json={"username": "weakuser", "password": "short", "role": "analyst"})
    assert weak.status_code == 400
    # Invalid usernames are rejected by schema validation.
    bad_name = client.post(f"{API}/users", headers=admin["headers"], json={"username": "a b!", "password": "Temp#Passw0rd1", "role": "analyst"})
    assert bad_name.status_code == 422

    login = client.post(f"{API}/auth/login", json={"username": "tempuser", "password": "Temp#Passw0rd1"})
    assert login.status_code == 200
    headers = {"Authorization": f"Bearer {login.json()['access_token']}"}

    prof = client.patch(f"{API}/auth/me", headers=headers, json={"full_name": "Temp User", "email": "temp@example.local"})
    assert prof.status_code == 200
    assert prof.json()["user"]["full_name"] == "Temp User"

    wrong_current = client.post(f"{API}/auth/change-password", headers=headers, json={"current_password": "nope", "new_password": "Brand#NewPassw0rd2"})
    assert wrong_current.status_code == 400
    weak_new = client.post(f"{API}/auth/change-password", headers=headers, json={"current_password": "Temp#Passw0rd1", "new_password": "weak"})
    assert weak_new.status_code == 400
    same = client.post(f"{API}/auth/change-password", headers=headers, json={"current_password": "Temp#Passw0rd1", "new_password": "Temp#Passw0rd1"})
    assert same.status_code == 400
    changed = client.post(f"{API}/auth/change-password", headers=headers, json={"current_password": "Temp#Passw0rd1", "new_password": "Brand#NewPassw0rd2"})
    assert changed.status_code == 200
    assert client.post(f"{API}/auth/login", json={"username": "tempuser", "password": "Temp#Passw0rd1"}).status_code == 401
    new_login = client.post(f"{API}/auth/login", json={"username": "tempuser", "password": "Brand#NewPassw0rd2"})
    assert new_login.status_code == 200
    new_headers = {"Authorization": f"Bearer {new_login.json()['access_token']}"}

    # Deactivated accounts cannot authenticate and their existing tokens stop working.
    deact = client.patch(f"{API}/users/{user_id}", headers=admin["headers"], json={"is_active": False})
    assert deact.status_code == 200
    assert deact.json()["user"]["is_active"] is False
    blocked = client.post(f"{API}/auth/login", json={"username": "tempuser", "password": "Brand#NewPassw0rd2"})
    assert blocked.status_code == 403
    stale = client.get(f"{API}/auth/me", headers=new_headers)
    assert stale.status_code == 401

    missing = client.patch(f"{API}/users/999999", headers=admin["headers"], json={"role": "analyst"})
    assert missing.status_code == 404
    # Administrators cannot deactivate themselves.
    self_deact = client.patch(f"{API}/users/{admin['user']['id']}", headers=admin["headers"], json={"is_active": False})
    assert self_deact.status_code == 400


# ---------------------------------------------------------------------------
# RBAC
# ---------------------------------------------------------------------------
def test_analyst_cannot_use_admin_endpoints(client, analyst, admin, trained_model):
    headers = analyst["headers"]
    admin_only = [
        ("get", "/users", None),
        ("post", "/users", {"username": "x-user", "password": "Another#Passw0rd9", "role": "analyst"}),
        ("patch", "/settings", {"patch": {"alert_min_risk": 45}}),
        ("post", "/settings/retention/run", None),
        ("patch", "/rules/connection_rate", {"params": {"min_connections": 31}}),
        ("post", "/training", {"dataset_id": "DS-whatever", "algorithm": "random_forest"}),
        ("post", f"/models/{trained_model['id']}/activate", None),
        ("delete", f"/models/{trained_model['id']}", None),
        ("get", "/logs/errors", None),
        ("delete", "/reports/REP-nonexistent", None),
    ]
    for method, path, body in admin_only:
        resp = client.request(method.upper(), f"{API}{path}", headers=headers, json=body)
        assert resp.status_code == 403, f"{method} {path} returned {resp.status_code}: {resp.text}"


def test_analyst_can_use_analyst_endpoints(client, analyst):
    headers = analyst["headers"]
    for path in ("/auth/me", "/dashboard/overview", "/traffic?page_size=1", "/alerts?page_size=1", "/incidents", "/models", "/datasets", "/settings", "/rules", "/logs/audit?page_size=1", "/capture/status", "/topology", "/knowledge", "/reports", "/reports/meta", "/simulation/scenarios", "/system/health"):
        resp = client.get(f"{API}{path}", headers=headers)
        assert resp.status_code == 200, f"{path} returned {resp.status_code}: {resp.text[:300]}"


# ---------------------------------------------------------------------------
# Token security
# ---------------------------------------------------------------------------
def test_invalid_tokens_are_rejected(client):
    tampered = create_access_token(ADMIN_USERNAME, "admin")[0][:-3] + "abc"
    cases = [
        {"Authorization": "Bearer " + tampered},
        {"Authorization": "Bearer not-a-jwt"},
        {"Authorization": "Basic YWRtaW46YWRtaW4="},
        {"Authorization": "Bearer "},
    ]
    for headers in cases:
        resp = client.get(f"{API}/auth/me", headers=headers)
        assert resp.status_code == 401, headers
    expired, _ = create_access_token(ADMIN_USERNAME, "admin", expires_minutes=-5)
    resp = client.get(f"{API}/auth/me", headers={"Authorization": f"Bearer {expired}"})
    assert resp.status_code == 401
    wrong_type = create_access_token(ADMIN_USERNAME, "admin")[0]
    # A token signed with a different secret must not be accepted.
    import jwt

    forged = jwt.encode({"sub": ADMIN_USERNAME, "role": "admin", "type": "access", "exp": int(time.time()) + 3600}, "other-secret", algorithm="HS256")
    resp = client.get(f"{API}/auth/me", headers={"Authorization": f"Bearer {forged}"})
    assert resp.status_code == 401
    assert wrong_type


def test_sse_stream_requires_valid_token(client):
    assert client.get(f"{API}/events").status_code == 401
    assert client.get(f"{API}/events?token=garbage").status_code == 401


def test_cors_and_security_headers(client, admin):
    allowed = client.options(
        f"{API}/health",
        headers={"Origin": "http://localhost:5173", "Access-Control-Request-Method": "GET", "Access-Control-Request-Headers": "authorization"},
    )
    assert allowed.status_code in (200, 204)
    assert allowed.headers.get("access-control-allow-origin") == "http://localhost:5173"
    denied = client.get(f"{API}/health", headers={"Origin": "https://evil.example"})
    assert denied.headers.get("access-control-allow-origin") is None
    resp = client.get(f"{API}/auth/me", headers=admin["headers"])
    assert resp.headers["Cache-Control"] == "no-store"
    assert resp.headers["Referrer-Policy"] == "no-referrer"
    assert "X-Frame-Options" in resp.headers


def test_login_rate_limit_returns_429(client, monkeypatch):
    settings = get_settings()
    monkeypatch.setattr(settings, "rate_limit_enabled", True)
    limiter.reset()
    try:
        last = None
        for _ in range(18):
            last = client.post(f"{API}/auth/login", json={"username": "ratelimit-user", "password": "wrong-password"})
            if last.status_code == 429:
                break
        assert last is not None and last.status_code == 429
        assert "Retry-After" in last.headers
        assert "Rate limit exceeded" in last.json()["detail"]
    finally:
        limiter.reset()


def test_validation_errors_are_readable(client, admin):
    resp = client.post(f"{API}/incidents", headers=admin["headers"], json={"title": "x", "severity": "extreme"})
    assert resp.status_code == 422
    body = resp.json()
    assert isinstance(body["detail"], str) and body["detail"].startswith("Invalid request:")
    assert isinstance(body["errors"], list) and len(body["errors"]) >= 1
    bad_json = client.post(f"{API}/incidents", headers={**admin["headers"], "Content-Type": "application/json"}, content=b"{not json")
    assert bad_json.status_code == 422


def test_unknown_routes_return_json_404(client):
    resp = client.get(f"{API}/does-not-exist")
    assert resp.status_code == 404
    assert resp.json() == {"detail": "Not Found"}


# ---------------------------------------------------------------------------
# Settings & rules
# ---------------------------------------------------------------------------
def test_settings_get_and_validation(client, admin):
    headers = admin["headers"]
    resp = client.get(f"{API}/settings", headers=headers)
    assert resp.status_code == 200
    data = resp.json()
    assert "risk_weights" in data["patchable_keys"]
    assert data["runtime"]["jwt_secret_configured"] is True
    assert data["runtime"]["rate_limit_enabled"] is False  # disabled only for the test run
    assert data["defaults"]["alert_min_risk"] == 40

    invalid_cases = [
        {"unknown_key": 1},
        {"risk_weights": {"supervised": 2.0}},
        {"risk_weights": {"nonexistent": 0.2}},
        {"severity_thresholds": {"low": 60, "medium": 50}},
        {"alert_min_risk": "high"},
        {"alert_dedup_window_seconds": 1},
        {"critical_assets": ["not-an-ip"]},
        {"anomaly_score_threshold": 0.2},
        {"capture_preferences": {"enabled": "yes"}},
    ]
    for patch in invalid_cases:
        r = client.patch(f"{API}/settings", headers=headers, json={"patch": patch})
        assert r.status_code == 400, f"{patch} -> {r.status_code} {r.text[:200]}"

    # Valid patch + restore.
    r = client.patch(f"{API}/settings", headers=headers, json={"patch": {"alert_dedup_window_seconds": 301, "critical_assets": ["192.168.10.10", "192.168.10.10"]}})
    assert r.status_code == 200, r.text
    assert r.json()["settings"]["alert_dedup_window_seconds"] == 301
    assert r.json()["settings"]["critical_assets"] == ["192.168.10.10"]
    restore = client.patch(f"{API}/settings", headers=headers, json={"patch": {"alert_dedup_window_seconds": 300, "critical_assets": []}})
    assert restore.status_code == 200
    assert restore.json()["settings"]["alert_dedup_window_seconds"] == 300


def test_rules_listing_and_updates(client, admin):
    headers = admin["headers"]
    resp = client.get(f"{API}/rules", headers=headers)
    assert resp.status_code == 200
    items = resp.json()["items"]
    assert len(items) == 8
    row = next(r for r in items if r["rule_key"] == "connection_rate")
    assert row["enabled"] is True and row["window_seconds"] == 60

    upd = client.patch(f"{API}/rules/connection_rate", headers=headers, json={"params": {"min_connections": 31}, "severity": "high"})
    assert upd.status_code == 200, upd.text
    assert upd.json()["rule"]["params"]["min_connections"] == 31
    assert upd.json()["rule"]["weight"] == 0.65

    bad_param = client.patch(f"{API}/rules/connection_rate", headers=headers, json={"params": {"bogus": 1}})
    assert bad_param.status_code == 400
    bad_value = client.patch(f"{API}/rules/connection_rate", headers=headers, json={"params": {"min_connections": 0}})
    assert bad_value.status_code == 400
    bad_window = client.patch(f"{API}/rules/connection_rate", headers=headers, json={"window_seconds": 5})
    assert bad_window.status_code == 400
    per_flow_window = client.patch(f"{API}/rules/abnormal_volume", headers=headers, json={"window_seconds": 30})
    assert per_flow_window.status_code == 400
    empty = client.patch(f"{API}/rules/connection_rate", headers=headers, json={})
    assert empty.status_code == 400
    missing = client.patch(f"{API}/rules/no_such_rule", headers=headers, json={"enabled": False})
    assert missing.status_code == 404

    # Disable and re-enable, then restore original parameters.
    off = client.patch(f"{API}/rules/connection_rate", headers=headers, json={"enabled": False})
    assert off.status_code == 200 and off.json()["rule"]["enabled"] is False
    restore = client.patch(f"{API}/rules/connection_rate", headers=headers, json={"enabled": True, "params": {"min_connections": 30}, "severity": "medium"})
    assert restore.status_code == 200
    assert restore.json()["rule"]["params"]["min_connections"] == 30
    assert restore.json()["rule"]["severity"] == "medium"


def test_retention_cleanup_endpoint(client, admin):
    resp = client.post(f"{API}/settings/retention/run", headers=admin["headers"])
    assert resp.status_code == 200
    data = resp.json()
    assert set(data["removed"]) == {"flows", "alerts", "audit_logs", "simulations", "reports"}
    assert data["removed"]["flows"] == 0  # nothing is old enough in a fresh test database


def test_audit_logs_and_errors_endpoints(client, admin):
    headers = admin["headers"]
    resp = client.get(f"{API}/logs/audit?page_size=5", headers=headers)
    assert resp.status_code == 200
    data = resp.json()
    assert data["page_size"] == 5 and len(data["items"]) <= 5
    assert data["total"] > 0
    assert "auth.login" in data["actions"]
    first = data["items"][0]
    assert {"timestamp", "user", "action", "level", "detail"} <= set(first)

    filtered = client.get(f"{API}/logs/audit?action=settings.updated&page_size=50", headers=headers)
    assert filtered.status_code == 200
    assert all("settings.updated" in item["action"] for item in filtered.json()["items"])
    assert filtered.json()["total"] >= 1

    errs = client.get(f"{API}/logs/errors", headers=headers)
    assert errs.status_code == 200 and isinstance(errs.json()["items"], list)


def test_knowledge_base(client, admin):
    headers = admin["headers"]
    resp = client.get(f"{API}/knowledge", headers=headers)
    assert resp.status_code == 200
    data = resp.json()
    assert data["total"] >= 10
    assert "not definitive attribution" in data["disclaimer"].lower() or "not definitive attribution" in data["items"][0]["disclaimer"].lower()
    scan = client.get(f"{API}/knowledge/Port Scan", headers=headers).json()
    assert scan["matched_local_entry"] is True
    assert any(t["id"] == "T1046" and t["name"] == "Network Service Discovery" for t in scan["mitre_techniques"])
    assert scan["mitre_techniques"][0]["url"].startswith("https://attack.mitre.org/techniques/")
    # Unknown categories get generic guidance and no forced ATT&CK mapping.
    unknown = client.get(f"{API}/knowledge/My Custom Class", headers=headers).json()
    assert unknown["mitre_techniques"] == []
    assert unknown["matched_local_entry"] is False
    assert unknown["caveat"]


def test_system_health_reports_real_state(client, admin, trained_model):
    resp = client.get(f"{API}/system/health", headers=admin["headers"])
    assert resp.status_code == 200
    data = resp.json()
    assert data["status"] == "ok"
    assert data["database"]["ok"] is True
    assert data["database"]["counts"]["models"] >= 1
    assert data["model"]["available"] is True
    assert data["model"]["id"] == trained_model["id"]
    assert data["security"]["jwt_secret_configured"] is True
    assert "capture" in data and "preflight" in data["capture"]
    assert data["runtime"]["python"].startswith("3.")
    assert isinstance(data["errors"], list)
