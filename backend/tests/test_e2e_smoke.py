"""End-to-end smoke tests: first-run status, auth, dataset -> training -> activation.

These use the session-scoped fixtures in conftest.py so the expensive training
step happens once and is reused by the other integration tests.
"""
from __future__ import annotations

from tests.conftest import API


def test_health_is_public(client, admin):
    assert admin["user"]["is_admin"] is True
    resp = client.get(f"{API}/health")
    assert resp.status_code == 200
    data = resp.json()
    assert data["status"] == "ok"
    assert data["app"] == "NIDS Sentinel"
    assert data["setup_required"] is False  # setup already completed by the admin fixture
    assert resp.headers["X-Content-Type-Options"] == "nosniff"
    assert resp.headers["X-Frame-Options"] == "DENY"
    assert "X-Process-Time-Ms" in resp.headers


def test_meta_endpoint_exposes_schema_without_auth(client):
    resp = client.get(f"{API}/meta")
    assert resp.status_code == 200
    data = resp.json()
    assert data["feature_schema_version"] == "1.0"
    assert len(data["features"]) == 23
    assert set(data["verdicts"]) == {"benign", "suspicious", "malicious"}
    assert "synthetic_simulation" in data["sources"]
    assert data["risk_disclaimer"]


def test_authenticated_routes_require_a_token(client):
    for path in ("/dashboard/overview", "/traffic", "/alerts", "/incidents", "/models", "/settings", "/logs/audit", "/capture/status"):
        resp = client.get(f"{API}{path}")
        assert resp.status_code == 401, f"{path} returned {resp.status_code}"


def test_trained_model_is_active_with_real_metrics(trained_model, admin, client, synthetic_dataset):
    model = trained_model
    assert model["is_active"] is True
    assert model["status"] == "active"
    assert model["algorithm"] == "random_forest"
    assert model["is_synthetic"] is True
    assert model["dataset_id"] == synthetic_dataset["id"]
    metrics = model["metrics"]
    for key in ("accuracy", "balanced_accuracy", "f1_macro", "precision_binary", "recall_binary", "f1_binary", "false_positive_rate"):
        assert key in metrics and 0.0 <= metrics[key] <= 1.0, key
    sizes = metrics["sizes"]
    assert sizes["train"] > sizes["validation"] > 0 and sizes["test"] > 0
    assert sizes["train"] + sizes["validation"] + sizes["test"] <= 900
    assert len(model["labels"]) == 7
    assert len(model["per_class"]) == 7 if "per_class" in model else True
    assert model["checksum_sha256"] and len(model["checksum_sha256"]) == 64
    assert model["inference_latency_ms"] > 0
    assert model["training_duration_seconds"] > 0
    # The model is marked as trained on synthetic data so the UI can label it.
    assert "synthetic" in model["notes"].lower()

    active = client.get(f"{API}/models/active", headers=admin["headers"]).json()
    assert active["available"] is True
    assert active["id"] == model["id"]
    assert active["status"] == "active"


def test_synthetic_dataset_listing_and_preview(client, admin, synthetic_dataset):
    listing = client.get(f"{API}/datasets", headers=admin["headers"])
    assert listing.status_code == 200
    data = listing.json()
    assert data["total"] >= 1
    row = next(d for d in data["items"] if d["id"] == synthetic_dataset["id"])
    assert row["row_count"] == 900
    assert row["is_synthetic"] is True
    assert row["status"] == "validated"

    preview = client.get(f"{API}/datasets/{synthetic_dataset['id']}/preview", headers=admin["headers"])
    assert preview.status_code == 200
    body = preview.json()
    assert body["columns"]
    assert body["rows"]
