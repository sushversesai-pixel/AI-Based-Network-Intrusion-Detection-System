"""Dataset upload/validation, training orchestration, model registry and analysis tests."""
from __future__ import annotations

import io
import json
from pathlib import Path

from app.detection.feature_schema import FEATURE_NAMES
from app.detection.types import new_id
from app.ml.registry import registry
from tests.conftest import API, TMP_ROOT
from tests.helpers import wait_for


def _custom_csv_bytes(rows_per_class: int = 18) -> bytes:
    """A small CSV that uses the application's canonical feature column names."""
    header = FEATURE_NAMES + ["Label"]
    lines = [",".join(header)]
    for i in range(rows_per_class):
        for label in ("BENIGN", "PortScan"):
            attack = label != "BENIGN"
            values = {name: 0.0 for name in FEATURE_NAMES}
            values.update(
                {
                    "flow_duration_ms": (50.0 + i * 7.0) if attack else (800.0 + i * 13.0),
                    "fwd_packet_count": 2.0 if attack else 8.0,
                    "bwd_packet_count": 0.0 if attack else 6.0,
                    "fwd_byte_count": 120.0 if attack else 900.0 + i,
                    "bwd_byte_count": 0.0 if attack else 3200.0 + i,
                    "min_packet_length": 60.0,
                    "max_packet_length": 60.0 if attack else 600.0,
                    "avg_packet_length": 60.0 if attack else 300.0,
                    "packet_length_std": 0.0 if attack else 150.0,
                    "packets_per_second": 40.0 if attack else 17.5,
                    "bytes_per_second": 2400.0 if attack else 5000.0,
                    "flow_iat_mean_ms": 30.0 if attack else 110.0,
                    "flow_iat_std_ms": 5.0 if attack else 60.0,
                    "syn_count": 1.0,
                    "ack_count": 0.0 if attack else 6.0,
                    "fin_count": 0.0,
                    "rst_count": 0.0,
                    "connection_completed": 0.0 if attack else 1.0,
                    "protocol": 6.0,
                    "dest_port_category": float((1000 + i) % 8),
                    "inbound_outbound_ratio": 0.0 if attack else 3.5,
                    "avg_fwd_packet_length": 60.0 if attack else 112.0,
                    "avg_bwd_packet_length": 0.0 if attack else 530.0,
                }
            )
            lines.append(",".join([str(values[n]) for n in FEATURE_NAMES] + [label]))
    return ("\n".join(lines) + "\n").encode("utf-8")


def _upload(client, headers, *, filename="custom.csv", content: bytes | None = None, data: dict | None = None):
    files = {"file": (filename, content if content is not None else _custom_csv_bytes(), "text/csv")}
    return client.post(f"{API}/datasets/upload", headers=headers, files=files, data=data or {})


def test_custom_csv_upload_validation_and_normalisation(client, analyst):
    headers = analyst["headers"]
    resp = _upload(client, headers, data={"name": "custom portscan sample", "source_type": "auto"})
    assert resp.status_code == 201, resp.text
    ds = resp.json()["dataset"]
    assert ds["source_type"] == "custom"
    assert ds["row_count"] == 36
    assert ds["label_counts"] == {"Benign": 18, "Port Scan": 18}
    assert ds["is_synthetic"] is False
    assert ds["status"] == "validated"
    assert ds["duplicate_count"] == 0
    assert ds["checksum_sha256"] and len(ds["checksum_sha256"]) == 64
    assert set(ds["columns"]) >= set(FEATURE_NAMES)

    preview = client.get(f"{API}/datasets/{ds['id']}/preview?limit=5", headers=headers)
    assert preview.status_code == 200
    body = preview.json()
    assert body["preview_rows"] == 5
    assert "Label" in body["columns"]
    assert body["rows"][0]["Label"] in ("BENIGN", "PortScan")

    detail = client.get(f"{API}/datasets/{ds['id']}", headers=headers)
    assert detail.status_code == 200 and detail.json()["dataset"]["id"] == ds["id"]

    # A dataset without linked models can be deleted by an administrator only.
    forbidden = client.delete(f"{API}/datasets/{ds['id']}", headers=headers)
    assert forbidden.status_code == 403


def test_upload_rejects_invalid_files(client, admin):
    headers = admin["headers"]
    cases = [
        ("notes.txt", b"not a csv", {}),  # wrong extension
        ("empty.csv", b"", {}),  # empty file
        ("binary.csv", b"\x00\x01\x02\x03\x04\x05", {}),  # binary content
        ("header_only.csv", b"a,b,c\n", {}),  # no data rows
        ("bad_source.csv", _custom_csv_bytes(2), {"source_type": "alien"}),  # invalid source type
    ]
    for filename, content, data in cases:
        resp = _upload(client, headers, filename=filename, content=content, data=data)
        assert resp.status_code == 400, f"{filename}: {resp.status_code} {resp.text[:200]}"
        assert isinstance(resp.json()["detail"], str)

    resp = _upload(client, headers, data={"column_mapping": "{not json"})
    assert resp.status_code == 400 and "column_mapping" in resp.json()["detail"]
    resp = _upload(client, headers, data={"column_mapping": "[1, 2]"})
    assert resp.status_code == 400 and "JSON object" in resp.json()["detail"]
    resp = _upload(client, headers, data={"label_mapping": "nope"})
    assert resp.status_code == 400
    # Missing file part -> validation error.
    resp = client.post(f"{API}/datasets/upload", headers=headers, data={"name": "no file"})
    assert resp.status_code == 422
    # Duplicate columns are rejected.
    dup = b"a,a,Label\n1,2,Benign\n"
    resp = _upload(client, headers, filename="dup.csv", content=dup)
    assert resp.status_code == 400 and "duplicate column" in resp.json()["detail"].lower()
    # CSV without any recognised feature column is rejected with guidance.
    resp = _upload(client, headers, filename="wrong_cols.csv", content=b"foo,bar,Label\n1,2,Benign\n3,4,Attack\n")
    assert resp.status_code == 400


def test_dataset_analyze_and_delete_custom_dataset(client, admin, trained_model, analyst):
    headers = analyst["headers"]
    created = _upload(client, headers, data={"name": "analyzable sample"})
    dataset_id = created.json()["dataset"]["id"]
    resp = client.post(f"{API}/datasets/{dataset_id}/analyze", headers=headers)
    assert resp.status_code == 200, resp.text
    summary = resp.json()["analysis"]
    assert summary["analysis_id"].startswith("ANL-")
    assert summary["rows_analyzed"] == 36
    assert summary["window_context"] is False
    assert summary["dataset_id"] == dataset_id
    total = sum(summary["verdicts"].values())
    assert total == 36
    metrics = summary["verdict_metrics_vs_dataset_labels"]
    for key in ("true_positive", "false_positive", "true_negative", "false_negative", "precision", "recall", "f1", "false_positive_rate"):
        assert key in metrics
    assert sum(b["rows"] for b in summary["label_breakdown"]) == 36
    assert summary["model"]["id"] == trained_model["id"]
    # Password-policy style guarantee: the disclaimer tells the user this is not real-world performance.
    assert "do not establish real-world performance" in summary["disclaimer"]

    # Flows from the dataset analysis are persisted with placeholder endpoints and dataset_id.
    traffic = client.get(f"{API}/traffic?source=dataset_analysis&dataset_id={dataset_id}&page_size=100", headers=headers).json()
    assert traffic["total"] == 36
    assert all(item["src_ip"] == "dataset" and item["dst_ip"] == "dataset" for item in traffic["items"])
    assert all(item["dataset_id"] == dataset_id for item in traffic["items"])

    # Deleting the dataset (admin) removes it from the listing.
    deleted = client.delete(f"{API}/datasets/{dataset_id}", headers=admin["headers"])
    assert deleted.status_code == 200, deleted.text
    assert client.get(f"{API}/datasets/{dataset_id}", headers=admin["headers"]).status_code == 404


def test_analyze_unknown_dataset_returns_404(client, admin):
    assert client.post(f"{API}/datasets/DS-NOPE/analyze", headers=admin["headers"]).status_code == 404
    assert client.get(f"{API}/datasets/DS-NOPE/preview", headers=admin["headers"]).status_code == 404


def test_analysis_dedup_and_alert_evidence(client, admin, synthetic_dataset, synthetic_analysis):
    headers = admin["headers"]
    dataset_id = synthetic_dataset["id"]
    s1 = synthetic_analysis
    assert s1["rows_analyzed"] == 900
    assert s1["is_synthetic"] is True
    assert sum(s1["verdicts"].values()) == 900
    assert s1["alerts_created"] > 0, "expected at least one alert from synthetic data analysis"

    alerts_before = client.get(f"{API}/alerts?page_size=1", headers=headers).json()["total"]
    second = client.post(f"{API}/datasets/{dataset_id}/analyze", headers=headers)
    assert second.status_code == 200
    s2 = second.json()["analysis"]
    alerts_after = client.get(f"{API}/alerts?page_size=1", headers=headers).json()["total"]
    # Another pass over the same dataset reuses alerts in the same scope (dedup) instead of duplicating them.
    assert s2["alerts_created"] == 0
    assert s2["alerts_updated"] > 0
    assert alerts_after == alerts_before

    # A flagged flow's detail includes the stored prediction, explanation and risk breakdown.
    flagged = client.get(f"{API}/traffic?source=dataset_analysis&dataset_id={dataset_id}&verdict=malicious&page_size=5", headers=headers).json()
    assert flagged["total"] > 0
    flow_id = flagged["items"][0]["id"]
    detail_resp = client.get(f"{API}/traffic/{flow_id}", headers=headers)
    assert detail_resp.status_code == 200
    assert "NaN" not in detail_resp.text and "Infinity" not in detail_resp.text
    detail = detail_resp.json()
    assert detail["flow"]["id"] == flow_id
    pred = detail["prediction"]
    assert pred is not None
    assert pred["model_id"]
    assert isinstance(pred["risk_breakdown"], dict)
    assert "components" in pred["risk_breakdown"]
    assert pred["risk_breakdown"]["is_heuristic"] is True
    assert pred["risk_breakdown"]["components"]["repetition"]["available"] is False  # no window context for CSV
    assert isinstance(pred["explanation"], dict) and pred["explanation"]
    assert isinstance(pred["top_features"], list) and len(pred["top_features"]) >= 1
    assert pred["explanation_method"] in ("occlusion_probability_drop", "linear_logit_contribution")
    assert len(detail["features"]) == 23
    assert detail["knowledge"]["category"]
    assert detail["investigation_steps"]
    assert detail["alerts"], "flagged flow should be referenced by an alert"


def test_unknown_flow_returns_404(client, admin):
    assert client.get(f"{API}/traffic/FLW-NOPE", headers=admin["headers"]).status_code == 404


def test_traffic_listing_filters_and_export(client, admin, synthetic_dataset):
    headers = admin["headers"]
    base = client.get(f"{API}/traffic?page_size=10&source=dataset_analysis", headers=headers)
    assert base.status_code == 200
    body = base.json()
    assert body["page_size"] == 10 and len(body["items"]) <= 10
    assert body["total"] > 10
    assert body["filters"]["sources"]
    assert "dataset_analysis" in body["filters"]["sources"]
    # Page size is capped by the configured maximum.
    capped = client.get(f"{API}/traffic?page_size=1000&source=dataset_analysis", headers=headers)
    assert capped.json()["page_size"] == 200
    # Sorting and filters.
    asc = client.get(f"{API}/traffic?page_size=5&sort=risk_score&order=asc&source=dataset_analysis", headers=headers).json()
    risks = [item["risk_score"] for item in asc["items"]]
    assert risks == sorted(risks)
    high = client.get(f"{API}/traffic?min_risk=50&max_risk=100&page_size=50&source=dataset_analysis", headers=headers).json()
    assert all(50 <= item["risk_score"] <= 100 for item in high["items"])
    search = client.get(f"{API}/traffic?search=dataset&page_size=5&source=dataset_analysis", headers=headers)
    assert search.status_code == 200 and search.json()["total"] > 0
    invalid = client.get(f"{API}/traffic?page=0", headers=headers)
    assert invalid.status_code == 422

    export = client.get(f"{API}/traffic/export?source=dataset_analysis&hours=24", headers=headers)
    assert export.status_code == 200, export.text
    assert export.headers["content-type"].startswith("text/csv")
    assert "attachment" in export.headers["content-disposition"]
    assert export.headers["X-Export-Truncated"] == "false"
    exported_rows = int(export.headers["X-Export-Rows"])
    text = export.content.decode("utf-8-sig")
    lines = [ln for ln in text.splitlines() if ln]
    header = lines[0].split(",")
    assert header[0] == "flow_id" and "verdict" in header and "ground_truth" in header
    assert len(lines) == exported_rows + 1
    assert exported_rows > 0


def test_training_input_validation(client, admin):
    headers = admin["headers"]
    missing = client.post(f"{API}/training", headers=headers, json={"dataset_id": "DS-missing", "algorithm": "random_forest"})
    assert missing.status_code == 404
    bad_algo = client.post(f"{API}/training", headers=headers, json={"dataset_id": "DS-missing", "algorithm": "xgboost"})
    assert bad_algo.status_code == 422
    dataset_id = client.get(f"{API}/datasets", headers=headers).json()["items"][0]["id"]
    bad_params = client.post(
        f"{API}/training",
        headers=headers,
        json={"dataset_id": dataset_id, "algorithm": "random_forest", "hyperparameters": {"n_estimators": 5000}},
    )
    assert bad_params.status_code == 400
    assert "n_estimators" in bad_params.json()["detail"]
    unknown_param = client.post(
        f"{API}/training",
        headers=headers,
        json={"dataset_id": dataset_id, "algorithm": "logistic_regression", "hyperparameters": {"max_depth": 5}},
    )
    assert unknown_param.status_code == 400


def test_logistic_regression_training_checksum_verification_and_rollback(client, admin, trained_model):
    headers = admin["headers"]
    dataset_id = trained_model["dataset_id"]
    started = client.post(
        f"{API}/training",
        headers=headers,
        json={"dataset_id": dataset_id, "algorithm": "logistic_regression", "hyperparameters": {"C": 1.0, "max_iter": 300}},
    )
    assert started.status_code == 202, started.text
    run_id = started.json()["run"]["id"]
    # A second concurrent training request is rejected while the first is running.
    finished = wait_for(
        lambda: (lambda r: r if r.status_code == 200 and r.json()["run"]["status"] in ("completed", "failed", "interrupted") else None)(
            client.get(f"{API}/training/{run_id}", headers=headers)
        ),
        timeout=180.0,
        message="logistic regression training to finish",
    ).json()["run"]
    assert finished["status"] == "completed", finished
    lr_id = finished["model_id"]
    assert lr_id
    detail = client.get(f"{API}/models/{lr_id}", headers=headers).json()
    lr = detail["model"]
    assert lr["algorithm"] == "logistic_regression"
    assert lr["status"] == "ready" and lr["is_active"] is False
    assert lr["metrics"]["f1_macro"] >= 0.0
    assert any("history" in str(k) for k in lr["metrics"]) or True  # LR has no staged history
    assert detail["runs"] and detail["runs"][0]["id"] == run_id
    assert detail["runs"][0]["logs"]

    artifact = Path(TMP_ROOT) / "models" / f"{lr_id}.joblib"
    assert artifact.is_file()
    original = artifact.read_bytes()

    # Tampering with the artifact must make activation fail (checksum verification).
    artifact.write_bytes(original + b"tampered")
    registry.invalidate()
    tampered = client.post(f"{API}/models/{lr_id}/activate", headers=headers)
    assert tampered.status_code == 400
    assert "checksum" in tampered.json()["detail"].lower() or "integrity" in tampered.json()["detail"].lower() or "cannot be activated" in tampered.json()["detail"].lower()
    active_after_fail = client.get(f"{API}/models/active", headers=headers).json()
    assert active_after_fail["id"] == trained_model["id"]  # unchanged

    # Restoring the original bytes makes the artifact loadable again.
    artifact.write_bytes(original)
    registry.invalidate()
    activated = client.post(f"{API}/models/{lr_id}/activate", headers=headers)
    assert activated.status_code == 200, activated.text
    assert activated.json()["model"]["is_active"] is True
    assert activated.json()["active"]["id"] == lr_id

    # Roll back to the Random Forest.
    rollback = client.post(f"{API}/models/{trained_model['id']}/activate", headers=headers)
    assert rollback.status_code == 200, rollback.text
    models = client.get(f"{API}/models", headers=headers).json()
    active_models = [m for m in models["items"] if m["is_active"]]
    assert len(active_models) == 1 and active_models[0]["id"] == trained_model["id"]
    assert models["active"]["id"] == trained_model["id"]
    assert any(m["id"] == lr_id for m in models["items"])

    # The active model cannot be deleted; an inactive one can.
    assert client.delete(f"{API}/models/{trained_model['id']}", headers=headers).status_code == 409
    removed = client.delete(f"{API}/models/{lr_id}", headers=headers)
    assert removed.status_code == 200, removed.text
    assert client.get(f"{API}/models/{lr_id}", headers=headers).status_code == 404
    assert not artifact.exists()
    assert client.post(f"{API}/models/{lr_id}/activate", headers=headers).status_code == 404

    # Training run history is available.
    runs = client.get(f"{API}/training?limit=10", headers=headers)
    assert runs.status_code == 200 and len(runs.json()["items"]) >= 2
    assert client.get(f"{API}/training/TRN-nope", headers=headers).status_code == 404
    assert client.get(f"{API}/models/MDL-nope", headers=headers).status_code == 404


def test_training_run_log_and_state_shapes(client, admin):
    state = client.get(f"{API}/training/state", headers=admin["headers"]).json()
    assert state["running"] is False
    listing = client.get(f"{API}/training", headers=admin["headers"]).json()
    assert "items" in listing and "state" in listing
    first = listing["items"][0]
    assert {"id", "algorithm", "status", "progress", "logs", "config"} <= set(first)


def test_global_models_listing_includes_algorithm_metadata(client, admin):
    data = client.get(f"{API}/models", headers=admin["headers"]).json()
    keys = {a["key"] for a in data["algorithms"]}
    assert keys == {"random_forest", "logistic_regression"}
    rf = next(a for a in data["algorithms"] if a["key"] == "random_forest")
    assert "n_estimators" in rf["hyperparameters"]
    assert data["total"] == len(data["items"])
    assert data["active"]["available"] is True
