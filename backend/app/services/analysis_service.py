"""Offline analysis services: labeled CSV dataset evaluation and PCAP flow analysis.

Both feed real extracted features through the same hybrid detection engine used
for simulation and live capture, persist flows/predictions/alerts to the
database, and emit SSE events. Neither stores packet payloads.
"""
from __future__ import annotations

import time
from datetime import timedelta
from typing import Any

from sqlalchemy.orm import Session

from ..config import get_settings
from ..core.events import bus
from ..database.base import utcnow
from ..database.models import Dataset
from ..detection.engine import engine as detection_engine
from ..detection.rules import RuleState
from ..detection.types import FlowRecord, new_flow_id, new_id
from ..ml.registry import registry
from ..traffic.pcap import PcapError, parse_pcap_bytes, validate_pcap_header
from .dataset_service import dataset_to_dict, load_prepared_dataset
from .settings_service import get_setting


def _predicted_positive(verdict: str) -> bool:
    return verdict != "benign"


def _eval_metrics(pairs: list[tuple[bool, bool]]) -> dict[str, Any]:
    tp = sum(1 for t, p in pairs if t and p)
    fp = sum(1 for t, p in pairs if not t and p)
    fn = sum(1 for t, p in pairs if t and not p)
    tn = sum(1 for t, p in pairs if not t and not p)
    total = tp + tn + fp + fn
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    return {
        "definition": "Positive = any label other than 'Benign'. Predicted positive = verdict suspicious or malicious.",
        "rows_evaluated": total,
        "true_positive": tp,
        "true_negative": tn,
        "false_positive": fp,
        "false_negative": fn,
        "accuracy": round((tp + tn) / total, 4) if total else 0.0,
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
        "false_positive_rate": round(fp / (fp + tn), 4) if (fp + tn) else 0.0,
    }


def analyze_dataset(
    db: Session,
    dataset: Dataset,
    *,
    username: str | None,
) -> dict[str, Any]:
    """Run the hybrid detector over labeled rows of a stored dataset."""
    if dataset.status != "validated":
        raise ValueError("Only datasets that passed validation can be analyzed.")
    settings = get_settings()
    max_rows = min(settings.max_analysis_rows, settings.max_training_rows)
    prepared, truncated = load_prepared_dataset(dataset, max_rows)
    if prepared.row_count == 0:
        raise ValueError("The dataset has no usable rows to analyze.")

    started = time.perf_counter()
    analysis_id = new_id("ANL")
    scope = f"dataset:{dataset.id}"
    model = registry.get_active(db)
    window_context = False  # CSV rows carry no reliable timing context
    now = utcnow()
    rule_state = RuleState()
    flows: list[FlowRecord] = []
    labels: list[str] = []
    for idx in range(prepared.row_count):
        row = prepared.features.iloc[idx]
        features = {name: (None if row[name] is None or row[name] != row[name] else float(row[name])) for name in prepared.features.columns}
        label = str(prepared.labels.iloc[idx])
        labels.append(label)
        flows.append(
            FlowRecord(
                flow_id=new_flow_id(),
                timestamp=now + timedelta(microseconds=idx),
                src_ip="dataset",
                dst_ip="dataset",
                src_port=0,
                dst_port=0,
                protocol=0,
                features=features,
                packet_count=int((features.get("fwd_packet_count") or 0) + (features.get("bwd_packet_count") or 0)),
                byte_count=int((features.get("fwd_byte_count") or 0) + (features.get("bwd_byte_count") or 0)),
                duration_ms=float(features.get("flow_duration_ms") or 0.0),
                source="dataset_analysis",
                dataset_id=dataset.id,
                meta={"analysis_id": analysis_id, "dataset_label": label, "dataset_row": idx},
            )
        )

    batch = detection_engine.process(
        db,
        flows,
        source="dataset_analysis",
        window_context=window_context,
        rule_state=rule_state,
        persist=True,
        dataset_id=dataset.id,
        alert_scope=scope,
        explain_limit=200,
    )

    verdict_pairs = [(label != "Benign", _predicted_positive(r.verdict)) for label, r in zip(labels, batch.results)]
    model_pairs = [
        (label != "Benign", r.predicted_label != "Benign" and r.predicted_label != "Unscored")
        for label, r in zip(labels, batch.results)
    ]
    label_comparison = sum(1 for label, r in zip(labels, batch.results) if label == r.predicted_label)
    latency_ms = (time.perf_counter() - started) * 1000.0
    verdict_counts = batch.verdict_counts

    by_label: dict[str, dict[str, Any]] = {}
    for label, r in zip(labels, batch.results):
        bucket = by_label.setdefault(label, {"label": label, "rows": 0, "benign": 0, "suspicious": 0, "malicious": 0, "flagged": 0})
        bucket["rows"] += 1
        bucket[r.verdict] = bucket.get(r.verdict, 0) + 1
        if r.verdict != "benign":
            bucket["flagged"] += 1

    summary = {
        "analysis_id": analysis_id,
        "dataset_id": dataset.id,
        "dataset_name": dataset.name,
        "is_synthetic": dataset.is_synthetic,
        "rows_analyzed": len(flows),
        "truncated": truncated,
        "row_cap": max_rows,
        "verdicts": verdict_counts,
        "verdict_metrics_vs_dataset_labels": _eval_metrics(verdict_pairs),
        "supervised_prediction_metrics_vs_dataset_labels": {
            **_eval_metrics(model_pairs),
            "note": "Compares the supervised model's predicted label (Benign vs any attack class) with dataset labels. "
            "Unavailable if no model is active.",
        },
        "exact_label_matches": label_comparison,
        "label_breakdown": list(by_label.values()),
        "alerts_created": len(set(batch.new_alert_ids)),
        "alerts_updated": len(set(batch.updated_alert_ids)),
        "model": {"id": model.model_id, "algorithm": model.algorithm, "is_synthetic": model.is_synthetic} if model is not None else None,
        "window_context": window_context,
        "timing": {"total_seconds": round(time.perf_counter() - started, 3), "avg_ms_per_row": round(latency_ms / max(len(flows), 1), 3)},
        "disclaimer": "Dataset analysis uses historical features with no timing context: windowed rules and repetition scoring were skipped. "
        "Metrics describe this dataset only; they do not establish real-world performance.",
        "created_at": utcnow().isoformat(),
        "created_by": username,
    }
    audit_detail = {k: summary[k] for k in ("analysis_id", "dataset_id", "rows_analyzed", "alerts_created", "verdicts")}
    from .audit import audit  # local import keeps this module's import graph small

    audit(db, "dataset.analyzed", user=username, entity_type="dataset", entity_id=dataset.id, detail=audit_detail)
    db.commit()
    bus.publish("analysis", {"kind": "dataset", **audit_detail, "is_synthetic": dataset.is_synthetic})
    return summary


def analyze_pcap(
    db: Session,
    *,
    filename: str,
    content: bytes,
    username: str | None,
) -> dict[str, Any]:
    """Parse an uploaded PCAP, aggregate bidirectional flows and run detection."""
    settings = get_settings()
    validate_pcap_header(filename, content)
    if len(content) > settings.max_upload_mb * 1024 * 1024:
        raise PcapError(f"File exceeds the {settings.max_upload_mb} MB upload limit.")
    prefs = get_setting(db, "capture_preferences", {}) or {}
    idle_timeout = float(prefs.get("idle_timeout_seconds", 15))
    started = time.perf_counter()
    parsed = parse_pcap_bytes(
        content,
        filename=filename,
        max_packets=settings.max_pcap_packets,
        max_flows=settings.max_pcap_flows,
        idle_timeout=idle_timeout,
        active_timeout=600.0,
    )
    flows: list[FlowRecord] = parsed["flows"]
    analysis_id = new_id("PCAP")
    scope = f"pcap:{analysis_id}"
    model = registry.get_active(db)
    warnings: list[str] = []
    if parsed["truncated_packets"]:
        warnings.append(f"Packet cap reached: only the first {settings.max_pcap_packets:,} packets were processed.")
    if parsed["truncated_flows"]:
        warnings.append(f"Flow table cap reached ({settings.max_pcap_flows:,} active flows); least-recently-used flows were finalized early.")
    if parsed["packets_ignored_non_ip"]:
        warnings.append(f"{parsed['packets_ignored_non_ip']:,} non-IP frame(s) were ignored.")
    if not flows:
        warnings.append("No IP flows were found in this capture file.")

    state = RuleState()
    results = []
    new_alerts: set[str] = set()
    updated_alerts: set[str] = set()
    counts = {"benign": 0, "suspicious": 0, "malicious": 0}
    chunk_size = 400
    for start in range(0, len(flows), chunk_size):
        chunk = flows[start : start + chunk_size]
        for f in chunk:
            f.meta = {**f.meta, "analysis_id": analysis_id, "pcap_filename": filename}
        batch = detection_engine.process(
            db,
            chunk,
            source="pcap_analysis",
            window_context=True,
            rule_state=state,
            persist=True,
            alert_scope=scope,
            explain_limit=60,
            emit=False,
        )
        results.extend(batch.results)
        new_alerts.update(batch.new_alert_ids)
        updated_alerts.update(batch.updated_alert_ids)
        for r in batch.results:
            counts[r.verdict] = counts.get(r.verdict, 0) + 1

    elapsed = time.perf_counter() - started
    latency = {
        "samples": len(results),
        "avg_ms": round(elapsed * 1000.0 / len(results), 3) if results else None,
        "max_ms": None,
        "p50_ms": None,
        "p95_ms": None,
        "note": "End-to-end offline analysis time (parse + aggregate + detect + persist) divided by flows. Offline files are processed as fast as possible; this is not live-capture latency.",
    }
    summary = {
        "analysis_id": analysis_id,
        "filename": filename,
        "file_size_bytes": len(content),
        "packets_read": parsed["packets_read"],
        "packets_ignored_non_ip": parsed["packets_ignored_non_ip"],
        "flows_extracted": len(flows),
        "truncated_packets": parsed["truncated_packets"],
        "truncated_flows": parsed["truncated_flows"],
        "verdicts": counts,
        "alerts_created": len(new_alerts),
        "alerts_updated": len(updated_alerts),
        "warnings": warnings,
        "window_context": True,
        "model": {"id": model.model_id, "algorithm": model.algorithm, "is_synthetic": model.is_synthetic} if model is not None else None,
        "timing": {"parse_seconds": parsed["parse_seconds"], "total_seconds": round(elapsed, 3), "latency": latency},
        "raw_payloads_stored": False,
        "created_at": utcnow().isoformat(),
        "created_by": username,
    }
    from .audit import audit

    audit(
        db,
        "pcap.analyzed",
        user=username,
        entity_type="analysis",
        entity_id=analysis_id,
        detail={"filename": filename, "packets_read": parsed["packets_read"], "flows_extracted": len(flows), "verdicts": counts, "alerts_created": len(new_alerts)},
    )
    db.commit()
    bus.publish("analysis", {"kind": "pcap", "analysis_id": analysis_id, "flows_extracted": len(flows), "verdicts": counts, "alerts_created": len(new_alerts)})
    return summary
