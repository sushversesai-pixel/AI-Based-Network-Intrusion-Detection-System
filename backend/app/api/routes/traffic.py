"""Traffic explorer: flow listing, flow/prediction detail, CSV export."""
from __future__ import annotations

import csv
import io
import logging
from datetime import timedelta
from typing import Any, Iterator

import numpy as np
import pandas as pd
from fastapi import APIRouter, Depends, HTTPException, Query, Request, status
from fastapi.responses import StreamingResponse
from sqlalchemy import String, cast, func, or_
from sqlalchemy.orm import Session

from ...config import get_settings
from ...core.rate_limit import rate_limit
from ...database.base import utcnow
from ...database.models import Alert, NetworkFlow, Prediction
from ...detection.explain import (
    build_limitations,
    compute_local_explanations,
    feature_inspection_rows,
)
from ...detection.feature_schema import FEATURE_NAMES, format_feature_value
from ...detection.knowledge import get_knowledge, investigation_steps_for
from ...ml.registry import registry
from ...services.audit import audit
from ..deps import CurrentUser, DbSession

logger = logging.getLogger("nids.traffic")

router = APIRouter(prefix="/traffic", tags=["traffic"])

SORT_COLUMNS = {"timestamp": NetworkFlow.timestamp, "risk_score": NetworkFlow.risk_score, "confidence": NetworkFlow.confidence, "ingested_at": NetworkFlow.ingested_at}
EXPORT_COLUMNS = [
    "flow_id",
    "timestamp_utc",
    "source",
    "src_ip",
    "src_port",
    "dst_ip",
    "dst_port",
    "protocol",
    "protocol_name",
    "packet_count",
    "byte_count",
    "duration_ms",
    "verdict",
    "predicted_label",
    "confidence",
    "anomaly_score",
    "risk_score",
    "severity",
    "ground_truth",
    "simulation_run_id",
    "dataset_id",
]


def _csv_cell(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, bool):
        return "yes" if value else "no"
    if isinstance(value, (int, float)):
        return str(value)
    text = str(value)
    if text and text[0] in ("=", "+", "-", "@", "\t", "\r"):
        return "'" + text
    return text


def flow_to_dict(flow: NetworkFlow) -> dict[str, Any]:
    return {
        "id": flow.id,
        "timestamp": flow.timestamp,
        "ingested_at": flow.ingested_at,
        "source": flow.source,
        "simulation_run_id": flow.simulation_run_id,
        "dataset_id": flow.dataset_id,
        "src_ip": flow.src_ip,
        "dst_ip": flow.dst_ip,
        "src_port": flow.src_port,
        "dst_port": flow.dst_port,
        "protocol": flow.protocol,
        "protocol_name": flow.protocol_name,
        "packet_count": flow.packet_count,
        "byte_count": flow.byte_count,
        "duration_ms": flow.duration_ms,
        "verdict": flow.verdict,
        "predicted_label": flow.predicted_label,
        "confidence": flow.confidence,
        "anomaly_score": flow.anomaly_score,
        "risk_score": flow.risk_score,
        "severity": flow.severity,
        "ground_truth": flow.ground_truth,
        "is_synthetic": flow.source in ("synthetic_simulation", "synthetic_monitoring"),
        "meta": flow.meta or {},
    }


def _apply_filters(
    q,
    *,
    verdict: str | None,
    source: str | None,
    severity: str | None,
    search: str | None,
    hours: int | None,
    simulation_run_id: str | None,
    dataset_id: str | None,
    min_risk: float | None,
    max_risk: float | None,
    label: str | None,
    since=None,
    until=None,
):
    if verdict:
        q = q.filter(NetworkFlow.verdict == verdict)
    if source:
        q = q.filter(NetworkFlow.source == source)
    if severity:
        q = q.filter(NetworkFlow.severity == severity)
    if label:
        q = q.filter(NetworkFlow.predicted_label == label)
    if min_risk is not None:
        q = q.filter(NetworkFlow.risk_score >= min_risk)
    if max_risk is not None:
        q = q.filter(NetworkFlow.risk_score <= max_risk)
    if hours:
        q = q.filter(NetworkFlow.timestamp >= utcnow() - timedelta(hours=int(hours)))
    if since is not None:
        q = q.filter(NetworkFlow.timestamp >= since)
    if until is not None:
        q = q.filter(NetworkFlow.timestamp <= until)
    if simulation_run_id:
        q = q.filter(NetworkFlow.simulation_run_id == simulation_run_id)
    if dataset_id:
        q = q.filter(NetworkFlow.dataset_id == dataset_id)
    if search:
        like = f"%{search.strip()}%"
        q = q.filter(
            or_(
                NetworkFlow.src_ip.ilike(like),
                NetworkFlow.dst_ip.ilike(like),
                NetworkFlow.id.ilike(like),
                NetworkFlow.predicted_label.ilike(like),
                NetworkFlow.source.ilike(like),
                cast(NetworkFlow.dst_port, String).ilike(like),
            )
        )
    return q


@router.get("")
def list_traffic(
    _: CurrentUser,
    db: DbSession,
    verdict: str | None = None,
    source: str | None = None,
    severity: str | None = None,
    label: str | None = None,
    search: str | None = Query(default=None, max_length=120),
    hours: int | None = Query(default=None, ge=1, le=8760),
    simulation_run_id: str | None = None,
    dataset_id: str | None = None,
    min_risk: float | None = Query(default=None, ge=0, le=100),
    max_risk: float | None = Query(default=None, ge=0, le=100),
    page: int = Query(default=1, ge=1),
    page_size: int | None = Query(default=None, ge=1),
    sort: str = "timestamp",
    order: str = "desc",
) -> dict[str, Any]:
    settings = get_settings()
    size = min(page_size or 25, settings.max_traffic_page_size)
    q = _apply_filters(
        db.query(NetworkFlow),
        verdict=verdict or None,
        source=source or None,
        severity=severity or None,
        label=label or None,
        search=search,
        hours=hours,
        simulation_run_id=simulation_run_id or None,
        dataset_id=dataset_id or None,
        min_risk=min_risk,
        max_risk=max_risk,
    )
    total = int(q.count())
    col = SORT_COLUMNS.get(sort, NetworkFlow.timestamp)
    q = q.order_by(col.asc() if order == "asc" else col.desc(), NetworkFlow.id.asc())
    rows = q.offset((page - 1) * size).limit(size).all()

    source_options = [r[0] for r in db.query(NetworkFlow.source).distinct().order_by(NetworkFlow.source.asc()).all()]
    label_options = [r[0] for r in db.query(NetworkFlow.predicted_label).distinct().order_by(NetworkFlow.predicted_label.asc()).limit(60).all()]
    return {
        "items": [flow_to_dict(f) for f in rows],
        "total": total,
        "page": page,
        "page_size": size,
        "max_page_size": settings.max_traffic_page_size,
        "filters": {"sources": source_options, "labels": label_options},
    }


@router.get("/export")
def export_traffic(
    request: Request,
    user: CurrentUser,
    db: DbSession,
    verdict: str | None = None,
    source: str | None = None,
    severity: str | None = None,
    label: str | None = None,
    search: str | None = Query(default=None, max_length=120),
    hours: int | None = Query(default=None, ge=1, le=8760),
    simulation_run_id: str | None = None,
    dataset_id: str | None = None,
    min_risk: float | None = Query(default=None, ge=0, le=100),
    max_risk: float | None = Query(default=None, ge=0, le=100),
    _rl=Depends(rate_limit("traffic_export", 20, 60)),
) -> StreamingResponse:
    settings = get_settings()
    limit = settings.max_traffic_export_rows
    q = _apply_filters(
        db.query(NetworkFlow),
        verdict=verdict or None,
        source=source or None,
        severity=severity or None,
        label=label or None,
        search=search,
        hours=hours,
        simulation_run_id=simulation_run_id or None,
        dataset_id=dataset_id or None,
        min_risk=min_risk,
        max_risk=max_risk,
    )
    total = int(q.count())
    rows = q.order_by(NetworkFlow.timestamp.desc()).limit(limit + 1).all()
    truncated = len(rows) > limit
    rows = rows[:limit]
    audit(
        db,
        "traffic.exported",
        user=user.username,
        entity_type="traffic",
        detail={"rows": len(rows), "total_matching": total, "truncated": truncated, "filters": {"verdict": verdict, "source": source, "severity": severity, "hours": hours}},
        ip_address=request.client.host if request.client else None,
    )
    db.commit()

    def generate() -> Iterator[str]:
        buffer = io.StringIO()
        writer = csv.writer(buffer, lineterminator="\n")
        writer.writerow(EXPORT_COLUMNS)
        for f in rows:
            writer.writerow(
                [
                    _csv_cell(f.id),
                    _csv_cell(f.timestamp.strftime("%Y-%m-%dT%H:%M:%S.%fZ") if f.timestamp else ""),
                    _csv_cell(f.source),
                    _csv_cell(f.src_ip),
                    f.src_port,
                    _csv_cell(f.dst_ip),
                    f.dst_port,
                    f.protocol,
                    _csv_cell(f.protocol_name),
                    f.packet_count,
                    f.byte_count,
                    round(f.duration_ms, 3),
                    _csv_cell(f.verdict),
                    _csv_cell(f.predicted_label),
                    "" if f.confidence is None else round(f.confidence, 5),
                    "" if f.anomaly_score is None else round(f.anomaly_score, 5),
                    round(f.risk_score, 2),
                    _csv_cell(f.severity),
                    _csv_cell(f.ground_truth),
                    _csv_cell(f.simulation_run_id),
                    _csv_cell(f.dataset_id),
                ]
            )
        yield "\ufeff" + buffer.getvalue()

    filename = f"nids_traffic_export_{len(rows)}rows.csv"
    return StreamingResponse(
        generate(),
        media_type="text/csv; charset=utf-8",
        headers={"Content-Disposition": f'attachment; filename="{filename}"', "X-Export-Rows": str(len(rows)), "X-Export-Truncated": "true" if truncated else "false"},
    )


@router.get("/{flow_id}")
def get_flow(flow_id: str, _: CurrentUser, db: DbSession) -> dict[str, Any]:
    flow = db.get(NetworkFlow, flow_id)
    if flow is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Flow not found.")
    pred = db.query(Prediction).filter(Prediction.flow_id == flow.id).first()
    explanation = dict(pred.explanation or {}) if pred else {}
    triggered = (pred.triggered_rules or []) if pred else []
    # Local explanations are computed for a bounded number of flows during
    # ingestion. When an inspector opens a flow outside that budget, compute
    # its contribution estimate on demand with the same active model.
    if pred is not None and not (pred.top_features or []) and pred.model_id:
        try:
            bundle = registry.get_active(db)
            if bundle is not None and bundle.model_id == pred.model_id and pred.predicted_label in bundle.classes:
                raw = flow.features or {}
                row = np.array(
                    [[np.nan if raw.get(n) is None else float(raw[n]) for n in FEATURE_NAMES]], dtype=float
                )
                probas = np.asarray(bundle.pipeline.predict_proba(pd.DataFrame(row, columns=FEATURE_NAMES)), dtype=float)
                class_idx = np.array([bundle.classes.index(pred.predicted_label)], dtype=int)
                tops, method_key, method_desc = compute_local_explanations(bundle, row, probas, class_idx)
                top = tops[0] if tops else []
                pred.top_features = top
                pred.explanation_method = method_key
                explanation.update(
                    {
                        "top_features": top,
                        "method": method_key,
                        "method_description": method_desc,
                        "on_demand": True,
                        "limitations": build_limitations(
                            bundle,
                            method_key=method_key,
                            window_context=flow.source in ("synthetic_simulation", "synthetic_monitoring", "live_capture", "pcap_analysis"),
                            anomaly_available=bundle.has_anomaly,
                        ),
                    }
                )
                db.commit()
        except Exception as exc:  # noqa: BLE001 - the endpoint still returns stored evidence
            db.rollback()
            logger.warning("On-demand explanation failed for flow %s: %s", flow.id, exc)
    data: dict[str, Any] = {"flow": flow_to_dict(flow), "prediction": None}
    if pred is not None:
        data["prediction"] = {
            "id": pred.id,
            "model_id": pred.model_id,
            "predicted_label": pred.predicted_label,
            "confidence": pred.confidence,
            "verdict": pred.verdict,
            "severity": pred.severity,
            "risk_score": pred.risk_score,
            "anomaly_score": pred.anomaly_score,
            "anomaly_flagged": pred.anomaly_flagged,
            "anomaly_threshold": pred.anomaly_threshold,
            "risk_breakdown": pred.risk_breakdown or {},
            "triggered_rules": triggered,
            "top_features": pred.top_features or [],
            "explanation_method": pred.explanation_method,
            "explanation": explanation,
            "created_at": pred.created_at,
        }
    # Category used to look up threat knowledge.
    category = flow.predicted_label
    if flow.verdict == "benign":
        category = "Benign"
    elif category in ("Benign", "Unscored", ""):
        if triggered:
            top = max(triggered, key=lambda r: float(r.get("weight", 0.0)))
            category = str(top.get("category_hint") or "Suspicious Activity")
        elif pred is not None and pred.anomaly_flagged:
            category = "Unknown Anomaly"
        else:
            category = "Suspicious Activity"
    data["category"] = category
    data["knowledge"] = get_knowledge(category)
    data["investigation_steps"] = investigation_steps_for(category, triggered)
    data["features"] = feature_inspection_rows(flow.features or {})
    # Key feature values for compact display.
    data["feature_summary"] = [
        {"name": name, "display": format_feature_value(name, (flow.features or {}).get(name))}
        for name in ("flow_duration_ms", "packets_per_second", "bytes_per_second", "inbound_outbound_ratio", "syn_count", "ack_count", "connection_completed")
    ]
    alert_rows = db.query(Alert).order_by(Alert.last_seen_at.desc()).limit(1000).all()
    linked = [{"id": a.id, "category": a.category, "severity": a.severity, "status": a.status, "risk_score": a.risk_score} for a in alert_rows if flow.id in (a.flow_ids or [])]
    data["alerts"] = linked
    data["disclaimer"] = "Features, predictions and explanations are stored evidence from the detection pipeline. Raw packet payloads are never stored."
    return data
