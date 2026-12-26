"""Hybrid detection engine: supervised + anomaly + rules -> correlation -> risk -> explain -> persist."""
from __future__ import annotations

import logging
import threading
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from typing import Any

import numpy as np
import pandas as pd
from sqlalchemy.orm import Session

from ..core.events import bus
from ..database.base import utcnow
from ..database.models import Alert, NetworkFlow, Prediction
from ..ml.registry import ModelBundle, ModelRegistry, registry as default_registry
from ..services.settings_service import get_all_settings
from .explain import (
    OCCLUSION_METHOD,
    build_limitations,
    build_summary,
    compute_local_explanations,
)
from .feature_schema import FEATURE_NAMES, protocol_name
from .risk import (
    CONFIDENCE_CAVEAT,
    RISK_DISCLAIMER,
    compute_risk,
    derive_category,
    derive_verdict,
    max_severity,
    score_rules,
    severity_from_risk,
)
from .rules import RuleEngine, RuleState, load_rules
from .types import FlowRecord, ensure_utc, new_id

logger = logging.getLogger("nids.engine")

OPEN_ALERT_STATUSES = ("new", "acknowledged", "investigating")
MAX_ALERT_FLOW_IDS = 200
MAX_ALERT_EVIDENCE = 10
_alert_lock = threading.Lock()  # serialises alert dedup across worker threads


@dataclass
class FlowResult:
    flow_id: str
    timestamp: datetime
    verdict: str
    predicted_label: str
    category: str
    confidence: float | None
    malicious_score: float | None
    anomaly_score: float | None
    anomaly_flagged: bool
    risk_score: float
    severity: str
    triggered_rules: list[dict[str, Any]]
    top_features: list[dict[str, Any]]
    explanation: dict[str, Any]
    breakdown: dict[str, Any]
    alert_ids: list[str] = field(default_factory=list)
    ground_truth: str | None = None
    detection_methods: list[str] = field(default_factory=list)


@dataclass
class BatchResult:
    results: list[FlowResult] = field(default_factory=list)
    new_alert_ids: list[str] = field(default_factory=list)
    updated_alert_ids: list[str] = field(default_factory=list)

    @property
    def verdict_counts(self) -> dict[str, int]:
        counts = {"benign": 0, "suspicious": 0, "malicious": 0}
        for r in self.results:
            counts[r.verdict] = counts.get(r.verdict, 0) + 1
        return counts


class DetectionEngine:
    def __init__(self, registry: ModelRegistry | None = None) -> None:
        self.registry = registry or default_registry

    # ------------------------------------------------------------------
    def process(
        self,
        db: Session,
        flows: list[FlowRecord],
        *,
        source: str,
        window_context: bool = True,
        rule_state: RuleState | None = None,
        persist: bool = True,
        simulation_run_id: str | None = None,
        dataset_id: str | None = None,
        alert_scope: str | None = None,
        explain_all: bool = False,
        explain_limit: int | None = 400,
        emit: bool = True,
    ) -> BatchResult:
        if not flows:
            return BatchResult()

        settings = get_all_settings(db)
        weights = dict(settings.get("risk_weights") or {})
        thresholds = dict(settings.get("severity_thresholds") or {})
        alert_min_risk = float(settings.get("alert_min_risk", 40))
        dedup_window = int(settings.get("alert_dedup_window_seconds", 300))
        anomaly_threshold = float(settings.get("anomaly_score_threshold", 0.95))
        repetition_window = int(settings.get("repetition_window_seconds", 300))
        asset_bonus = float(settings.get("asset_criticality_bonus", 10))
        critical_assets = set(settings.get("critical_assets") or [])

        rules = load_rules(db, enabled_only=True)
        rule_engine = RuleEngine(rules, window_context=window_context, state=rule_state)
        bundle: ModelBundle | None = self.registry.get_active(db)

        n = len(flows)
        X = np.array(
            [[(np.nan if f.features.get(name) is None else float(f.features[name])) for name in FEATURE_NAMES] for f in flows],
            dtype=float,
        )

        probas: np.ndarray | None = None
        pred_idx: np.ndarray | None = None
        malicious_scores: np.ndarray | None = None
        if bundle is not None:
            try:
                probas = bundle.pipeline.predict_proba(pd.DataFrame(X, columns=FEATURE_NAMES))
                pred_idx = np.argmax(probas, axis=1)
                malicious_scores = 1.0 - probas[:, bundle.benign_index]
            except Exception as exc:  # noqa: BLE001 - incompatible inputs must not crash ingestion
                logger.error("Supervised inference failed: %s", exc)
                bundle = None
                probas = pred_idx = malicious_scores = None

        anomaly_scores: np.ndarray | None = None
        anomaly_flags: np.ndarray | None = None
        anomaly_available = bundle is not None and bundle.has_anomaly
        anomaly_failure: str | None = None
        if bundle is not None and bundle.has_anomaly:
            try:
                raw = -bundle.anomaly_pipeline.score_samples(pd.DataFrame(X, columns=FEATURE_NAMES))
                q = np.asarray(bundle.anomaly_quantiles, dtype=float)
                grid = np.linspace(0.0, 1.0, len(q))
                anomaly_scores = np.clip(np.interp(raw, q, grid), 0.0, 1.0)
                anomaly_flags = anomaly_scores >= anomaly_threshold
            except Exception as exc:  # noqa: BLE001
                logger.error("Anomaly inference failed: %s", exc)
                anomaly_available = False
                anomaly_failure = str(exc)
                anomaly_scores = anomaly_flags = None

        intermediate: list[dict[str, Any]] = []
        flagged_indices: list[int] = []
        scope = alert_scope or simulation_run_id or dataset_id or "live"

        for i, flow in enumerate(flows):
            flow.timestamp = ensure_utc(flow.timestamp)
            bundle_ok = bundle is not None and probas is not None
            if bundle_ok:
                label = bundle.classes[int(pred_idx[i])]  # type: ignore[index]
                confidence: float | None = float(probas[i, pred_idx[i]])  # type: ignore[index]
                p_mal: float | None = float(malicious_scores[i])  # type: ignore[index]
            else:
                label = "Unscored"
                confidence = None
                p_mal = None

            supervised = {
                "available": bundle_ok,
                "raw": p_mal,
                "malicious_score": p_mal,
                "detail": (
                    f"{bundle.algorithm} predicted {label} with confidence {confidence:.3f}; malicious-class score {p_mal:.3f}"
                    if bundle_ok and bundle is not None and confidence is not None and p_mal is not None
                    else ""
                ),
                "reason": None if bundle_ok else (self.registry.error or "No active supervised model is configured"),
            }

            if anomaly_available and anomaly_scores is not None and anomaly_flags is not None:
                a_score = float(anomaly_scores[i])
                a_flag = bool(anomaly_flags[i])
                anomaly = {
                    "available": True,
                    "raw": a_score,
                    "score": round(a_score, 4),
                    "flagged": a_flag,
                    "threshold": anomaly_threshold,
                    "detail": f"Isolation Forest anomaly score {a_score:.3f} vs threshold {anomaly_threshold:.2f} ({'above' if a_flag else 'below'} threshold)",
                }
            else:
                a_score = None
                a_flag = False
                anomaly = {
                    "available": False,
                    "raw": None,
                    "score": None,
                    "flagged": False,
                    "threshold": anomaly_threshold,
                    "detail": "",
                    "reason": anomaly_failure or (self.registry.error if bundle is None else "The active model bundle has no anomaly detector"),
                }

            triggered_raw = rule_engine.evaluate(flow, flow.features)
            rule_score, _, triggered = score_rules(triggered_raw)
            rules_detail = f"{len(triggered)} rule(s) triggered" if triggered else "No rules triggered"
            if not window_context:
                rules_detail += "; windowed rules skipped (no timing context)"
            rules_sig = {
                "available": True,
                "raw": rule_score,
                "triggered": triggered,
                "detail": rules_detail,
            }

            flagged_now = (p_mal is not None and p_mal >= 0.5) or a_flag or bool(triggered)
            ts = flow.timestamp.timestamp()
            rep_raw, rep_count, _ = rule_engine.repetition_raw(flow.src_ip, ts, flagged_now, repetition_window)
            repetition = {
                "available": window_context,
                "raw": rep_raw if window_context else None,
                "detail": f"{rep_count} flagged flow(s) from {flow.src_ip} within {repetition_window}s (saturates at 5)" if window_context else "",
                "reason": None if window_context else "No timing context available for this data source; repetition scoring skipped",
            }

            matched_assets = [ip for ip in (flow.src_ip, flow.dst_ip) if ip in critical_assets]
            asset = {
                "available": True,
                "bonus": asset_bonus if matched_assets else 0.0,
                "configured_bonus": asset_bonus,
                "matched_assets": sorted(set(matched_assets)),
                "reason": None if matched_assets else "No critical asset matched",
            }

            risk, severity, breakdown = compute_risk(
                supervised=supervised,
                anomaly=anomaly,
                rules=rules_sig,
                repetition=repetition,
                asset=asset,
                weights=weights,
                thresholds=thresholds,
            )
            verdict = derive_verdict(
                supervised=supervised,
                anomaly=anomaly,
                triggered_rules=triggered,
                rule_score=rule_score,
                risk=risk,
                predicted_label=label,
                confidence=confidence,
            )
            category = derive_category(
                verdict=verdict,
                predicted_label=label,
                supervised=supervised,
                anomaly=anomaly,
                triggered_rules=triggered,
            )
            if flagged_now:
                rule_engine.register_flagged(flow.src_ip, ts)

            methods: list[str] = []
            evidence: list[str] = []
            if bundle_ok and bundle is not None and confidence is not None and p_mal is not None:
                methods.append(f"supervised:{bundle.algorithm}")
                evidence.append(
                    f"Supervised model ({bundle.algorithm}) predicted {label} with confidence {confidence:.3f} "
                    f"(malicious-class score {p_mal:.3f})"
                )
            if a_flag and anomaly.get("score") is not None:
                methods.append("anomaly:isolation_forest")
                evidence.append(f"Isolation Forest anomaly score {anomaly['score']:.3f} exceeded threshold {anomaly_threshold:.2f}")
            if triggered:
                methods.append("rules:" + ",".join(r["rule_key"] for r in triggered))
                for r in triggered:
                    evidence.append(f"Rule [{r['name']}]: {r['evidence']}")

            if verdict != "benign":
                flagged_indices.append(i)
            intermediate.append(
                {
                    "label": label,
                    "confidence": confidence,
                    "p_mal": p_mal,
                    "supervised": supervised,
                    "anomaly": anomaly,
                    "a_score": a_score,
                    "a_flag": a_flag,
                    "triggered": triggered,
                    "verdict": verdict,
                    "category": category,
                    "risk": risk,
                    "severity": severity,
                    "breakdown": breakdown,
                    "methods": methods,
                    "evidence": evidence,
                }
            )

        # ---------------- local explanations (only where useful) --------
        if explain_all:
            explain_mask = list(range(n))
        else:
            explain_mask = list(flagged_indices)
        if explain_limit is not None and len(explain_mask) > explain_limit:
            explain_mask = explain_mask[:explain_limit]
        top_features_map: dict[int, list[dict[str, Any]]] = {}
        method_key: str | None = None
        method_desc: str | None = None
        if bundle is not None and probas is not None and pred_idx is not None and explain_mask:
            try:
                tops, method_key, method_desc = compute_local_explanations(
                    bundle,
                    X[explain_mask],
                    probas[explain_mask],
                    pred_idx[explain_mask],
                )
                for pos, row_index in enumerate(explain_mask):
                    top_features_map[row_index] = tops[pos]
            except Exception as exc:  # noqa: BLE001
                logger.error("Local explanation failed: %s", exc)
                method_key = None
                method_desc = None

        limitations = build_limitations(
            bundle, method_key=method_key, window_context=window_context, anomaly_available=anomaly_available
        )

        results: list[FlowResult] = []
        new_alert_ids: list[str] = []
        updated_alert_ids: list[str] = []
        now = utcnow()

        for i, flow in enumerate(flows):
            item = intermediate[i]
            top = top_features_map.get(i, [])
            explanation = {
                "summary": build_summary(
                    verdict=item["verdict"],
                    predicted_label=item["label"],
                    confidence=item["confidence"],
                    malicious_score=item["p_mal"],
                    anomaly=item["anomaly"],
                    triggered_rules=item["triggered"],
                    risk_score=item["risk"],
                    severity=item["severity"],
                    top_features=top,
                    algorithm=bundle.algorithm if bundle is not None and probas is not None else None,
                    window_context=window_context,
                ),
                "method": method_key,
                "method_description": method_desc
                or ("No active supervised model: explanations rely on rule and anomaly evidence only." if bundle is None else "No local model contribution was computed for this flow."),
                "top_features": top,
                "local_vs_global_note": "This list is a local contribution estimate for this prediction. Global feature importance is reported separately on the Model Intelligence page.",
                "limitations": limitations,
                "confidence_caveat": CONFIDENCE_CAVEAT,
                "risk_disclaimer": RISK_DISCLAIMER,
                "model_id": bundle.model_id if bundle is not None and probas is not None else None,
                "model_algorithm": bundle.algorithm if bundle is not None and probas is not None else None,
                "model_trained_on_synthetic": bundle.is_synthetic if bundle is not None and probas is not None else None,
            }

            alert_ids: list[str] = []
            if persist:
                flow_row = NetworkFlow(
                    id=flow.flow_id,
                    timestamp=flow.timestamp,
                    ingested_at=now,
                    source=source,
                    simulation_run_id=simulation_run_id or flow.simulation_run_id,
                    dataset_id=dataset_id or flow.dataset_id,
                    src_ip=flow.src_ip,
                    dst_ip=flow.dst_ip,
                    src_port=int(flow.src_port),
                    dst_port=int(flow.dst_port),
                    protocol=int(flow.protocol),
                    protocol_name=protocol_name(flow.protocol),
                    packet_count=int(flow.packet_count),
                    byte_count=int(flow.byte_count),
                    duration_ms=float(flow.duration_ms),
                    verdict=item["verdict"],
                    predicted_label=item["label"],
                    confidence=item["confidence"],
                    anomaly_score=item["a_score"],
                    risk_score=item["risk"],
                    severity=item["severity"],
                    ground_truth=flow.ground_truth,
                    features=flow.features,
                    meta={**flow.meta, "alert_scope": scope},
                )
                pred_row = Prediction(
                    flow_id=flow.flow_id,
                    model_id=bundle.model_id if bundle is not None and probas is not None else None,
                    predicted_label=item["label"],
                    confidence=item["confidence"],
                    verdict=item["verdict"],
                    severity=item["severity"],
                    risk_score=item["risk"],
                    anomaly_score=item["a_score"],
                    anomaly_flagged=item["a_flag"],
                    anomaly_threshold=anomaly_threshold if item["anomaly"].get("available") else None,
                    risk_breakdown=item["breakdown"],
                    triggered_rules=item["triggered"],
                    explanation=explanation,
                    top_features=top,
                    explanation_method=method_key,
                    created_at=now,
                )
                db.add(flow_row)
                db.add(pred_row)

                should_alert = item["verdict"] != "benign" and (item["risk"] >= alert_min_risk or item["verdict"] == "malicious")
                if should_alert:
                    alert, created = self._upsert_alert(
                        db,
                        flow=flow,
                        verdict=item["verdict"],
                        category=item["category"],
                        severity=item["severity"],
                        risk=item["risk"],
                        confidence=item["confidence"],
                        methods=item["methods"],
                        evidence=item["evidence"],
                        dedup_window=dedup_window,
                        scope=scope,
                        thresholds=thresholds,
                        now=now,
                    )
                    alert_ids.append(alert.id)
                    (new_alert_ids if created else updated_alert_ids).append(alert.id)

            results.append(
                FlowResult(
                    flow_id=flow.flow_id,
                    timestamp=flow.timestamp,
                    verdict=item["verdict"],
                    predicted_label=item["label"],
                    category=item["category"],
                    confidence=item["confidence"],
                    malicious_score=item["p_mal"],
                    anomaly_score=item["a_score"],
                    anomaly_flagged=bool(item["a_flag"]),
                    risk_score=item["risk"],
                    severity=item["severity"],
                    triggered_rules=item["triggered"],
                    top_features=top,
                    explanation=explanation,
                    breakdown=item["breakdown"],
                    alert_ids=alert_ids,
                    ground_truth=flow.ground_truth,
                    detection_methods=item["methods"],
                )
            )

        if persist:
            db.commit()
            if emit:
                counts = BatchResult(results=results).verdict_counts
                bus.publish(
                    "flows",
                    {
                        "count": n,
                        "source": source,
                        "verdicts": counts,
                        "new_alerts": len(set(new_alert_ids)),
                        "updated_alerts": len(set(updated_alert_ids)),
                        "simulation_run_id": simulation_run_id,
                        "dataset_id": dataset_id,
                    },
                )
                if new_alert_ids:
                    bus.publish("alerts", {"new": len(set(new_alert_ids)), "updated": len(set(updated_alert_ids))})
        return BatchResult(results=results, new_alert_ids=new_alert_ids, updated_alert_ids=updated_alert_ids)

    # ------------------------------------------------------------------
    def _upsert_alert(
        self,
        db: Session,
        *,
        flow: FlowRecord,
        verdict: str,
        category: str,
        severity: str,
        risk: float,
        confidence: float | None,
        methods: list[str],
        evidence: list[str],
        dedup_window: int,
        scope: str,
        thresholds: dict[str, float],
        now: datetime,
    ) -> tuple[Alert, bool]:
        dedup_key = f"{flow.src_ip}|{category}|{scope}"
        with _alert_lock:
            db.flush()  # make alerts added earlier in this transaction visible to the query
            cutoff = flow.timestamp - timedelta(seconds=dedup_window)
            existing: Alert | None = (
                db.query(Alert)
                .filter(
                    Alert.dedup_key == dedup_key,
                    Alert.status.in_(OPEN_ALERT_STATUSES),
                    Alert.last_seen_at >= cutoff,
                )
                .order_by(Alert.last_seen_at.desc())
                .first()
            )
            if existing is not None:
                existing.occurrence_count += 1
                existing.last_seen_at = max(existing.last_seen_at, flow.timestamp, now)
                existing.updated_at = now
                if risk > existing.risk_score:
                    existing.risk_score = risk
                    existing.severity = severity_from_risk(risk, thresholds)
                if confidence is not None and (existing.confidence is None or confidence > existing.confidence):
                    existing.confidence = confidence
                if verdict == "malicious":
                    existing.verdict = "malicious"
                merged_methods = list(existing.detection_methods or [])
                for m in methods:
                    if m not in merged_methods:
                        merged_methods.append(m)
                existing.detection_methods = merged_methods
                merged_evidence = list(existing.evidence or [])
                for e in evidence:
                    if e in merged_evidence:
                        merged_evidence.remove(e)
                    merged_evidence.append(e)
                existing.evidence = merged_evidence[-MAX_ALERT_EVIDENCE:]
                ids = list(existing.flow_ids or [])
                if flow.flow_id not in ids:
                    ids.append(flow.flow_id)
                existing.flow_ids = ids[-MAX_ALERT_FLOW_IDS:]
                return existing, False

            alert = Alert(
                id=new_id("ALT"),
                created_at=now,
                last_seen_at=max(now, flow.timestamp),
                updated_at=now,
                source=flow.source or "api",
                dedup_key=dedup_key,
                category=category,
                verdict=verdict,
                severity=severity,
                risk_score=risk,
                confidence=confidence,
                src_ip=flow.src_ip,
                dst_ip=flow.dst_ip,
                dst_port=int(flow.dst_port),
                protocol_name=protocol_name(flow.protocol),
                detection_methods=methods,
                evidence=evidence[:MAX_ALERT_EVIDENCE],
                flow_ids=[flow.flow_id],
                occurrence_count=1,
                status="new",
                notes=[],
            )
            db.add(alert)
            return alert, True


engine = DetectionEngine()
