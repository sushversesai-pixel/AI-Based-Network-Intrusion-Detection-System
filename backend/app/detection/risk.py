"""Transparent heuristic risk scoring, severity mapping and verdict correlation."""
from __future__ import annotations

from typing import Any

from ..core.defaults import RULE_WEIGHT_BY_SEVERITY, SEVERITY_ORDER

RISK_DISCLAIMER = (
    "The risk score is a transparent heuristic prioritisation score between 0 and 100, "
    "not a calibrated probability that an attack occurred."
)
CONFIDENCE_CAVEAT = (
    "Model confidence is the predicted class probability from the trained model, "
    "not the probability that a real-world attack definitely occurred."
)


def severity_from_risk(risk: float, thresholds: dict[str, float]) -> str:
    if risk >= thresholds.get("critical", 85):
        return "critical"
    if risk >= thresholds.get("high", 70):
        return "high"
    if risk >= thresholds.get("medium", 50):
        return "medium"
    if risk >= thresholds.get("low", 25):
        return "low"
    return "informational"


def max_severity(*severities: str) -> str:
    best = "informational"
    for sev in severities:
        if sev in SEVERITY_ORDER and SEVERITY_ORDER.index(sev) > SEVERITY_ORDER.index(best):
            best = sev
    return best


def score_rules(triggered: list[dict[str, Any]]) -> tuple[float, float, list[dict[str, Any]]]:
    """Return (rule_score 0..1, max_weight, enriched triggers)."""
    if not triggered:
        return 0.0, 0.0, []
    enriched = []
    weights = []
    for rule in triggered:
        weight = float(rule.get("weight") or RULE_WEIGHT_BY_SEVERITY.get(rule.get("severity", "medium"), 0.45))
        weights.append(weight)
        enriched.append({**rule, "weight": weight})
    raw = min(1.0, max(weights) + 0.1 * (len(weights) - 1))
    return round(raw, 4), max(weights), enriched


def derive_verdict(
    *,
    supervised: dict[str, Any],
    anomaly: dict[str, Any],
    triggered_rules: list[dict[str, Any]],
    rule_score: float,
    risk: float,
    predicted_label: str,
    confidence: float | None,
) -> str:
    """Correlate all engine outputs; no single engine can silently void another."""
    p_mal = supervised.get("malicious_score") if supervised.get("available") else None
    anomaly_flagged = bool(anomaly.get("available") and anomaly.get("flagged"))
    any_rule = len(triggered_rules) > 0

    if p_mal is not None:
        if (p_mal >= 0.5 and risk >= 50) or p_mal >= 0.8:
            return "malicious"
        predicted_attack = predicted_label != "Benign"
        if predicted_attack or p_mal >= 0.3 or anomaly_flagged or any_rule or risk >= 25:
            return "suspicious"
        return "benign"

    # No supervised model available: rules and anomaly evidence still count.
    if rule_score >= 0.6 and any_rule and risk >= 70:
        return "malicious"
    if anomaly_flagged or any_rule or risk >= 25:
        return "suspicious"
    return "benign"


def derive_category(
    *,
    verdict: str,
    predicted_label: str,
    supervised: dict[str, Any],
    anomaly: dict[str, Any],
    triggered_rules: list[dict[str, Any]],
) -> str:
    if verdict == "benign":
        return "Benign"
    supervised_available = bool(supervised.get("available"))
    p_mal = supervised.get("malicious_score") if supervised_available else None
    if supervised_available and predicted_label != "Benign" and p_mal is not None and p_mal >= 0.5:
        return predicted_label
    if triggered_rules:
        top = max(triggered_rules, key=lambda r: float(r.get("weight", 0.0)))
        return str(top.get("category_hint") or "Suspicious Activity")
    if anomaly.get("available") and anomaly.get("flagged"):
        return "Unknown Anomaly"
    if supervised_available and predicted_label != "Benign":
        return predicted_label
    return "Suspicious Activity"


def compute_risk(
    *,
    supervised: dict[str, Any],
    anomaly: dict[str, Any],
    rules: dict[str, Any],
    repetition: dict[str, Any],
    asset: dict[str, Any],
    weights: dict[str, float],
    thresholds: dict[str, float],
) -> tuple[float, str, dict[str, Any]]:
    """Combine available detection signals with re-normalised weights.

    Each input dict has ``available`` (bool), ``raw`` (0..1 or None) and ``detail``.
    Unavailable signals are excluded from the weighted average (weights are
    re-normalised across available signals) and documented in the breakdown.
    """
    components: dict[str, dict[str, Any]] = {}
    total_w = 0.0
    for key in ("supervised", "anomaly", "rules", "repetition"):
        signal = {"supervised": supervised, "anomaly": anomaly, "rules": rules, "repetition": repetition}[key]
        configured_w = float(weights.get(key, 0.0))
        raw = signal.get("raw")
        available = bool(signal.get("available")) and raw is not None
        total_w += configured_w if available else 0.0
        components[key] = {
            "available": available,
            "raw": round(float(raw), 4) if (available and raw is not None) else None,
            "weight": round(configured_w, 4),
            "detail": signal.get("detail", ""),
            "reason": None if available else signal.get("reason", "Signal unavailable"),
        }
        if key == "rules":
            components[key]["triggered"] = signal.get("triggered", [])

    breakdown_components: dict[str, dict[str, Any]] = {}
    base = 0.0
    for key, comp in components.items():
        if comp["available"] and total_w > 0:
            effective = comp["weight"] / total_w
            points = comp["raw"] * effective * 100.0
            comp["effective_weight"] = round(effective, 4)
            comp["points"] = round(points, 2)
            base += points
        else:
            comp["effective_weight"] = 0.0
            comp["points"] = 0.0
        breakdown_components[key] = comp

    bonus = float(asset.get("bonus", 0.0)) if asset.get("available") else 0.0
    risk = round(max(0.0, min(100.0, base + bonus)), 1)
    severity = severity_from_risk(risk, thresholds)

    breakdown = {
        "risk_score": risk,
        "severity": severity,
        "is_heuristic": True,
        "disclaimer": RISK_DISCLAIMER,
        "weights_configured": weights,
        "available_weight_total": round(total_w, 4),
        "base_score": round(base, 2),
        "components": breakdown_components,
        "asset_criticality": {
            "available": bool(asset.get("available")),
            "bonus": round(bonus, 2),
            "configured_bonus": asset.get("configured_bonus", 0.0),
            "matched_assets": asset.get("matched_assets", []),
            "reason": asset.get("reason"),
        },
        "severity_thresholds": thresholds,
    }
    return risk, severity, breakdown
