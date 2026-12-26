"""Explainable AI: local contribution fallback and deterministic explanation text.

SHAP is intentionally not a dependency (it is large for student laptops and not
required). Local contributions use:
- Logistic Regression: exact additive logit contributions (coefficient x scaled value).
- Tree ensembles (Random Forest): occlusion fallback - the drop in predicted-class
  probability when one feature is replaced with its training median.
These are clearly labelled as local contribution estimates, distinct from the
global feature importance shown on the Model Intelligence page.
"""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from .feature_schema import FEATURE_BY_NAME, FEATURE_NAMES, format_feature_value
from .risk import CONFIDENCE_CAVEAT, RISK_DISCLAIMER

OCCLUSION_METHOD = "occlusion_probability_drop"
LINEAR_METHOD = "linear_logit_contribution"

METHOD_DESCRIPTIONS = {
    OCCLUSION_METHOD: (
        "Occlusion fallback: drop in the predicted-class probability when the feature is replaced "
        "by the training median. A lightweight local contribution estimate, not a SHAP value."
    ),
    LINEAR_METHOD: (
        "Linear contribution: coefficient multiplied by the standardized feature value for the "
        "predicted class (exact additive logit contribution of the logistic regression model)."
    ),
}


def _frame(X: np.ndarray) -> pd.DataFrame:
    return pd.DataFrame(X, columns=FEATURE_NAMES)


def _top_from_scores(
    scores_row: np.ndarray,
    X_row: np.ndarray,
    k: int,
    *,
    positive_only: bool,
) -> list[dict[str, Any]]:
    order = np.argsort(-scores_row)
    items: list[dict[str, Any]] = []
    for j in order:
        score = float(scores_row[j])
        if positive_only and score <= 1e-6:
            break
        if not positive_only and score < 0:
            break
        value = float(X_row[j]) if np.isfinite(X_row[j]) else None
        spec = FEATURE_BY_NAME[FEATURE_NAMES[j]]
        items.append(
            {
                "feature": FEATURE_NAMES[j],
                "label": spec["label"],
                "value": value,
                "display_value": format_feature_value(FEATURE_NAMES[j], value),
                "contribution": round(score, 5),
                "direction": "supports_prediction",
            }
        )
        if len(items) >= k:
            break
    return items


def compute_local_explanations(
    bundle: Any,
    X: np.ndarray,
    base_probas: np.ndarray,
    class_indices: np.ndarray,
    *,
    k: int = 5,
) -> tuple[list[list[dict[str, Any]]], str, str]:
    """Compute local top-k feature contributions for each row in ``X``.

    Returns ``(top_features_per_row, method_key, method_description)``.
    """
    m = X.shape[0]
    if m == 0:
        return [], OCCLUSION_METHOD, METHOD_DESCRIPTIONS[OCCLUSION_METHOD]
    pipe = bundle.pipeline
    steps = getattr(pipe, "named_steps", {})
    imputer = steps.get("imputer")
    scaler = steps.get("scaler")
    clf = steps.get("clf")

    if clf is not None and imputer is not None and scaler is not None and hasattr(clf, "coef_"):
        try:
            transformed = imputer.transform(_frame(X))
            transformed = np.asarray(scaler.transform(transformed), dtype=float)
            coef = np.asarray(clf.coef_, dtype=float)
            n_classes = len(bundle.classes)
            rows: list[list[dict[str, Any]]] = []
            for i in range(m):
                ci = int(class_indices[i])
                if coef.shape[0] == 1 and n_classes == 2:
                    coef_row = coef[0] if ci == 1 else -coef[0]
                else:
                    coef_row = coef[ci]
                contrib = coef_row * transformed[i]
                rows.append(_top_from_scores(contrib, X[i], k, positive_only=True))
            return rows, LINEAR_METHOD, METHOD_DESCRIPTIONS[LINEAR_METHOD]
        except Exception:  # noqa: BLE001 - fall through to occlusion
            pass

    medians = bundle.training_medians or {}
    row_idx = np.arange(m)
    base = base_probas[row_idx, class_indices]
    deltas = np.zeros((m, len(FEATURE_NAMES)), dtype=float)
    for j, name in enumerate(FEATURE_NAMES):
        Xm = X.copy()
        Xm[:, j] = medians.get(name, 0.0)
        alt = pipe.predict_proba(_frame(Xm))
        deltas[:, j] = base - alt[row_idx, class_indices]
    top = [_top_from_scores(deltas[i], X[i], k, positive_only=True) for i in range(m)]
    return top, OCCLUSION_METHOD, METHOD_DESCRIPTIONS[OCCLUSION_METHOD]


def build_limitations(
    bundle: Any | None,
    *,
    method_key: str | None,
    window_context: bool,
    anomaly_available: bool,
) -> list[str]:
    limitations = [
        CONFIDENCE_CAVEAT,
        "Explanations are generated deterministically from flow-level features and detector evidence; "
        "packet payloads, application logs and authentication telemetry are not inspected.",
    ]
    if bundle is not None:
        if method_key == OCCLUSION_METHOD:
            limitations.append(METHOD_DESCRIPTIONS[OCCLUSION_METHOD] + " It is a fallback, not SHAP.")
        elif method_key == LINEAR_METHOD:
            limitations.append(METHOD_DESCRIPTIONS[LINEAR_METHOD])
        if not anomaly_available:
            limitations.append("The active model bundle has no anomaly detector, so the anomaly signal was unavailable.")
        if getattr(bundle, "is_synthetic", False):
            limitations.append("The active model was trained on synthetic data; its probabilities reflect synthetic patterns only.")
    else:
        limitations.append("No supervised model was active; this result relies on rule-based and/or anomaly evidence only.")
    if not window_context:
        limitations.append("This data source has no timing context, so windowed rules and repetition scoring were not evaluated.")
    limitations.append(
        "Isolation Forest anomaly detection learns only from normal traffic patterns and may flag rare legitimate behaviour; "
        "anomalies are labelled suspicious, not confirmed zero-day attacks."
    )
    return limitations


def build_summary(
    *,
    verdict: str,
    predicted_label: str,
    confidence: float | None,
    malicious_score: float | None,
    anomaly: dict[str, Any],
    triggered_rules: list[dict[str, Any]],
    risk_score: float,
    severity: str,
    top_features: list[dict[str, Any]],
    algorithm: str | None,
    window_context: bool,
) -> str:
    """Deterministic, evidence-grounded explanation text (no generative AI)."""
    anomaly_ok = bool(anomaly.get("available"))
    anomaly_flagged = anomaly_ok and bool(anomaly.get("flagged"))
    anomaly_text = (
        f"anomaly score {anomaly['score']:.3f} vs threshold {anomaly['threshold']:.2f}"
        if anomaly_ok and anomaly.get("score") is not None
        else "anomaly detector unavailable"
    )

    if verdict == "benign":
        if algorithm and confidence is not None:
            model_text = f"the supervised {algorithm} model predicted Benign with confidence {confidence:.2f} (malicious-class score {malicious_score:.2f})"
        else:
            model_text = "no supervised model is active"
        return (
            f"No detection engine flagged this flow: {model_text}; {anomaly_text}; "
            f"{len(triggered_rules)} detection rule(s) triggered. Heuristic risk score {risk_score:.0f}/100 ({severity})."
        )

    lead = "Likely malicious activity" if verdict == "malicious" else "Suspicious activity"
    parts: list[str] = [f"{lead} was detected (category: {predicted_label if predicted_label not in ('Benign', 'Unscored') else 'heuristic category'})."]
    if algorithm and confidence is not None and malicious_score is not None:
        parts.append(
            f"The supervised {algorithm} model predicted {predicted_label} with confidence {confidence:.2f} "
            f"(malicious-class score {malicious_score:.2f})."
        )
    else:
        parts.append("No supervised model was available, so this verdict relies on rule and anomaly evidence.")

    if anomaly_ok and anomaly.get("score") is not None:
        if anomaly_flagged:
            parts.append(f"The Isolation Forest anomaly score {anomaly['score']:.3f} exceeded the configured threshold {anomaly['threshold']:.2f}.")
        else:
            parts.append(f"The Isolation Forest anomaly score {anomaly['score']:.3f} stayed below the configured threshold {anomaly['threshold']:.2f}.")

    if triggered_rules:
        names = ", ".join(r["name"] for r in triggered_rules)
        parts.append(f"{len(triggered_rules)} detection rule(s) triggered: {names}.")
        top_rule = max(triggered_rules, key=lambda r: float(r.get("weight", 0.0)))
        parts.append(f"Key rule evidence: {top_rule['evidence']}.")
    else:
        parts.append("No detection rules triggered.")
        if not window_context:
            parts.append("Windowed rules were not evaluated because this data source has no timing context.")

    if top_features:
        labels = ", ".join(f"{t['label']} ({t['display_value']})" for t in top_features[:3])
        parts.append(f"Top local contributors to the model's prediction: {labels}.")

    parts.append(f"Heuristic risk score {risk_score:.0f}/100 ({severity}); {RISK_DISCLAIMER[0].lower() + RISK_DISCLAIMER[1:]}")
    return " ".join(parts)


def feature_inspection_rows(features: dict[str, Any]) -> list[dict[str, Any]]:
    """All schema features with availability and display formatting."""
    rows = []
    for name in FEATURE_NAMES:
        spec = FEATURE_BY_NAME[name]
        value = features.get(name)
        if value is None:
            rows.append({"name": name, "label": spec["label"], "unit": spec["unit"], "group": spec["group"], "description": spec["description"], "value": None, "display": "Unavailable", "available": False})
            continue
        try:
            num = float(value)
            if not np.isfinite(num):
                raise ValueError
        except (TypeError, ValueError):
            rows.append({"name": name, "label": spec["label"], "unit": spec["unit"], "group": spec["group"], "description": spec["description"], "value": None, "display": "Unavailable", "available": False})
            continue
        rows.append({"name": name, "label": spec["label"], "unit": spec["unit"], "group": spec["group"], "description": spec["description"], "value": num, "display": format_feature_value(name, num), "available": True})
    return rows
