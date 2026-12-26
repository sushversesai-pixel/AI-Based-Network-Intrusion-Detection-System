"""Leakage-safe training pipeline: Random Forest, Logistic Regression baseline, Isolation Forest.

Split protocol (fixed seed):
1. Exact duplicate feature+label rows are removed before splitting.
2. Stratified 60% train / 20% validation / 20% test split.
3. Imputer/scaler are fitted inside scikit-learn pipelines on the training split only.
4. Validation split is used for training history and threshold analysis only.
5. The test split is evaluated once for final metrics; it is never used to tune.
6. Isolation Forest is fitted on benign training rows only; anomaly scores are
   calibrated against the benign-training score distribution stored in the bundle.
"""
from __future__ import annotations

import platform
import time
from typing import Any, Callable

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from ..detection.feature_schema import FEATURE_NAMES, FEATURE_SCHEMA_VERSION
from .dataset import PreparedDataset

ProgressFn = Callable[[int, str, str], None]

ALGORITHM_LABELS = {
    "random_forest": "Random Forest",
    "logistic_regression": "Logistic Regression (baseline)",
}
DEFAULT_HYPERPARAMS: dict[str, dict[str, Any]] = {
    "random_forest": {"n_estimators": 80, "max_depth": 16, "min_samples_leaf": 1},
    "logistic_regression": {"C": 1.0, "max_iter": 1000},
}
SEED = 42
MAX_EVAL_POINTS = 60


class TrainingInputError(Exception):
    """Raised for user-fixable dataset or configuration problems."""


def validate_hyperparams(algorithm: str, params: dict[str, Any] | None) -> dict[str, Any]:
    if algorithm not in ALGORITHM_LABELS:
        raise TrainingInputError(f"Unsupported algorithm '{algorithm}'. Choose random_forest or logistic_regression.")
    params = params or {}
    defaults = DEFAULT_HYPERPARAMS[algorithm]
    unknown = set(params) - set(defaults)
    if unknown:
        raise TrainingInputError(f"Unknown hyperparameter(s) for {algorithm}: {', '.join(sorted(unknown))}.")

    def _int(name: str, lo: int, hi: int) -> int:
        value = params.get(name, defaults[name])
        if isinstance(value, bool) or not isinstance(value, (int, float)) or float(value) != int(value):
            raise TrainingInputError(f"{name} must be an integer.")
        value = int(value)
        if not lo <= value <= hi:
            raise TrainingInputError(f"{name} must be between {lo} and {hi}.")
        return value

    def _float(name: str, lo: float, hi: float) -> float:
        value = params.get(name, defaults[name])
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise TrainingInputError(f"{name} must be a number.")
        value = float(value)
        if not lo <= value <= hi:
            raise TrainingInputError(f"{name} must be between {lo} and {hi}.")
        return value

    if algorithm == "random_forest":
        out = {
            "n_estimators": _int("n_estimators", 10, 300),
            "max_depth": _int("max_depth", 4, 40),
            "min_samples_leaf": _int("min_samples_leaf", 1, 20),
            "random_state": SEED,
        }
        return out
    return {"C": _float("C", 0.01, 100.0), "max_iter": _int("max_iter", 100, 3000), "random_state": SEED}


def _downsample(xs: np.ndarray, ys: np.ndarray, max_points: int = MAX_EVAL_POINTS) -> tuple[list[float], list[float]]:
    if len(xs) > max_points:
        idx = np.unique(np.linspace(0, len(xs) - 1, max_points).astype(int))
        xs, ys = xs[idx], ys[idx]
    return [round(float(v), 5) for v in xs], [round(float(v), 5) for v in ys]


def _binary_scores(proba: np.ndarray, classes: list[str], threshold: float, y_bin: np.ndarray) -> dict[str, float]:
    pred = (proba >= threshold).astype(int)
    tp = int(((pred == 1) & (y_bin == 1)).sum())
    fp = int(((pred == 1) & (y_bin == 0)).sum())
    fn = int(((pred == 0) & (y_bin == 1)).sum())
    tn = int(((pred == 0) & (y_bin == 0)).sum())
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    fpr = fp / (fp + tn) if (fp + tn) else 0.0
    fnr = fn / (fn + tp) if (fn + tp) else 0.0
    return {"precision": precision, "recall": recall, "f1": f1, "fpr": fpr, "fnr": fnr}


def evaluate_model(
    pipe: Pipeline,
    classes: list[str],
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    X_val: pd.DataFrame,
    y_val: np.ndarray,
    X_test: pd.DataFrame,
    y_test: np.ndarray,
) -> dict[str, Any]:
    benign_idx = classes.index("Benign")
    y_pred = pipe.predict(X_test)
    proba_test = pipe.predict_proba(X_test)
    proba_val = pipe.predict_proba(X_val)

    labels_present = sorted(set(y_test.tolist()) | set(y_pred.tolist()))
    cm = confusion_matrix(y_test, y_pred, labels=classes)
    per_class_rows = []
    prec, rec, f1s, support = precision_score(y_test, y_pred, labels=classes, average=None, zero_division=0), \
        recall_score(y_test, y_pred, labels=classes, average=None, zero_division=0), \
        f1_score(y_test, y_pred, labels=classes, average=None, zero_division=0), \
        [int((y_test == c).sum()) for c in classes]
    for i, c in enumerate(classes):
        per_class_rows.append(
            {"label": c, "precision": round(float(prec[i]), 4), "recall": round(float(rec[i]), 4), "f1": round(float(f1s[i]), 4), "support": support[i]}
        )

    y_test_bin = (y_test != "Benign").astype(int)
    y_pred_bin = (y_pred != "Benign").astype(int)
    y_val_bin = (y_val != "Benign").astype(int)
    p_test = 1.0 - proba_test[:, benign_idx]
    p_val = 1.0 - proba_val[:, benign_idx]

    cm_bin = confusion_matrix(y_test_bin, y_pred_bin, labels=[0, 1])
    tn, fp, fn, tp = [int(v) for v in cm_bin.ravel()]
    fpr_bin = fp / (fp + tn) if (fp + tn) else None
    fnr_bin = fn / (fn + tp) if (fn + tp) else None

    # Binary detection metrics at the default 0.5 threshold (malicious = any non-Benign class)
    metrics: dict[str, Any] = {
        "accuracy": round(float(accuracy_score(y_test, y_pred)), 4),
        "balanced_accuracy": round(float(balanced_accuracy_score(y_test, y_pred)), 4),
        "precision_macro": round(float(precision_score(y_test, y_pred, average="macro", zero_division=0)), 4),
        "recall_macro": round(float(recall_score(y_test, y_pred, average="macro", zero_division=0)), 4),
        "f1_macro": round(float(f1_score(y_test, y_pred, average="macro", zero_division=0)), 4),
        "f1_weighted": round(float(f1_score(y_test, y_pred, average="weighted", zero_division=0)), 4),
        "precision_binary": round(float(precision_score(y_test_bin, y_pred_bin, zero_division=0)), 4),
        "recall_binary": round(float(recall_score(y_test_bin, y_pred_bin, zero_division=0)), 4),
        "f1_binary": round(float(f1_score(y_test_bin, y_pred_bin, zero_division=0)), 4),
        "false_positive_rate": round(float(fpr_bin), 4) if fpr_bin is not None else None,
        "false_negative_rate": round(float(fnr_bin), 4) if fnr_bin is not None else None,
        "confusion_matrix": {"labels": classes, "matrix": cm.astype(int).tolist()},
        "binary_confusion": {"tn": tn, "fp": fp, "fn": fn, "tp": tp},
        "per_class": per_class_rows,
        "binary_definition": "Malicious = any class other than 'Benign'. Binary metrics use the default 0.5 threshold unless stated otherwise.",
        "classes_in_test": labels_present,
        "sizes": {"train": int(len(y_train)), "validation": int(len(y_val)), "test": int(len(y_test))},
    }

    # ROC-AUC / PR-AUC (binary) - only defined when both classes are present in the test set.
    if len(np.unique(y_test_bin)) == 2:
        roc_auc_bin = float(roc_auc_score(y_test_bin, p_test))
        pr_auc_bin = float(average_precision_score(y_test_bin, p_test))
        metrics["roc_auc"] = round(roc_auc_bin, 4)
        metrics["pr_auc"] = round(pr_auc_bin, 4)
        metrics["roc_auc_note"] = "Binary: malicious (any non-Benign class) vs Benign on the held-out test set."
        fpr_curve, tpr_curve, _ = roc_curve(y_test_bin, p_test)
        fpr_ds, tpr_ds = _downsample(fpr_curve, tpr_curve)
        metrics["roc_curve"] = {"fpr": fpr_ds, "tpr": tpr_ds}
        pr_precision, pr_recall, _ = precision_recall_curve(y_test_bin, p_test)
        rec_ds, prec_ds = _downsample(pr_recall, pr_precision)
        metrics["pr_curve"] = {"recall": rec_ds, "precision": prec_ds}
    else:
        metrics["roc_auc"] = None
        metrics["pr_auc"] = None
        metrics["roc_auc_note"] = "Unavailable: the held-out test split contains only one binary class, so ROC-AUC/PR-AUC are undefined."
        metrics["roc_curve"] = None
        metrics["pr_curve"] = None

    # Multiclass ROC-AUC (one-vs-rest, macro) - None when not defined.
    try:
        metrics["roc_auc_ovr_macro"] = round(
            float(roc_auc_score(y_test, proba_test, multi_class="ovr", average="macro", labels=classes)), 4
        )
        metrics["macro_pr_auc"] = round(
            float(np.mean([average_precision_score((y_test == c).astype(int), proba_test[:, i]) for i, c in enumerate(classes)])), 4
        )
    except ValueError as exc:
        metrics["roc_auc_ovr_macro"] = None
        metrics["macro_pr_auc"] = None
        metrics["multiclass_auc_note"] = f"Unavailable: {exc}"

    # Threshold analysis on the VALIDATION split only (never the test set).
    thresholds = [round(0.05 * k, 2) for k in range(1, 20)]
    rows = [_binary_scores(p_val, classes, t, y_val_bin) for t in thresholds]
    metrics["threshold_analysis"] = {
        "source": "validation",
        "description": "Binary malicious-vs-benign threshold sweep computed on the validation split (not the test split). Informational only; the deployed decision threshold is fixed at 0.5 by the correlation engine unless configured weights change.",
        "thresholds": thresholds,
        "precision": [round(r["precision"], 4) for r in rows],
        "recall": [round(r["recall"], 4) for r in rows],
        "f1": [round(r["f1"], 4) for r in rows],
        "fpr": [round(r["fpr"], 4) for r in rows],
        "fnr": [round(r["fnr"], 4) for r in rows],
    }
    return metrics


def train_model(
    prepared: PreparedDataset,
    *,
    algorithm: str,
    hyperparams: dict[str, Any],
    model_id: str,
    is_synthetic: bool,
    progress: ProgressFn,
    seed: int = SEED,
) -> dict[str, Any]:
    """Train the requested classifier + Isolation Forest and return artifact data & metadata."""
    started = time.perf_counter()
    progress(8, "Validating dataset", f"Prepared dataset: {prepared.row_count} usable rows, {len(FEATURE_NAMES)} schema features.")
    X = prepared.features.reset_index(drop=True)
    y_all = prepared.labels.reset_index(drop=True).to_numpy(dtype=object)

    if len(y_all) == 0:
        raise TrainingInputError("The dataset has no usable labeled rows.")
    if "Benign" not in set(y_all.tolist()):
        raise TrainingInputError("The dataset must contain a 'Benign' class to train a supervised detector.")

    # Drop classes with fewer than 5 rows (cannot be split reliably) - recorded in config.
    counts = pd.Series(y_all).value_counts()
    dropped_classes = {str(k): int(v) for k, v in counts.items() if v < 5}
    if dropped_classes:
        keep = ~pd.Series(y_all).isin(list(dropped_classes)).to_numpy()
        X = X.loc[keep].reset_index(drop=True)
        y_all = y_all[keep]
        if len(y_all) < 20:
            raise TrainingInputError("Too few rows remain after removing classes with fewer than 5 samples.")
    classes = sorted(set(y_all.tolist()))
    if len(classes) < 2 or "Benign" not in classes:
        raise TrainingInputError("Dataset must contain 'Benign' and at least one attack class with at least 5 rows each.")

    # Remove exact duplicates (feature + label) BEFORE splitting to avoid leakage.
    combined = X.round(6).copy()
    combined["__label__"] = y_all
    dup_mask = combined.duplicated().to_numpy()
    duplicates_removed = int(dup_mask.sum())
    if duplicates_removed:
        X = X.loc[~dup_mask].reset_index(drop=True)
        y_all = y_all[~dup_mask]
        counts = pd.Series(y_all).value_counts()
        rare = counts[counts < 3]
        if len(rare):
            keep = ~pd.Series(y_all).isin(rare.index.tolist()).to_numpy()
            X = X.loc[keep].reset_index(drop=True)
            y_all = y_all[keep]
            for k, v in rare.items():
                dropped_classes[str(k)] = dropped_classes.get(str(k), 0) + int(v)
        classes = sorted(set(y_all.tolist()))
        if len(classes) < 2 or "Benign" not in classes or len(y_all) < 20:
            raise TrainingInputError("Too few rows remain after removing duplicates for a reliable train/validation/test split.")

    progress(15, "Splitting dataset", f"Removed {duplicates_removed} exact duplicate row(s) before splitting.")
    indices = np.arange(len(y_all))
    try:
        idx_train, idx_temp = train_test_split(indices, test_size=0.40, random_state=seed, stratify=y_all)
        idx_val, idx_test = train_test_split(idx_temp, test_size=0.50, random_state=seed, stratify=y_all[idx_temp])
    except ValueError as exc:
        raise TrainingInputError(f"Stratified split failed (each class needs enough rows): {exc}") from exc

    X_train = X.iloc[idx_train].reset_index(drop=True)
    X_val = X.iloc[idx_val].reset_index(drop=True)
    X_test = X.iloc[idx_test].reset_index(drop=True)
    y_train = y_all[idx_train]
    y_val = y_all[idx_val]
    y_test = y_all[idx_test]

    imputed_features = [name for name in FEATURE_NAMES if bool(X_train[name].isna().any())]
    imputer = SimpleImputer(strategy="median", keep_empty_features=True)
    history: list[dict[str, Any]] = []

    if algorithm == "random_forest":
        progress(20, "Training Random Forest", f"Fitting Random Forest with {hyperparams['n_estimators']} trees...")
        clf = RandomForestClassifier(
            n_estimators=hyperparams["n_estimators"],
            max_depth=hyperparams["max_depth"],
            min_samples_leaf=hyperparams["min_samples_leaf"],
            random_state=seed,
            n_jobs=-1,
            warm_start=True,
        )
        pipe = Pipeline([("imputer", imputer), ("clf", clf)])
        total_trees = int(hyperparams["n_estimators"])
        stages = sorted({max(1, int(round(total_trees * f))) for f in (0.25, 0.5, 0.75, 1.0)})
        if stages[-1] != total_trees:
            stages.append(total_trees)
        for pos, trees in enumerate(stages):
            pipe.set_params(clf__n_estimators=trees)
            pipe.fit(X_train, y_train)
            val_pred = pipe.predict(X_val)
            val_macro_f1 = float(f1_score(y_val, val_pred, average="macro", zero_division=0))
            val_acc = float(accuracy_score(y_val, val_pred))
            history.append(
                {"step": f"{trees} trees", "trees": trees, "val_macro_f1": round(val_macro_f1, 4), "val_accuracy": round(val_acc, 4)}
            )
            progress(
                22 + int(48 * (pos + 1) / len(stages)),
                "Training Random Forest",
                f"{trees}/{total_trees} trees fitted - validation macro F1 {val_macro_f1:.4f}, accuracy {val_acc:.4f}.",
            )
        explainer_kind = "occlusion"
    elif algorithm == "logistic_regression":
        progress(20, "Training Logistic Regression", f"Fitting Logistic Regression baseline (C={hyperparams['C']}, max_iter={hyperparams['max_iter']})...")
        clf = LogisticRegression(
            C=hyperparams["C"],
            max_iter=hyperparams["max_iter"],
            class_weight="balanced",
            random_state=seed,
        )
        pipe = Pipeline([("imputer", imputer), ("scaler", StandardScaler()), ("clf", clf)])
        pipe.fit(X_train, y_train)
        val_pred = pipe.predict(X_val)
        val_macro_f1 = float(f1_score(y_val, val_pred, average="macro", zero_division=0))
        val_acc = float(accuracy_score(y_val, val_pred))
        history.append(
            {"step": f"converged in {int(np.max(clf.n_iter_))} iters", "trees": None, "val_macro_f1": round(val_macro_f1, 4), "val_accuracy": round(val_acc, 4)}
        )
        progress(70, "Training Logistic Regression", f"Converged in {int(np.max(clf.n_iter_))} iterations - validation macro F1 {val_macro_f1:.4f}.")
        explainer_kind = "linear"
    else:  # pragma: no cover - validated earlier
        raise TrainingInputError(f"Unsupported algorithm '{algorithm}'.")

    # Feature importances (global, distinct from local explanations).
    clf_fitted = pipe.named_steps["clf"]
    if hasattr(clf_fitted, "feature_importances_"):
        importance = np.asarray(clf_fitted.feature_importances_, dtype=float)
        importance_kind = "impurity_based_feature_importance"
    else:
        coef = np.asarray(clf_fitted.coef_, dtype=float)
        importance = np.mean(np.abs(coef), axis=0) if coef.ndim == 2 else np.abs(coef[0])
        importance_kind = "mean_absolute_standardized_coefficient"
    if importance.sum() > 0:
        importance = importance / importance.sum()
    global_importance = {name: round(float(val), 6) for name, val in zip(FEATURE_NAMES, importance)}
    training_medians = {name: float(stat) for name, stat in zip(FEATURE_NAMES, np.asarray(imputer.statistics_, dtype=float))}
    for k, v in training_medians.items():
        if not np.isfinite(v):
            training_medians[k] = 0.0

    # ---------------- Isolation Forest (benign training rows only) -------
    benign_train = X_train[y_train == "Benign"]
    anomaly_pipe: Pipeline | None = None
    anomaly_quantiles: list[float] | None = None
    anomaly_info: dict[str, Any] = {"trained": False, "reason": "Not enough benign training rows."}
    if len(benign_train) >= 20:
        progress(74, "Training anomaly detector", f"Fitting Isolation Forest on {len(benign_train)} benign training flows only...")
        anom_imputer = SimpleImputer(strategy="median", keep_empty_features=True)
        iso = IsolationForest(n_estimators=100, contamination=0.05, random_state=seed, n_jobs=-1)
        anomaly_pipe = Pipeline([("imputer", anom_imputer), ("iforest", iso)])
        anomaly_pipe.fit(benign_train)
        raw_ref = -anomaly_pipe.score_samples(benign_train)
        quantiles = np.quantile(raw_ref, np.linspace(0.0, 1.0, 101))
        quantiles = np.maximum.accumulate(np.asarray(quantiles, dtype=float)) + np.arange(101, dtype=float) * 1e-12
        anomaly_quantiles = [float(q) for q in quantiles]
        anomaly_info = {
            "trained": True,
            "training_rows": int(len(benign_train)),
            "n_estimators": 100,
            "contamination": 0.05,
            "score_definition": "Percentile rank (0-1) of -decision_function among benign training reference flows; anomaly if score >= threshold.",
            "reference_quantiles": 101,
        }

    # ---------------- Evaluation on held-out test split -----------------
    progress(82, "Evaluating on held-out test set", "Computing test metrics, confusion matrix, ROC/PR curves and per-class report...")
    metrics = evaluate_model(pipe, classes, X_train, y_train, X_val, y_val, X_test, y_test)
    metrics["training_history"] = history
    metrics["feature_importance"] = global_importance
    metrics["feature_importance_kind"] = importance_kind
    metrics["anomaly_detector"] = anomaly_info

    # ---------------- Inference latency (measured) ----------------------
    progress(90, "Measuring inference latency", "Benchmarking predict_proba on held-out test rows...")
    probe = X_test.iloc[: min(500, len(X_test))]
    timings = []
    for _ in range(3):
        t0 = time.perf_counter()
        pipe.predict_proba(probe)
        timings.append((time.perf_counter() - t0) / max(len(probe), 1) * 1000.0)
    inference_latency_ms = round(float(np.median(timings)), 4)

    duration = round(time.perf_counter() - started, 3)
    bundle = {
        "format": 1,
        "model_id": model_id,
        "algorithm": algorithm,
        "pipeline": pipe,
        "classes": classes,
        "feature_names": list(FEATURE_NAMES),
        "feature_schema": FEATURE_SCHEMA_VERSION,
        "anomaly_pipeline": anomaly_pipe,
        "anomaly_quantiles": anomaly_quantiles,
        "training_medians": training_medians,
        "imputed_features": imputed_features,
        "global_importance": global_importance,
        "explainer_kind": explainer_kind,
        "is_synthetic": bool(is_synthetic),
    }
    training_config = {
        "seed": seed,
        "split": {"train": 0.6, "validation": 0.2, "test": 0.2, "stratified": True},
        "duplicates_removed": duplicates_removed,
        "dropped_rare_classes": dropped_classes,
        "rows_used": int(len(y_all)),
        "rows_original": int(prepared.row_count),
        "train_rows": int(len(y_train)),
        "validation_rows": int(len(y_val)),
        "test_rows": int(len(y_test)),
        "imputed_features": imputed_features,
        "dropped_classes_note": "Classes with fewer than 5 rows were excluded before splitting.",
        "threshold_analysis_source": "validation",
        "synthetic_dataset": bool(is_synthetic),
    }
    library_versions = {
        "scikit_learn": sklearn.__version__,
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "joblib": joblib.__version__,
        "python": platform.python_version(),
    }
    progress(96, "Finalising model", f"Training completed in {duration:.2f}s; measured inference latency {inference_latency_ms:.4f} ms/flow.")
    return {
        "bundle": bundle,
        "classes": classes,
        "metrics": metrics,
        "hyperparameters": hyperparams,
        "training_config": training_config,
        "imputed_features": imputed_features,
        "training_duration_seconds": duration,
        "inference_latency_ms": inference_latency_ms,
        "library_versions": library_versions,
    }
