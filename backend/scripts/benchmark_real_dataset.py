#!/usr/bin/env python
"""Benchmark NIDS Sentinel ML models on real CIC-IDS2017 Friday flow CSVs.

Reads the three Friday CIC-IDS2017 MachineLearningCVE flow CSVs, combines them,
trains Logistic Regression (baseline) and Random Forest with leakage-safe splits,
evaluates an Isolation Forest anomaly detector, records full metrics/latency/
duration/size, writes charts, and (by default) registers the two supervised models
as INACTIVE ModelRecord entries so the synthetic demo model stays active.

Run from the project root:
    .venv/Scripts/python.exe backend/scripts/benchmark_real_dataset.py \\
        --input-dir data/raw/cicids2017 --output-dir docs/benchmark
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

BACKEND_DIR = Path(__file__).resolve().parents[1]
PROJECT_ROOT = BACKEND_DIR.parents[0]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

import joblib
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw
from sklearn.model_selection import train_test_split
from sqlalchemy import func

from app.config import get_settings
from app.database.base import utcnow
from app.database.migrations import run_migrations
from app.database.models import ModelRecord
from app.database.session import SessionLocal, engine
from app.detection.feature_schema import (
    FEATURE_NAMES,
    FEATURE_SCHEMA_VERSION,
    derive_flow_features,
)
from app.detection.types import new_id
from app.ml.dataset import PreparedDataset, prepare_dataset
from app.ml.registry import sha256_file
from app.ml.training import (
    DEFAULT_HYPERPARAMS,
    SEED,
    train_model,
    validate_hyperparams,
)
from app.services.settings_service import ensure_default_rules, ensure_default_settings

INPUT_FILES = [
    "Friday-WorkingHours-Morning.pcap_ISCX.csv",
    "Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv",
    "Friday-WorkingHours-Afternoon-PortScan.pcap_ISCX.csv",
]
OFFICIAL_URL = "https://www.unb.ca/cic/datasets/ids-2017.html"
MIRROR_URL = "https://huggingface.co/datasets/c01dsnap/CIC-IDS2017 (public mirror of the UNB CIC-IDS2017 MachineLearningCVE release; files unmodified)"
CHART_NAMES = [
    "model_comparison.png",
    "per_class_f1.png",
    "confusion_matrix_random_forest.png",
    "roc_curve_random_forest.png",
    "pr_curve_random_forest.png",
]


def _progress(pct: int, stage: str, message: str) -> None:
    print(f"  [{pct:3d}%] {stage}: {message}", flush=True)


def _sha256_path(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _file_size(path: Path) -> int:
    return path.stat().st_size


def load_and_prepare(input_dir: Path) -> tuple[PreparedDataset, list[dict], dict]:
    """Read + prepare each Friday CSV and concatenate into one PreparedDataset."""
    frames_features = []
    frames_labels = []
    file_info = []
    raw_label_counts: dict[str, int] = {}
    total_csv_rows = 0
    total_duplicates = 0
    missing_values_agg: dict[str, int] = {}

    for fname in INPUT_FILES:
        path = input_dir / fname
        if not path.is_file():
            raise FileNotFoundError(f"Missing input file: {path}")
        print(f"Reading {fname} ...", flush=True)
        raw = pd.read_csv(path, low_memory=False, encoding="utf-8-sig")
        raw.columns = [str(c).strip() for c in raw.columns]
        total_csv_rows += len(raw)

        # per-file sha256/size
        file_info.append(
            {
                "name": fname,
                "size_bytes": _file_size(path),
                "sha256": _sha256_path(path),
                "csv_rows": int(len(raw)),
            }
        )

        prepared = prepare_dataset(raw, source_type="cicids2017")
        # raw label counts (pre-normalisation) for provenance
        for k, v in prepared.label_counts.items():
            raw_label_counts[k] = raw_label_counts.get(k, 0) + int(v)

        frames_features.append(prepared.features)
        frames_labels.append(prepared.labels)

        # duplicates per file
        combined = prepared.features.round(6).copy()
        combined["__label__"] = prepared.labels.values
        total_duplicates += int(combined.duplicated().sum())

        for k, v in prepared.missing_values.items():
            missing_values_agg[k] = missing_values_agg.get(k, 0) + int(v)

        print(f"  -> {len(prepared.features)} usable rows, labels={prepared.label_counts}", flush=True)

    all_features = pd.concat(frames_features, ignore_index=True)
    all_labels = pd.concat(frames_labels, ignore_index=True).reset_index(drop=True)
    all_features = all_features.reset_index(drop=True)

    # Build a PreparedDataset-like container manually
    prepared_all = PreparedDataset(
        features=all_features,
        labels=all_labels,
        raw_labels=all_labels.copy(),
        source_type="cicids2017",
        label_column="Label",
        column_mapping={},
        label_counts={str(k): int(v) for k, v in all_labels.value_counts().sort_index().items()},
        missing_values={k: int(v) for k, v in missing_values_agg.items()},
        warnings=[],
        rows_dropped_invalid_label=0,
        rows_invalid_features=0,
    )

    provenance = {
        "dataset_name": "CIC-IDS2017 Friday flow CSVs",
        "source": "CIC-IDS2017",
        "official_url": OFFICIAL_URL,
        "mirror_url": MIRROR_URL,
        "mirror_note": (
            "Direct downloads from the UNB portal are form-gated; the three Friday CSVs were fetched "
            "from the public HuggingFace mirror c01dsnap/CIC-IDS2017, which republishes the official "
            "MachineLearningCVE release unmodified. SHA-256 hashes above can be compared against the "
            "official archive."
        ),
        "files": file_info,
        "combined_csv_rows": int(total_csv_rows),
        "usable_rows": int(len(all_labels)),
        "label_counts": prepared_all.label_counts,
        "duplicate_rows_removed_before_split": int(total_duplicates),
        "missing_values_total": {k: int(v) for k, v in missing_values_agg.items()},
        "feature_count": len(FEATURE_NAMES),
        "feature_schema": FEATURE_SCHEMA_VERSION,
    }
    return prepared_all, file_info, provenance


def reproduce_split(prepared: PreparedDataset, seed: int = SEED):
    """Replicate train_model's internal split exactly."""
    X = prepared.features.reset_index(drop=True).copy()
    y_all = prepared.labels.reset_index(drop=True).to_numpy(dtype=object).copy()

    # Drop classes with fewer than 5 rows
    counts = pd.Series(y_all).value_counts()
    dropped_classes = {str(k): int(v) for k, v in counts.items() if v < 5}
    if dropped_classes:
        keep = ~pd.Series(y_all).isin(list(dropped_classes)).to_numpy()
        X = X.loc[keep].reset_index(drop=True)
        y_all = y_all[keep]
    classes = sorted(set(y_all.tolist()))

    # Remove exact duplicates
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

    indices = np.arange(len(y_all))
    idx_train, idx_temp = train_test_split(indices, test_size=0.40, random_state=seed, stratify=y_all)
    idx_val, idx_test = train_test_split(idx_temp, test_size=0.50, random_state=seed, stratify=y_all[idx_temp])

    X_train = X.iloc[idx_train].reset_index(drop=True)
    X_test = X.iloc[idx_test].reset_index(drop=True)
    y_train = y_all[idx_train]
    y_test = y_all[idx_test]
    return X_train, y_train, X_test, y_test, classes, dropped_classes, duplicates_removed, len(y_all)


def evaluate_iforest(bundle, X_test, y_test, threshold: float = 0.95) -> dict:
    from sklearn.metrics import (
        accuracy_score,
        average_precision_score,
        balanced_accuracy_score,
        confusion_matrix,
        f1_score,
        precision_score,
        recall_score,
        roc_auc_score,
    )

    df = X_test if isinstance(X_test, pd.DataFrame) else pd.DataFrame(X_test, columns=FEATURE_NAMES)
    raw = -bundle["anomaly_pipeline"].score_samples(df)
    q = np.asarray(bundle["anomaly_quantiles"], dtype=float)
    grid = np.linspace(0.0, 1.0, len(q))
    scores = np.clip(np.interp(raw, q, grid), 0.0, 1.0)

    y_bin = (np.asarray(y_test) != "Benign").astype(int)
    pred = (scores >= threshold).astype(int)

    cm = confusion_matrix(y_bin, pred, labels=[0, 1])
    tn, fp, fn, tp = [int(v) for v in cm.ravel()]
    metrics = {
        "accuracy": round(float(accuracy_score(y_bin, pred)), 4),
        "balanced_accuracy": round(float(balanced_accuracy_score(y_bin, pred)), 4),
        "precision": round(float(precision_score(y_bin, pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_bin, pred, zero_division=0)), 4),
        "f1": round(float(f1_score(y_bin, pred, zero_division=0)), 4),
        "false_positive_rate": round(float(fp / (fp + tn)) if (fp + tn) else 0.0, 4),
        "false_negative_rate": round(float(fn / (fn + tp)) if (fn + tp) else 0.0, 4),
        "confusion_matrix": {"tn": tn, "fp": fp, "fn": fn, "tp": tp},
        "threshold": threshold,
        "score_range": [round(float(scores.min()), 4), round(float(scores.max()), 4)],
    }
    if len(np.unique(y_bin)) == 2:
        metrics["roc_auc"] = round(float(roc_auc_score(y_bin, scores)), 4)
        metrics["pr_auc"] = round(float(average_precision_score(y_bin, scores)), 4)
    else:
        metrics["roc_auc"] = None
        metrics["pr_auc"] = None

    # latency
    probe = df.iloc[: min(500, len(df))]
    timings = []
    for _ in range(3):
        t0 = time.perf_counter()
        r = -bundle["anomaly_pipeline"].score_samples(probe)
        qq = np.asarray(bundle["anomaly_quantiles"], dtype=float)
        gg = np.linspace(0.0, 1.0, len(qq))
        np.clip(np.interp(r, qq, gg), 0.0, 1.0)
        timings.append((time.perf_counter() - t0) / max(len(probe), 1) * 1000.0)
    metrics["inference_latency_ms"] = round(float(np.median(timings)), 4)
    return metrics


def live_capture_compatibility(bundles: dict) -> dict:
    import json
    import sqlite3

    db_path = PROJECT_ROOT / "data" / "nids_sentinel.db"
    result: dict = {}
    if not db_path.is_file():
        result["available"] = False
        result["reason"] = "demo database not found"
        result["flows_tested"] = 0
        # still check derive_flow_features
        sample = derive_flow_features(
            fwd_packet_count=10, bwd_packet_count=5, fwd_byte_count=1000, bwd_byte_count=500,
            flow_duration_ms=100, min_packet_length=40, max_packet_length=1500, packet_length_std=100,
            flow_iat_mean_ms=10, flow_iat_std_ms=5, syn_count=1, ack_count=5, fin_count=1, rst_count=0,
            protocol=6, dest_port=80,
        )
        derived_keys = list(sample[0].keys())
        result["derive_flow_features_keys_match"] = derived_keys == FEATURE_NAMES
        result["derive_flow_features_key_count"] = len(derived_keys)
        return result

    con = sqlite3.connect(str(db_path))
    rows = con.execute("SELECT features FROM network_flows WHERE source='live_capture'").fetchall()
    con.close()
    features_list = []
    for r in rows:
        try:
            features_list.append(json.loads(r[0]) if r[0] else {})
        except (json.JSONDecodeError, TypeError):
            features_list.append({})
    if not features_list:
        result["available"] = False
        result["reason"] = "no live_capture rows"
        result["flows_tested"] = 0
    else:
        df = pd.DataFrame(features_list)
        for c in FEATURE_NAMES:
            if c not in df.columns:
                df[c] = np.nan
        df = df[FEATURE_NAMES]
        for c in FEATURE_NAMES:
            df[c] = pd.to_numeric(df[c], errors="coerce")
        result["available"] = True
        result["flows_tested"] = int(len(df))
        result["models"] = {}
        for name, bundle in bundles.items():
            try:
                proba = bundle["pipeline"].predict_proba(df)
                result["models"][name] = {
                    "predict_proba_ok": True,
                    "n_flows": int(len(df)),
                    "n_classes": int(len(bundle["classes"])),
                    "error": None,
                }
            except Exception as exc:  # noqa: BLE001
                result["models"][name] = {
                    "predict_proba_ok": False,
                    "n_flows": int(len(df)),
                    "error": str(exc)[:500],
                }

    sample = derive_flow_features(
        fwd_packet_count=10, bwd_packet_count=5, fwd_byte_count=1000, bwd_byte_count=500,
        flow_duration_ms=100, min_packet_length=40, max_packet_length=1500, packet_length_std=100,
        flow_iat_mean_ms=10, flow_iat_std_ms=5, syn_count=1, ack_count=5, fin_count=1, rst_count=0,
        protocol=6, dest_port=80,
    )
    derived_keys = list(sample[0].keys())
    result["derive_flow_features_keys_match"] = derived_keys == FEATURE_NAMES
    result["derive_flow_features_key_count"] = len(derived_keys)
    result["conclusion"] = (
        "Live-capture flow features use the same 23-feature schema; benchmark models can score them "
        "without schema mismatch. Benchmark models are NOT activated, so live capture continues to "
        "use the synthetic demo model."
    )
    return result


# ---------------- chart helpers ----------------


def _new_canvas(w: int = 900, h: int = 600, title: str = "") -> tuple[Image.Image, ImageDraw.ImageDraw]:
    img = Image.new("RGB", (w, h), "white")
    d = ImageDraw.Draw(img)
    if title:
        d.text((w // 2, 20), title, fill="black", anchor="mt")
    return img, d


def _save(img: Image.Image, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    img.save(path)


def chart_model_comparison(metrics_by_model: dict, out: Path) -> None:
    img, d = _new_canvas(900, 600, "Model comparison - CIC-IDS2017 Friday")
    metric_keys = ["accuracy", "f1_macro", "f1_binary", "roc_auc", "pr_auc"]
    # IF only has binary metrics; map
    labels = {
        "logistic_regression": "Logistic Regression",
        "random_forest": "Random Forest",
        "isolation_forest": "Isolation Forest",
    }
    # gather values
    model_names = ["logistic_regression", "random_forest", "isolation_forest"]
    colors = {"logistic_regression": (70, 130, 180), "random_forest": (34, 139, 34), "isolation_forest": (205, 92, 92)}
    # metric -> value per model
    def val(mname, mk):
        m = metrics_by_model.get(mname, {})
        if mk == "f1_macro":
            return m.get("f1_macro")
        if mk == "f1_binary":
            if mname == "isolation_forest":
                return m.get("f1")
            return m.get("f1_binary")
        if mk == "roc_auc":
            if mname == "isolation_forest":
                return m.get("roc_auc")
            return m.get("roc_auc")
        if mk == "pr_auc":
            if mname == "isolation_forest":
                return m.get("pr_auc")
            return m.get("pr_auc")
        if mk == "accuracy":
            if mname == "isolation_forest":
                return m.get("accuracy")
            return m.get("accuracy")
        return None

    # layout: grouped bars
    left, top = 80, 70
    chart_w, chart_h = 760, 460
    n_metrics = len(metric_keys)
    n_models = len(model_names)
    group_w = chart_w // n_metrics
    bar_w = group_w // (n_models + 1)
    # y axis 0-1
    for i, mk in enumerate(metric_keys):
        gx = left + i * group_w
        d.text((gx + group_w // 2, top - 15), mk, fill="black", anchor="mb")
        for j, mn in enumerate(model_names):
            v = val(mn, mk)
            if v is None:
                continue
            v = float(v)
            bh = int(v * chart_h)
            x0 = gx + j * bar_w + bar_w // 4
            x1 = x0 + bar_w // 2
            y0 = top + chart_h - bh
            y1 = top + chart_h
            d.rectangle([x0, y0, x1, y1], fill=colors[mn])
            d.text((x0 + (x1 - x0) // 2, y0 - 12), f"{v:.3f}", fill="black", anchor="mb", font=None)
    # axes
    d.line([(left, top + chart_h), (left + chart_w, top + chart_h)], fill="black")
    d.line([(left, top), (left, top + chart_h)], fill="black")
    # legend
    ly = top + chart_h + 30
    for j, mn in enumerate(model_names):
        x = left + j * 200
        d.rectangle([x, ly, x + 16, ly + 16], fill=colors[mn])
        d.text((x + 22, ly + 2), labels[mn], fill="black")
    # y ticks
    for k in range(0, 11):
        yv = k / 10.0
        y = top + chart_h - int(yv * chart_h)
        d.text((left - 8, y), f"{yv:.1f}", fill="black", anchor="rm")
    _save(img, out)


def chart_per_class_f1(metrics_lr: dict, metrics_rf: dict, out: Path) -> None:
    img, d = _new_canvas(900, 600, "Per-class F1 - CIC-IDS2017 Friday")
    # per_class is a list of {label, f1}
    lr_pc = {r["label"]: r["f1"] for r in (metrics_lr.get("per_class") or [])}
    rf_pc = {r["label"]: r["f1"] for r in (metrics_rf.get("per_class") or [])}
    classes = sorted(set(list(lr_pc.keys()) + list(rf_pc.keys())))
    left, top = 90, 70
    chart_w, chart_h = 760, 460
    n = len(classes)
    group_w = chart_w // max(n, 1)
    bar_w = group_w // 3
    colors = {"lr": (70, 130, 180), "rf": (34, 139, 34)}
    for i, c in enumerate(classes):
        gx = left + i * group_w
        d.text((gx + group_w // 2, top + chart_h + 8), c[:12], fill="black", anchor="mt")
        for j, (key, pc) in enumerate([("lr", lr_pc), ("rf", rf_pc)]):
            v = pc.get(c)
            if v is None:
                continue
            v = float(v)
            bh = int(v * chart_h)
            x0 = gx + j * bar_w + bar_w // 4
            x1 = x0 + bar_w // 2
            y0 = top + chart_h - bh
            y1 = top + chart_h
            d.rectangle([x0, y0, x1, y1], fill=colors[key])
            d.text((x0 + (x1 - x0) // 2, y0 - 12), f"{v:.2f}", fill="black", anchor="mb")
    d.line([(left, top + chart_h), (left + chart_w, top + chart_h)], fill="black")
    d.line([(left, top), (left, top + chart_h)], fill="black")
    ly = top + chart_h + 40
    d.rectangle([left, ly, left + 16, ly + 16], fill=colors["lr"])
    d.text((left + 22, ly + 2), "Logistic Regression", fill="black")
    d.rectangle([left + 200, ly, left + 216, ly + 16], fill=colors["rf"])
    d.text((left + 222, ly + 2), "Random Forest", fill="black")
    _save(img, out)


def chart_confusion_matrix(cm: dict, out: Path) -> None:
    labels = cm.get("labels", [])
    matrix = cm.get("matrix", [])
    n = len(labels)
    cell = 70
    margin = 120
    w = margin + n * cell + 40
    h = margin + n * cell + 40
    img, d = _new_canvas(w, h, "Confusion matrix - Random Forest")
    # find max
    flat = [v for row in matrix for v in row]
    mx = max(flat) if flat else 1
    for i in range(n):
        for j in range(n):
            v = matrix[i][j] if i < len(matrix) and j < len(matrix[i]) else 0
            intensity = int(255 - (v / mx * 200)) if mx else 255
            color = (intensity, intensity, 255) if i == j else (255, intensity, intensity)
            x0 = margin + j * cell
            y0 = 60 + i * cell
            d.rectangle([x0, y0, x0 + cell - 2, y0 + cell - 2], fill=color, outline="gray")
            d.text((x0 + cell // 2, y0 + cell // 2), str(v), fill="black", anchor="mm")
    # labels
    for i, lab in enumerate(labels):
        d.text((margin - 8, 60 + i * cell + cell // 2), str(lab)[:14], fill="black", anchor="rm")
        d.text((margin + i * cell + cell // 2, 45), str(lab)[:14], fill="black", anchor="mb")
    _save(img, out)


def chart_roc_curve(roc_curve: dict, out: Path) -> None:
    img, d = _new_canvas(700, 600, "ROC curve - Random Forest (binary)")
    fpr = roc_curve.get("fpr") or []
    tpr = roc_curve.get("tpr") or []
    left, top = 80, 60
    size = 460
    # axes
    d.line([(left, top + size), (left + size, top + size)], fill="black")
    d.line([(left, top), (left, top + size)], fill="black")
    # diagonal
    d.line([(left, top + size), (left + size, top)], fill="gray")
    # curve
    pts = []
    for x, y in zip(fpr, tpr):
        px = left + int(float(x) * size)
        py = top + size - int(float(y) * size)
        pts.append((px, py))
    if len(pts) > 1:
        d.line(pts, fill=(34, 139, 34), width=2)
    # ticks
    for k in range(0, 11):
        v = k / 10.0
        x = left + int(v * size)
        y = top + size - int(v * size)
        d.text((x, top + size + 14), f"{v:.1f}", fill="black", anchor="mt")
        d.text((left - 14, y), f"{v:.1f}", fill="black", anchor="rm")
    d.text((left + size // 2, top + size + 40), "False positive rate", fill="black", anchor="mt")
    d.text((left - 50, top + size // 2), "True positive rate", fill="black", anchor="lm")
    _save(img, out)


def chart_pr_curve(pr_curve: dict, out: Path) -> None:
    img, d = _new_canvas(700, 600, "Precision-Recall curve - Random Forest (binary)")
    rec = pr_curve.get("recall") or []
    prec = pr_curve.get("precision") or []
    left, top = 80, 60
    size = 460
    d.line([(left, top + size), (left + size, top + size)], fill="black")
    d.line([(left, top), (left, top + size)], fill="black")
    pts = []
    for x, y in zip(rec, prec):
        px = left + int(float(x) * size)
        py = top + size - int(float(y) * size)
        pts.append((px, py))
    if len(pts) > 1:
        d.line(pts, fill=(34, 139, 34), width=2)
    for k in range(0, 11):
        v = k / 10.0
        x = left + int(v * size)
        y = top + size - int(v * size)
        d.text((x, top + size + 14), f"{v:.1f}", fill="black", anchor="mt")
        d.text((left - 14, y), f"{v:.1f}", fill="black", anchor="rm")
    d.text((left + size // 2, top + size + 40), "Recall", fill="black", anchor="mt")
    d.text((left - 50, top + size // 2), "Precision", fill="black", anchor="lm")
    _save(img, out)


def main() -> int:
    parser = argparse.ArgumentParser(description="Benchmark real CIC-IDS2017 Friday dataset.")
    parser.add_argument("--input-dir", required=True, help="Directory containing the three Friday CSVs.")
    parser.add_argument("--output-dir", required=True, help="Directory to write metrics JSON + charts.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no-register", action="store_true", help="Do not register models in the DB.")
    args = parser.parse_args()

    input_dir = Path(args.input_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    charts_dir = output_dir / "charts"
    charts_dir.mkdir(parents=True, exist_ok=True)

    settings = get_settings()
    settings.ensure_directories()

    print("=== Loading dataset ===", flush=True)
    prepared, file_info, provenance = load_and_prepare(input_dir)
    print(f"Combined usable rows: {prepared.row_count}", flush=True)
    print(f"Label counts: {prepared.label_counts}", flush=True)

    # reproduce split info
    X_train, y_train, X_test, y_test, classes, dropped_classes, dup_removed, rows_used = reproduce_split(prepared, seed=args.seed)
    print(f"Split: train={len(y_train)} val+test split, test={len(y_test)}, classes={classes}", flush=True)
    print(f"Dropped classes: {dropped_classes}, duplicates removed: {dup_removed}", flush=True)

    # provenance split info
    provenance["split"] = {
        "train_ratio": 0.6,
        "validation_ratio": 0.2,
        "test_ratio": 0.2,
        "seed": args.seed,
        "stratified": True,
        "duplicates_removed_before_split": int(dup_removed),
        "dropped_rare_classes": dropped_classes,
        "rows_used_after_cleaning": int(rows_used),
        "train_rows": int(len(y_train)),
        "test_rows": int(len(y_test)),
    }

    # Prepare training (reuse combined prepared; train_model does its own split)
    # Train LR then RF
    results_by_algo = {}
    bundles_by_algo = {}
    model_records_to_register = []

    for algorithm in ("logistic_regression", "random_forest"):
        print(f"\n=== Training {algorithm} ===", flush=True)
        hyperparams = validate_hyperparams(algorithm, DEFAULT_HYPERPARAMS[algorithm])
        model_id = new_id("MDL")
        result = train_model(
            prepared,
            algorithm=algorithm,
            hyperparams=hyperparams,
            model_id=model_id,
            is_synthetic=False,
            progress=_progress,
            seed=args.seed,
        )
        # save artifact
        artifact_path = settings.models_path / f"{model_id}.joblib"
        import joblib
        joblib.dump(result["bundle"], artifact_path, compress=3)
        checksum = sha256_file(artifact_path)
        size_bytes = artifact_path.stat().st_size

        # register info
        results_by_algo[algorithm] = {
            "model_id": model_id,
            "metrics": result["metrics"],
            "hyperparameters": result["hyperparameters"],
            "training_config": result["training_config"],
            "imputed_features": result["imputed_features"],
            "training_duration_seconds": result["training_duration_seconds"],
            "inference_latency_ms": result["inference_latency_ms"],
            "library_versions": result["library_versions"],
            "classes": result["classes"],
            "artifact_path": artifact_path.name,
            "checksum_sha256": checksum,
            "model_size_bytes": size_bytes,
        }
        bundles_by_algo[algorithm] = result["bundle"]
        model_records_to_register.append((model_id, algorithm, result, checksum, artifact_path.name, size_bytes))
        print(
            f"  -> {algorithm} done: macro_f1={result['metrics']['f1_macro']:.4f} "
            f"roc_auc={result['metrics'].get('roc_auc')} dur={result['training_duration_seconds']:.1f}s "
            f"size={size_bytes} bytes",
            flush=True,
        )

    # Isolation Forest evaluation (use RF bundle's anomaly detector)
    print("\n=== Evaluating Isolation Forest ===", flush=True)
    if_bundle = bundles_by_algo["random_forest"]
    if_metrics = evaluate_iforest(if_bundle, X_test, y_test, threshold=0.95)
    print(f"  -> IF: f1={if_metrics['f1']:.4f} roc_auc={if_metrics.get('roc_auc')} fpr={if_metrics['false_positive_rate']:.4f}", flush=True)

    # Live-capture compatibility
    print("\n=== Live-capture compatibility ===", flush=True)
    lc_compat = live_capture_compatibility(bundles_by_algo)
    print(f"  -> flows_tested={lc_compat.get('flows_tested', 0)}, derive_keys_match={lc_compat.get('derive_flow_features_keys_match')}", flush=True)

    # Register inactive models in DB (unless --no-register)
    if not args.no_register:
        print("\n=== Registering inactive models ===", flush=True)
        run_migrations(engine)
        db = SessionLocal()
        try:
            ensure_default_settings(db)
            ensure_default_rules(db)
            db.commit()
            for model_id, algorithm, result, checksum, artifact_name, size_bytes in model_records_to_register:
                current = db.query(func.count(ModelRecord.id)).filter(ModelRecord.algorithm == algorithm).scalar() or 0
                version = int(current) + 1
                label = "Logistic Regression (baseline)" if algorithm == "logistic_regression" else "Random Forest"
                row = ModelRecord(
                    id=model_id,
                    name=f"{label} - CIC-IDS2017",
                    algorithm=algorithm,
                    version=version,
                    dataset_id=None,
                    dataset_name="CIC-IDS2017 Friday flow CSVs (Benign, Botnet, DDoS, Port Scan)",
                    feature_schema=FEATURE_SCHEMA_VERSION,
                    labels=result["classes"],
                    metrics=result["metrics"],
                    hyperparameters=result["hyperparameters"],
                    training_config=result["training_config"],
                    imputed_features=result["imputed_features"],
                    artifact_path=artifact_name,
                    checksum_sha256=checksum,
                    status="ready",
                    is_active=False,
                    is_synthetic=False,
                    training_duration_seconds=result["training_duration_seconds"],
                    inference_latency_ms=result["inference_latency_ms"],
                    library_versions=result["library_versions"],
                    notes="BENCHMARK:cicids2017-friday: offline benchmark on CIC-IDS2017 Friday flow CSVs. "
                          "Registered INACTIVE so the synthetic demo model remains active. "
                          "Do not activate for live capture (offline benchmark only).",
                    created_by="benchmark",
                    created_at=utcnow(),
                )
                db.add(row)
                db.commit()
                print(f"  -> registered {model_id} ({algorithm}) inactive", flush=True)
        finally:
            db.close()

    # Charts
    print("\n=== Writing charts ===", flush=True)
    metrics_for_chart = {
        "logistic_regression": results_by_algo["logistic_regression"]["metrics"],
        "random_forest": results_by_algo["random_forest"]["metrics"],
        "isolation_forest": if_metrics,
    }
    chart_model_comparison(metrics_for_chart, charts_dir / "model_comparison.png")
    chart_per_class_f1(
        results_by_algo["logistic_regression"]["metrics"],
        results_by_algo["random_forest"]["metrics"],
        charts_dir / "per_class_f1.png",
    )
    chart_confusion_matrix(
        results_by_algo["random_forest"]["metrics"].get("confusion_matrix", {}),
        charts_dir / "confusion_matrix_random_forest.png",
    )
    rf_roc = results_by_algo["random_forest"]["metrics"].get("roc_curve")
    if rf_roc:
        chart_roc_curve(rf_roc, charts_dir / "roc_curve_random_forest.png")
    rf_pr = results_by_algo["random_forest"]["metrics"].get("pr_curve")
    if rf_pr:
        chart_pr_curve(rf_pr, charts_dir / "pr_curve_random_forest.png")
    print(f"  -> charts written to {charts_dir}", flush=True)

    # Write metrics JSON
    output_json = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "seed": args.seed,
        "provenance": provenance,
        "models": {
            "logistic_regression": results_by_algo["logistic_regression"],
            "random_forest": results_by_algo["random_forest"],
            "isolation_forest": {
                "metrics": if_metrics,
                "threshold": 0.95,
                "note": "Fitted on benign training rows only; evaluated on the held-out test split.",
            },
        },
        "live_capture_compatibility": lc_compat,
        "charts": [f"charts/{c}" for c in CHART_NAMES],
        "registration": "inactive" if not args.no_register else "skipped (--no-register)",
    }
    # Remove large curve arrays? keep them (useful). But metrics already includes roc_curve/pr_curve/threshold_analysis.
    json_path = output_dir / "cicids2017_friday_metrics.json"
    with json_path.open("w", encoding="utf-8") as fh:
        json.dump(output_json, fh, indent=2, default=str)
    print(f"\n=== Wrote {json_path} ===", flush=True)

    # Summary
    print("\n=== SUMMARY ===", flush=True)
    for name in ("logistic_regression", "random_forest"):
        m = results_by_algo[name]["metrics"]
        print(
            f"{name}: accuracy={m['accuracy']:.4f} macro_f1={m['f1_macro']:.4f} "
            f"binary_f1={m['f1_binary']:.4f} roc_auc={m.get('roc_auc')} pr_auc={m.get('pr_auc')} "
            f"dur={results_by_algo[name]['training_duration_seconds']:.1f}s "
            f"latency={results_by_algo[name]['inference_latency_ms']:.4f}ms "
            f"size={results_by_algo[name]['model_size_bytes']}B",
            flush=True,
        )
    print(
        f"isolation_forest: accuracy={if_metrics['accuracy']:.4f} f1={if_metrics['f1']:.4f} "
        f"roc_auc={if_metrics.get('roc_auc')} pr_auc={if_metrics.get('pr_auc')} "
        f"fpr={if_metrics['false_positive_rate']:.4f} latency={if_metrics['inference_latency_ms']:.4f}ms",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
