"""Dataset adapters and validation for CIC-IDS2017, UNSW-NB15 (partial) and custom CSVs.

Design rules:
- Labels are normalised from the actual dataset; attack categories are never
  hard-coded beyond alias mapping for well-known public datasets.
- Features that a dataset cannot provide remain NaN and are explicitly listed
  in ``missing_values`` / warnings. Training pipelines impute them with medians
  fitted on the training split only.
- Row caps bound memory use for student laptops.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from ..detection.feature_schema import (
    FEATURE_NAMES,
    dest_port_category,
    protocol_to_number,
    safe_float,
)

SOURCE_TYPES = ("auto", "cicids2017", "unsw_nb15", "custom", "synthetic")
LABEL_CANDIDATES = ("label", "attack_cat", "class", "target", "category")
MAX_CATEGORY_LENGTH = 60


def _norm_col(name: Any) -> str:
    return re.sub(r"\s+", " ", str(name).strip().lower().replace("_", " "))


def normalize_label(raw: Any) -> str | None:
    """Normalise a raw dataset label into a display-ready category name."""
    if raw is None:
        return None
    if isinstance(raw, float) and (np.isnan(raw) or np.isinf(raw)):
        return None
    text = str(raw).strip()
    if not text or text.lower() in ("nan", "none", "null", ""):
        return None
    low = text.lower().replace("–", "-").replace("—", "-").replace("_", " ")
    low = re.sub(r"\s+", " ", low).strip()
    if low in ("benign", "normal", "0", "0.0"):
        return "Benign"
    if low in ("1", "1.0"):
        return "Malicious"
    if low.startswith("ddos"):
        return "DDoS"
    if low.startswith("dos") or low.startswith("heartbleed"):
        return "DoS"
    if low in ("portscan", "port scan"):
        return "Port Scan"
    if "patator" in low or "brute" in low:
        return "Brute Force"
    if low in ("bot", "botnet"):
        return "Botnet"
    if low.startswith("web attack"):
        return "Web Attack"
    if low.startswith("infiltration"):
        return "Infiltration"
    if low.startswith("exploit"):
        return "Exploits"
    if low.startswith("fuzzer"):
        return "Fuzzers"
    if low.startswith("recon"):
        return "Reconnaissance"
    if low == "generic":
        return "Generic"
    if low.startswith("backdoor"):
        return "Backdoor"
    if low.startswith("shellcode"):
        return "Shellcode"
    if low.startswith("worm"):
        return "Worms"
    if low == "analysis":
        return "Analysis"
    cleaned = " ".join(w.capitalize() for w in low.split())
    return cleaned[:MAX_CATEGORY_LENGTH] or None


def detect_source_type(columns: list[str], requested: str = "auto") -> str:
    if requested and requested != "auto":
        return requested
    norm = {_norm_col(c) for c in columns}
    if {"flow duration", "total fwd packets"} <= norm and "label" in norm:
        return "cicids2017"
    if {"spkts", "dpkts", "sbytes", "dbytes"} <= norm and ({"attack cat", "label"} & norm):
        return "unsw_nb15"
    return "custom"


@dataclass
class PreparedDataset:
    features: pd.DataFrame
    labels: pd.Series
    raw_labels: pd.Series
    source_type: str
    label_column: str | None
    column_mapping: dict[str, str]
    label_mapping_used: dict[str, str] = field(default_factory=dict)
    label_aliases: dict[str, str] = field(default_factory=dict)
    label_counts: dict[str, int] = field(default_factory=dict)
    missing_values: dict[str, int] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)
    rows_dropped_invalid_label: int = 0
    rows_invalid_features: int = 0

    @property
    def row_count(self) -> int:
        return int(len(self.labels))


def _col_lookup(columns: list[str]) -> dict[str, str]:
    lookup: dict[str, str] = {}
    for col in columns:
        lookup.setdefault(_norm_col(col), col)
    return lookup


def _num(df: pd.DataFrame, col: str | None) -> pd.Series:
    if col is None or col not in df.columns:
        return pd.Series(np.nan, index=df.index, dtype=float)
    return pd.to_numeric(df[col], errors="coerce").astype(float)


def _clean_number_series(series: pd.Series) -> pd.Series:
    out = pd.to_numeric(series, errors="coerce").astype(float)
    out = out.replace([np.inf, -np.inf], np.nan)
    return out.clip(lower=0.0, upper=1e15)


def _derive_connection_completed(fin: pd.Series, rst: pd.Series) -> pd.Series:
    done = (fin.fillna(0) > 0) | (rst.fillna(0) > 0)
    return done.astype(float)


def _min_positive(a: pd.Series, b: pd.Series) -> pd.Series:
    stacked = pd.concat([a.where(a > 0), b.where(b > 0)], axis=1)
    return stacked.min(axis=1)


def _build_cicids(df: pd.DataFrame) -> tuple[pd.DataFrame, str | None, dict[str, str], list[str]]:
    lookup = _col_lookup(list(df.columns))
    cmap = {
        "flow_duration_ms": "Flow Duration",
        "fwd_packet_count": "Total Fwd Packets",
        "bwd_packet_count": "Total Backward Packets",
        "fwd_byte_count": "Total Length of Fwd Packets",
        "bwd_byte_count": "Total Length of Bwd Packets",
        "min_packet_length": "Fwd Packet Length Min",
        "max_packet_length": "Fwd Packet Length Max",
        "avg_packet_length": "Packet Length Mean",
        "packet_length_std": "Packet Length Std",
        "packets_per_second": "Flow Packets/s",
        "bytes_per_second": "Flow Bytes/s",
        "flow_iat_mean_ms": "Flow IAT Mean",
        "flow_iat_std_ms": "Flow IAT Std",
        "syn_count": "SYN Flag Count",
        "ack_count": "ACK Flag Count",
        "fin_count": "FIN Flag Count",
        "rst_count": "RST Flag Count",
        "protocol": "Protocol",
        "inbound_outbound_ratio": None,
        "avg_fwd_packet_length": "Fwd Packet Length Mean",
        "avg_bwd_packet_length": "Bwd Packet Length Mean",
    }
    cols: dict[str, str | None] = {}
    used_mapping: dict[str, str] = {}
    for key, human in cmap.items():
        src = lookup.get(_norm_col(human)) if human else None
        cols[key] = src
        if src:
            used_mapping[src] = key

    out = pd.DataFrame(index=df.index)
    out["flow_duration_ms"] = _num(df, cols["flow_duration_ms"]) / 1000.0
    out["fwd_packet_count"] = _num(df, cols["fwd_packet_count"])
    out["bwd_packet_count"] = _num(df, cols["bwd_packet_count"])
    out["fwd_byte_count"] = _num(df, cols["fwd_byte_count"])
    out["bwd_byte_count"] = _num(df, cols["bwd_byte_count"])
    out["min_packet_length"] = _min_positive(_num(df, cols["min_packet_length"]), _num(df, lookup.get("bwd packet length min")))
    out["max_packet_length"] = pd.concat([_num(df, cols["max_packet_length"]), _num(df, lookup.get("bwd packet length max"))], axis=1).max(axis=1)
    out["avg_packet_length"] = _num(df, cols["avg_packet_length"])
    out["packet_length_std"] = _num(df, cols["packet_length_std"])
    out["packets_per_second"] = _num(df, cols["packets_per_second"])
    out["bytes_per_second"] = _num(df, cols["bytes_per_second"])
    out["flow_iat_mean_ms"] = _num(df, cols["flow_iat_mean_ms"]) / 1000.0
    out["flow_iat_std_ms"] = _num(df, cols["flow_iat_std_ms"]) / 1000.0
    out["syn_count"] = _num(df, cols["syn_count"])
    out["ack_count"] = _num(df, cols["ack_count"])
    out["fin_count"] = _num(df, cols["fin_count"])
    out["rst_count"] = _num(df, cols["rst_count"])
    out["connection_completed"] = _derive_connection_completed(out["fin_count"], out["rst_count"])
    out["protocol"] = _num(df, cols["protocol"]).map(lambda v: protocol_to_number(v) if pd.notna(v) else np.nan)
    port_col = lookup.get("destination port")
    if port_col:
        out["dest_port_category"] = pd.to_numeric(df[port_col], errors="coerce").map(
            lambda v: float(dest_port_category(int(v))) if pd.notna(v) and 0 <= float(v) <= 65535 else np.nan
        )
        used_mapping[port_col] = "dest_port_category (from port)"
    else:
        out["dest_port_category"] = np.nan
    out["inbound_outbound_ratio"] = out["bwd_byte_count"] / (out["fwd_byte_count"].clip(lower=0) + 1.0)
    fwd_mean = _num(df, cols["avg_fwd_packet_length"])
    bwd_mean = _num(df, cols["avg_bwd_packet_length"])
    out["avg_fwd_packet_length"] = fwd_mean.where(fwd_mean >= 0, out["fwd_byte_count"] / out["fwd_packet_count"].replace(0, np.nan))
    out["avg_bwd_packet_length"] = bwd_mean.where(bwd_mean >= 0, out["bwd_byte_count"] / out["bwd_packet_count"].replace(0, np.nan))
    out = out.reindex(columns=FEATURE_NAMES)
    for name in FEATURE_NAMES:
        out[name] = _clean_number_series(out[name])
    label_col = lookup.get("label")
    warnings = _warnings_for_columns(out, "CIC-IDS2017")
    return out, label_col, used_mapping, warnings


def _build_unsw(df: pd.DataFrame) -> tuple[pd.DataFrame, str | None, dict[str, str], list[str]]:
    lookup = _col_lookup(list(df.columns))
    cols = {k: lookup.get(_norm_col(k)) for k in ("dur", "proto", "spkts", "dpkts", "sbytes", "dbytes", "dsport")}
    used_mapping: dict[str, str] = {}
    for key, src in cols.items():
        if src:
            used_mapping[src] = key
    out = pd.DataFrame(index=df.index)
    dur_s = _num(df, cols["dur"]).clip(lower=0.0)
    out["flow_duration_ms"] = dur_s * 1000.0
    fwd_pkts = _num(df, cols["spkts"])
    bwd_pkts = _num(df, cols["dpkts"])
    fwd_bytes = _num(df, cols["sbytes"])
    bwd_bytes = _num(df, cols["dbytes"])
    out["fwd_packet_count"] = fwd_pkts
    out["bwd_packet_count"] = bwd_pkts
    out["fwd_byte_count"] = fwd_bytes
    out["bwd_byte_count"] = bwd_bytes
    total_pkts = fwd_pkts + bwd_pkts
    total_bytes = fwd_bytes + bwd_bytes
    safe_dur = dur_s.where(dur_s > 0, np.nan)
    out["avg_packet_length"] = (total_bytes / total_pkts.replace(0, np.nan))
    out["packets_per_second"] = (total_pkts / safe_dur)
    out["bytes_per_second"] = (total_bytes / safe_dur)
    out["inbound_outbound_ratio"] = bwd_bytes / (fwd_bytes + 1.0)
    out["avg_fwd_packet_length"] = fwd_bytes / fwd_pkts.replace(0, np.nan)
    out["avg_bwd_packet_length"] = bwd_bytes / bwd_pkts.replace(0, np.nan)
    if cols["proto"]:
        out["protocol"] = df[cols["proto"]].map(lambda v: float(protocol_to_number(v)))
        used_mapping[cols["proto"]] = "protocol"
    else:
        out["protocol"] = np.nan
    if cols["dsport"]:
        out["dest_port_category"] = pd.to_numeric(df[cols["dsport"]], errors="coerce").map(
            lambda v: float(dest_port_category(int(v))) if pd.notna(v) and 0 <= float(v) <= 65535 else np.nan
        )
        used_mapping[cols["dsport"]] = "dest_port_category (from dsport)"
    else:
        out["dest_port_category"] = np.nan
    # Not available in UNSW-NB15 flow records: explicit NaN (imputed during training).
    for name in ("min_packet_length", "max_packet_length", "packet_length_std", "flow_iat_mean_ms", "flow_iat_std_ms",
                 "syn_count", "ack_count", "fin_count", "rst_count", "connection_completed"):
        out[name] = np.nan
    out = out.reindex(columns=FEATURE_NAMES)
    for name in FEATURE_NAMES:
        out[name] = _clean_number_series(out[name])

    attack_cat_col = lookup.get("attack cat")
    label_col = lookup.get("label")
    warnings = _warnings_for_columns(out, "UNSW-NB15")
    warnings.append(
        "UNSW-NB15 adapter is partial: packet-length min/max/std, inter-arrival times and TCP flag counts are not "
        "available in the source and are imputed with training-split medians (listed in model metadata)."
    )
    if attack_cat_col and label_col:
        return out, f"{attack_cat_col}|{label_col}", used_mapping, warnings
    return out, attack_cat_col or label_col, used_mapping, warnings


def _alias_target(target: str) -> str:
    t = target.strip()
    if t in ("destination_port", "dst_port", "dest_port", "port"):
        return "dest_port_category"
    if t in ("flow_duration_us",):
        return "flow_duration_ms"
    return t


def _build_custom(
    df: pd.DataFrame,
    column_mapping: dict[str, str] | None,
    label_column: str | None,
) -> tuple[pd.DataFrame, str | None, dict[str, str], list[str]]:
    lookup = _col_lookup(list(df.columns))
    warnings: list[str] = []
    mapping: dict[str, str] = {}
    # 1) explicit mapping (source column -> feature name)
    for src, target in (column_mapping or {}).items():
        src_col = src if src in df.columns else lookup.get(_norm_col(src))
        if src_col is None:
            warnings.append(f"Column mapping ignored: source column '{src}' was not found.")
            continue
        mapping[src_col] = _alias_target(str(target))
    # 2) auto-map direct feature-name columns not already mapped
    for col in df.columns:
        if col in mapping:
            continue
        norm = _norm_col(col).replace(" ", "_")
        if norm in FEATURE_NAMES and norm not in mapping.values():
            mapping[col] = norm

    out = pd.DataFrame(np.nan, index=df.index, columns=FEATURE_NAMES)
    used: dict[str, str] = {}
    for src_col, target in mapping.items():
        if target not in FEATURE_NAMES:
            warnings.append(f"Column mapping ignored: '{src_col}' -> unknown feature '{target}'.")
            continue
        if target in used.values():
            warnings.append(f"Duplicate mapping for feature '{target}': keeping the first mapping.")
            continue
        series = df[src_col]
        if target == "dest_port_category":
            out[target] = pd.to_numeric(series, errors="coerce").map(
                lambda v: float(dest_port_category(int(v))) if pd.notna(v) and 0 <= float(v) <= 65535 else np.nan
            )
            used[src_col] = target
        elif target == "protocol":
            out[target] = series.map(lambda v: float(protocol_to_number(v)) if pd.notna(v) and str(v).strip() != "" else np.nan)
            used[src_col] = target
        elif target == "connection_completed":
            truthy = {"1", "true", "yes", "y", "t", "completed"}
            out[target] = series.map(
                lambda v: 1.0 if str(v).strip().lower() in truthy else (0.0 if str(v).strip() != "" and not pd.isna(v) else np.nan)
            )
            used[src_col] = target
        elif target == "flow_duration_ms" and _norm_col(src_col) in ("flow duration us", "flow_duration_us"):
            out[target] = pd.to_numeric(series, errors="coerce").astype(float) / 1000.0
            used[src_col] = target
        else:
            out[target] = pd.to_numeric(series, errors="coerce").astype(float)
            used[src_col] = target

    for name in FEATURE_NAMES:
        out[name] = _clean_number_series(out[name])

    lc: str | None = None
    if label_column:
        lc = label_column if label_column in df.columns else lookup.get(_norm_col(label_column))
        if lc is None:
            warnings.append(f"Label column '{label_column}' was not found; attempted auto-detection.")
    if lc is None:
        for cand in LABEL_CANDIDATES:
            if cand in lookup:
                lc = lookup[cand]
                break
    warnings.extend(_warnings_for_columns(out, "uploaded CSV"))
    return out, lc, used, warnings


def _warnings_for_columns(out: pd.DataFrame, label: str) -> list[str]:
    warnings: list[str] = []
    missing_features = [name for name in FEATURE_NAMES if out[name].isna().all()]
    if missing_features:
        warnings.append(
            f"{label}: {len(missing_features)} feature(s) are entirely unavailable and will be median-imputed inside the "
            f"training pipeline: {', '.join(missing_features)}."
        )
    partial = [name for name in FEATURE_NAMES if out[name].isna().any() and not out[name].isna().all()]
    if partial:
        warnings.append(
            f"{label}: {len(partial)} feature(s) contain some missing/invalid values: {', '.join(partial)}."
        )
    return warnings


def _extract_labels(
    df: pd.DataFrame,
    label_column: str | None,
    label_mapping: dict[str, str] | None,
    source_type: str,
    warnings: list[str],
) -> tuple[pd.Series, pd.Series]:
    """Return (normalised labels, raw label strings)."""
    if label_column is None:
        return pd.Series([None] * len(df), index=df.index, dtype=object), pd.Series([None] * len(df), index=df.index, dtype=object)

    if "|" in label_column and source_type == "unsw_nb15":
        cat_col, bin_col = label_column.split("|", 1)
        raw_series = df[cat_col].astype(object).where(df[cat_col].notna(), df[bin_col].astype(object))
    else:
        raw_series = df[label_column].astype(object)
    raw_strings = raw_series.map(lambda v: "" if v is None or (isinstance(v, float) and np.isnan(v)) else str(v).strip())
    mapping_lower = {str(k).strip().lower(): v for k, v in (label_mapping or {}).items()}
    if mapping_lower:
        raw_strings = raw_strings.map(lambda s: mapping_lower.get(s.lower(), s) if s else s)
    labels = raw_strings.map(normalize_label)
    return labels, raw_strings


def prepare_dataset(
    df: pd.DataFrame,
    *,
    source_type: str = "auto",
    column_mapping: dict[str, str] | None = None,
    label_column: str | None = None,
    label_mapping: dict[str, str] | None = None,
) -> PreparedDataset:
    """Validate and convert a raw dataframe into schema features + normalised labels."""
    df = df.copy()
    df.columns = [str(c) for c in df.columns]
    warnings: list[str] = []
    resolved = detect_source_type(list(df.columns), source_type) if source_type != "synthetic" else "synthetic"

    if resolved == "cicids2017":
        features, lc, used, warn = _build_cicids(df)
    elif resolved == "unsw_nb15":
        features, lc, used, warn = _build_unsw(df)
    else:
        features, lc, used, warn = _build_custom(df, column_mapping, label_column)
    if not used:
        raise ValueError(
            "No recognised feature columns were found in the CSV. Use the canonical feature names "
            "(see the feature schema) or provide an explicit column_mapping."
        )
    warnings.extend(warn)
    if resolved == "synthetic" and lc is None:
        lc = "Label" if "Label" in df.columns else None

    labels, raw_strings = _extract_labels(df, lc, label_mapping, resolved, warnings)
    valid = labels.notna()
    dropped = int((~valid).sum())
    if dropped:
        warnings.append(f"{dropped} row(s) had missing or empty labels and were excluded.")
    features = features.loc[valid].reset_index(drop=True)
    labels = labels.loc[valid].astype(str).reset_index(drop=True)
    raw_strings = raw_strings.loc[valid].reset_index(drop=True)
    if len(labels) == 0:
        warnings.append("No usable labeled rows were found.")

    # rows where every feature is invalid are dropped (cannot be used at all)
    all_nan = features.isna().all(axis=1)
    rows_invalid = int(all_nan.sum())
    if rows_invalid:
        warnings.append(f"{rows_invalid} row(s) had no usable feature values and were excluded.")
        features = features.loc[~all_nan].reset_index(drop=True)
        labels = labels.loc[~all_nan].reset_index(drop=True)
        raw_strings = raw_strings.loc[~all_nan].reset_index(drop=True)

    label_counts = {str(k): int(v) for k, v in labels.value_counts().sort_index().items()}
    missing_values = {name: int(features[name].isna().sum()) for name in FEATURE_NAMES if features[name].isna().any()}

    aliases: dict[str, str] = {}
    for raw, norm in zip(raw_strings.tolist(), labels.tolist()):
        aliases.setdefault(raw, norm)
    label_mapping_used = {k: v for k, v in aliases.items() if k != v}

    if lc is None:
        warnings.append("No label column was detected. Specify the label column explicitly for custom CSV files.")
    if len(label_counts) == 1:
        warnings.append("Only one class is present in this dataset; supervised training requires Benign and at least one attack class.")

    return PreparedDataset(
        features=features,
        labels=labels,
        raw_labels=raw_strings,
        source_type=resolved,
        label_column=lc,
        column_mapping=used,
        label_mapping_used=label_mapping_used,
        label_aliases=aliases,
        label_counts=label_counts,
        missing_values=missing_values,
        warnings=warnings,
        rows_dropped_invalid_label=dropped,
        rows_invalid_features=rows_invalid,
    )


def prepare_dataset_file(
    path: str,
    *,
    source_type: str = "auto",
    column_mapping: dict[str, str] | None = None,
    label_column: str | None = None,
    label_mapping: dict[str, str] | None = None,
    max_rows: int = 100000,
) -> tuple[PreparedDataset, pd.DataFrame, bool]:
    """Read a CSV (bounded) and prepare it. Returns (prepared, raw_df, truncated)."""
    raw = read_csv_bounded(path, nrows=max_rows + 1)
    truncated = len(raw) > max_rows
    if truncated:
        raw = raw.iloc[:max_rows].reset_index(drop=True)
    prepared = prepare_dataset(
        raw,
        source_type=source_type,
        column_mapping=column_mapping,
        label_column=label_column,
        label_mapping=label_mapping,
    )
    if truncated:
        prepared.warnings.append(f"Only the first {max_rows:,} rows were read (row cap for validation/preview).")
    return prepared, raw, truncated


def read_csv_bounded(path: str, *, nrows: int | None = None) -> pd.DataFrame:
    """Read a CSV trying UTF-8 (with BOM) first and falling back to Latin-1."""
    last_error: Exception | None = None
    for encoding in ("utf-8-sig", "latin-1"):
        try:
            return pd.read_csv(path, nrows=nrows, low_memory=False, encoding=encoding)
        except UnicodeDecodeError as exc:
            last_error = exc
        except pd.errors.EmptyDataError as exc:
            raise ValueError("The CSV file is empty or has no header row.") from exc
        except pd.errors.ParserError as exc:
            raise ValueError(f"The file could not be parsed as CSV: {exc}") from exc
    raise ValueError(f"The file could not be decoded as CSV: {last_error}")


def duplicate_count(features: pd.DataFrame, labels: pd.Series) -> int:
    """Exact duplicate rows across features + label."""
    if len(features) == 0:
        return 0
    combined = features.round(6).copy()
    combined["__label__"] = labels.values
    return int(combined.duplicated().sum())


def dataset_summary_for_storage(prepared: PreparedDataset, *, duplicate_rows: int, raw_columns: list[str], total_csv_rows: int) -> dict[str, Any]:
    label_counts = prepared.label_counts
    benign = int(label_counts.get("Benign", 0))
    total = sum(label_counts.values())
    attack = total - benign
    return {
        "row_count": total,
        "feature_count": len(FEATURE_NAMES),
        "benign_count": benign,
        "attack_count": attack,
        "label_counts": label_counts,
        "columns": raw_columns[:200],
        "column_mapping": prepared.column_mapping,
        "label_column": prepared.label_column,
        "label_mapping": prepared.label_mapping_used,
        "missing_values": prepared.missing_values,
        "duplicate_count": duplicate_rows,
        "validation_warnings": prepared.warnings,
        "status": "validated" if total > 0 and benign > 0 and attack > 0 else "invalid",
        "total_csv_rows": total_csv_rows,
    }


def sanitize_float_map(values: dict[str, Any]) -> dict[str, float]:
    result: dict[str, float] = {}
    for key, value in values.items():
        f = safe_float(value)
        result[str(key)] = float(f) if f is not None else 0.0
    return result
