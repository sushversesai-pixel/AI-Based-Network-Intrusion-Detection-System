# Dataset Guide

## Supported dataset sources

| Source | How to use | Notes |
|---|---|---|
| Synthetic (reproducible) | Dataset Manager → Generate synthetic, or `setup.ps1` | 200–200,000 rows, seed-controlled, 23 features + `Label` (Benign, DoS, DDoS, Port Scan, Brute Force, Botnet, Web Attack) |
| CIC-IDS2017 | Upload a CSV from the official dataset | Auto-detected from CICFlowMeter columns (`Flow Duration`, `Total Fwd Packets`, ...) and `Label` |
| CIC-IDS2018 (CICFlowMeter CSV) | Upload CSV; may auto-detect as CIC-IDS2017 or choose Custom with mapping | Adapter keys on CICFlowMeter column names |
| UNSW-NB15 (partial) | Upload CSV, select `unsw_nb15` if not auto-detected | Only fields that map to the 23-feature schema are used; unavailable features stay missing and are median-imputed (recorded in model metadata) |
| Custom labeled CSV | Upload with `source_type=custom` and optional column/label mapping | Map your columns to the 23 feature names |

Large datasets are **never downloaded automatically**. Download them from the official sources and upload a file you are authorized to use:

- CIC-IDS2017: <https://www.unb.ca/cic/datasets/ids-2017.html>
- CIC-IDS2018: <https://www.unb.ca/cic/datasets/ids-2018.html>
- UNSW-NB15: <https://research.unsw.edu.au/projects/unsw-nb15-dataset>

Usually the "MachineLearningCVE" / flow-feature CSV files are the right choice (one row per bidirectional flow), not raw packet captures.

## Feature schema (v1.0)

Model inputs are exactly these 23 numeric features:

`flow_duration_ms`, `fwd_packet_count`, `bwd_packet_count`, `fwd_byte_count`, `bwd_byte_count`, `min_packet_length`, `max_packet_length`, `avg_packet_length`, `packet_length_std`, `packets_per_second`, `bytes_per_second`, `flow_iat_mean_ms`, `flow_iat_std_ms`, `syn_count`, `ack_count`, `fin_count`, `rst_count`, `connection_completed`, `protocol`, `dest_port_category`, `inbound_outbound_ratio`, `avg_fwd_packet_length`, `avg_bwd_packet_length`.

Raw IP addresses, timestamps, flow IDs and labels are not model inputs. Missing/invalid values (empty cells, NaN, infinity, unparseable text) remain missing and are imputed inside the training pipeline using medians fitted on the training split only. They are reported as `missing_values` and `imputed_features`.

## Upload validation rules

- Only `.csv` files; binary content is rejected.
- Size limit: `NIDS_MAX_UPLOAD_MB` (default 50 MB).
- Row limit: `NIDS_MAX_VALIDATION_ROWS` (default 100,000 rows) and max 500 columns.
- Duplicate column names are rejected (raw header checked before pandas renames them).
- Empty files or files with no data rows are rejected.
- Invalid labels are dropped and counted; files with no usable labels are marked failed.
- Labels: `Benign`/normal/0 → `Benign`; attack labels normalised (e.g. `DDoS`, `DoS`, `Port Scan`, `Brute Force`, `Botnet`, `Web Attack`, `Reconnaissance`, `Generic`, `Exploits`, `Fuzzers`, `Shellcode`, `Worms`, `Backdoor`, `Infiltration`); 1 → `Malicious`; unknown labels are title-cased and kept.

## Column and label mapping (custom CSV)

Open Dataset Manager → Upload dataset.

- Set **Label column** if it is not auto-detected (`label`, `attack_cat`, `class`, `target`, `category`).
- Optional **Column mapping** JSON maps your CSV column names → schema feature names:

```json
{
  " Destination Port": "dest_port",
  "Flow Duration": "flow_duration_ms",
  "Total Fwd Packets": "fwd_packet_count",
  "Total Backward Packets": "bwd_packet_count"
}
```

- Optional **Label mapping** JSON maps raw labels → category names, e.g. `{"normal": "Benign", "attack": "Malicious"}`.

Mapping is stored in dataset metadata and reused when analyzing/training.

## Validation and inspection

After upload/generation, the Dataset Manager shows:

- Row count, feature count, benign/attack counts and class distribution
- Missing values per feature
- Duplicate row count
- Column mapping, label column/mapping
- Validation warnings (e.g. missing features, ignored labels)
- Data preview (first rows)

## Analyze vs train

- **Analyze** runs the hybrid detection pipeline over dataset rows (bounded by `NIDS_MAX_ANALYSIS_ROWS`, default 20,000) and persists flows/predictions/alerts labelled `dataset_analysis`. Synthetic/generated datasets include ground-truth labels for comparison; uploaded labeled datasets may report label-based evaluation where supported.
- **Train** (Model Intelligence) trains a new model on the dataset (bounded by `NIDS_MAX_TRAINING_ROWS`, default 50,000). Models record the dataset name/id and whether it is synthetic.

## Removing datasets

Admins can delete a dataset; its stored CSV and metadata are removed. Models trained on it stay usable (summary shows "Dataset removed (unlinked)") but cannot be retrained from it.

## Large-file handling

- Validation, previews and analysis use row caps and chunked/bounded reads.
- Large CSV files belong outside Git (`*.csv` is gitignored).
- For very large public datasets, use the flow-feature CSV variants and consider raising limits via `NIDS_*` environment variables only as far as your laptop memory allows.

## Real-dataset sample checks (2026-12-26)

Two small public samples were uploaded to an isolated backend (temporary data directory) to check the adapters on real data. Nothing from these samples is committed.

| Sample | Rows | Result |
|---|---|---|
| CIC-IDS2017 flow CSV (`bvk/CICIDS-2017` on HuggingFace), 1,400 rows | 1,043 Benign / 357 attack (DDoS 120, DoS 108, Port Scan 72, Infiltration 47, Brute Force 7, Botnet 3) | Upload passed with 0 warnings. Hybrid dataset analysis with the synthetic-trained demo model: F1 0.0177 — the synthetic model does not transfer. Random Forest training completed: accuracy 0.9926, weighted F1 0.9906, macro F1 0.8056 (macro is pulled down by classes with 1–7 rows). |
| UNSW-NB15 (`Mouwiya/UNSW-NB15` on HuggingFace), 1,000 rows | 876 Benign / 124 attack across 8 categories | Upload passed. Hybrid dataset analysis: accuracy 0.764, precision 0.3343, recall 0.9113, F1 0.4892. Training **failed**: after exact-duplicate removal one class has only 1 unique row, so the stratified split cannot run. A larger sample is required. |

Lessons for your own uploads:

- **Label mapping keys must match the raw label text exactly** (case-insensitive, but whitespace is kept). Some public CSVs contain labels such as `" Fuzzers "` with leading/trailing spaces; include those exact strings in the label-mapping JSON or clean the CSV first.
- **Exact duplicate rows are removed before the 60/20/20 split.** On small or heavily duplicated files, a class can collapse to one unique row and training stops with "Stratified split failed (each class needs enough rows)". Use a larger file or drop rare classes yourself before upload.
- **Analysis uses the currently active model.** If the active model was trained on synthetic data, dataset-analysis metrics on real flows will be poor. Train and activate a model on real data first for meaningful supervised metrics.
- **Always report the dataset, row count and class distribution** next to any metric. Small samples with classes of 1–7 rows produce unstable macro metrics.

## Full CIC-IDS2017 Friday benchmark (2026-12-26)

A full offline benchmark was run on the three CIC-IDS2017 Friday flow CSVs (212,346,752 bytes total; 703,245 usable rows: Benign 414,322; DDoS 128,027; Port Scan 158,930; Botnet 1,966). Source files: `data/raw/cicids2017/` (gitignored; SHA-256 in `data/raw/cicids2017_sha256.txt`).

- Script: `backend/scripts/benchmark_real_dataset.py` → `docs/benchmark/cicids2017_friday_metrics.json` + 5 charts in `docs/benchmark/charts/`.
- 235,263 exact duplicate rows removed before the stratified 60/20/20 split (seed 42). All 23 schema features available (no imputation needed).
- Models registered as INACTIVE ModelRecord entries (`MDL-F9FBBC2514` LR, `MDL-A6B2B8799E` RF) with notes prefixed `BENCHMARK:cicids2017-friday`. The synthetic demo model `MDL-4CB7F4B179` stays active.
- Live-capture compatibility confirmed: 112 stored live-capture flows scored with both bundles; `derive_flow_features` keys match the 23-feature schema.

See `RELEASE_CHECKLIST.md` Section 4 for the full metric table.
