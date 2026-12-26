# ML Pipeline

## Goals and constraints

- CPU-only, lightweight defaults for a student laptop.
- Reproducible training from validated datasets.
- No data leakage between training, validation and test splits.
- Training and inference use the same versioned feature schema (`1.0`, 23 features).
- Honest metadata: dataset identity, split, library versions, checksums, synthetic flags.

## Algorithms

| Algorithm | Role | Why |
|---|---|---|
| Random Forest (`n_estimators` 10–300, `max_depth` 4–40, `min_samples_leaf` 1–20) | Primary supervised classifier | Handles non-linear relations, mixed scales, robust to noise; fast CPU training/inference; provides feature importance |
| Logistic Regression (`C` 0.01–100, `max_iter` 100–3000) | Linear baseline | Fast comparison; exact linear local contributions; tests whether complexity is needed |
| Isolation Forest | Unsupervised anomaly detection | Flags behaviour unlike benign baselines without needing attack labels; bundled with every trained model |

### Supervised labels

- Labels are normalised from the actual dataset (`Benign` always present; attack classes such as `DoS`, `DDoS`, `Port Scan`, `Brute Force`, `Botnet`, `Web Attack`, `Reconnaissance`, `Generic`, `Exploits`, `Fuzzers`, `Shellcode`, `Worms`, `Backdoor`, `Infiltration`, or `Malicious` for binary datasets).
- Binary scores (malicious vs benign) treat every non-`Benign` class as positive.
- Nothing is hard-coded beyond well-known public-dataset alias normalisation.

### Anomaly detector

- Trained only on benign rows of the **training split**.
- Anomaly scores are percentile ranks against the benign training score distribution (stored in the model bundle as `anomaly_quantiles`).
- Default flag threshold 0.95 (`anomaly_score_threshold` setting). Flags mean "unusual", not confirmed attack.

## Training flow (`backend/app/ml/training.py`, `services/model_service.py`)

1. Load validated dataset (row cap `NIDS_MAX_TRAINING_ROWS`, default 50,000).
2. Normalize labels; build the 23-feature matrix; unavailable features stay `NaN`.
3. Remove exact duplicate (features + label) rows before splitting.
4. Stratified 3-way split with fixed seed 42: **60% train / 20% validation / 20% test**.
5. Fit preprocessing **inside scikit-learn pipelines on the training split only**:
   - `SimpleImputer(strategy="median")` → classifier (Random Forest).
   - `SimpleImputer(median)` → `StandardScaler` → Logistic Regression.
6. Train the classifier; record validation history (cumulative tree stages for RF; solver iterations where available for LR) and threshold sweep on the **validation** split only.
7. Train Isolation Forest on benign training rows; calibrate score quantiles.
8. Evaluate once on the held-out **test** split: metrics, confusion matrix, ROC/PR curves, per-class metrics, feature importance, measured per-row inference latency on test rows.
9. Save bundle (`pipeline`, `anomaly_pipeline`, `anomaly_quantiles`, `classes`, `feature_names`, `feature_schema`, `training_medians`, `imputed_features`, `global_importance`, `explainer_kind`, `format=1`) to `models/{model_id}.joblib` with compression; compute SHA-256 checksum.
10. Persist `models` metadata and `training_runs` logs; emit SSE progress events.

Training runs in a daemon thread so the API stays responsive; only one training run at a time; models cannot be activated/deleted while training is active.

## Model registry trust boundary

`backend/app/ml/registry.py`:

- Resolves artifact names inside `models/` only (no path traversal).
- Verifies SHA-256 against the database record before loading.
- Loads with `joblib.load` (local artifacts only; there is no model upload endpoint).
- Validates bundle format, feature schema version, exact feature name list, presence of `predict_proba`, and that `Benign` is in classes.
- Caches the active bundle; invalidation on activation/deletion/training.
- Load failures are surfaced in health/UI; the engine falls back to rules + anomaly-only behaviour (verdicts marked accordingly).

## Evaluation metrics

Computed on the held-out test split only:

- Accuracy, balanced accuracy
- Macro precision/recall/F1, weighted F1
- Binary (non-Benign vs Benign) precision, recall, F1, false positive rate, false negative rate
- ROC-AUC (binary), PR-AUC (binary), ROC-AUC OvR macro, macro PR-AUC where defined
- Per-class precision/recall/F1/support
- Multiclass confusion matrix
- ROC curve and PR curve (downsampled)
- Binary decision-threshold sweep on validation split
- Global feature importance (impurity-based for RF; standardised coefficient magnitude for LR)
- Training history
- Training duration (seconds) and per-row inference latency (milliseconds, measured)

Unavailable metrics are stored/displayed as unavailable. Every evaluation records the dataset name/id, split sizes, and whether the dataset is synthetic.

## Inference and compatibility

- The active model is used by every simulation, dataset analysis, PCAP analysis and live capture batch.
- Feature vector = the 23 schema features computed by shared code (`feature_schema.derive_flow_features` / `sanitize_features`) from flow records.
- Models with an incompatible feature schema version cannot be activated.
- Missing features are not padded with made-up values; the training-fitted imputer handles them explicitly (and they are listed in `imputed_features`).
- If the active model cannot load, predictions are skipped and flows are marked unscored; rules and anomaly signals still contribute.

## Demo model measured results (synthetic only)

Prepared by `setup.ps1` on this machine (Model `MDL-4CB7F4B179`, Random Forest v1, dataset "Demo synthetic dataset (n=4000, seed=42)", row split 2,400 / 800 / 800):

| Metric | Value (held-out synthetic test split) |
|---|---|
| Accuracy | 0.9788 |
| Balanced accuracy | 0.9782 |
| Macro F1 | 0.9751 |
| Weighted F1 | 0.9788 |
| Binary precision (malicious) | 0.9903 |
| Binary recall (malicious) | 1.0000 |
| Binary F1 | 0.9951 |
| False positive rate | 0.0174 |
| False negative rate | 0.0000 |
| ROC-AUC (binary) | 0.9996 |
| PR-AUC (binary) | 0.9997 |
| ROC-AUC OvR macro | 0.9987 |
| Binary confusion (TP/FP/FN/TN) | 512 / 5 / 0 / 283 |
| Training duration | 2.447 s |
| Inference latency (measured) | 0.1778 ms/row |
| Classes | Benign, Botnet, Brute Force, DDoS, DoS, Port Scan, Web Attack |

**Interpretation:** these numbers describe separability of the application's own synthetic classes. They do **not** show real-world detection accuracy. A model trained on a real dataset (e.g. CIC-IDS2017) produces its own measured metrics in the same UI/report format.

## Explainability

- Random Forest local explanation: occlusion fallback (`occlusion_probability_drop`) — drop in predicted-class probability when a feature is replaced by its training median. Labelled as an estimate, not a SHAP value.
- Logistic Regression local explanation: exact additive logit contribution (`linear_logit_contribution`).
- Global feature importance is shown separately in Model Intelligence.
- Deterministic evidence templates generate human-readable summaries from observed values only.
- SHAP is intentionally not installed to keep the stack light; the fallback is documented in the UI.

## Risk scoring (for reference)

`detection/risk.py` combines available signals using configurable weights (defaults: supervised 0.45, anomaly 0.20, rules 0.25, repetition 0.10; unavailable signals are excluded and remaining weights renormalised). Severity bands: informational <25, low 25–49, medium 50–69, high 70–84, critical ≥85. The score is a heuristic prioritisation value, not a calibrated probability.
