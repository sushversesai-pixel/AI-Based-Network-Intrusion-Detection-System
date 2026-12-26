import { useEffect, useRef, useState, type ChangeEvent } from "react";
import { Link } from "react-router-dom";
import {
  BarChart3,
  Database,
  Eye,
  FileSpreadsheet,
  FileUp,
  FlaskConical,
  Info,
  Loader2,
  Play,
  RefreshCw,
  ShieldAlert,
  Trash2,
  Upload,
  Wand2,
} from "lucide-react";
import { ApiError, api, errorMessage } from "../lib/api";
import { useApi } from "../lib/hooks";
import {
  asArray,
  asRecord,
  fmtBytes,
  fmtDateTime,
  fmtNum,
  fmtRatio,
  timeAgo,
  titleCase,
} from "../lib/format";
import { useAuth } from "../context/AuthContext";
import { usePollMs, useSseVersion } from "../context/EventsContext";
import { useToast } from "../context/ToastContext";
import {
  Chip,
  EmptyState,
  ErrorBox,
  Field,
  InfoNote,
  Loading,
  Modal,
  Pagination,
  Panel,
  SectionLabel,
  StatCard,
  StatusBadge,
  Tabs,
} from "../components/ui";

type CreateMode = "synthetic" | "upload";

const DEFAULT_UPLOAD = {
  name: "",
  description: "",
  source_type: "auto",
  label_column: "",
  column_mapping: "",
  label_mapping: "",
};

const EXAMPLE_MAPPING = `{
  "Destination Port": "dest_port",
  "Protocol": "protocol",
  "Flow Duration": "duration_ms",
  "Tot Fwd Pkts": "src_packets",
  "Tot Bwd Pkts": "dst_packets",
  "TotLen Fwd Pkts": "src_bytes",
  "TotLen Bwd Pkts": "dst_bytes",
  "Fwd Pkt Len Max": "src_packet_len_max",
  "Fwd Pkt Len Min": "src_packet_len_min",
  "Fwd Pkt Len Mean": "src_packet_len_mean",
  "Bwd Pkt Len Max": "dst_packet_len_max",
  "Bwd Pkt Len Min": "dst_packet_len_min",
  "Bwd Pkt Len Mean": "dst_packet_len_mean",
  "Flow Byts/s": "bytes_per_second",
  "Flow Pkts/s": "packets_per_second",
  "Flow IAT Mean": "flow_iat_mean_ms",
  "Flow IAT Std": "flow_iat_std_ms",
  "Flow IAT Max": "flow_iat_max_ms",
  "Fwd IAT Mean": "src_iat_mean_ms",
  "Bwd IAT Mean": "dst_iat_mean_ms",
  "SYN Flag Cnt": "syn_count",
  "ACK Flag Cnt": "ack_count",
  "Init Fwd Win Byts": "init_window_bytes"
}`;

const ANALYSIS_TABS = [
  { key: "verdict", label: "Hybrid verdicts vs labels" },
  { key: "supervised", label: "Supervised model vs labels" },
  { key: "labels", label: "Per-dataset-label breakdown" },
] as const;

type AnalysisTab = (typeof ANALYSIS_TABS)[number]["key"];

function MetricTile({ label, value, tone }: { label: string; value: string; tone?: string }) {
  return (
    <div className="rounded-lg border border-line bg-panel2 px-2.5 py-2">
      <div className="text-[10px] uppercase tracking-wide text-muted">{label}</div>
      <div className="text-lg font-semibold tabular-nums" style={{ color: tone }}>
        {value}
      </div>
    </div>
  );
}

function EvalTable({ m }: { m: Record<string, any> }) {
  return (
    <div className="space-y-3">
      {m.rows_evaluated !== undefined && (
        <p className="text-xs text-muted">
          Rows evaluated: <strong className="text-ink">{fmtNum(m.rows_evaluated)}</strong>
          {m.definition ? ` · ${m.definition}` : ""}
        </p>
      )}
      <div className="grid grid-cols-2 gap-2 sm:grid-cols-4 lg:grid-cols-8">
        <MetricTile label="Accuracy" value={fmtRatio(m.accuracy)} />
        <MetricTile label="Precision" value={fmtRatio(m.precision)} />
        <MetricTile label="Recall" value={fmtRatio(m.recall)} />
        <MetricTile label="F1" value={fmtRatio(m.f1)} />
        <MetricTile label="False positive rate" value={fmtRatio(m.false_positive_rate)} />
        <MetricTile label="TP" value={fmtNum(m.true_positive)} tone="#34d399" />
        <MetricTile label="FP" value={fmtNum(m.false_positive)} tone="#fb7185" />
        <MetricTile label="FN" value={fmtNum(m.false_negative)} tone="#fbbf24" />
      </div>
      {m.note && <p className="text-[11px] leading-relaxed text-muted">{m.note}</p>}
    </div>
  );
}

export function DatasetsPage() {
  const toast = useToast();
  const { isAdmin } = useAuth();
  const sseVersion = useSseVersion(["datasets", "analysis", "models", "training"]);
  const pollMs = usePollMs(8000, 45000);

  const [mode, setMode] = useState<CreateMode>("synthetic");
  const [page, setPage] = useState(1);
  const pageSize = 15;

  // Synthetic form
  const [synth, setSynth] = useState({ n: "6000", seed: "42", name: "", description: "" });
  const [generating, setGenerating] = useState(false);
  const [synthError, setSynthError] = useState<string | null>(null);

  // Upload form
  const [upload, setUpload] = useState({ ...DEFAULT_UPLOAD });
  const [file, setFile] = useState<File | null>(null);
  const [uploading, setUploading] = useState(false);
  const [uploadError, setUploadError] = useState<string | null>(null);
  const fileRef = useRef<HTMLInputElement | null>(null);

  // Preview
  const [previewDs, setPreviewDs] = useState<any | null>(null);
  const [previewLimit, setPreviewLimit] = useState(15);
  // Delete
  const [deleteDs, setDeleteDs] = useState<any | null>(null);
  const [deleting, setDeleting] = useState(false);
  // Analysis
  const [analyzingId, setAnalyzingId] = useState<string | null>(null);
  const [analysis, setAnalysis] = useState<any | null>(null);
  const [analysisError, setAnalysisError] = useState<string | null>(null);
  const [analysisTab, setAnalysisTab] = useState<AnalysisTab>("verdict");

  const listApi = useApi(
    (signal) => api("/datasets", { signal, params: { page, page_size: pageSize } }),
    [page, sseVersion],
    { intervalMs: pollMs },
  );
  const items: any[] = asArray(listApi.data?.items);
  const total = Number(listApi.data?.total ?? 0);
  const sourceTypes: any[] = asArray(listApi.data?.source_types);

  const previewApi = useApi(
    (signal) => api(`/datasets/${previewDs.id}/preview`, { signal, params: { limit: previewLimit } }),
    [previewDs?.id, previewLimit],
    { enabled: Boolean(previewDs) },
  );

  const previewDsId = previewDs?.id;
  useEffect(() => {
    if (previewDsId) {
      setPreviewLimit(15);
    }
  }, [previewDsId]);

  // If retention / deletion empties the current page, step back.
  useEffect(() => {
    if (listApi.data && items.length === 0 && page > 1 && total > 0) setPage(Math.max(1, Math.ceil(total / pageSize)));
  }, [listApi.data, items.length, page, total]);

  async function generateSynthetic() {
    setSynthError(null);
    const n = Number(synth.n);
    const seed = Number(synth.seed);
    if (!Number.isFinite(n) || !Number.isInteger(n) || n < 200 || n > 200000) {
      setSynthError("Number of rows must be a whole number between 200 and 200,000.");
      return;
    }
    if (!Number.isFinite(seed) || !Number.isInteger(seed) || seed < 0 || seed > 2147483647) {
      setSynthError("Seed must be a whole number between 0 and 2,147,483,647.");
      return;
    }
    setGenerating(true);
    try {
      const resp = await api("/datasets/synthetic", {
        method: "POST",
        body: {
          n,
          seed,
          name: synth.name.trim() || null,
          description: synth.description.trim() || null,
        },
      });
      toast.success(`Synthetic dataset “${resp.dataset.name}” created with ${fmtNum(resp.dataset.row_count)} rows.`);
      setSynth({ n: "6000", seed: "42", name: "", description: "" });
      setPage(1);
      listApi.reload();
    } catch (err) {
      setSynthError(errorMessage(err));
    } finally {
      setGenerating(false);
    }
  }

  function onFile(e: ChangeEvent<HTMLInputElement>) {
    const f = e.target.files?.[0] ?? null;
    setFile(f);
    setUploadError(null);
    if (f && !upload.name.trim()) {
      setUpload((u) => ({ ...u, name: f.name.replace(/\.csv$/i, "").slice(0, 100) }));
    }
  }

  async function uploadCsv() {
    setUploadError(null);
    if (!file) {
      setUploadError("Choose a CSV file first.");
      return;
    }
    if (!/\.csv$/i.test(file.name)) {
      setUploadError("Only .csv files are accepted by the dataset uploader.");
      return;
    }
    if (upload.column_mapping.trim()) {
      try {
        const parsed = JSON.parse(upload.column_mapping);
        if (!parsed || typeof parsed !== "object" || Array.isArray(parsed)) throw new Error("not an object");
      } catch {
        setUploadError("Column mapping must be a valid JSON object: {\"Source Column\": \"schema_feature\"}.");
        return;
      }
    }
    if (upload.label_mapping.trim()) {
      try {
        const parsed = JSON.parse(upload.label_mapping);
        if (!parsed || typeof parsed !== "object" || Array.isArray(parsed)) throw new Error("not an object");
      } catch {
        setUploadError("Label mapping must be a valid JSON object: {\"raw label\": \"Canonical Class\"}.");
        return;
      }
    }
    setUploading(true);
    try {
      const fd = new FormData();
      fd.append("file", file, file.name);
      if (upload.name.trim()) fd.append("name", upload.name.trim());
      if (upload.description.trim()) fd.append("description", upload.description.trim());
      fd.append("source_type", upload.source_type);
      if (upload.label_column.trim()) fd.append("label_column", upload.label_column.trim());
      if (upload.column_mapping.trim()) fd.append("column_mapping", upload.column_mapping.trim());
      if (upload.label_mapping.trim()) fd.append("label_mapping", upload.label_mapping.trim());
      const resp = await api("/datasets/upload", { method: "POST", formData: fd });
      const ds = resp.dataset;
      toast.success(`Dataset “${ds.name}” uploaded: ${fmtNum(ds.row_count)} rows, ${fmtNum(ds.feature_count)} schema features resolved.`);
      setUpload({ ...DEFAULT_UPLOAD });
      setFile(null);
      if (fileRef.current) fileRef.current.value = "";
      setPage(1);
      listApi.reload();
    } catch (err) {
      setUploadError(err instanceof ApiError ? err.message : errorMessage(err));
    } finally {
      setUploading(false);
    }
  }

  async function analyze(ds: any) {
    setAnalyzingId(ds.id);
    setAnalysisError(null);
    try {
      const resp = await api(`/datasets/${ds.id}/analyze`, { method: "POST" });
      setAnalysis(resp.analysis);
      setAnalysisTab("verdict");
      toast.success(`Analysis complete for “${ds.name}”: ${fmtNum(resp.analysis.rows_analyzed)} rows processed, ${fmtNum(resp.analysis.alerts_created)} new alert(s).`);
      listApi.reload();
    } catch (err) {
      setAnalysisError(errorMessage(err));
      toast.error(errorMessage(err));
    } finally {
      setAnalyzingId(null);
    }
  }

  async function confirmDelete() {
    if (!deleteDs) return;
    setDeleting(true);
    try {
      const resp = await api(`/datasets/${deleteDs.id}`, { method: "DELETE" });
      toast.success(`Dataset deleted.${resp.models_now_unlinked ? ` ${resp.models_now_unlinked} model(s) were unlinked but kept.` : ""}`);
      if (analysis?.dataset_id === deleteDs.id) setAnalysis(null);
      if (previewDs?.id === deleteDs.id) setPreviewDs(null);
      setDeleteDs(null);
      listApi.reload();
    } catch (err) {
      toast.error(errorMessage(err));
    } finally {
      setDeleting(false);
    }
  }

  const previewColumns: string[] = asArray<string>(previewApi.data?.columns);
  const previewRows: any[] = asArray(previewApi.data?.rows);
  const selectedSourceType = sourceTypes.find((s) => s.key === upload.source_type);

  const a = analysis ? asRecord(analysis) : null;
  const aVerdicts = asRecord(a?.verdicts);
  const aTiming = asRecord(a?.timing);
  const aModel = a?.model ? asRecord(a.model) : null;

  return (
    <div className="space-y-4">
      <div className="flex flex-wrap items-end justify-between gap-3">
        <div>
          <h1 className="text-xl font-semibold text-ink">Dataset Manager</h1>
          <p className="mt-1 max-w-4xl text-sm text-muted">
            Manage the labelled flow datasets used to train supervised models and to evaluate the hybrid detector offline. Generate reproducible synthetic datasets, or upload approved CIC-IDS2017, UNSW-NB15 (partial feature coverage) or custom CSV files with an explicit column mapping.
          </p>
        </div>
        <button type="button" className="btn btn-sm" onClick={listApi.reload} disabled={listApi.loading}>
          <RefreshCw size={13} className={listApi.loading ? "animate-spin" : ""} /> Refresh
        </button>
      </div>

      <div className="grid gap-3 sm:grid-cols-2 xl:grid-cols-4">
        <StatCard label="Stored datasets" value={fmtNum(total)} sub="Synthetic and uploaded CSV datasets on this host" icon={Database} iconClass="text-accent" />
        <StatCard label="Datasets ready for training" value={fmtNum(items.filter((d) => d.status === "ready").length)} sub="Shown on this page; failed validation datasets are marked" icon={FileSpreadsheet} iconClass="text-emerald-500" />
        <StatCard label="Synthetic datasets on this page" value={fmtNum(items.filter((d) => d.is_synthetic).length)} sub="Generated locally; labelled synthetic everywhere they are used" icon={FlaskConical} iconClass="text-violet-500" />
        <StatCard label="External / uploaded on this page" value={fmtNum(items.filter((d) => !d.is_synthetic).length)} sub="Your own or public CSV files; metrics describe these rows only" icon={Upload} iconClass="text-amber-500" />
      </div>

      {/* Create dataset */}
      <Panel
        title="Add a dataset"
        subtitle="Synthetic generation is deterministic for a given seed and size; CSV uploads are validated, normalised into the 23-feature schema and stored locally."
        actions={
          <Tabs
            value={mode}
            onChange={setMode}
            tabs={[
              { key: "synthetic", label: <span className="inline-flex items-center gap-1.5"><Wand2 size={13} /> Generate synthetic</span> },
              { key: "upload", label: <span className="inline-flex items-center gap-1.5"><FileUp size={13} /> Upload CSV</span> },
            ]}
          />
        }
      >
        {mode === "synthetic" ? (
          <div className="space-y-3">
            <div className="grid gap-3 sm:grid-cols-2 lg:grid-cols-4">
              <Field label="Rows" htmlFor="synth-n" hint="200 – 200,000 rows across the 7 training classes">
                <input id="synth-n" className="input" type="number" min={200} max={200000} step={100} value={synth.n} onChange={(e) => setSynth({ ...synth, n: e.target.value })} disabled={generating} />
              </Field>
              <Field label="Random seed" htmlFor="synth-seed" hint="Same seed + size produces the same dataset">
                <input id="synth-seed" className="input" type="number" min={0} max={2147483647} step={1} value={synth.seed} onChange={(e) => setSynth({ ...synth, seed: e.target.value })} disabled={generating} />
              </Field>
              <Field label="Name (optional)" htmlFor="synth-name" hint="Leave blank for an auto-generated name">
                <input id="synth-name" className="input" maxLength={120} value={synth.name} onChange={(e) => setSynth({ ...synth, name: e.target.value })} placeholder="e.g. Synthetic baseline 6k" disabled={generating} />
              </Field>
              <Field label="Description (optional)" htmlFor="synth-description">
                <input id="synth-description" className="input" maxLength={1000} value={synth.description} onChange={(e) => setSynth({ ...synth, description: e.target.value })} placeholder="Purpose of this dataset" disabled={generating} />
              </Field>
            </div>
            {synthError && <ErrorBox message={synthError} />}
            <div className="flex flex-wrap items-center gap-2">
              <button type="button" className="btn btn-primary" onClick={generateSynthetic} disabled={generating}>
                {generating ? <Loader2 size={15} className="animate-spin" /> : <Wand2 size={15} />}
                {generating ? "Generating…" : "Generate synthetic dataset"}
              </button>
              <span className="text-[11px] leading-relaxed text-muted">
                Classes: Benign, DoS, DDoS, Port Scan, Brute Force, Botnet, Web Attack. Generated from statistical templates — synthetic performance does not establish real-world detection accuracy.
              </span>
            </div>
          </div>
        ) : (
          <div className="space-y-3">
            <div className="grid gap-3 lg:grid-cols-3">
              <Field label="CSV file" htmlFor="upload-file" hint="Required. Header row expected. Files are capped by the backend upload limit.">
                <input
                  id="upload-file"
                  ref={fileRef}
                  type="file"
                  accept=".csv,text/csv"
                  className="input file:mr-3 file:rounded file:border-0 file:bg-raised file:px-2 file:py-0.5 file:text-xs file:text-ink"
                  onChange={onFile}
                  disabled={uploading}
                />
                {file && (
                  <span className="mt-1 block text-[11px] text-muted">
                    {file.name} · {fmtBytes(file.size)}
                  </span>
                )}
              </Field>
              <Field label="Dataset name (optional)" htmlFor="upload-name">
                <input id="upload-name" className="input" maxLength={120} value={upload.name} onChange={(e) => setUpload({ ...upload, name: e.target.value })} placeholder="Defaults to the file name" disabled={uploading} />
              </Field>
              <Field label="Source type" htmlFor="upload-source" hint={selectedSourceType?.description}>
                <select id="upload-source" className="input" value={upload.source_type} onChange={(e) => setUpload({ ...upload, source_type: e.target.value })} disabled={uploading}>
                  {sourceTypes.length === 0 ? (
                    <>
                      <option value="auto">Auto-detect</option>
                      <option value="cicids2017">CIC-IDS2017 CSV</option>
                      <option value="unsw_nb15">UNSW-NB15 CSV (partial)</option>
                      <option value="custom">Custom CSV</option>
                    </>
                  ) : (
                    sourceTypes.map((s) => (
                      <option key={s.key} value={s.key}>
                        {s.label}
                      </option>
                    ))
                  )}
                </select>
              </Field>
              <Field label="Description (optional)" htmlFor="upload-description" className="lg:col-span-2">
                <input id="upload-description" className="input" maxLength={1000} value={upload.description} onChange={(e) => setUpload({ ...upload, description: e.target.value })} placeholder="Source, licence, known caveats…" disabled={uploading} />
              </Field>
              <Field label="Label column (optional)" htmlFor="upload-label-column" hint="Auto-detected for CIC-IDS2017 / UNSW-NB15 and common names; required for unusual custom files.">
                <input id="upload-label-column" className="input" maxLength={120} value={upload.label_column} onChange={(e) => setUpload({ ...upload, label_column: e.target.value })} placeholder="e.g. Label" disabled={uploading} />
              </Field>
            </div>

            <details className="rounded-lg border border-line bg-panel2 p-3" open={upload.source_type === "custom" || upload.source_type === "unsw_nb15"}>
              <summary className="cursor-pointer text-xs font-semibold text-ink">Custom CSV options — column mapping &amp; label mapping (JSON)</summary>
              <div className="mt-3 grid gap-3 lg:grid-cols-2">
                <Field
                  label="Column mapping (optional)"
                  htmlFor="upload-column-mapping"
                  hint={
                    <>
                      Maps source columns to the 23-feature schema, e.g. <span className="mono">{'{"Destination Port": "dest_port"}'}</span>. Merge with auto-detection; unmapped features are left missing and imputed at training time.
                    </>
                  }
                >
                  <textarea
                    id="upload-column-mapping"
                    className="input min-h-[120px] font-mono text-[11px]"
                    value={upload.column_mapping}
                    onChange={(e) => setUpload({ ...upload, column_mapping: e.target.value })}
                    placeholder={EXAMPLE_MAPPING}
                    disabled={uploading}
                  />
                </Field>
                <Field
                  label="Label mapping (optional)"
                  htmlFor="upload-label-mapping"
                  hint={
                    <>
                      Maps raw label values to canonical classes, e.g. <span className="mono">{'{"DoS Hulk": "DoS", "DDoS": "DDoS", "BENIGN": "Benign"}'}</span>. Unmapped labels are kept as-is (unrecognised attack labels become attacks in binary evaluation).
                    </>
                  }
                >
                  <textarea
                    id="upload-label-mapping"
                    className="input min-h-[120px] font-mono text-[11px]"
                    value={upload.label_mapping}
                    onChange={(e) => setUpload({ ...upload, label_mapping: e.target.value })}
                    placeholder={'{\n  "DoS Hulk": "DoS",\n  "DoS GoldenEye": "DoS",\n  "DDoS": "DDoS",\n  "PortScan": "Port Scan",\n  "FTP-Patator": "Brute Force",\n  "SSH-Patator": "Brute Force",\n  "Bot": "Botnet",\n  "Web Attack – Brute Force": "Web Attack"\n}'}
                    disabled={uploading}
                  />
                </Field>
              </div>
              <p className="mt-2 text-[11px] leading-relaxed text-muted">
                Canonical schema targets: dest_port, protocol (IANA number), duration_ms, src_packets, dst_packets, src_bytes, dst_bytes, src_packet_len_max/min/mean, dst_packet_len_max/min/mean, bytes_per_second, packets_per_second, flow_iat_mean_ms, flow_iat_std_ms, flow_iat_max_ms, src_iat_mean_ms, dst_iat_mean_ms, syn_count, ack_count, init_window_bytes. CIC-IDS2017 column names are auto-mapped; verification results are shown on the dataset row after upload.
              </p>
            </details>

            {uploadError && <ErrorBox message={uploadError} />}
            <div className="flex flex-wrap items-center gap-2">
              <button type="button" className="btn btn-primary" onClick={uploadCsv} disabled={uploading || !file}>
                {uploading ? <Loader2 size={15} className="animate-spin" /> : <Upload size={15} />}
                {uploading ? "Uploading & validating…" : "Upload & validate CSV"}
              </button>
              <span className="text-[11px] text-muted">The file is parsed locally; nothing is sent to any external service. Only recognised flow features are persisted.</span>
            </div>
          </div>
        )}
      </Panel>

      {/* Analysis result */}
      {analysisError && <ErrorBox message={analysisError} />}
      {a && (
        <Panel
          title={
            <span className="flex flex-wrap items-center gap-2">
              <BarChart3 size={16} className="text-accent" /> Dataset analysis result
              <span className="text-muted">· {a.dataset_name}</span>
              {a.is_synthetic && <Chip tone="border-violet-500/40 bg-violet-500/10 text-violet-700 dark:text-violet-300">Synthetic dataset</Chip>}
            </span>
          }
          subtitle={`Analysis ${a.analysis_id} · ${fmtNum(a.rows_analyzed)} of ${fmtNum(a.truncated ? a.row_cap : a.rows_analyzed)} row cap${a.truncated ? " (truncated at server row cap)" : ""} · finished ${fmtDateTime(a.created_at)} by ${a.created_by || "—"}`}
          actions={
            <button type="button" className="btn btn-ghost btn-sm" onClick={() => setAnalysis(null)}>
              Dismiss
            </button>
          }
        >
          <div className="space-y-3">
            {a.disclaimer && <InfoNote tone="warn">{String(a.disclaimer)}</InfoNote>}
            <div className="grid grid-cols-2 gap-2 sm:grid-cols-4 lg:grid-cols-8">
              <MetricTile label="Rows analyzed" value={fmtNum(a.rows_analyzed)} />
              <MetricTile label="Benign flows" value={fmtNum(aVerdicts.benign)} tone="#34d399" />
              <MetricTile label="Suspicious flows" value={fmtNum(aVerdicts.suspicious)} tone="#fbbf24" />
              <MetricTile label="Malicious flows" value={fmtNum(aVerdicts.malicious)} tone="#fb7185" />
              <MetricTile label="Alerts created" value={fmtNum(a.alerts_created)} tone="#38bdf8" />
              <MetricTile label="Alerts updated" value={fmtNum(a.alerts_updated)} />
              <MetricTile label="Total time" value={`${Number(aTiming.total_seconds ?? 0).toFixed(1)} s`} />
              <MetricTile label="Avg per row" value={`${Number(aTiming.avg_ms_per_row ?? 0).toFixed(2)} ms`} />
            </div>

            <div className="flex flex-wrap items-center gap-2 text-xs">
              <Chip>
                Model: {aModel ? `${aModel.algorithm}${aModel.is_synthetic ? " (synthetic-trained)" : ""} · ${aModel.id}` : "none active — rules/anomaly only"}
              </Chip>
              <Chip>Window context: {a.window_context ? "available (windowed rules & repetition active)" : "unavailable (windowed rules & repetition skipped)"}</Chip>
              <Link to="/traffic?source=dataset_analysis" className="link">
                View persisted dataset flows
              </Link>
              <Link to="/alerts" className="link">
                View alerts
              </Link>
            </div>

            <Tabs value={analysisTab} onChange={setAnalysisTab} tabs={ANALYSIS_TABS.map((t) => ({ key: t.key, label: t.label }))} />

            {analysisTab === "verdict" && (
              <div className="rounded-lg border border-line bg-panel2 p-3">
                <SectionLabel>Hybrid verdict (benign vs suspicious/malicious) against dataset labels</SectionLabel>
                <EvalTable m={asRecord(a.verdict_metrics_vs_dataset_labels)} />
              </div>
            )}
            {analysisTab === "supervised" && (
              <div className="rounded-lg border border-line bg-panel2 p-3">
                <SectionLabel>Raw supervised prediction (Benign vs any attack class) against dataset labels</SectionLabel>
                {aModel ? (
                  <EvalTable m={asRecord(a.supervised_prediction_metrics_vs_dataset_labels)} />
                ) : (
                  <p className="text-xs text-muted">No active supervised model was available for this analysis. Train and activate a model, then re-run the analysis to compare raw model predictions with dataset labels.</p>
                )}
              </div>
            )}
            {analysisTab === "labels" && (
              <div className="space-y-3">
                {a.exact_label_matches && Object.keys(asRecord(a.exact_label_matches)).length > 0 && (
                  <div className="flex flex-wrap gap-2">
                    {Object.entries(asRecord(a.exact_label_matches)).map(([k, v]) => (
                      <Chip key={k}>
                        {titleCase(k)}: <strong className="text-ink">{typeof v === "number" ? fmtRatio(v) : String(v)}</strong>
                      </Chip>
                    ))}
                  </div>
                )}
                <div className="table-wrap rounded-lg border border-line">
                  <table className="tbl tbl-compact">
                    <thead>
                      <tr>
                        <th>Dataset label</th>
                        <th className="text-right">Rows</th>
                        <th className="text-right">Benign verdict</th>
                        <th className="text-right">Suspicious</th>
                        <th className="text-right">Malicious</th>
                        <th className="text-right">Flagged</th>
                        <th className="text-right">Flag rate</th>
                      </tr>
                    </thead>
                    <tbody>
                      {asArray(a.label_breakdown).map((row: any) => (
                        <tr key={String(row.label)}>
                          <td className="text-xs font-medium text-ink">{row.label}</td>
                          <td className="text-right text-xs tabular-nums">{fmtNum(row.rows)}</td>
                          <td className="text-right text-xs tabular-nums text-emerald-600 dark:text-emerald-300">{fmtNum(row.benign)}</td>
                          <td className="text-right text-xs tabular-nums text-amber-600 dark:text-amber-300">{fmtNum(row.suspicious)}</td>
                          <td className="text-right text-xs tabular-nums text-rose-600 dark:text-rose-300">{fmtNum(row.malicious)}</td>
                          <td className="text-right text-xs tabular-nums">{fmtNum(row.flagged)}</td>
                          <td className="text-right text-xs tabular-nums">{fmtRatio(Number(row.rows) > 0 ? Number(row.flagged) / Number(row.rows) : 0)}</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              </div>
            )}
          </div>
        </Panel>
      )}

      {/* Dataset list */}
      <Panel
        title={
          <span className="flex flex-wrap items-center gap-2">
            Stored datasets <Chip>{fmtNum(total)} total</Chip>
          </span>
        }
        subtitle="Analyze runs the hybrid detection engine over the dataset rows and creates real alerts. Uploading and analyzing is available to analysts; generation, upload and analysis are rate-limited by the backend."
        bodyClassName="p-0"
      >
        {listApi.error && !listApi.data && (
          <div className="p-4">
            <ErrorBox message={listApi.error} onRetry={listApi.reload} />
          </div>
        )}
        {listApi.loading && !listApi.data && <Loading label="Loading datasets…" />}
        {listApi.data && items.length === 0 && (
          <EmptyState icon={Database} title="No datasets stored yet">
            Generate a synthetic dataset above to train your first model, or upload an approved labelled CSV such as CIC-IDS2017. Training and dataset analysis both require a dataset.
          </EmptyState>
        )}
        {items.length > 0 && (
          <>
            <div className="table-wrap">
              <table className="tbl">
                <thead>
                  <tr>
                    <th>Dataset</th>
                    <th>Source</th>
                    <th className="text-right">Rows</th>
                    <th className="text-right">Benign / Attack</th>
                    <th className="text-right">Features</th>
                    <th className="text-right">Models trained</th>
                    <th>Status</th>
                    <th>Created</th>
                    <th className="text-right">Actions</th>
                  </tr>
                </thead>
                <tbody>
                  {items.map((d) => (
                    <tr key={d.id}>
                      <td className="max-w-[300px]">
                        <div className="truncate font-medium text-ink" title={d.name}>{d.name}</div>
                        <div className="mono text-muted">{d.id} · {fmtBytes(d.file_size_bytes)}</div>
                        {d.description && <div className="mt-0.5 truncate text-[11px] text-muted" title={d.description}>{d.description}</div>}
                      </td>
                      <td>
                        <div className="flex flex-wrap gap-1">
                          <Chip tone={d.is_synthetic ? "border-violet-500/40 bg-violet-500/10 text-violet-700 dark:text-violet-300" : "border-sky-500/40 bg-sky-500/10 text-sky-700 dark:text-sky-300"}>
                            {d.is_synthetic ? "Synthetic" : d.source_type}
                          </Chip>
                        </div>
                        {!d.is_synthetic && <div className="mt-1 text-[11px] text-muted">{d.feature_count} of 23 schema features</div>}
                      </td>
                      <td className="text-right text-sm font-semibold tabular-nums">{fmtNum(d.row_count)}</td>
                      <td className="text-right text-xs tabular-nums">
                        <span className="text-emerald-600 dark:text-emerald-300">{fmtNum(d.benign_count)}</span>
                        <span className="text-muted"> / </span>
                        <span className="text-rose-600 dark:text-rose-300">{fmtNum(d.attack_count)}</span>
                      </td>
                      <td className="text-right text-xs tabular-nums">{fmtNum(d.feature_count)}</td>
                      <td className="text-right text-xs tabular-nums">
                        {d.models_trained > 0 ? (
                          <Link to="/models" className="link">{fmtNum(d.models_trained)}</Link>
                        ) : (
                          fmtNum(0)
                        )}
                      </td>
                      <td>
                        <StatusBadge status={d.status === "ready" ? "resolved" : d.status === "failed" ? "false_positive" : d.status} />
                        {asArray<string>(d.validation_warnings).length > 0 && (
                          <div className="mt-0.5 text-[11px] text-amber-600 dark:text-amber-300" title={asArray<string>(d.validation_warnings).join("\n")}>
                            {asArray<string>(d.validation_warnings).length} warning(s)
                          </div>
                        )}
                      </td>
                      <td className="whitespace-nowrap text-xs text-muted" title={fmtDateTime(d.created_at)}>
                        {timeAgo(d.created_at)}
                        <div className="text-[10px]">{d.created_by || "—"}</div>
                      </td>
                      <td className="text-right">
                        <div className="flex flex-wrap justify-end gap-1.5">
                          <button type="button" className="btn btn-sm" onClick={() => setPreviewDs(d)} title="Preview the first rows of the stored CSV">
                            <Eye size={12} /> Preview
                          </button>
                          <button
                            type="button"
                            className="btn btn-primary btn-sm"
                            onClick={() => analyze(d)}
                            disabled={analyzingId !== null || d.status !== "ready"}
                            title={d.status !== "ready" ? "Dataset is not ready for analysis" : "Run the hybrid detection engine over this dataset's rows"}
                          >
                            {analyzingId === d.id ? <Loader2 size={12} className="animate-spin" /> : <Play size={12} />}
                            {analyzingId === d.id ? "Analyzing…" : "Analyze"}
                          </button>
                          {isAdmin && (
                            <button type="button" className="btn btn-danger btn-sm" onClick={() => setDeleteDs(d)} title="Delete dataset (administrator)">
                              <Trash2 size={12} />
                            </button>
                          )}
                        </div>
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
            <Pagination page={Number(listApi.data?.page ?? page)} pageSize={Number(listApi.data?.page_size ?? pageSize)} total={total} onPage={setPage} />
          </>
        )}
      </Panel>

      <InfoNote>
        Dataset analysis processes rows in file order with no wall-clock timestamps, so windowed rules and repetition scoring are skipped and this is stated in every analysis result. Rows labelled “unknown” are evaluated as attacks in binary metrics, so label mappings matter for external datasets. Deletion removes the stored CSV and unlinks (but keeps) models trained from it.
      </InfoNote>

      {/* Preview modal */}
      <Modal
        open={Boolean(previewDs)}
        onClose={() => setPreviewDs(null)}
        wide
        title={`Preview · ${previewDs?.name ?? ""}`}
        footer={
          <>
            <label className="mr-auto flex items-center gap-2 text-xs text-muted">
              Rows:
              <select className="input w-auto py-1" value={previewLimit} onChange={(e) => setPreviewLimit(Number(e.target.value))}>
                {[5, 15, 30, 50].map((n) => (
                  <option key={n} value={n}>{n}</option>
                ))}
              </select>
            </label>
            <button type="button" className="btn" onClick={() => setPreviewDs(null)}>
              Close
            </button>
          </>
        }
      >
        {previewApi.error && <ErrorBox message={previewApi.error} onRetry={previewApi.reload} />}
        {previewApi.loading && !previewApi.data && <Loading label="Loading preview…" />}
        {previewDs && (
          <div className="space-y-3">
            <div className="flex flex-wrap gap-2">
              <Chip>{previewDs.is_synthetic ? "Synthetic dataset" : previewDs.source_type}</Chip>
              <Chip>{fmtNum(previewApi.data?.preview_rows ?? 0)} of {fmtNum(previewApi.data?.total_rows ?? previewDs.row_count)} rows shown</Chip>
              <Chip>{fmtNum(previewColumns.length)} columns</Chip>
              <Chip>SHA-256 <span className="mono">{String(previewDs.checksum_sha256 ?? "").slice(0, 12)}…</span></Chip>
            </div>
            {previewDs.label_counts && Object.keys(asRecord(previewDs.label_counts)).length > 0 && (
              <div>
                <SectionLabel>Label counts</SectionLabel>
                <div className="flex flex-wrap gap-1.5">
                  {Object.entries(asRecord(previewDs.label_counts)).map(([label, count]) => (
                    <Chip key={label}>
                      {label}: <strong className="text-ink">{fmtNum(Number(count))}</strong>
                    </Chip>
                  ))}
                </div>
              </div>
            )}
            {asArray<string>(previewDs.validation_warnings).length > 0 && (
              <InfoNote tone="warn">
                <div className="font-semibold">Validation warnings</div>
                <ul className="mt-1 list-disc space-y-1 pl-4">
                  {asArray<string>(previewDs.validation_warnings).map((w, i) => (
                    <li key={i}>{w}</li>
                  ))}
                </ul>
              </InfoNote>
            )}
            {previewApi.data && previewColumns.length > 0 && (
              <div className="table-wrap max-h-[52vh] overflow-y-auto rounded-lg border border-line">
                <table className="tbl tbl-compact">
                  <thead className="sticky top-0">
                    <tr>
                      <th>#</th>
                      {previewColumns.map((c) => (
                        <th key={c} className="whitespace-nowrap">{c}</th>
                      ))}
                    </tr>
                  </thead>
                  <tbody>
                    {previewRows.map((row, i) => (
                      <tr key={i}>
                        <td className="text-xs text-muted">{i + 1}</td>
                        {previewColumns.map((c) => (
                          <td key={c} className="mono whitespace-nowrap text-[11px]">
                            {row[c] === null || row[c] === undefined ? <span className="text-muted">—</span> : String(row[c])}
                          </td>
                        ))}
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            )}
            {previewDs.column_mapping && Object.keys(asRecord(previewDs.column_mapping)).length > 0 && (
              <details className="rounded-lg border border-line bg-panel2 p-2.5 text-xs">
                <summary className="cursor-pointer font-semibold text-ink">Column mapping used</summary>
                <pre className="mono mt-2 overflow-x-auto whitespace-pre-wrap text-[11px] text-muted">{JSON.stringify(previewDs.column_mapping, null, 2)}</pre>
              </details>
            )}
            {previewDs.missing_values && Object.keys(asRecord(previewDs.missing_values)).length > 0 && (
              <details className="rounded-lg border border-line bg-panel2 p-2.5 text-xs">
                <summary className="cursor-pointer font-semibold text-ink">Missing values per column ({Object.keys(asRecord(previewDs.missing_values)).length})</summary>
                <pre className="mono mt-2 overflow-x-auto whitespace-pre-wrap text-[11px] text-muted">{JSON.stringify(previewDs.missing_values, null, 2)}</pre>
              </details>
            )}
          </div>
        )}
      </Modal>

      {/* Delete modal */}
      <Modal
        open={Boolean(deleteDs)}
        onClose={() => setDeleteDs(null)}
        title="Delete dataset?"
        footer={
          <>
            <button type="button" className="btn" onClick={() => setDeleteDs(null)} disabled={deleting}>
              Cancel
            </button>
            <button type="button" className="btn btn-danger" onClick={confirmDelete} disabled={deleting}>
              {deleting ? "Deleting…" : "Delete dataset"}
            </button>
          </>
        }
      >
        <div className="space-y-3 text-sm text-ink/85">
          <p>
            This permanently deletes dataset <strong>{deleteDs?.name}</strong> (<span className="mono">{deleteDs?.id}</span>) and its stored CSV file.
          </p>
          {Number(deleteDs?.models_trained ?? 0) > 0 ? (
            <InfoNote tone="warn">
              {fmtNum(deleteDs.models_trained)} model(s) were trained from this dataset. They are kept (and remain usable) but become unlinked from the deleted dataset. The active model is not affected.
            </InfoNote>
          ) : (
            <InfoNote>No models were trained from this dataset. Alerts and flows previously produced by analyzing it are kept.</InfoNote>
          )}
        </div>
      </Modal>

      {items.length === 0 && !listApi.loading && (
        <div className="grid gap-4 lg:grid-cols-3">
          <Panel title={<span className="flex items-center gap-2"><FileSpreadsheet size={15} className="text-accent" /> Supported CSV formats</span>}>
            <ul className="list-disc space-y-1.5 pl-4 text-xs leading-relaxed text-muted">
              <li><strong className="text-ink">CIC-IDS2017</strong> flow CSVs (CICFlowMeter columns) are auto-mapped, including <span className="mono">Label</span> (and <span className="mono">Destination Port</span> / <span className="mono">Protocol</span> handling).</li>
              <li><strong className="text-ink">UNSW-NB15</strong> flow CSVs are supported with partial feature coverage; unavailable schema features are median-imputed and listed on the trained model.</li>
              <li><strong className="text-ink">Custom CSV</strong>: provide a label column and a column mapping JSON for the best coverage.</li>
            </ul>
          </Panel>
          <Panel title={<span className="flex items-center gap-2"><ShieldAlert size={15} className="text-amber-500" /> Evaluation honesty</span>}>
            <p className="text-xs leading-relaxed text-muted">
              Uploaded datasets are evaluated with both the hybrid verdict (rules + anomaly + model) and the raw supervised prediction. Metrics describe only the rows in the file and the active model; dataset-only flows have placeholder IPs and do not appear in topology or top-source rankings.
            </p>
          </Panel>
          <Panel title={<span className="flex items-center gap-2"><Info size={15} className="text-violet-500" /> Next steps</span>}>
            <ol className="list-decimal space-y-1.5 pl-4 text-xs leading-relaxed text-muted">
              <li>Create a synthetic dataset (6,000 rows is a good default) or upload a CSV.</li>
              <li>Preview and confirm label counts and warnings.</li>
              <li><Link to="/models" className="link">Train and activate a model</Link> in Model Intelligence.</li>
              <li>Click <strong className="text-ink">Analyze</strong> on a dataset to evaluate the full detector and create alerts.</li>
            </ol>
          </Panel>
        </div>
      )}
    </div>
  );
}
