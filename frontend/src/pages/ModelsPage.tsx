import { useEffect, useRef, useState } from "react";
import { Link } from "react-router-dom";
import {
  Activity,
  AlertTriangle,
  BrainCircuit,
  CheckCircle2,
  Clock,
  Cpu,
  Database,
  FlaskConical,
  Gauge,
  Layers,
  Loader2,
  Play,
  RefreshCw,
  ShieldAlert,
  Trash2,
} from "lucide-react";
import { api, errorMessage } from "../lib/api";
import { useApi } from "../lib/hooks";
import {
  CHART_COLORS,
  asArray,
  asRecord,
  fmtDateTime,
  fmtNum,
  fmtRatio,
  timeAgo,
  titleCase,
} from "../lib/format";
import { useAuth } from "../context/AuthContext";
import { useEvents, usePollMs, useSseVersion, type StreamEvent } from "../context/EventsContext";
import { useToast } from "../context/ToastContext";
import { CurveChart, HistoryChart, RankBars } from "../components/charts";
import {
  BoolChip,
  Chip,
  EmptyState,
  ErrorBox,
  Field,
  InfoNote,
  KeyValue,
  Loading,
  MeterBar,
  Modal,
  Panel,
  SectionLabel,
  StatCard,
  StatusBadge,
  Tabs,
} from "../components/ui";

type DetailTab = "metrics" | "curves" | "explainability" | "card";

const HYPERPARAM_HINTS: Record<string, string> = {
  n_estimators: "Number of trees in the forest (10 – 400)",
  max_depth: "Maximum tree depth (2 – 64)",
  min_samples_leaf: "Minimum samples per leaf (1 – 50)",
  C: "Inverse regularisation strength (0.01 – 100). Smaller = stronger regularisation.",
  max_iter: "Maximum solver iterations (50 – 5000)",
};

function toNum(v: unknown, fallback = 0): number {
  const n = Number(v);
  return Number.isFinite(n) ? n : fallback;
}

function fmtDur(seconds: unknown): string {
  const s = Number(seconds);
  if (!Number.isFinite(s)) return "—";
  if (s < 60) return `${s.toFixed(1)} s`;
  return `${Math.floor(s / 60)}m ${Math.round(s % 60)}s`;
}

export function ModelsPage() {
  const toast = useToast();
  const { isAdmin } = useAuth();
  const sseVersion = useSseVersion(["models", "training"]);
  const pollMs = usePollMs(8000, 45000);
  const { subscribe } = useEvents();

  const [selectedId, setSelectedId] = useState<string | null>(null);
  const [detailTab, setDetailTab] = useState<DetailTab>("metrics");
  const [deleteOpen, setDeleteOpen] = useState(false);
  const [busyAction, setBusyAction] = useState<string | null>(null);
  const [actionError, setActionError] = useState<string | null>(null);

  const modelsApi = useApi((signal) => api("/models", { signal }), [sseVersion], { intervalMs: pollMs });
  const datasetsApi = useApi(
    (signal) => api("/datasets", { signal, params: { page: 1, page_size: 100 } }),
    [],
    { intervalMs: pollMs },
  );
  const stateApi = useApi((signal) => api("/training/state", { signal }), [sseVersion], { intervalMs: 6000 });
  const trainingRunning = Boolean(stateApi.data?.running);
  const reloadState = stateApi.reload;
  const reloadModels = modelsApi.reload;

  // Live training progress streamed over SSE while a run is active.
  const [liveProgress, setLiveProgress] = useState<{ progress: number; stage: string; status: string; logs: Array<{ ts?: string; message: string }>; error?: string | null } | null>(null);

  useEffect(() => {
    return subscribe(["training"], (event: StreamEvent) => {
      const d = asRecord(event.data);
      setLiveProgress((prev) => {
        const base = prev ?? { progress: 0, stage: "Queued", status: "running", logs: [] };
        const logs = d.message ? [...base.logs, { ts: event.ts, message: String(d.message) }].slice(-80) : base.logs;
        return {
          progress: d.progress !== undefined ? Number(d.progress) : base.progress,
          stage: typeof d.stage === "string" ? d.stage : base.stage,
          status: typeof d.status === "string" ? d.status : base.status,
          logs,
          error: d.error ? String(d.error) : d.status === "running" ? null : base.error,
        };
      });
      if (d.status === "completed" || d.status === "failed") {
        reloadState();
        reloadModels();
      }
    });
  }, [subscribe, reloadState, reloadModels]);

  // Poll the run record while training is active so logs/progress survive missed SSE events.
  const trainRunsApi = useApi(
    (signal) => api("/training", { signal, params: { limit: 10 } }),
    [sseVersion],
    { intervalMs: trainingRunning ? 2000 : 30000 },
  );
  const trainRuns: any[] = asArray(trainRunsApi.data?.items);
  const activeRun = trainRuns.find((r) => r.status === "running" || r.status === "queued") ?? trainRuns[0] ?? null;
  const isTraining = trainingRunning || activeRun?.status === "running" || activeRun?.status === "queued" || liveProgress?.status === "running";

  // A fresh run id means the stream buffer belongs to an older run: clear it.
  const lastRunIdRef = useRef<string | null>(null);
  const activeRunRef = useRef<any>(activeRun);
  activeRunRef.current = activeRun;
  useEffect(() => {
    const id: string | null = activeRunRef.current?.id ?? null;
    if (id && id !== lastRunIdRef.current) {
      lastRunIdRef.current = id;
      const run = activeRunRef.current;
      setLiveProgress({
        progress: toNum(run?.progress, 0),
        stage: String(run?.stage ?? "Queued"),
        status: String(run?.status ?? "queued"),
        logs: asArray(run?.logs).map((l: any) => ({ ts: l.ts, message: String(l.message ?? "") })),
        error: run?.error ?? null,
      });
    }
  }, [activeRun?.id]);

  const models: any[] = asArray(modelsApi.data?.items);
  const algorithms: any[] = asArray(modelsApi.data?.algorithms);
  const active = asRecord(modelsApi.data?.active);
  const datasets: any[] = asArray(datasetsApi.data?.items).filter((d) => d.status !== "failed");

  const selectedSummary = models.find((m) => m.id === selectedId) ?? models[0] ?? null;
  const effectiveId: string | null = selectedId ?? selectedSummary?.id ?? null;

  const detailApi = useApi(
    (signal) => api(`/models/${effectiveId}`, { signal }),
    [effectiveId, sseVersion],
    { enabled: Boolean(effectiveId), intervalMs: pollMs },
  );
  const model: any | null = detailApi.data?.model ?? null;
  const metrics = asRecord(model?.metrics);

  // Training form state
  const [datasetId, setDatasetId] = useState("");
  const [algorithm, setAlgorithm] = useState("random_forest");
  const [hyper, setHyper] = useState<Record<string, string>>({});
  const [formError, setFormError] = useState<string | null>(null);
  const [starting, setStarting] = useState(false);

  const selectedAlgorithm = algorithms.find((a) => a.key === algorithm);
  const defaults = asRecord(selectedAlgorithm?.hyperparameters);

  useEffect(() => {
    if (!datasetId && datasets.length > 0) {
      const preferred = datasets.find((d) => d.status === "ready") ?? datasets[0];
      setDatasetId(String(preferred.id));
    }
  }, [datasets, datasetId]);

  const defaultsRef = useRef<Record<string, any>>(defaults);
  defaultsRef.current = defaults;
  const defaultsKey = JSON.stringify(defaults);
  useEffect(() => {
    const next: Record<string, string> = {};
    Object.entries(defaultsRef.current).forEach(([k, v]) => {
      next[k] = String(v);
    });
    setHyper(next);
  }, [algorithm, defaultsKey]);

  async function startTraining() {
    setFormError(null);
    if (!datasetId) {
      setFormError("Select a dataset. Generate a synthetic dataset or upload a CSV in Dataset Manager first.");
      return;
    }
    const hp: Record<string, number> = {};
    for (const [k, raw] of Object.entries(hyper)) {
      const n = Number(raw);
      if (!Number.isFinite(n)) {
        setFormError(`Hyperparameter ${k} must be a number.`);
        return;
      }
      hp[k] = n;
    }
    setStarting(true);
    try {
      const resp = await api("/training", { method: "POST", body: { dataset_id: datasetId, algorithm, hyperparameters: hp } });
      toast.success(`Training queued (${resp.run?.id ?? "run"}). Progress updates stream live below.`);
      setLiveProgress({ progress: 0, stage: "Queued", status: "running", logs: [], error: null });
      modelsApi.reload();
      stateApi.reload();
      trainRunsApi.reload();
    } catch (err) {
      setFormError(errorMessage(err));
    } finally {
      setStarting(false);
    }
  }

  async function activateModel(m: any) {
    setBusyAction(m.id);
    setActionError(null);
    try {
      await api(`/models/${m.id}/activate`, { method: "POST" });
      toast.success(`${m.name} is now the active detection model.`);
      modelsApi.reload();
      stateApi.reload();
      detailApi.reload();
    } catch (err) {
      const msg = errorMessage(err);
      setActionError(msg);
      toast.error(msg);
    } finally {
      setBusyAction(null);
    }
  }

  async function deleteModel() {
    if (!model) return;
    setBusyAction(model.id);
    try {
      await api(`/models/${model.id}`, { method: "DELETE" });
      toast.success(`Model ${model.name} deleted.`);
      setDeleteOpen(false);
      if (effectiveId === model.id) setSelectedId(null);
      modelsApi.reload();
      stateApi.reload();
    } catch (err) {
      toast.error(errorMessage(err));
      setDeleteOpen(false);
    } finally {
      setBusyAction(null);
    }
  }

  const liveLogs = liveProgress?.logs ?? [];
  const showTrainingPanel = Boolean(isTraining || liveProgress);

  return (
    <div className="space-y-4">
      <div className="flex flex-wrap items-end justify-between gap-3">
        <div>
          <h1 className="text-xl font-semibold text-ink">Model Intelligence</h1>
          <p className="mt-1 max-w-4xl text-sm text-muted">
            Train, compare and activate supervised classifiers on network-flow features. Every score below is measured on a held-out test split and shown with its dataset context — synthetic-trained models are labelled as such and are not evidence of real-world performance.
          </p>
        </div>
        <button
          type="button"
          className="btn btn-sm"
          onClick={() => {
            modelsApi.reload();
            detailApi.reload();
            trainRunsApi.reload();
            stateApi.reload();
          }}
          disabled={modelsApi.loading}
        >
          <RefreshCw size={13} className={modelsApi.loading ? "animate-spin" : ""} /> Refresh
        </button>
      </div>

      {/* Active model banner */}
      {active.id ? (
        <InfoNote tone={active.available ? "info" : "warn"}>
          {active.available ? (
            <>
              <strong>Active model:</strong> {active.name} ({active.id}) · {active.algorithm_label} · trained {fmtDateTime(active.trained_at)} · feature schema {active.feature_schema}
              {active.is_synthetic ? " · trained on synthetic data" : ""}. It is used by the detection engine for every simulation, dataset, PCAP and live-capture batch.
            </>
          ) : (
            <>
              <strong>Active model cannot be loaded:</strong> {active.name} ({active.id}) is marked active but failed validation ({String(active.error ?? "unknown error")}). The engine falls back to rules and anomaly scoring only until a compatible model is activated.
            </>
          )}
        </InfoNote>
      ) : (
        <InfoNote tone="warn">
          <strong>No active model.</strong> The hybrid engine still runs rules and (where available) anomaly scoring, but supervised predictions are skipped and flows are marked “Unscored”. Train a model on a dataset below and activate it for full supervised detection.
        </InfoNote>
      )}

      {actionError && <ErrorBox message={actionError} />}

      {/* Training */}
      <Panel
        title={
          <span className="flex flex-wrap items-center gap-2">
            <BrainCircuit size={16} className="text-accent" /> Train a new model
          </span>
        }
        subtitle="A stratified 60% train / 20% validation / 20% test split. Reported metrics come from the held-out test split; the validation split is used for threshold sweeps and training history."
      >
        {!isAdmin && (
          <InfoNote tone="warn">
            You are signed in as an analyst. Starting a training job requires an administrator. You can still inspect models, metrics and charts.
          </InfoNote>
        )}
        <div className="mt-3 grid gap-3 lg:grid-cols-12">
          <Field label="Training dataset" htmlFor="train-dataset" className="lg:col-span-5" hint={datasets.length === 0 ? "No datasets yet — create one in Dataset Manager." : "Only ready datasets are listed. Row caps apply from server settings."}>
            <select id="train-dataset" className="input" value={datasetId} onChange={(e) => setDatasetId(e.target.value)} disabled={!isAdmin || isTraining}>
              {datasets.length === 0 && <option value="">No datasets available</option>}
              {datasets.map((d) => (
                <option key={d.id} value={d.id}>
                  {d.name} · {fmtNum(d.row_count)} rows · {d.is_synthetic ? "synthetic" : d.source_type}
                </option>
              ))}
            </select>
          </Field>
          <Field label="Algorithm" htmlFor="train-algorithm" className="lg:col-span-3" hint="Random Forest is the primary classifier; Logistic Regression is the linear baseline.">
            <select
              id="train-algorithm"
              className="input"
              value={algorithm}
              onChange={(e) => setAlgorithm(e.target.value)}
              disabled={!isAdmin || isTraining}
            >
              {algorithms.length === 0 ? (
                <>
                  <option value="random_forest">Random Forest</option>
                  <option value="logistic_regression">Logistic Regression</option>
                </>
              ) : (
                algorithms.map((a) => (
                  <option key={a.key} value={a.key}>
                    {a.label}
                  </option>
                ))
              )}
            </select>
          </Field>
          <div className="lg:col-span-4">
            <SectionLabel>Hyperparameters</SectionLabel>
            <div className="grid grid-cols-2 gap-2 sm:grid-cols-3 lg:grid-cols-2 xl:grid-cols-3">
              {Object.keys(defaults).length === 0 ? (
                <span className="text-xs text-muted">No configurable hyperparameters.</span>
              ) : (
                Object.keys(defaults).map((key) => (
                  <Field key={key} label={key} htmlFor={`hp-${key}`} hint={HYPERPARAM_HINTS[key]}>
                    <input
                      id={`hp-${key}`}
                      className="input"
                      type="number"
                      step="any"
                      value={hyper[key] ?? ""}
                      onChange={(e) => setHyper((h) => ({ ...h, [key]: e.target.value }))}
                      disabled={!isAdmin || isTraining}
                    />
                  </Field>
                ))
              )}
            </div>
          </div>
        </div>
        {formError && (
          <div className="mt-3">
            <ErrorBox message={formError} />
          </div>
        )}
        <div className="mt-3 flex flex-wrap items-center gap-2">
          <button type="button" className="btn btn-primary" onClick={startTraining} disabled={!isAdmin || isTraining || starting || !datasetId}>
            {starting || (isTraining && !activeRun?.id) ? <Loader2 size={15} className="animate-spin" /> : <Play size={15} />}
            {isTraining ? "Training in progress…" : starting ? "Queueing…" : "Start training"}
          </button>
          {datasets.length === 0 && (
            <Link to="/datasets" className="btn btn-sm">
              <Database size={13} /> Open Dataset Manager
            </Link>
          )}
          {!isAdmin && <span className="text-xs text-muted">Administrator role required.</span>}
          <span className="ml-auto text-[11px] text-muted">Model artifacts are checksum-verified before loading, and only models trained locally by this app are accepted. Model files cannot be uploaded.</span>
        </div>

        {showTrainingPanel && liveProgress && (
          <div className="mt-4 rounded-lg border border-line bg-panel2 p-3">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <div className="flex flex-wrap items-center gap-2 text-sm">
                {isTraining ? (
                  <Loader2 size={15} className="animate-spin text-accent" />
                ) : liveProgress.status === "completed" ? (
                  <CheckCircle2 size={15} className="text-emerald-500" />
                ) : (
                  <AlertTriangle size={15} className="text-rose-500" />
                )}
                <span className="font-semibold text-ink">
                  {isTraining ? "Training run active" : liveProgress.status === "completed" ? "Training completed" : liveProgress.status === "failed" ? "Training failed" : "Most recent training run"}
                </span>
                {activeRun?.id && <Chip><span className="mono">{activeRun.id}</span></Chip>}
                {activeRun?.algorithm_label && <Chip>{activeRun.algorithm_label}</Chip>}
                {activeRun?.dataset_id && <Chip>{activeRun.dataset_id}</Chip>}
              </div>
              <span className="text-xs text-muted">{liveProgress.stage}</span>
            </div>
            {isTraining && <div className="mt-2"><MeterBar value={liveProgress.progress} max={100} label="Training progress" color={CHART_COLORS.accent} /></div>}
            {liveProgress.error && (
              <div className="mt-2">
                <ErrorBox message={liveProgress.error} />
              </div>
            )}
            {liveLogs.length > 0 && (
              <div className="mt-2 max-h-44 overflow-y-auto rounded-md border border-line bg-app/70 p-2 font-mono text-[11px] leading-relaxed text-ink/85">
                {liveLogs.map((l, i) => (
                  <div key={i} className="flex gap-2">
                    <span className="shrink-0 text-muted">{l.ts ? fmtDateTime(l.ts) : ""}</span>
                    <span className="break-words">{l.message}</span>
                  </div>
                ))}
              </div>
            )}
            {!isTraining && liveProgress.status === "completed" && activeRun?.model_id && (
              <div className="mt-2 flex flex-wrap gap-2">
                <button
                  type="button"
                  className="btn btn-sm"
                  onClick={() => {
                    setSelectedId(activeRun.model_id);
                    setLiveProgress(null);
                  }}
                >
                  View trained model metrics
                </button>
              </div>
            )}
          </div>
        )}
      </Panel>

      {/* Models list */}
      <Panel
        title={
          <span className="flex flex-wrap items-center gap-2">
            Model registry <Chip>{fmtNum(models.length)} model{models.length === 1 ? "" : "s"}</Chip>
          </span>
        }
        subtitle="Select a model to inspect its full evaluation. Activation makes it the live detection model; only one model is active at a time."
        bodyClassName="p-0"
      >
        {modelsApi.error && !modelsApi.data && (
          <div className="p-4">
            <ErrorBox message={modelsApi.error} onRetry={modelsApi.reload} />
          </div>
        )}
        {modelsApi.loading && !modelsApi.data && <Loading label="Loading models…" />}
        {modelsApi.data && models.length === 0 && (
          <EmptyState icon={BrainCircuit} title="No trained models yet">
            Generate a synthetic dataset in <Link to="/datasets" className="link">Dataset Manager</Link>, then start a training run above. Training Random Forest on a 6,000-row synthetic dataset typically takes a few seconds.
          </EmptyState>
        )}
        {models.length > 0 && (
          <div className="table-wrap">
            <table className="tbl">
              <thead>
                <tr>
                  <th>Model</th>
                  <th>Algorithm</th>
                  <th>Training dataset</th>
                  <th className="text-right">Macro F1</th>
                  <th className="text-right">Accuracy</th>
                  <th className="text-right">Malicious recall</th>
                  <th className="text-right">FPR</th>
                  <th>Schema</th>
                  <th>Status</th>
                  <th className="text-right">Actions</th>
                </tr>
              </thead>
              <tbody>
                {models.map((m) => {
                  const mm = asRecord(m.metrics);
                  const isSel = effectiveId === m.id;
                  return (
                    <tr key={m.id} className={`cursor-pointer ${isSel ? "bg-accent/5" : ""}`} onClick={() => setSelectedId(m.id)}>
                      <td>
                        <div className="flex items-center gap-1.5 font-medium text-ink">
                          {m.is_active && <CheckCircle2 size={13} className="text-emerald-500" />}
                          {m.name}
                        </div>
                        <div className="mono text-muted">{m.id}</div>
                      </td>
                      <td className="whitespace-nowrap text-xs">{m.algorithm_label}</td>
                      <td className="max-w-[220px]">
                        <div className="truncate text-xs text-ink" title={m.dataset_name || "dataset removed"}>{m.dataset_name || "—"}</div>
                        <div className="mt-0.5 flex flex-wrap gap-1">
                          {m.is_synthetic && <Chip tone="border-violet-500/40 bg-violet-500/10 text-violet-700 dark:text-violet-300">Synthetic</Chip>}
                          {!m.is_synthetic && <Chip>Real / external</Chip>}
                        </div>
                      </td>
                      <td className="text-right text-xs font-semibold tabular-nums">{fmtRatio(mm.f1_macro)}</td>
                      <td className="text-right text-xs tabular-nums">{fmtRatio(mm.accuracy)}</td>
                      <td className="text-right text-xs tabular-nums">{fmtRatio(mm.recall_binary)}</td>
                      <td className="text-right text-xs tabular-nums">{fmtRatio(mm.false_positive_rate)}</td>
                      <td>
                        <BoolChip value={m.compatible} yes="Compatible" no="Incompatible" />
                      </td>
                      <td>
                        <div className="flex flex-wrap gap-1">
                          {m.is_active ? (
                            <Chip tone="border-emerald-500/40 bg-emerald-500/10 text-emerald-700 dark:text-emerald-300">Active</Chip>
                          ) : (
                            <StatusBadge status={m.status === "ready" ? "resolved" : m.status} />
                          )}
                        </div>
                      </td>
                      <td className="text-right">
                        <div className="flex justify-end gap-1.5" onClick={(e) => e.stopPropagation()}>
                          {isAdmin && !m.is_active && (
                            <button
                              type="button"
                              className="btn btn-sm"
                              disabled={busyAction !== null || isTraining || !m.compatible || m.status !== "ready"}
                              onClick={() => activateModel(m)}
                              title={!m.compatible ? "Incompatible feature schema" : m.status !== "ready" ? "Model artifact is not ready" : isTraining ? "Wait for training to finish" : "Activate this model"}
                            >
                              {busyAction === m.id ? <Loader2 size={12} className="animate-spin" /> : <CheckCircle2 size={12} />} Activate
                            </button>
                          )}
                          {isAdmin && !m.is_active && (
                            <button
                              type="button"
                              className="btn btn-danger btn-sm"
                              disabled={busyAction !== null || isTraining}
                              onClick={() => {
                                setSelectedId(m.id);
                                setDeleteOpen(true);
                              }}
                              title="Delete this model"
                            >
                              <Trash2 size={12} />
                            </button>
                          )}
                        </div>
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        )}
      </Panel>

      {/* Detail */}
      {effectiveId && (
        <Panel
          title={
            <span className="flex flex-wrap items-center gap-2">
              <Activity size={16} className="text-accent" /> Model evaluation
              {model && <span className="text-muted">· {model.name}</span>}
              {model?.is_active && <Chip tone="border-emerald-500/40 bg-emerald-500/10 text-emerald-700 dark:text-emerald-300">Active model</Chip>}
              {model?.is_synthetic && <Chip tone="border-violet-500/40 bg-violet-500/10 text-violet-700 dark:text-violet-300">Trained on synthetic data</Chip>}
            </span>
          }
          subtitle={model ? `Model ${model.id} · version ${model.version} · trained ${fmtDateTime(model.created_at)} by ${model.created_by || "—"}` : "Loading model…"}
        >
          {detailApi.error && !model && <ErrorBox message={detailApi.error} onRetry={detailApi.reload} />}
          {detailApi.loading && !model && <Loading label="Loading model evaluation…" />}
          {model && (
            <div className="space-y-4">
              {!model.compatible && (
                <InfoNote tone="warn">
                  This model was trained with feature schema <span className="mono">{String(model.feature_schema)}</span>, but the engine expects <span className="mono">1.0</span>. It cannot be activated and is not used for predictions.
                </InfoNote>
              )}
              {model.notes && (
                <InfoNote tone={model.is_synthetic ? "warn" : "info"}>
                  {String(model.notes)}
                </InfoNote>
              )}

              <div className="grid gap-3 sm:grid-cols-2 xl:grid-cols-4">
                <StatCard label="Macro F1 (test)" value={fmtRatio(metrics.f1_macro)} sub={`Accuracy ${fmtRatio(metrics.accuracy)} · balanced ${fmtRatio(metrics.balanced_accuracy)}`} icon={Gauge} iconClass="text-accent" />
                <StatCard label="Malicious recall (binary)" value={fmtRatio(metrics.recall_binary)} sub={`Precision ${fmtRatio(metrics.precision_binary)} · F1 ${fmtRatio(metrics.f1_binary)}`} icon={ShieldAlert} iconClass="text-rose-500" />
                <StatCard label="False positive rate" value={fmtRatio(metrics.false_positive_rate)} sub={`False negative rate ${fmtRatio(metrics.false_negative_rate)}`} icon={AlertTriangle} iconClass="text-amber-500" />
                <StatCard
                  label="Measured inference latency"
                  value={model.inference_latency_ms !== null && model.inference_latency_ms !== undefined ? `${Number(model.inference_latency_ms).toFixed(3)} ms` : "—"}
                  sub={`Per-row predict_proba on held-out test rows · training ${fmtDur(model.training_duration_seconds)}`}
                  icon={Cpu}
                  iconClass="text-violet-500"
                />
              </div>

              <Tabs
                value={detailTab}
                onChange={setDetailTab}
                tabs={[
                  { key: "metrics", label: "Test metrics & confusion" },
                  { key: "curves", label: "Curves & threshold sweep" },
                  { key: "explainability", label: "Important features & training history" },
                  { key: "card", label: "Model card & provenance" },
                ]}
              />

              {detailTab === "metrics" && (
                <div className="space-y-4">
                  <div className="grid gap-4 lg:grid-cols-2">
                    <div>
                      <SectionLabel>All test metrics</SectionLabel>
                      <div className="overflow-hidden rounded-lg border border-line">
                        <table className="tbl tbl-compact">
                          <tbody>
                            {[
                              ["Accuracy", metrics.accuracy],
                              ["Balanced accuracy", metrics.balanced_accuracy],
                              ["Macro precision", metrics.precision_macro],
                              ["Macro recall", metrics.recall_macro],
                              ["Macro F1", metrics.f1_macro],
                              ["Weighted F1", metrics.f1_weighted],
                              ["Binary precision (malicious)", metrics.precision_binary],
                              ["Binary recall (malicious)", metrics.recall_binary],
                              ["Binary F1 (malicious)", metrics.f1_binary],
                              ["False positive rate", metrics.false_positive_rate],
                              ["False negative rate", metrics.false_negative_rate],
                              ["ROC-AUC (binary)", metrics.roc_auc],
                              ["PR-AUC (binary)", metrics.pr_auc],
                              ["ROC-AUC OvR macro", metrics.roc_auc_ovr_macro],
                              ["Macro PR-AUC", metrics.macro_pr_auc],
                            ].map(([label, value]) => (
                              <tr key={String(label)}>
                                <td className="text-xs text-muted">{label}</td>
                                <td className="text-right text-xs font-semibold tabular-nums text-ink">
                                  {value === null || value === undefined ? "Unavailable" : typeof value === "number" ? fmtRatio(value) : String(value)}
                                </td>
                              </tr>
                            ))}
                          </tbody>
                        </table>
                      </div>
                      {metrics.binary_definition && <p className="mt-1.5 text-[11px] leading-relaxed text-muted">{String(metrics.binary_definition)}</p>}
                    </div>

                    <div className="space-y-4">
                      <div>
                        <SectionLabel>Per-class test performance</SectionLabel>
                        <div className="table-wrap rounded-lg border border-line">
                          <table className="tbl tbl-compact">
                            <thead>
                              <tr>
                                <th>Class</th>
                                <th className="text-right">Precision</th>
                                <th className="text-right">Recall</th>
                                <th className="text-right">F1</th>
                                <th className="text-right">Support</th>
                              </tr>
                            </thead>
                            <tbody>
                              {asArray(metrics.per_class).map((row: any) => (
                                <tr key={String(row.label)}>
                                  <td className="text-xs font-medium text-ink">{row.label}</td>
                                  <td className="text-right text-xs tabular-nums">{fmtRatio(row.precision)}</td>
                                  <td className="text-right text-xs tabular-nums">{fmtRatio(row.recall)}</td>
                                  <td className="text-right text-xs tabular-nums">{fmtRatio(row.f1)}</td>
                                  <td className="text-right text-xs tabular-nums">{fmtNum(row.support)}</td>
                                </tr>
                              ))}
                            </tbody>
                          </table>
                        </div>
                      </div>
                      <div className="grid grid-cols-2 gap-2 text-xs">
                        <div className="rounded-lg border border-line bg-panel2 px-3 py-2">
                          <SectionLabel>Split sizes</SectionLabel>
                          <div className="flex flex-wrap gap-x-3 gap-y-1 text-muted">
                            <span>Train <strong className="text-ink">{fmtNum(metrics.sizes?.train)}</strong></span>
                            <span>Validation <strong className="text-ink">{fmtNum(metrics.sizes?.validation)}</strong></span>
                            <span>Test <strong className="text-ink">{fmtNum(metrics.sizes?.test)}</strong></span>
                          </div>
                        </div>
                        <div className="rounded-lg border border-line bg-panel2 px-3 py-2">
                          <SectionLabel>Binary confusion (test)</SectionLabel>
                          <div className="flex flex-wrap gap-x-3 gap-y-1 text-muted">
                            <span>TP <strong className="text-ink">{fmtNum(metrics.binary_confusion?.tp)}</strong></span>
                            <span>FP <strong className="text-ink">{fmtNum(metrics.binary_confusion?.fp)}</strong></span>
                            <span>FN <strong className="text-ink">{fmtNum(metrics.binary_confusion?.fn)}</strong></span>
                            <span>TN <strong className="text-ink">{fmtNum(metrics.binary_confusion?.tn)}</strong></span>
                          </div>
                        </div>
                      </div>
                    </div>
                  </div>

                  <div>
                    <SectionLabel>Multiclass confusion matrix (held-out test split · rows = actual, columns = predicted)</SectionLabel>
                    {asArray(metrics.confusion_matrix?.labels).length === 0 ? (
                      <p className="text-xs text-muted">Confusion matrix not recorded for this model.</p>
                    ) : (
                      <div className="table-wrap rounded-lg border border-line">
                        <table className="tbl tbl-compact">
                          <thead>
                            <tr>
                              <th>Actual ↓ / Predicted →</th>
                              {asArray(metrics.confusion_matrix.labels).map((l: any) => (
                                <th key={String(l)} className="text-right">{l}</th>
                              ))}
                            </tr>
                          </thead>
                          <tbody>
                            {asArray(metrics.confusion_matrix.labels).map((rowLabel: any, i: number) => {
                              const row = asArray(metrics.confusion_matrix.matrix[i]);
                              return (
                                <tr key={String(rowLabel)}>
                                  <th className="text-left text-xs font-medium text-ink">{rowLabel}</th>
                                  {row.map((v: any, j: number) => {
                                    const correct = i === j;
                                    const val = Number(v) || 0;
                                    return (
                                      <td
                                        key={j}
                                        className="text-right text-xs tabular-nums"
                                        style={{
                                          backgroundColor: correct ? `rgba(52,211,153,${Math.min(0.4, 0.05 + (val > 0 ? 0.2 : 0))})` : val > 0 ? "rgba(251,113,133,0.14)" : undefined,
                                          color: !correct && val > 0 ? "#fb7185" : undefined,
                                          fontWeight: correct ? 600 : 400,
                                        }}
                                      >
                                        {fmtNum(val)}
                                      </td>
                                    );
                                  })}
                                </tr>
                              );
                            })}
                          </tbody>
                        </table>
                      </div>
                    )}
                  </div>
                </div>
              )}

              {detailTab === "curves" && (
                <div className="space-y-4">
                  <div className="grid gap-4 lg:grid-cols-2">
                    <div className="rounded-lg border border-line bg-panel2 p-3">
                      <SectionLabel>ROC curve — malicious vs benign (test)</SectionLabel>
                      {metrics.roc_curve && asArray(metrics.roc_curve.fpr).length > 0 ? (
                        <>
                          <CurveChart
                            series={[
                              {
                                name: `Model (AUC ${metrics.roc_auc !== null && metrics.roc_auc !== undefined ? Number(metrics.roc_auc).toFixed(3) : "—"})`,
                                color: CHART_COLORS.accent,
                                data: asArray<number>(metrics.roc_curve.fpr).map((x, i) => ({ x: Number(x), y: Number(asArray<number>(metrics.roc_curve.tpr)[i] ?? 0) })),
                              },
                              { name: "Chance", color: CHART_COLORS.muted, data: [{ x: 0, y: 0 }, { x: 1, y: 1 }] },
                            ]}
                            xLabel="False positive rate"
                            yLabel="True positive rate"
                            xDomain={[0, 1]}
                            yDomain={[0, 1]}
                          />
                          <p className="mt-1 text-[11px] leading-relaxed text-muted">{String(metrics.roc_auc_note ?? "")}</p>
                        </>
                      ) : (
                        <div className="flex h-48 items-center justify-center text-xs text-muted">{String(metrics.roc_auc_note ?? "ROC curve unavailable for this model.")}</div>
                      )}
                    </div>
                    <div className="rounded-lg border border-line bg-panel2 p-3">
                      <SectionLabel>Precision–recall curve — malicious vs benign (test)</SectionLabel>
                      {metrics.pr_curve && asArray(metrics.pr_curve.recall).length > 0 ? (
                        <>
                          <CurveChart
                            series={[
                              {
                                name: `Model (AUC ${metrics.pr_auc !== null && metrics.pr_auc !== undefined ? Number(metrics.pr_auc).toFixed(3) : "—"})`,
                                color: CHART_COLORS.accent2,
                                data: asArray<number>(metrics.pr_curve.recall).map((x, i) => ({ x: Number(x), y: Number(asArray<number>(metrics.pr_curve.precision)[i] ?? 0) })),
                              },
                            ]}
                            xLabel="Recall"
                            yLabel="Precision"
                            xDomain={[0, 1]}
                            yDomain={[0, 1]}
                          />
                          <p className="mt-1 text-[11px] leading-relaxed text-muted">PR curves are informative under class imbalance; the baseline equals the malicious prevalence in the test split.</p>
                        </>
                      ) : (
                        <div className="flex h-48 items-center justify-center text-xs text-muted">{String(metrics.roc_auc_note ?? "PR curve unavailable for this model.")}</div>
                      )}
                    </div>
                  </div>

                  <div className="rounded-lg border border-line bg-panel2 p-3">
                    <SectionLabel>Binary decision-threshold sweep (computed on the validation split)</SectionLabel>
                    {metrics.threshold_analysis && asArray(metrics.threshold_analysis.thresholds).length > 0 ? (
                      <>
                        <CurveChart
                          height={260}
                          series={[
                            { name: "Precision", color: CHART_COLORS.accent, data: asArray<number>(metrics.threshold_analysis.thresholds).map((t, i) => ({ x: Number(t), y: Number(asArray<number>(metrics.threshold_analysis.precision)[i] ?? 0) })) },
                            { name: "Recall", color: CHART_COLORS.benign, data: asArray<number>(metrics.threshold_analysis.thresholds).map((t, i) => ({ x: Number(t), y: Number(asArray<number>(metrics.threshold_analysis.recall)[i] ?? 0) })) },
                            { name: "F1", color: CHART_COLORS.accent2, data: asArray<number>(metrics.threshold_analysis.thresholds).map((t, i) => ({ x: Number(t), y: Number(asArray<number>(metrics.threshold_analysis.f1)[i] ?? 0) })) },
                            { name: "FPR", color: CHART_COLORS.malicious, data: asArray<number>(metrics.threshold_analysis.thresholds).map((t, i) => ({ x: Number(t), y: Number(asArray<number>(metrics.threshold_analysis.fpr)[i] ?? 0) })) },
                          ]}
                          xLabel="Decision threshold"
                          yLabel="Score"
                          xDomain={[0, 1]}
                          yDomain={[0, 1]}
                          refLine={{ x: 0.5 }}
                        />
                        <p className="mt-1 text-[11px] leading-relaxed text-muted">{String(metrics.threshold_analysis.description ?? "")}</p>
                      </>
                    ) : (
                      <p className="text-xs text-muted">Threshold analysis is not available for this model.</p>
                    )}
                  </div>
                </div>
              )}

              {detailTab === "explainability" && (
                <div className="space-y-4">
                  <div className="grid gap-4 lg:grid-cols-2">
                    <div className="rounded-lg border border-line bg-panel2 p-3">
                      <SectionLabel>
                        Global feature importance ({String(metrics.feature_importance_kind ?? "impurity-based")})
                      </SectionLabel>
                      {Object.keys(asRecord(metrics.feature_importance)).length === 0 ? (
                        <p className="text-xs text-muted">No feature importance recorded.</p>
                      ) : (
                        <>
                          <RankBars
                            data={Object.entries(asRecord(metrics.feature_importance))
                              .map(([name, value]) => ({ name, value: Number(value) || 0, color: CHART_COLORS.accent }))
                              .sort((a, b) => b.value - a.value)}
                            maxItems={12}
                            labelWidth={190}
                          />
                          <p className="mt-1 text-[11px] leading-relaxed text-muted">
                            {metrics.feature_importance_kind === "coefficient_magnitude"
                              ? "Logistic Regression: magnitude of standardised coefficients per feature. A large magnitude means the feature shifts the linear decision strongly."
                              : "Random Forest: mean decrease in impurity across trees. Importance is descriptive of this training dataset and can reflect synthetic generation artefacts."}
                          </p>
                        </>
                      )}
                    </div>
                    <div className="rounded-lg border border-line bg-panel2 p-3">
                      <SectionLabel>Training history (per boosting / fitting stage)</SectionLabel>
                      <HistoryChart history={asArray(metrics.training_history)} />
                      <p className="mt-1 text-[11px] leading-relaxed text-muted">Validation metrics recorded during training. Random Forest history is recorded per cumulative tree stage; Logistic Regression via its iterative solver where available.</p>
                    </div>
                  </div>
                  {metrics.anomaly_detector && (
                    <div className="rounded-lg border border-line bg-panel2 p-3">
                      <SectionLabel>Paired anomaly detector (Isolation Forest)</SectionLabel>
                      <KeyValue
                        columns={3}
                        items={Object.entries(asRecord(metrics.anomaly_detector)).map(([k, v]) => ({
                          label: titleCase(k),
                          value: typeof v === "object" && v !== null ? JSON.stringify(v) : String(v),
                        }))}
                      />
                      <p className="mt-2 text-[11px] leading-relaxed text-muted">The anomaly detector is bundled with the supervised model artifact and scores flows without using labels. Its threshold is derived from the benign reference distribution, so it may flag novel behaviour but cannot name an attack class.</p>
                    </div>
                  )}
                </div>
              )}

              {detailTab === "card" && (
                <div className="space-y-4">
                  <div>
                    <SectionLabel>Provenance & validity</SectionLabel>
                    <KeyValue
                      columns={3}
                      items={[
                        { label: "Model id", value: <span className="mono">{model.id}</span> },
                        { label: "Name", value: model.name },
                        { label: "Version", value: model.version },
                        { label: "Algorithm", value: model.algorithm_label },
                        { label: "Training dataset", value: model.dataset_id ? <Link to="/datasets" className="link">{model.dataset_name || model.dataset_id}</Link> : "Dataset removed (unlinked)" },
                        { label: "Dataset is synthetic", value: <BoolChip value={Boolean(model.is_synthetic)} yes="Synthetic" no="Real / external" /> },
                        { label: "Feature schema", value: <span className="mono">{String(model.feature_schema)}</span> },
                        { label: "Schema compatible", value: <BoolChip value={model.compatible} /> },
                        { label: "Status", value: <StatusBadge status={model.status === "ready" ? "resolved" : model.status} /> },
                        { label: "Classes", value: asArray<string>(model.labels).join(", ") || "—" },
                        { label: "Imputed features", value: asArray<string>(model.imputed_features).length ? asArray<string>(model.imputed_features).join(", ") : "None" },
                        { label: "Trained by / at", value: `${model.created_by || "—"} · ${fmtDateTime(model.created_at)} (${timeAgo(model.created_at)})` },
                      ]}
                    />
                  </div>
                  <div className="grid gap-4 lg:grid-cols-2">
                    <div>
                      <SectionLabel>Artifact integrity</SectionLabel>
                      <KeyValue
                        columns={1}
                        items={[
                          { label: "SHA-256 checksum", value: <span className="mono break-all text-xs">{model.checksum_sha256 || "—"}</span> },
                          { label: "Library versions at training", value: <span className="mono break-all text-xs">{JSON.stringify(model.library_versions ?? {})}</span> },
                          { label: "Training configuration", value: <span className="mono break-all text-xs">{JSON.stringify(model.training_config ?? {})}</span> },
                        ]}
                      />
                    </div>
                    <div>
                      <SectionLabel>Hyperparameters</SectionLabel>
                      <KeyValue
                        columns={2}
                        items={Object.entries(asRecord(model.hyperparameters)).map(([k, v]) => ({ label: k, value: String(v) }))}
                      />
                    </div>
                  </div>
                  <InfoNote>
                    Artifacts are stored locally under <span className="mono">models/</span> and loaded only after checksum and schema validation. The evaluation shown is measured on a held-out split of <strong>{model.dataset_name || "the training dataset"}</strong>
                    {model.is_synthetic ? " — synthetic traffic generated by this application, so scores describe separability of synthetic classes and must not be read as real-network accuracy." : "."}
                  </InfoNote>
                </div>
              )}

              {/* Actions */}
              <div className="flex flex-wrap items-center gap-2 border-t border-line pt-3">
                {isAdmin && !model.is_active && (
                  <button
                    type="button"
                    className="btn btn-primary btn-sm"
                    disabled={busyAction !== null || isTraining || !model.compatible || model.status !== "ready"}
                    onClick={() => activateModel(model)}
                  >
                    {busyAction === model.id ? <Loader2 size={13} className="animate-spin" /> : <CheckCircle2 size={13} />} Activate as detection model
                  </button>
                )}
                {model.is_active && (
                  <span className="inline-flex items-center gap-1.5 text-xs text-emerald-600 dark:text-emerald-300">
                    <CheckCircle2 size={14} /> This model is currently active in the hybrid detection engine.
                  </span>
                )}
                {isAdmin && !model.is_active && (
                  <button type="button" className="btn btn-danger btn-sm" onClick={() => setDeleteOpen(true)} disabled={busyAction !== null || isTraining}>
                    <Trash2 size={13} /> Delete model
                  </button>
                )}
                {!isAdmin && <span className="text-xs text-muted">Model activation and deletion require an administrator.</span>}
                <span className="ml-auto inline-flex items-center gap-1 text-[11px] text-muted">
                  <Clock size={12} /> Latency: {model.inference_latency_ms !== null && model.inference_latency_ms !== undefined ? `${Number(model.inference_latency_ms).toFixed(3)} ms/row` : "—"}
                </span>
              </div>
            </div>
          )}
        </Panel>
      )}

      {models.length === 0 && !effectiveId && (
        <div className="grid gap-4 lg:grid-cols-3">
          <Panel title={<span className="flex items-center gap-2"><Layers size={15} className="text-accent" /> Hybrid scoring</span>}>
            <p className="text-xs leading-relaxed text-muted">Risk combines supervised probability, anomaly score, defensive rules and repetition history. Signals that are unavailable are excluded and remaining weights renormalised.</p>
          </Panel>
          <Panel title={<span className="flex items-center gap-2"><FlaskConical size={15} className="text-violet-500" /> Synthetic vs real</span>}>
            <p className="text-xs leading-relaxed text-muted">Models trained on generated data are flagged “Synthetic” everywhere. Train on an approved CIC-IDS2017 / UNSW-NB15 / custom CSV for real-data evaluation.</p>
          </Panel>
          <Panel title={<span className="flex items-center gap-2"><ShieldAlert size={15} className="text-amber-500" /> Honest limits</span>}>
            <p className="text-xs leading-relaxed text-muted">Metrics describe the test split of the training dataset only. Distribution shift, novel attacks and feature drift can all degrade real deployment performance.</p>
          </Panel>
        </div>
      )}

      <Modal
        open={deleteOpen}
        onClose={() => setDeleteOpen(false)}
        title="Delete model?"
        footer={
          <>
            <button type="button" className="btn" onClick={() => setDeleteOpen(false)} disabled={busyAction !== null}>
              Cancel
            </button>
            <button type="button" className="btn btn-danger" onClick={deleteModel} disabled={busyAction !== null}>
              {busyAction ? "Deleting…" : "Delete model"}
            </button>
          </>
        }
      >
        <div className="space-y-3 text-sm text-ink/85">
          <p>
            This permanently deletes <strong>{model?.name}</strong> (<span className="mono">{model?.id}</span>) and its joblib artifact. Flows and alerts already scored by this model are kept, including their stored predictions.
          </p>
          <InfoNote>The active model cannot be deleted. Activate another model first.</InfoNote>
        </div>
      </Modal>
    </div>
  );
}
