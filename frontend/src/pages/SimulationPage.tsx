import { useEffect, useMemo, useRef, useState, type ChangeEvent } from "react";
import { Link, useSearchParams } from "react-router-dom";
import {
  Activity,
  ArrowRight,
  CheckCircle2,
  Clock,
  FileUp,
  FlaskConical,
  Gauge,
  Loader2,
  Play,
  Radio,
  RefreshCw,
  ShieldAlert,
  Square,
  Upload,
  Wifi,
  WifiOff,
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
  BoolChip,
  Chip,
  EmptyState,
  ErrorBox,
  Field,
  InfoNote,
  KeyValue,
  Loading,
  MeterBar,
  Panel,
  SectionLabel,
  StatusBadge,
  Tabs,
} from "../components/ui";

type TabKey = "synthetic" | "live" | "pcap";

const GROUP_LABELS: Record<string, string> = {
  normal: "Benign scenarios",
  malicious: "Malicious / suspicious scenarios",
  mixed: "Mixed and demo scenarios",
};

function num(v: string): number {
  const n = Number(v);
  return Number.isFinite(n) ? n : NaN;
}

export function SimulationPage() {
  const [searchParams, setSearchParams] = useSearchParams();
  const initialTab = (searchParams.get("tab") as TabKey) || "synthetic";
  const [tab, setTab] = useState<TabKey>(["synthetic", "live", "pcap"].includes(initialTab) ? initialTab : "synthetic");

  useEffect(() => {
    const wanted = searchParams.get("tab");
    if (wanted && ["synthetic", "live", "pcap"].includes(wanted) && wanted !== tab) {
      setTab(wanted as TabKey);
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [searchParams]);

  const changeTab = (next: TabKey) => {
    setTab(next);
    const sp = new URLSearchParams(searchParams);
    if (next === "synthetic") sp.delete("tab");
    else sp.set("tab", next);
    setSearchParams(sp, { replace: true });
  };

  return (
    <div className="space-y-4">
      <div>
        <h1 className="text-xl font-semibold text-ink">Simulation Lab</h1>
        <p className="mt-1 max-w-4xl text-sm text-muted">
          Exercise the full detection pipeline with synthetic traffic, run authorized passive live capture on this host, or analyze an offline PCAP file. Every flow is labelled with its real origin so synthetic results are never confused with real network data.
        </p>
      </div>

      <Tabs
        value={tab}
        onChange={changeTab}
        tabs={[
          { key: "synthetic", label: <span className="inline-flex items-center gap-1.5"><FlaskConical size={13} /> Synthetic traffic</span> },
          { key: "live", label: <span className="inline-flex items-center gap-1.5"><Radio size={13} /> Live capture (passive)</span> },
          { key: "pcap", label: <span className="inline-flex items-center gap-1.5"><FileUp size={13} /> PCAP analysis</span> },
        ]}
      />

      {tab === "synthetic" && <SyntheticTab />}
      {tab === "live" && <LiveCaptureTab />}
      {tab === "pcap" && <PcapTab />}
    </div>
  );
}

// ===========================================================================
// Synthetic traffic
// ===========================================================================
interface BoundedForm {
  scenario: string;
  records: string;
  duration_seconds: string;
  rate_per_second: string;
  seed: string;
  benign_ratio: string;
}

interface ContinuousForm {
  scenario: string;
  rate_per_second: string;
  duration_seconds: string;
  benign_ratio: string;
}

const FALLBACK_BOUNDED: BoundedForm = {
  scenario: "mixed",
  records: "600",
  duration_seconds: "120",
  rate_per_second: "5",
  seed: "42",
  benign_ratio: "0.6",
};
const FALLBACK_CONTINUOUS: ContinuousForm = { scenario: "mixed", rate_per_second: "3", duration_seconds: "0", benign_ratio: "0.6" };

function SyntheticTab() {
  const [searchParams] = useSearchParams();
  const toast = useToast();
  const scenarioParam = searchParams.get("scenario") || "";

  const sseVersion = useSseVersion(["simulation", "flows", "alerts"]);
  const pollMs = usePollMs(5000, 20000);
  const scenariosApi = useApi((signal) => api("/simulation/scenarios", { signal }), []);
  const stateApi = useApi((signal) => api("/simulation/state", { signal }), [sseVersion], {
    intervalMs: 6000,
  });
  const runsApi = useApi((signal) => api("/simulation/runs", { signal, params: { limit: 15 } }), [sseVersion], {
    intervalMs: 12000,
  });

  const active = Boolean(stateApi.data?.state?.active);
  const stateInterval = active ? 1200 : pollMs;
  // Re-arm the state poll quickly while a run is active.
  const liveState = useApi((signal) => api("/simulation/state", { signal }), [sseVersion], { intervalMs: stateInterval, enabled: active });
  const currentState = (liveState.data ?? stateApi.data)?.state ?? {};
  const activeRun = (liveState.data ?? stateApi.data)?.run ?? null;

  const scenarios: any[] = asArray(scenariosApi.data?.scenarios);
  const scenarioGroups = useMemo(() => {
    const groups: Record<string, any[]> = {};
    scenarios.forEach((s) => {
      const g = String(s.group || "other");
      (groups[g] ||= []).push(s);
    });
    return groups;
  }, [scenarios]);

  const [bounded, setBounded] = useState<BoundedForm>(FALLBACK_BOUNDED);
  const [continuous, setContinuous] = useState<ContinuousForm>(FALLBACK_CONTINUOUS);
  const defaultsApplied = useRef(false);
  useEffect(() => {
    if (defaultsApplied.current || !scenariosApi.data) return;
    defaultsApplied.current = true;
    const d = asRecord(scenariosApi.data.defaults);
    const m = asRecord(scenariosApi.data.monitoring_defaults);
    setBounded({
      scenario: scenarioParam || (typeof d.scenario === "string" ? d.scenario : FALLBACK_BOUNDED.scenario),
      records: String(d.records ?? FALLBACK_BOUNDED.records),
      duration_seconds: String(d.duration_seconds ?? FALLBACK_BOUNDED.duration_seconds),
      rate_per_second: String(d.rate_per_second ?? FALLBACK_BOUNDED.rate_per_second),
      seed: String(d.seed ?? FALLBACK_BOUNDED.seed),
      benign_ratio: String(d.benign_ratio ?? FALLBACK_BOUNDED.benign_ratio),
    });
    setContinuous({
      scenario: typeof m.scenario === "string" ? m.scenario : FALLBACK_CONTINUOUS.scenario,
      rate_per_second: String(m.rate_per_second ?? FALLBACK_CONTINUOUS.rate_per_second),
      duration_seconds: String(m.duration_seconds ?? FALLBACK_CONTINUOUS.duration_seconds),
      benign_ratio: String(m.benign_ratio ?? FALLBACK_CONTINUOUS.benign_ratio),
    });
  }, [scenariosApi.data, scenarioParam]);

  useEffect(() => {
    if (scenarioParam && scenarios.some((s) => s.key === scenarioParam)) {
      setBounded((b) => ({ ...b, scenario: scenarioParam }));
      setContinuous((c) => ({ ...c, scenario: scenarioParam === "guided_demo" ? "mixed" : scenarioParam }));
    }
  }, [scenarioParam, scenarios]);

  const [busy, setBusy] = useState<"bounded" | "continuous" | "stop" | null>(null);
  const [formError, setFormError] = useState<string | null>(null);
  const [selectedRunId, setSelectedRunId] = useState<string | null>(null);

  const runs: any[] = asArray(runsApi.data?.items);
  const selectedRun = runs.find((r) => r.id === selectedRunId) ?? runs[0] ?? null;

  const refreshAll = () => {
    stateApi.reload();
    liveState.reload();
    runsApi.reload();
  };

  const reloadScenarios = () => {
    scenariosApi.reload();
  };

  async function startBounded() {
    setFormError(null);
    const payload = {
      scenario: bounded.scenario,
      records: num(bounded.records),
      duration_seconds: num(bounded.duration_seconds),
      rate_per_second: num(bounded.rate_per_second),
      seed: num(bounded.seed),
      benign_ratio: num(bounded.benign_ratio),
    };
    if (Object.values(payload).some((v) => Number.isNaN(v))) {
      setFormError("All fields must be valid numbers.");
      return;
    }
    if (payload.records < 1 || payload.records > 5000) return setFormError("Records must be between 1 and 5,000.");
    if (payload.duration_seconds < 1 || payload.duration_seconds > 3600) return setFormError("Simulated duration must be between 1 and 3,600 seconds.");
    if (payload.rate_per_second < 0.1 || payload.rate_per_second > 200) return setFormError("Rate must be between 0.1 and 200 records/second.");
    if (payload.benign_ratio < 0.05 || payload.benign_ratio > 0.95) return setFormError("Benign ratio must be between 0.05 and 0.95.");
    setBusy("bounded");
    try {
      const resp = await api("/simulation/run", { method: "POST", body: payload });
      toast.success(`Simulation started: ${resp.run?.scenario_name ?? bounded.scenario} (${resp.run?.kind ?? "bounded"}).`);
      setSelectedRunId(resp.run?.id ?? null);
      refreshAll();
    } catch (err) {
      setFormError(errorMessage(err));
    } finally {
      setBusy(null);
    }
  }

  async function startContinuous() {
    setFormError(null);
    const payload = {
      scenario: continuous.scenario,
      rate_per_second: num(continuous.rate_per_second),
      duration_seconds: Math.trunc(num(continuous.duration_seconds)),
      benign_ratio: num(continuous.benign_ratio),
    };
    if (Object.values(payload).some((v) => Number.isNaN(v))) {
      setFormError("All fields must be valid numbers.");
      return;
    }
    if (payload.scenario === "guided_demo") return setFormError("Guided demo is bounded only. Choose another scenario for continuous monitoring.");
    if (payload.rate_per_second < 0.1 || payload.rate_per_second > 50) return setFormError("Rate must be between 0.1 and 50 records/second for continuous monitoring.");
    if (payload.duration_seconds < 0 || payload.duration_seconds > 86400) return setFormError("Duration must be 0 (until stopped) or up to 86,400 seconds.");
    if (payload.benign_ratio < 0.05 || payload.benign_ratio > 0.95) return setFormError("Benign ratio must be between 0.05 and 0.95.");
    setBusy("continuous");
    try {
      const resp = await api("/simulation/monitor/start", { method: "POST", body: payload });
      toast.success(`Continuous synthetic monitoring started (${resp.run?.scenario_name ?? continuous.scenario}).`);
      setSelectedRunId(resp.run?.id ?? null);
      refreshAll();
    } catch (err) {
      setFormError(errorMessage(err));
    } finally {
      setBusy(null);
    }
  }

  async function stopRun() {
    setBusy("stop");
    setFormError(null);
    try {
      await api("/simulation/stop", { method: "POST" });
      toast.info("Stop requested. The current run will finalize shortly.");
      refreshAll();
    } catch (err) {
      setFormError(errorMessage(err));
    } finally {
      setBusy(null);
    }
  }

  const stateActive = Boolean(currentState.active);
  const kind = String(currentState.kind ?? "");
  const progress = Number(currentState.progress ?? 0);

  return (
    <div className="space-y-4">
      <InfoNote tone="warn">
        {String(scenariosApi.data?.disclaimer ?? "Scenarios generate synthetic flow telemetry locally for demonstration and testing. No packets are sent on any network and no offensive tooling is used. Results against ground truth are synthetic-only and do not establish real-world performance.")}
      </InfoNote>

      {/* Active run status */}
      {(stateActive || activeRun) && (
        <Panel
          title={
            <span className="flex flex-wrap items-center gap-2">
              {stateActive ? <Loader2 size={15} className="animate-spin text-accent" /> : <CheckCircle2 size={15} className="text-emerald-500" />}
              {stateActive ? (kind === "continuous" ? "Continuous synthetic monitoring active" : "Bounded simulation running") : "Most recent simulation finished"}
              {activeRun?.status && <StatusBadge status={activeRun.status === "completed" ? "resolved" : activeRun.status === "running" ? "investigating" : activeRun.status} />}
            </span>
          }
          subtitle={stateActive ? String(currentState.stage ?? "Working…") : activeRun ? `${activeRun.scenario_name ?? activeRun.scenario} · ${activeRun.kind} · started ${fmtDateTime(activeRun.started_at)}` : undefined}
          actions={
            stateActive ? (
              <button type="button" className="btn btn-danger btn-sm" onClick={stopRun} disabled={busy !== null}>
                <Square size={13} /> {busy === "stop" ? "Stopping…" : kind === "continuous" ? "Stop monitoring" : "Stop simulation"}
              </button>
            ) : undefined
          }
        >
          <div className="space-y-3">
            {stateActive && kind === "bounded" ? (
              <>
                <MeterBar value={progress} max={100} color="#38bdf8" label="Simulation progress" />
                <div className="flex flex-wrap items-center justify-between gap-2 text-xs text-muted">
                  <span>
                    Scenario <strong className="text-ink">{String(currentState.scenario ?? activeRun?.scenario ?? "")}</strong> · run <span className="mono">{String(currentState.run_id ?? "")}</span>
                  </span>
                  <span className="font-semibold tabular-nums text-ink">{progress}%</span>
                </div>
              </>
            ) : stateActive ? (
              <div className="flex flex-wrap items-center gap-3 text-xs">
                <span className="inline-flex items-center gap-2 rounded-lg border border-violet-500/40 bg-violet-500/10 px-3 py-1.5 text-violet-700 dark:text-violet-200">
                  <span className="h-2 w-2 animate-pulseSoft rounded-full bg-violet-500" /> Generating synthetic flows until stopped or duration limit
                </span>
                <span className="text-muted">
                  Scenario <strong className="text-ink">{String(currentState.scenario ?? "")}</strong> · run <span className="mono">{String(currentState.run_id ?? "")}</span>
                </span>
              </div>
            ) : (
              <div className="flex flex-wrap items-center gap-3 text-xs text-muted">
                <span>
                  Run <span className="mono">{activeRun.id}</span> finished at {fmtDateTime(activeRun.completed_at)} · {fmtNum(activeRun.flows_processed)} flows · {fmtNum(activeRun.alerts_created)} alerts
                </span>
                <Link to={`/traffic?source=${activeRun.kind === "continuous" ? "synthetic_monitoring" : "synthetic_simulation"}`} className="link">
                  View flows
                </Link>
                <Link to="/alerts" className="link">
                  View alerts
                </Link>
              </div>
            )}
            {stateActive && activeRun && (
              <div className="grid grid-cols-2 gap-2 text-center sm:grid-cols-4 lg:grid-cols-7">
                {[
                  { label: "Flows processed", value: activeRun.flows_processed },
                  { label: "Benign", value: activeRun.benign_count, color: "#34d399" },
                  { label: "Suspicious", value: activeRun.suspicious_count, color: "#fbbf24" },
                  { label: "Malicious", value: activeRun.malicious_count, color: "#fb7185" },
                  { label: "Alerts", value: activeRun.alerts_created, color: "#38bdf8" },
                  { label: "Records generated", value: activeRun.records_generated },
                  { label: "Progress", value: kind === "continuous" ? "live" : `${progress}%` },
                ].map((s) => (
                  <div key={s.label} className="rounded-lg border border-line bg-panel2 px-2 py-1.5">
                    <div className="text-[10px] uppercase tracking-wide text-muted">{s.label}</div>
                    <div className="text-base font-semibold tabular-nums" style={{ color: s.color }}>
                      {typeof s.value === "number" ? fmtNum(s.value) : s.value}
                    </div>
                  </div>
                ))}
              </div>
            )}
          </div>
        </Panel>
      )}

      <div className="grid gap-4 xl:grid-cols-2">
        {/* Bounded simulation */}
        <Panel
          title="Bounded simulation run"
          subtitle="Generate a fixed number of synthetic flows, process them through the hybrid detector and measure verdicts against scenario ground truth."
          actions={
            <button type="button" className="btn btn-ghost btn-sm" onClick={reloadScenarios} title="Reload scenarios">
              <RefreshCw size={13} />
            </button>
          }
        >
          {scenariosApi.error && !scenariosApi.data ? (
            <ErrorBox message={scenariosApi.error} onRetry={scenariosApi.reload} />
          ) : scenariosApi.loading && !scenariosApi.data ? (
            <Loading label="Loading scenarios…" />
          ) : (
            <div className="space-y-3">
              <Field label="Scenario" htmlFor="bounded-scenario" hint={scenarios.find((s) => s.key === bounded.scenario)?.description}>
                <select id="bounded-scenario" className="input" value={bounded.scenario} onChange={(e) => setBounded({ ...bounded, scenario: e.target.value })}>
                  {Object.entries(scenarioGroups).map(([group, list]) => (
                    <optgroup key={group} label={GROUP_LABELS[group] ?? titleCase(group)}>
                      {list.map((s) => (
                        <option key={s.key} value={s.key}>
                          {s.name}
                        </option>
                      ))}
                    </optgroup>
                  ))}
                </select>
              </Field>
              <div className="grid gap-3 sm:grid-cols-2">
                <Field label="Records" htmlFor="bounded-records" hint="1 – 5,000 synthetic flows">
                  <input id="bounded-records" className="input" type="number" min={1} max={5000} step={1} value={bounded.records} onChange={(e) => setBounded({ ...bounded, records: e.target.value })} />
                </Field>
                <Field label="Simulated span (seconds)" htmlFor="bounded-duration" hint="Simulated flow timestamps span this window">
                  <input id="bounded-duration" className="input" type="number" min={1} max={3600} step={1} value={bounded.duration_seconds} onChange={(e) => setBounded({ ...bounded, duration_seconds: e.target.value })} />
                </Field>
                <Field label="Pacing rate (records/sec)" htmlFor="bounded-rate" hint="Wall-clock pacing; smaller runs finish quickly">
                  <input id="bounded-rate" className="input" type="number" min={0.1} max={200} step={0.1} value={bounded.rate_per_second} onChange={(e) => setBounded({ ...bounded, rate_per_second: e.target.value })} />
                </Field>
                <Field label="Random seed" htmlFor="bounded-seed" hint="Same seed + parameters = reproducible traffic">
                  <input id="bounded-seed" className="input" type="number" min={0} max={2147483647} step={1} value={bounded.seed} onChange={(e) => setBounded({ ...bounded, seed: e.target.value })} />
                </Field>
                <Field label="Benign ratio (mixed scenarios)" htmlFor="bounded-benign" hint="0.05 – 0.95. Ignored by single-class scenarios." className="sm:col-span-2">
                  <input id="bounded-benign" className="input" type="number" min={0.05} max={0.95} step={0.05} value={bounded.benign_ratio} onChange={(e) => setBounded({ ...bounded, benign_ratio: e.target.value })} />
                </Field>
              </div>
              <div className="flex flex-wrap items-center gap-2">
                <button type="button" className="btn btn-primary" onClick={startBounded} disabled={busy !== null || stateActive || !bounded.scenario}>
                  {busy === "bounded" ? <Loader2 size={15} className="animate-spin" /> : <Play size={15} />}
                  {busy === "bounded" ? "Starting…" : "Run bounded simulation"}
                </button>
                {stateActive && <span className="text-xs text-muted">A run is active. Stop it before starting another.</span>}
              </div>
              <p className="text-[11px] leading-relaxed text-muted">
                Synthetic runs persist flows with source <span className="mono">synthetic_simulation</span> and create real alerts through the same detection engine used for datasets and PCAPs. Ground truth is stored only in run metrics and on synthetic flows for evaluation.
              </p>
            </div>
          )}
        </Panel>

        {/* Continuous monitoring */}
        <Panel
          title="Continuous synthetic monitoring"
          subtitle="Generate synthetic flows paced in real time until you stop the run (or the optional duration limit is reached)."
        >
          <div className="space-y-3">
            <Field label="Scenario" htmlFor="continuous-scenario" hint="Guided demo is bounded-only. Mixed scenarios use the benign ratio below.">
              <select id="continuous-scenario" className="input" value={continuous.scenario} onChange={(e) => setContinuous({ ...continuous, scenario: e.target.value })}>
                {Object.entries(scenarioGroups).map(([group, list]) => {
                  const allowed = list.filter((s) => s.key !== "guided_demo");
                  if (allowed.length === 0) return null;
                  return (
                    <optgroup key={group} label={GROUP_LABELS[group] ?? titleCase(group)}>
                      {allowed.map((s) => (
                        <option key={s.key} value={s.key}>
                          {s.name}
                        </option>
                      ))}
                    </optgroup>
                  );
                })}
              </select>
            </Field>
            <div className="grid gap-3 sm:grid-cols-3">
              <Field label="Rate (flows/sec)" htmlFor="continuous-rate" hint="0.1 – 50">
                <input id="continuous-rate" className="input" type="number" min={0.1} max={50} step={0.1} value={continuous.rate_per_second} onChange={(e) => setContinuous({ ...continuous, rate_per_second: e.target.value })} />
              </Field>
              <Field label="Duration limit (s)" htmlFor="continuous-duration" hint="0 = until stopped">
                <input id="continuous-duration" className="input" type="number" min={0} max={86400} step={1} value={continuous.duration_seconds} onChange={(e) => setContinuous({ ...continuous, duration_seconds: e.target.value })} />
              </Field>
              <Field label="Benign ratio" htmlFor="continuous-benign" hint="0.05 – 0.95">
                <input id="continuous-benign" className="input" type="number" min={0.05} max={0.95} step={0.05} value={continuous.benign_ratio} onChange={(e) => setContinuous({ ...continuous, benign_ratio: e.target.value })} />
              </Field>
            </div>
            <div className="flex flex-wrap items-center gap-2">
              <button type="button" className="btn btn-primary" onClick={startContinuous} disabled={busy !== null || stateActive || !continuous.scenario}>
                {busy === "continuous" ? <Loader2 size={15} className="animate-spin" /> : <Radio size={15} />}
                {busy === "continuous" ? "Starting…" : "Start continuous monitoring"}
              </button>
              {stateActive && kind === "continuous" && (
                <button type="button" className="btn btn-danger" onClick={stopRun} disabled={busy !== null}>
                  <Square size={14} /> Stop monitoring
                </button>
              )}
            </div>
            {formError && <ErrorBox message={formError} />}
            <InfoNote>
              Continuous synthetic monitoring is still synthetic: every flow carries source <span className="mono">synthetic_monitoring</span> and <span className="mono">is_synthetic = true</span>. It lets you demo live-updating charts, SSE events and alert roll-ups without touching a real network.
            </InfoNote>
          </div>
        </Panel>
      </div>

      {formError && !scenariosApi.error && <ErrorBox message={formError} />}

      {/* Selected run detail */}
      <RunDetailPanel run={selectedRun} />

      {/* Run history */}
      <Panel
        title="Simulation run history"
        subtitle="Persisted run records. Select a row to inspect its results above."
        actions={
          <button type="button" className="btn btn-sm" onClick={() => runsApi.reload()} disabled={runsApi.loading}>
            <RefreshCw size={13} className={runsApi.loading ? "animate-spin" : ""} /> Refresh
          </button>
        }
        bodyClassName="p-0"
      >
        {runsApi.error && !runsApi.data && (
          <div className="p-4">
            <ErrorBox message={runsApi.error} onRetry={runsApi.reload} />
          </div>
        )}
        {runsApi.loading && !runsApi.data && <Loading label="Loading simulation runs…" />}
        {runsApi.data && runs.length === 0 && (
          <EmptyState icon={FlaskConical} title="No simulation runs yet">
            Run a bounded simulation or continuous monitoring above. The pipeline will persist flows, alerts and run metrics.
          </EmptyState>
        )}
        {runs.length > 0 && (
          <div className="table-wrap">
            <table className="tbl">
              <thead>
                <tr>
                  <th>Run / scenario</th>
                  <th>Type</th>
                  <th>Status</th>
                  <th className="text-right">Flows</th>
                  <th className="text-right">Benign</th>
                  <th className="text-right">Suspicious</th>
                  <th className="text-right">Malicious</th>
                  <th className="text-right">Alerts</th>
                  <th className="text-right">GT F1</th>
                  <th>Started</th>
                </tr>
              </thead>
              <tbody>
                {runs.map((r) => {
                  const gt = asRecord(asRecord(r.metrics).ground_truth);
                  const isSelected = selectedRun?.id === r.id;
                  return (
                    <tr key={r.id} className={`cursor-pointer ${isSelected ? "bg-accent/5" : ""}`} onClick={() => setSelectedRunId(r.id)}>
                      <td>
                        <div className="font-medium text-ink">{r.scenario_name || r.scenario}</div>
                        <div className="mono text-muted">
                          {r.id} · seeds/params in detail
                        </div>
                      </td>
                      <td>
                        <Chip tone={r.kind === "continuous" ? "border-violet-500/40 bg-violet-500/10 text-violet-700 dark:text-violet-300" : "border-sky-500/40 bg-sky-500/10 text-sky-700 dark:text-sky-300"}>{titleCase(r.kind)}</Chip>
                      </td>
                      <td>
                        <StatusBadge status={r.status === "completed" ? "resolved" : r.status === "running" ? "investigating" : r.status === "failed" ? "false_positive" : r.status === "stopped" ? "acknowledged" : r.status} />
                        {r.error && <div className="mt-0.5 max-w-[180px] truncate text-[11px] text-rose-600 dark:text-rose-300" title={r.error}>{r.error}</div>}
                      </td>
                      <td className="text-right text-xs tabular-nums">{fmtNum(r.flows_processed)}</td>
                      <td className="text-right text-xs tabular-nums text-emerald-600 dark:text-emerald-300">{fmtNum(r.benign_count)}</td>
                      <td className="text-right text-xs tabular-nums text-amber-600 dark:text-amber-300">{fmtNum(r.suspicious_count)}</td>
                      <td className="text-right text-xs tabular-nums text-rose-600 dark:text-rose-300">{fmtNum(r.malicious_count)}</td>
                      <td className="text-right text-xs tabular-nums">{fmtNum(r.alerts_created)}</td>
                      <td className="text-right text-xs tabular-nums">{gt.f1 !== undefined ? fmtRatio(Number(gt.f1)) : "—"}</td>
                      <td className="whitespace-nowrap text-xs text-muted" title={fmtDateTime(r.started_at)}>
                        {timeAgo(r.started_at)}
                        <div className="text-[10px]">{fmtDateTime(r.started_at)}</div>
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        )}
      </Panel>
    </div>
  );
}

function RunDetailPanel({ run }: { run: any | null }) {
  if (!run) return null;
  const metrics = asRecord(run.metrics);
  const gt = asRecord(metrics.ground_truth);
  const params = asRecord(run.params);
  const hasGt = Object.keys(gt).length > 0;
  const tp = Number(gt.true_positive ?? 0);
  const tn = Number(gt.true_negative ?? 0);
  const fp = Number(gt.false_positive ?? 0);
  const fn = Number(gt.false_negative ?? 0);
  const total = tp + tn + fp + fn;
  const maxCell = Math.max(1, tp, tn, fp, fn);
  const cellBg = (v: number, good: boolean) => ({
    backgroundColor: good ? `rgba(52, 211, 153, ${0.08 + (v / maxCell) * 0.22})` : `rgba(251, 113, 133, ${0.08 + (v / maxCell) * 0.25})`,
  });

  return (
    <Panel
      title={
        <span className="flex flex-wrap items-center gap-2">
          Run results · {run.scenario_name || run.scenario}
          <Chip>{titleCase(run.kind)}</Chip>
          <Chip>{run.status}</Chip>
          {run.is_synthetic && <Chip tone="border-violet-500/40 bg-violet-500/10 text-violet-700 dark:text-violet-300">Synthetic</Chip>}
        </span>
      }
      subtitle={`Run ${run.id} · ${fmtDateTime(run.started_at)} → ${run.completed_at ? fmtDateTime(run.completed_at) : "in progress"}`}
    >
      <div className="space-y-4">
        {run.error && <ErrorBox message={String(run.error)} />}
        <div className="grid grid-cols-2 gap-2 text-center sm:grid-cols-3 lg:grid-cols-6">
          {[
            { label: "Flows processed", value: fmtNum(run.flows_processed), color: undefined },
            { label: "Benign", value: fmtNum(run.benign_count), color: "#34d399" },
            { label: "Suspicious", value: fmtNum(run.suspicious_count), color: "#fbbf24" },
            { label: "Malicious", value: fmtNum(run.malicious_count), color: "#fb7185" },
            { label: "Alerts created", value: fmtNum(run.alerts_created), color: "#38bdf8" },
            { label: "Records generated", value: fmtNum(run.records_generated), color: undefined },
          ].map((s) => (
            <div key={s.label} className="rounded-lg border border-line bg-panel2 px-2 py-2">
              <div className="text-[10px] uppercase tracking-wide text-muted">{s.label}</div>
              <div className="text-lg font-semibold tabular-nums" style={{ color: s.color }}>
                {s.value}
              </div>
            </div>
          ))}
        </div>

        <div className="grid gap-4 lg:grid-cols-5">
          <div className="lg:col-span-3">
            <SectionLabel>Ground-truth evaluation (synthetic labels only)</SectionLabel>
            {hasGt ? (
              <>
                <div className="grid gap-3 sm:grid-cols-2">
                  <div className="overflow-hidden rounded-lg border border-line">
                    <table className="w-full text-center text-xs">
                      <thead>
                        <tr className="bg-panel2 text-[10px] uppercase tracking-wide text-muted">
                          <th className="px-2 py-1.5 text-left">Predicted ↓ / Actual →</th>
                          <th className="px-2 py-1.5">Non-benign</th>
                          <th className="px-2 py-1.5">Benign</th>
                        </tr>
                      </thead>
                      <tbody>
                        <tr>
                          <th className="bg-panel2 px-2 py-1.5 text-left font-medium text-ink">Flagged (suspicious/malicious)</th>
                          <td className="border-l border-t border-line px-2 py-2" style={cellBg(tp, true)}>
                            <div className="text-base font-semibold tabular-nums text-ink">{fmtNum(tp)}</div>
                            <div className="text-[10px] text-muted">True positive</div>
                          </td>
                          <td className="border-l border-t border-line px-2 py-2" style={cellBg(fp, false)}>
                            <div className="text-base font-semibold tabular-nums text-ink">{fmtNum(fp)}</div>
                            <div className="text-[10px] text-muted">False positive</div>
                          </td>
                        </tr>
                        <tr>
                          <th className="bg-panel2 px-2 py-1.5 text-left font-medium text-ink">Benign verdict</th>
                          <td className="border-l border-t border-line px-2 py-2" style={cellBg(fn, false)}>
                            <div className="text-base font-semibold tabular-nums text-ink">{fmtNum(fn)}</div>
                            <div className="text-[10px] text-muted">False negative</div>
                          </td>
                          <td className="border-l border-t border-line px-2 py-2" style={cellBg(tn, true)}>
                            <div className="text-base font-semibold tabular-nums text-ink">{fmtNum(tn)}</div>
                            <div className="text-[10px] text-muted">True negative</div>
                          </td>
                        </tr>
                      </tbody>
                    </table>
                  </div>
                  <div className="grid grid-cols-2 gap-2">
                    {[
                      { label: "Accuracy", value: gt.accuracy },
                      { label: "Precision", value: gt.precision },
                      { label: "Recall", value: gt.recall },
                      { label: "F1", value: gt.f1 },
                      { label: "False positive rate", value: gt.false_positive_rate },
                      { label: "Flows evaluated", value: total, raw: true },
                    ].map((m) => (
                      <div key={m.label} className="rounded-lg border border-line bg-panel2 px-2.5 py-1.5">
                        <div className="text-[10px] uppercase tracking-wide text-muted">{m.label}</div>
                        <div className="text-base font-semibold tabular-nums text-ink">{m.raw ? fmtNum(m.value) : fmtRatio(Number(m.value))}</div>
                      </div>
                    ))}
                  </div>
                </div>
                {gt.definition && <p className="mt-2 text-[11px] leading-relaxed text-muted">{String(gt.definition)}</p>}
              </>
            ) : (
              <div className="rounded-lg border border-dashed border-line bg-panel2 px-3 py-4 text-xs leading-relaxed text-muted">
                {run.status === "running" ? "Ground-truth metrics are computed when the run finalizes." : "No ground-truth metrics were recorded for this run."}
              </div>
            )}
          </div>

          <div className="lg:col-span-2">
            <SectionLabel>Run parameters & timing</SectionLabel>
            <KeyValue
              columns={2}
              items={[
                { label: "Kind", value: titleCase(run.kind) },
                { label: "Status", value: titleCase(run.status) },
                { label: "Records requested", value: params.records !== undefined ? fmtNum(Number(params.records)) : "continuous" },
                { label: "Rate (per sec)", value: params.rate_per_second !== undefined ? String(params.rate_per_second) : "—" },
                { label: "Simulated span", value: params.duration_seconds !== undefined ? `${params.duration_seconds}s` : "—" },
                { label: "Benign ratio", value: params.benign_ratio !== undefined ? String(params.benign_ratio) : "—" },
                { label: "Seed", value: params.seed !== undefined ? String(params.seed) : "—" },
                { label: "Real duration", value: metrics.real_duration_seconds !== undefined ? `${metrics.real_duration_seconds}s` : "—" },
                { label: "Created by", value: run.created_by || "—" },
                { label: "Stopped early / partial", value: metrics.stopped_early || metrics.partial || metrics.stopped_by_user ? "Yes" : "No" },
              ]}
            />
          </div>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          <Link to={`/traffic?source=${run.kind === "continuous" ? "synthetic_monitoring" : "synthetic_simulation"}`} className="btn btn-sm">
            <Activity size={13} /> View persisted flows <ArrowRight size={12} />
          </Link>
          <Link to="/alerts" className="btn btn-sm">
            <ShieldAlert size={13} /> View alerts
          </Link>
          <Link to={`/traffic?search=${encodeURIComponent(String(run.id))}`} className="btn btn-sm">
            Flows for this run
          </Link>
          <span className="ml-auto text-[11px] text-muted">Synthetic run results do not establish real-world detection performance.</span>
        </div>
      </div>
    </Panel>
  );
}

// ===========================================================================
// Live capture
// ===========================================================================
function LiveCaptureTab() {
  const toast = useToast();
  const { isAdmin } = useAuth();
  const sseVersion = useSseVersion(["capture", "flows", "alerts", "settings"]);
  const pollMs = usePollMs(5000, 30000);
  const [now, setNow] = useState(() => Date.now());
  const [form, setForm] = useState({ interface: "", duration_seconds: "60", max_packets: "20000", idle_timeout_seconds: "15", authorization_confirmed: false });
  const [prefsApplied, setPrefsApplied] = useState(false);
  const [busy, setBusy] = useState<"start" | "stop" | "preflight" | null>(null);
  const [formError, setFormError] = useState<string | null>(null);

  const statusApi = useApi((signal) => api("/capture/status", { signal }), [sseVersion], {
    intervalMs: pollMs,
  });
  const snapshot = asRecord(statusApi.data?.status);
  const running = ["starting", "running", "stopping"].includes(String(snapshot.status ?? ""));
  const live = useApi((signal) => api("/capture/status", { signal }), [sseVersion], {
    intervalMs: 1500,
    enabled: running,
  });
  const payload = live.data ?? statusApi.data;
  const status = asRecord(payload?.status);
  const preflight = asRecord(payload?.preflight);
  const prefs = asRecord(payload?.preferences);
  const serverLimits = asRecord(payload?.settings);
  const lastSummary = payload?.last_summary ? asRecord(payload.last_summary) : null;
  const isRunning = ["starting", "running", "stopping"].includes(String(status.status ?? ""));
  const interfaces: any[] = asArray(preflight.interfaces);
  const maxDuration = Number(serverLimits.max_capture_seconds ?? 300);
  const maxPacketsLimit = Number(serverLimits.max_packets_limit ?? 500000);
  const enabledInSettings = Boolean(preflight.enabled_in_settings);
  const available = Boolean(preflight.available);
  const canStart = available && enabledInSettings && !isRunning && form.interface !== "" && form.authorization_confirmed;

  useEffect(() => {
    if (!payload || prefsApplied) return;
    setPrefsApplied(true);
    setForm((f) => ({
      ...f,
      duration_seconds: String(Math.min(maxDuration, Number(prefs.default_duration_seconds ?? 60))),
      max_packets: String(Number(prefs.max_packets ?? 20000)),
      idle_timeout_seconds: String(Number(prefs.idle_timeout_seconds ?? 15)),
    }));
  }, [payload, prefsApplied, prefs.default_duration_seconds, prefs.idle_timeout_seconds, prefs.max_packets, maxDuration]);

  useEffect(() => {
    if (!isRunning) return;
    const id = window.setInterval(() => setNow(Date.now()), 1000);
    return () => window.clearInterval(id);
  }, [isRunning]);

  async function refreshPreflight() {
    setBusy("preflight");
    setFormError(null);
    try {
      await api("/capture/preflight", { method: "POST", params: { refresh: true } });
      statusApi.reload();
      live.reload();
      toast.info("Preflight refreshed. Npcap and interface checks were re-run.");
    } catch (err) {
      setFormError(errorMessage(err));
    } finally {
      setBusy(null);
    }
  }

  async function startCapture() {
    setFormError(null);
    if (!form.authorization_confirmed) {
      setFormError("You must confirm that you are authorized to capture traffic on the selected interface.");
      return;
    }
    if (!form.interface) {
      setFormError("Select a capture interface first.");
      return;
    }
    const duration = Math.trunc(num(form.duration_seconds));
    const maxPackets = Math.trunc(num(form.max_packets));
    const idle = Math.trunc(num(form.idle_timeout_seconds));
    if (!Number.isFinite(duration) || duration < 5) return setFormError("Duration must be a whole number of at least 5 seconds.");
    if (duration > maxDuration) return setFormError(`Duration cannot exceed ${maxDuration} seconds on this server.`);
    if (!Number.isFinite(maxPackets) || maxPackets < 10 || maxPackets > maxPacketsLimit) return setFormError(`Packet limit must be between 10 and ${maxPacketsLimit}.`);
    if (!Number.isFinite(idle) || idle < 2 || idle > 300) return setFormError("Idle timeout must be between 2 and 300 seconds.");
    setBusy("start");
    try {
      const resp = await api("/capture/start", {
        method: "POST",
        body: {
          interface: form.interface,
          duration_seconds: duration,
          max_packets: maxPackets,
          idle_timeout_seconds: idle,
          authorization_confirmed: true,
        },
      });
      toast.success(`Passive capture started on ${form.interface} (${resp.capture?.id ?? "capture"}).`);
      statusApi.reload();
      live.reload();
    } catch (err) {
      const msg = err instanceof ApiError ? err.message : errorMessage(err);
      setFormError(msg);
      statusApi.reload();
      live.reload();
    } finally {
      setBusy(null);
    }
  }

  async function stopCapture() {
    setBusy("stop");
    setFormError(null);
    try {
      await api("/capture/stop", { method: "POST" });
      toast.info("Stop requested. Finalizing captured flows…");
      statusApi.reload();
      live.reload();
    } catch (err) {
      setFormError(errorMessage(err));
    } finally {
      setBusy(null);
    }
  }

  if (statusApi.loading && !payload) return <Loading label="Checking capture capability on this machine…" />;
  if (statusApi.error && !payload) return <ErrorBox message={statusApi.error} onRetry={statusApi.reload} />;

  const elapsed = (() => {
    const started = Number(status.started_epoch ?? 0);
    const ended = Number(status.ended_epoch ?? 0);
    if (!started) return null;
    const end = isRunning ? now / 1000 : ended || now / 1000;
    return Math.max(0, end - started);
  })();
  const latency = asRecord(status.latency);
  const stopReason = status.stop_reason ? String(status.stop_reason) : null;
  const limitsHit: string[] = asArray<string>(status.limits_hit);

  return (
    <div className="space-y-4">
      <InfoNote tone="warn">
        <strong>Authorized, passive capture only.</strong> Live capture observes packets already arriving at a network interface on this host. It sends nothing, stores no payloads, and is disabled by default. Only capture traffic on networks and systems you own or have explicit written permission to monitor, and follow your organization's privacy and monitoring policies.
      </InfoNote>

      {/* Preflight */}
      <Panel
        title="Capture capability check (live environment probe)"
        subtitle={preflight.checked_at ? `Last checked ${fmtDateTime(preflight.checked_at)} · ${preflight.platform ?? ""} · Python ${preflight.python ?? ""}` : "Environment preflight"}
        actions={
          <button type="button" className="btn btn-sm" onClick={refreshPreflight} disabled={busy !== null || isRunning}>
            <RefreshCw size={13} className={busy === "preflight" ? "animate-spin" : ""} /> Refresh preflight
          </button>
        }
      >
        <div className="space-y-3">
          <div className="grid grid-cols-2 gap-2 sm:grid-cols-4 lg:grid-cols-8">
            {[
              { label: "Capture available", node: <BoolChip value={available} yes="Available" no="Unavailable" /> },
              { label: "Enabled in settings", node: <BoolChip value={enabledInSettings} yes="Enabled" no="Disabled" /> },
              { label: "Npcap installed", node: <BoolChip value={preflight.npcap_installed} /> },
              { label: "Administrator", node: <BoolChip value={preflight.is_admin} /> },
              { label: "Scapy available", node: <BoolChip value={preflight.scapy_available} /> },
              { label: "Scapy using Npcap", node: <BoolChip value={preflight.use_pcap} /> },
              { label: "Interfaces found", node: <Chip>{fmtNum(interfaces.length)}</Chip> },
              { label: "Capture state", node: <StatusBadge status={status.status === "running" ? "investigating" : status.status === "completed" ? "resolved" : status.status === "failed" ? "false_positive" : status.status === "stopped" ? "acknowledged" : status.status === "idle" ? "new" : status.status} /> },
            ].map((item) => (
              <div key={item.label} className="rounded-lg border border-line bg-panel2 px-2.5 py-2">
                <div className="mb-1 text-[10px] uppercase tracking-wide text-muted">{item.label}</div>
                {item.node}
              </div>
            ))}
          </div>

          {!available && (
            <InfoNote tone="warn">
              <div className="font-semibold">Live capture is not available on this host right now.</div>
              <div className="mt-1 whitespace-pre-wrap">{String(preflight.reason || "The preflight check did not report a reason.")}</div>
              <div className="mt-1.5">Other modes (synthetic simulation, dataset analysis, PCAP analysis) work without Npcap or administrator rights.</div>
            </InfoNote>
          )}
          {available && !enabledInSettings && (
            <InfoNote tone="warn">
              <strong>Live capture is disabled in Settings.</strong> The environment check says capture is possible (Npcap detected), but an administrator must enable it in <Link to="/settings?tab=capture" className="link font-medium">Settings → Live capture</Link> before it can be started. {!isAdmin && "You are signed in as an analyst, so an administrator needs to enable it."}
            </InfoNote>
          )}
          {preflight.guidance && (
            <details className="rounded-lg border border-line bg-panel2 px-3 py-2 text-xs text-muted" open={!available}>
              <summary className="cursor-pointer font-semibold text-ink">Npcap / Windows setup guidance</summary>
              <p className="mt-2 whitespace-pre-wrap leading-relaxed">{String(preflight.guidance)}</p>
            </details>
          )}
          <p className="text-[11px] leading-relaxed text-muted">
            Roles: signed in as <strong className="text-ink">{isAdmin ? "administrator" : "analyst"}</strong> — capture can be started by any signed-in user once an administrator has enabled it in Settings. Enabling capture is an administrative action, separate from starting a capture.
          </p>
        </div>
      </Panel>

      {formError && <ErrorBox message={formError} />}
      {status.error && (
        <ErrorBox message={`Capture status: ${status.error}`} />
      )}

      <div className="grid gap-4 xl:grid-cols-5">
        {/* Start form */}
        <Panel className="xl:col-span-2" title="Start passive capture" subtitle="Interface selection, limits and explicit authorization">
          <div className="space-y-3">
            {interfaces.length === 0 ? (
              <div className="rounded-lg border border-dashed border-line bg-panel2 px-3 py-4 text-xs leading-relaxed text-muted">
                No capture interfaces are currently listed. Install Npcap and refresh preflight; if Npcap is already installed, make sure the backend runs with sufficient privileges.
              </div>
            ) : (
              <>
                <Field label="Network interface" htmlFor="capture-interface" hint="Interfaces reported by the local capture backend (Npcap on Windows). Choose the adapter carrying the traffic you are authorized to monitor.">
                  <select id="capture-interface" className="input" value={form.interface} onChange={(e) => setForm({ ...form, interface: e.target.value })} disabled={isRunning}>
                    <option value="">Select an interface…</option>
                    {interfaces.map((i) => (
                      <option key={String(i.name)} value={String(i.name)}>
                        {String(i.description || i.name)}
                        {asArray<string>(i.ips).length ? ` — ${asArray<string>(i.ips).join(", ")}` : ""}
                        {i.loopback ? " (loopback)" : ""}
                      </option>
                    ))}
                  </select>
                </Field>
                <div className="grid gap-3 sm:grid-cols-3">
                  <Field label="Duration (seconds)" htmlFor="capture-duration" hint={`5 – ${maxDuration}s`}>
                    <input id="capture-duration" className="input" type="number" min={5} max={maxDuration} step={1} value={form.duration_seconds} onChange={(e) => setForm({ ...form, duration_seconds: e.target.value })} disabled={isRunning} />
                  </Field>
                  <Field label="Max packets" htmlFor="capture-max-packets" hint={`10 – ${maxPacketsLimit}`}>
                    <input id="capture-max-packets" className="input" type="number" min={10} max={maxPacketsLimit} step={10} value={form.max_packets} onChange={(e) => setForm({ ...form, max_packets: e.target.value })} disabled={isRunning} />
                  </Field>
                  <Field label="Idle timeout (s)" htmlFor="capture-idle" hint="2 – 300s">
                    <input id="capture-idle" className="input" type="number" min={2} max={300} step={1} value={form.idle_timeout_seconds} onChange={(e) => setForm({ ...form, idle_timeout_seconds: e.target.value })} disabled={isRunning} />
                  </Field>
                </div>
                <label className={`flex cursor-pointer items-start gap-2.5 rounded-lg border px-3 py-2.5 text-xs leading-relaxed transition-colors ${form.authorization_confirmed ? "border-emerald-500/50 bg-emerald-500/10" : "border-amber-500/40 bg-amber-500/5"}`}>
                  <input
                    type="checkbox"
                    className="mt-0.5 h-4 w-4 accent-emerald-500"
                    checked={form.authorization_confirmed}
                    onChange={(e) => setForm({ ...form, authorization_confirmed: e.target.checked })}
                    disabled={isRunning}
                  />
                  <span className="text-ink/90">
                    <strong>I confirm I am authorized</strong> to capture and analyze traffic on the selected interface, that this capture is passive and read-only, and that I will handle any observed data according to applicable policy and law.
                  </span>
                </label>
              </>
            )}

            {disabledReason(available, enabledInSettings, isRunning, form.interface, form.authorization_confirmed, isAdmin) && (
              <p className="text-[11px] leading-relaxed text-amber-700 dark:text-amber-300">{disabledReason(available, enabledInSettings, isRunning, form.interface, form.authorization_confirmed, isAdmin)}</p>
            )}

            <div className="flex flex-wrap gap-2">
              <button type="button" className="btn btn-primary" onClick={startCapture} disabled={!canStart || busy !== null}>
                {busy === "start" ? <Loader2 size={15} className="animate-spin" /> : <Radio size={15} />}
                {busy === "start" ? "Starting…" : "Start authorized capture"}
              </button>
              {isRunning && (
                <button type="button" className="btn btn-danger" onClick={stopCapture} disabled={busy !== null}>
                  <Square size={14} /> {busy === "stop" ? "Stopping…" : "Stop capture"}
                </button>
              )}
            </div>
            <p className="text-[11px] leading-relaxed text-muted">
              Capture stops automatically at the packet limit or duration limit, or when you stop it. Only flow features are stored — raw packet payloads are never persisted. Capture shares the detector with simulation and will not start while a simulation is running.
            </p>
            <Link to="/settings?tab=capture" className="link text-xs">
              Need capture enabled? Ask an administrator to use Settings → Live capture.
            </Link>
          </div>
        </Panel>

        {/* Live status */}
        <Panel className="xl:col-span-3" title="Capture status & streaming counters" subtitle={status.id ? `Capture ${status.id} · ${status.interface || "—"} · started ${fmtDateTime(status.started_at)}` : "No capture has been started in this session"}>
          {isRunning || String(status.status) !== "idle" ? (
            <div className="space-y-3">
              <div className="flex flex-wrap items-center gap-2">
                {isRunning ? (
                  <span className="inline-flex items-center gap-2 rounded-full border border-rose-500/40 bg-rose-500/10 px-3 py-1 text-xs font-semibold text-rose-700 dark:text-rose-200">
                    <span className="h-2 w-2 animate-pulseSoft rounded-full bg-rose-500" /> {String(status.status).toUpperCase()}
                  </span>
                ) : (
                  <Chip>{titleCase(String(status.status ?? "idle"))}</Chip>
                )}
                {elapsed !== null && (
                  <Chip>
                    <Clock size={11} /> {elapsed.toFixed(0)}s elapsed
                  </Chip>
                )}
                {stopReason && <Chip>Stop reason: {stopReason.replace(/_/g, " ")}</Chip>}
                {status.interface && <Chip>Interface: {String(status.interface)}</Chip>}
              </div>

              <div className="grid grid-cols-2 gap-2 sm:grid-cols-3 lg:grid-cols-4">
                {[
                  { label: "IP packets seen", value: status.packets_seen },
                  { label: "Non-IP ignored", value: status.packets_ignored },
                  { label: "Flows finalized", value: status.flows_finalized },
                  { label: "Flows processed", value: status.flows_processed },
                  { label: "Benign", value: status.benign, color: "#34d399" },
                  { label: "Suspicious", value: status.suspicious, color: "#fbbf24" },
                  { label: "Malicious", value: status.malicious, color: "#fb7185" },
                  { label: "New alerts", value: status.alerts_new, color: "#38bdf8" },
                ].map((s) => (
                  <div key={s.label} className="rounded-lg border border-line bg-panel2 px-3 py-2">
                    <div className="text-[10px] uppercase tracking-wide text-muted">{s.label}</div>
                    <div className="text-xl font-semibold tabular-nums" style={{ color: s.color }}>
                      {fmtNum(Number(s.value ?? 0))}
                    </div>
                  </div>
                ))}
              </div>

              {(asArray(limitsHit).length > 0 || status.truncated_flows) && (
                <InfoNote tone="warn">
                  {asArray(limitsHit).length > 0 && <>Limits hit: {asArray(limitsHit).join(", ")}. </>}
                  {status.truncated_flows ? "Some flows were still open at capture end and were flushed as truncated flows." : ""}
                </InfoNote>
              )}

              <div className="rounded-lg border border-line bg-panel2 p-3">
                <div className="mb-1.5 flex items-center gap-2 text-xs font-semibold text-ink">
                  <Gauge size={14} className="text-accent" /> Measured pipeline latency
                </div>
                {latency.decision_after_finalization !== undefined && latency.decision_after_finalization !== null ? (
                  <KeyValue
                    columns={2}
                    items={[
                      { label: "Decision after flow finalization (avg)", value: `${Number(latency.decision_after_finalization).toFixed(2)} ms` },
                      { label: "Inference batch time (last)", value: latency.inference_batch_ms !== undefined && latency.inference_batch_ms !== null ? `${Number(latency.inference_batch_ms).toFixed(2)} ms` : "—" },
                    ]}
                  />
                ) : (
                  <p className="text-xs text-muted">Latency measurements will appear after the first finalized flow is processed.</p>
                )}
                {latency.note && <p className="mt-1.5 text-[11px] leading-relaxed text-muted">{String(latency.note)}</p>}
              </div>

              {status.last_event_at && <p className="text-[11px] text-muted">Last pipeline event: {fmtDateTime(status.last_event_at)}</p>}
              {status.status === "starting" && <p className="text-xs text-muted">Opening the capture interface…</p>}
            </div>
          ) : (
            <EmptyState icon={available ? Radio : WifiOff} title="Capture is idle">
              {available
                ? "Select an interface, confirm authorization and start a capture to see streaming counters, verdicts and measured latency here."
                : "This machine cannot capture packets right now. See the capability check above for the exact blocker and setup guidance."}
            </EmptyState>
          )}
        </Panel>
      </div>

      {lastSummary && (
        <Panel title="Last persisted capture summary" subtitle={`Capture ${lastSummary.id ?? "—"} · saved by the backend so results survive restarts`}>
          <KeyValue
            columns={4}
            items={[
              { label: "Interface", value: String(lastSummary.interface ?? "—") },
              { label: "Started", value: fmtDateTime(lastSummary.started_at) },
              { label: "Stopped", value: fmtDateTime(lastSummary.stopped_at) },
              { label: "Stop reason", value: titleCase(String(lastSummary.stop_reason ?? "—")) },
              { label: "Packets seen / ignored", value: `${fmtNum(Number(lastSummary.packets_seen ?? 0))} / ${fmtNum(Number(lastSummary.packets_ignored ?? 0))}` },
              { label: "Flows processed", value: `${fmtNum(Number(lastSummary.flows_processed ?? 0))} (${fmtNum(Number(lastSummary.flows_finalized ?? 0))} finalized)` },
              { label: "Verdicts (B / S / M)", value: `${fmtNum(Number(lastSummary.benign ?? 0))} / ${fmtNum(Number(lastSummary.suspicious ?? 0))} / ${fmtNum(Number(lastSummary.malicious ?? 0))}` },
              { label: "Alerts new / updated", value: `${fmtNum(Number(lastSummary.alerts_new ?? 0))} / ${fmtNum(Number(lastSummary.alerts_updated ?? 0))}` },
              { label: "Limits hit", value: asArray(lastSummary.limits_hit).length ? asArray(lastSummary.limits_hit).join(", ") : "None" },
              { label: "Duration limit", value: `${fmtNum(Number(lastSummary.duration_seconds ?? 0))}s` },
              { label: "Packet limit", value: fmtNum(Number(lastSummary.max_packets ?? 0)) },
              { label: "Error", value: lastSummary.error ? String(lastSummary.error) : "None" },
            ]}
          />
          <div className="mt-3 flex flex-wrap gap-2">
            <Link to="/traffic?source=live_capture" className="btn btn-sm">
              <Activity size={13} /> View live-capture flows
            </Link>
            <Link to="/topology?source=live_capture" className="btn btn-sm">
              Live-capture topology
            </Link>
            <Link to="/alerts" className="btn btn-sm">
              Alerts
            </Link>
          </div>
        </Panel>
      )}
    </div>
  );
}

function disabledReason(available: boolean, enabled: boolean, running: boolean, iface: string, authorized: boolean, isAdmin: boolean): string | null {
  if (running) return "A capture is active. Stop it before starting another.";
  if (!available) return "Start is disabled because the environment preflight did not pass.";
  if (!enabled) return isAdmin ? "Start is disabled until an administrator enables live capture in Settings." : "Start is disabled until an administrator enables live capture in Settings. You are signed in as an analyst.";
  if (!iface) return "Select an interface to continue.";
  if (!authorized) return "Tick the authorization confirmation to enable the start button.";
  return null;
}

// ===========================================================================
// PCAP analysis
// ===========================================================================
function PcapTab() {
  const toast = useToast();
  const [file, setFile] = useState<File | null>(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [result, setResult] = useState<any | null>(null);
  const inputRef = useRef<HTMLInputElement | null>(null);

  const onFile = (e: ChangeEvent<HTMLInputElement>) => {
    setFile(e.target.files?.[0] ?? null);
    setError(null);
  };

  async function analyze() {
    if (!file) {
      setError("Choose a PCAP file first.");
      return;
    }
    setBusy(true);
    setError(null);
    setResult(null);
    try {
      const fd = new FormData();
      fd.append("file", file, file.name);
      const resp = await api("/pcap/analyze", { method: "POST", formData: fd });
      setResult(resp.analysis);
      toast.success(`PCAP analyzed: ${fmtNum(resp.analysis?.flows_extracted)} flows extracted from ${fmtNum(resp.analysis?.packets_read)} packets.`);
    } catch (err) {
      setError(err instanceof ApiError ? err.message : errorMessage(err));
    } finally {
      setBusy(false);
    }
  }

  const verdicts = asRecord(result?.verdicts);
  const timing = asRecord(result?.timing);
  const latency = asRecord(timing.latency);
  const warnings: string[] = asArray<string>(result?.warnings);

  return (
    <div className="grid gap-4 xl:grid-cols-5">
      <Panel className="xl:col-span-2" title="Analyze an offline PCAP" subtitle="Parse a capture file locally with Scapy, aggregate flows and run the same hybrid detector">
        <div className="space-y-3">
          <Field label="PCAP file" htmlFor="pcap-file" hint="Supported: .pcap, .pcapng, .cap. The file is parsed locally; only flow features are stored and raw payloads are never persisted.">
            <input id="pcap-file" ref={inputRef} type="file" accept=".pcap,.pcapng,.cap" className="input file:mr-3 file:rounded file:border-0 file:bg-raised file:px-2 file:py-0.5 file:text-xs file:text-ink" onChange={onFile} disabled={busy} />
          </Field>
          {file && (
            <div className="flex flex-wrap items-center gap-2 text-xs text-muted">
              <FileUp size={13} /> {file.name} · {fmtBytes(file.size)}
            </div>
          )}
          {error && <ErrorBox message={error} />}
          <div className="flex flex-wrap gap-2">
            <button type="button" className="btn btn-primary" onClick={analyze} disabled={busy || !file}>
              {busy ? <Loader2 size={15} className="animate-spin" /> : <Upload size={15} />}
              {busy ? "Parsing and detecting…" : "Upload & analyze PCAP"}
            </button>
            {(file || result) && (
              <button
                type="button"
                className="btn"
                disabled={busy}
                onClick={() => {
                  setFile(null);
                  setResult(null);
                  setError(null);
                  if (inputRef.current) inputRef.current.value = "";
                }}
              >
                Clear
              </button>
            )}
          </div>
          <InfoNote>
            PCAP analysis preserves timing context, so windowed detection rules and repetition scoring apply exactly as they do in synthetic monitoring. Flows are persisted with source <span className="mono">pcap_analysis</span> and appear in Traffic Monitor, Topology, Alerts and Dashboard.
          </InfoNote>
          <p className="text-[11px] leading-relaxed text-muted">
            Upload limits and packet/flow caps are configured on the backend (environment variables). Very large capture files are rejected or truncated with warnings rather than exhausting memory.
          </p>
        </div>
      </Panel>

      <Panel className="xl:col-span-3" title="PCAP analysis result" subtitle={result ? `${result.filename} · ${fmtDateTime(result.created_at)}` : "Upload a PCAP to see extracted flow counts, verdicts and timing"}>
        {!result ? (
          <EmptyState icon={FileUp} title="No PCAP analyzed in this session">
            Choose a capture file and click “Upload &amp; analyze PCAP”. Results are also persisted as flows and alerts that you can inspect in the Traffic Monitor.
          </EmptyState>
        ) : (
          <div className="space-y-4">
            <div className="grid grid-cols-2 gap-2 sm:grid-cols-3 lg:grid-cols-4">
              {[
                { label: "Packets read", value: result.packets_read },
                { label: "Non-IP ignored", value: result.packets_ignored_non_ip },
                { label: "Flows extracted", value: result.flows_extracted },
                { label: "Truncated packets", value: result.truncated_packets },
                { label: "Benign flows", value: verdicts.benign, color: "#34d399" },
                { label: "Suspicious flows", value: verdicts.suspicious, color: "#fbbf24" },
                { label: "Malicious flows", value: verdicts.malicious, color: "#fb7185" },
                { label: "Alerts new / updated", value: undefined, text: `${fmtNum(result.alerts_created)} / ${fmtNum(result.alerts_updated)}`, color: "#38bdf8" },
              ].map((s) => (
                <div key={s.label} className="rounded-lg border border-line bg-panel2 px-3 py-2">
                  <div className="text-[10px] uppercase tracking-wide text-muted">{s.label}</div>
                  <div className="text-xl font-semibold tabular-nums" style={{ color: s.color }}>
                    {s.text ?? fmtNum(Number(s.value ?? 0))}
                  </div>
                </div>
              ))}
            </div>

            {warnings.length > 0 && (
              <InfoNote tone="warn">
                <div className="font-semibold">Warnings ({warnings.length})</div>
                <ul className="mt-1 list-disc space-y-1 pl-4">
                  {warnings.map((w, i) => (
                    <li key={i}>{w}</li>
                  ))}
                </ul>
              </InfoNote>
            )}

            <KeyValue
              columns={3}
              items={[
                { label: "File size", value: fmtBytes(result.file_size_bytes) },
                { label: "Flows truncated at cap", value: fmtNum(result.truncated_flows) },
                { label: "Window context", value: result.window_context ? "Preserved (windowed rules active)" : "Not available" },
                { label: "Parse time", value: timing.parse_seconds !== undefined ? `${Number(timing.parse_seconds).toFixed(3)} s` : "—" },
                { label: "Total analysis time", value: timing.total_seconds !== undefined ? `${Number(timing.total_seconds).toFixed(3)} s` : "—" },
                { label: "Avg decision latency", value: latency.avg_ms_per_flow !== undefined ? `${Number(latency.avg_ms_per_flow).toFixed(3)} ms/flow` : "—" },
                { label: "Model used", value: result.model ? `${result.model.algorithm}${result.model.is_synthetic ? " (synthetic-trained)" : ""}` : "No active model — rules/anomaly only" },
                { label: "Raw payloads stored", value: result.raw_payloads_stored ? "Yes" : "No" },
                { label: "Analysis id", value: <span className="mono">{result.analysis_id}</span> },
              ]}
            />

            <div className="flex flex-wrap gap-2">
              <Link to="/traffic?source=pcap_analysis" className="btn btn-primary btn-sm">
                <Activity size={13} /> View PCAP flows <ArrowRight size={12} />
              </Link>
              <Link to="/alerts" className="btn btn-sm">
                <ShieldAlert size={13} /> View alerts
              </Link>
              <Link to="/topology?source=live_capture" className="btn btn-sm" title="PCAP flows use source pcap_analysis and are not included in topology (which covers simulation, synthetic monitoring and live capture).">
                <Wifi size={13} /> Topology note
              </Link>
            </div>
            <p className="text-[11px] leading-relaxed text-muted">
              PCAP-derived flows are stored with source <span className="mono">pcap_analysis</span>. They are included in Traffic Monitor, alerts and dashboard counts. Topology currently plots only synthetic simulation, synthetic monitoring and live-capture flows.
            </p>
          </div>
        )}
      </Panel>
    </div>
  );
}
