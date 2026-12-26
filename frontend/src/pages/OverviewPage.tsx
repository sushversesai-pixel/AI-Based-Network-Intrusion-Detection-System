import { useState } from "react";
import { Link } from "react-router-dom";
import {
  Activity,
  ArrowRight,
  BrainCircuit,
  Database,
  FileText,
  FlaskConical,
  FolderKanban,
  Network,
  Radio,
  ShieldAlert,
  ShieldCheck,
  Upload,
} from "lucide-react";
import { api } from "../lib/api";
import { useApi } from "../lib/hooks";
import {
  CHART_COLORS,
  asArray,
  asRecord,
  fmtDateTime,
  fmtNum,
  fmtRatio,
  fmtTime,
  riskColor,
  severityColor,
  sourceLabel,
  timeAgo,
} from "../lib/format";
import { usePollMs, useSseVersion } from "../context/EventsContext";
import { RankBars, VerdictDonut, VerdictTimeSeries, type TimePoint } from "../components/charts";
import { FlowDrawer } from "../components/FlowInspector";
import {
  Chip,
  EmptyState,
  ErrorBox,
  InfoNote,
  Loading,
  Panel,
  SectionLabel,
  SeverityBadge,
  StatCard,
  StatusBadge,
  Tabs,
  VerdictBadge,
} from "../components/ui";

const RANGES = [
  { key: "6", label: "6h" },
  { key: "24", label: "24h" },
  { key: "168", label: "7d" },
] as const;

export function OverviewPage() {
  const sseVersion = useSseVersion(["flows", "alerts", "incidents", "simulation", "capture", "models", "training", "analysis"]);
  const pollMs = usePollMs(6000, 30000);
  const [hours, setHours] = useState<"6" | "24" | "168">("24");
  const [flowId, setFlowId] = useState<string | null>(null);

  const overview = useApi((signal) => api("/dashboard/overview", { signal }), [sseVersion], { intervalMs: pollMs });
  const ts = useApi((signal) => api("/dashboard/timeseries", { signal, params: { hours } }), [sseVersion, hours], { intervalMs: pollMs });

  if (overview.loading && !overview.data) return <Loading label="Loading dashboard overview…" className="py-24" />;
  if (overview.error && !overview.data) return <ErrorBox message={overview.error} onRetry={overview.reload} />;
  const data = overview.data;
  if (!data) return null;

  const flows = asRecord(data.flows);
  const verdictTotal = asRecord(flows.verdict_total);
  const verdict24 = asRecord(flows.verdict_24h);
  const alerts = asRecord(data.alerts);
  const incidents = asRecord(data.incidents);
  const model = asRecord(data.model);
  const mode = asRecord(data.monitoring_mode);
  const sim = asRecord(data.simulation);
  const capture = asRecord(data.capture);
  const lastSim = data.last_simulation ? asRecord(data.last_simulation) : null;
  const bySource: any[] = asArray(flows.by_source);
  const recentAlerts: any[] = asArray(data.recent_alerts);
  const recentFlows: any[] = asArray(data.recent_flows);
  const topCategories: any[] = asArray(data.top_categories_7d);
  const topSources: any[] = asArray(data.top_sources_7d);
  const topPorts: any[] = asArray(data.top_flagged_ports_24h);
  const points: TimePoint[] = asArray(ts.data?.points);
  const dataPresent = Boolean(data.data_present);

  const modeKey = String(mode.mode ?? "idle");
  const modeTone =
    modeKey === "live"
      ? "border-rose-500/40 bg-rose-500/10 text-rose-700 dark:text-rose-300"
      : modeKey === "synthetic"
        ? "border-violet-500/40 bg-violet-500/10 text-violet-700 dark:text-violet-300"
        : "border-line bg-raised text-muted";

  return (
    <div className="space-y-4 lg:space-y-5">
      {/* Header */}
      <div className="flex flex-wrap items-end justify-between gap-3">
        <div>
          <h1 className="text-xl font-semibold text-ink">Security operations overview</h1>
          <p className="mt-1 max-w-3xl text-sm text-muted">
            Every number on this page is computed from persisted NIDS Sentinel data. Start with the Simulation Lab for synthetic data, Dataset Manager for CSV analysis, or live capture when enabled.
          </p>
        </div>
        <div className="flex flex-wrap items-center gap-2">
          <Chip tone={modeTone} title={String(mode.label ?? "")}>
            {modeKey === "live" ? <Radio size={11} /> : modeKey === "synthetic" ? <FlaskConical size={11} /> : null}
            {String(mode.label ?? "Idle")}
          </Chip>
          <span className="text-xs text-muted">Updated {fmtTime(data.generated_at)}</span>
        </div>
      </div>

      {!model.available && (
        <InfoNote tone="warn">
          <strong>No active supervised model.</strong>{" "}
          {model.error ? String(model.error) : "Train a model in Model Intelligence to enable supervised classification."} Until then, detection falls back to rule-based and (when available) anomaly evidence only.{" "}
          <Link className="link font-medium" to="/models">
            Go to Model Intelligence
          </Link>
        </InfoNote>
      )}

      {!dataPresent ? (
        <Panel title="Get started — no traffic analyzed yet" subtitle="The dashboard stays empty until real pipeline runs persist flows and alerts.">
          <div className="grid gap-4 lg:grid-cols-3">
            <div className="panel-2 flex flex-col gap-2 p-4">
              <div className="flex items-center gap-2 text-sm font-semibold text-ink">
                <span className="grid h-6 w-6 place-items-center rounded-full bg-accent/15 text-xs font-bold text-accent">1</span>
                <Database size={16} className="text-accent" /> Train a model
              </div>
              <p className="text-xs leading-relaxed text-muted">
                Generate a labelled synthetic dataset in Dataset Manager, then train a Random Forest (primary) or Logistic Regression baseline in Model Intelligence. Training also fits an Isolation Forest on benign rows.
              </p>
              <div className="mt-auto flex flex-wrap gap-2 pt-2">
                <Link to="/datasets" className="btn btn-sm">
                  <Database size={13} /> Dataset Manager
                </Link>
                <Link to="/models" className="btn btn-sm">
                  <BrainCircuit size={13} /> Model Intelligence
                </Link>
              </div>
            </div>
            <div className="panel-2 flex flex-col gap-2 p-4">
              <div className="flex items-center gap-2 text-sm font-semibold text-ink">
                <span className="grid h-6 w-6 place-items-center rounded-full bg-accent/15 text-xs font-bold text-accent">2</span>
                <FlaskConical size={16} className="text-accent" /> Run synthetic traffic
              </div>
              <p className="text-xs leading-relaxed text-muted">
                Run the guided demo or a mixed scenario in Simulation Lab to exercise the full pipeline: flow features → model + anomaly + rules → risk score → alerts → dashboard.
              </p>
              <div className="mt-auto flex flex-wrap gap-2 pt-2">
                <Link to="/simulation?scenario=guided_demo" className="btn btn-primary btn-sm">
                  <FlaskConical size={13} /> Open Simulation Lab
                </Link>
              </div>
            </div>
            <div className="panel-2 flex flex-col gap-2 p-4">
              <div className="flex items-center gap-2 text-sm font-semibold text-ink">
                <span className="grid h-6 w-6 place-items-center rounded-full bg-accent/15 text-xs font-bold text-accent">3</span>
                <Upload size={16} className="text-accent" /> Analyze real data
              </div>
              <p className="text-xs leading-relaxed text-muted">
                Upload a CIC-IDS2017 / UNSW-NB15 / custom CSV in Dataset Manager and run analysis, or upload an offline PCAP in Simulation Lab. Live capture requires Npcap, administrator rights and explicit authorization.
              </p>
              <div className="mt-auto flex flex-wrap gap-2 pt-2">
                <Link to="/datasets" className="btn btn-sm">
                  <Upload size={13} /> Upload CSV
                </Link>
                <Link to="/simulation?tab=pcap" className="btn btn-sm">
                  <FileText size={13} /> Analyze PCAP
                </Link>
              </div>
            </div>
          </div>
        </Panel>
      ) : (
        <>
          {/* KPI cards */}
          <div className="grid gap-3 sm:grid-cols-2 xl:grid-cols-5">
            <StatCard
              label="Flows analyzed"
              value={fmtNum(flows.total)}
              sub={`${fmtNum(flows.last_24h)} in the last 24h · source-labelled`}
              icon={Activity}
              iconClass="text-sky-500"
              to="/traffic"
            />
            <StatCard
              label="Malicious flows"
              value={fmtNum(verdictTotal.malicious)}
              sub={`Suspicious ${fmtNum(verdictTotal.suspicious)} · benign ${fmtNum(verdictTotal.benign)} (all time)`}
              icon={ShieldAlert}
              iconClass="text-rose-500"
              to="/traffic?verdict=malicious"
            />
            <StatCard
              label="Open alerts"
              value={fmtNum(alerts.open_total)}
              sub={`${fmtNum(alerts.open_high_or_critical)} high/critical · ${fmtNum(alerts.new_24h)} new in 24h`}
              icon={ShieldAlert}
              iconClass="text-amber-500"
              to="/alerts"
            />
            <StatCard
              label="Open incidents"
              value={fmtNum(incidents.open_total)}
              sub={`${fmtNum(incidents.total)} total incidents recorded`}
              icon={FolderKanban}
              iconClass="text-violet-500"
              to="/incidents"
            />
            <StatCard
              label="Active supervised model"
              value={model.available ? String(model.algorithm_label ?? model.algorithm ?? "Active") : "None"}
              sub={
                model.available
                  ? `${String(model.name ?? model.id)}${model.is_synthetic ? " · synthetic-trained" : ""}`
                  : model.error
                    ? String(model.error)
                    : "Train a model to enable supervised scoring"
              }
              icon={BrainCircuit}
              iconClass={model.available ? "text-emerald-500" : "text-amber-500"}
              to="/models"
            />
          </div>

          {/* Trend + donut */}
          <div className="grid gap-4 xl:grid-cols-3">
            <Panel
              className="xl:col-span-2"
              title="Flow verdicts over time"
              subtitle={ts.data ? `Persisted flow counts per ${ts.data.bucket_minutes}-minute bucket (UTC) · ${fmtNum(ts.data.rows_considered)} rows considered` : "Persisted flow counts"}
              actions={<Tabs tabs={RANGES.map((r) => ({ key: r.key, label: r.label }))} value={hours} onChange={setHours} />}
            >
              {ts.error && !ts.data ? <ErrorBox message={ts.error} onRetry={ts.reload} /> : <VerdictTimeSeries points={points} height={260} />}
              {ts.data?.truncated && (
                <p className="mt-2 text-[11px] text-amber-600 dark:text-amber-300">
                  The selected window contains more rows than the chart samples; counts shown cover the most recent {fmtNum(ts.data.rows_considered)} flows only.
                </p>
              )}
            </Panel>
            <Panel title="Verdict mix" subtitle="Last 24 hours (persisted flows)">
              <VerdictDonut benign={Number(verdict24.benign ?? 0)} suspicious={Number(verdict24.suspicious ?? 0)} malicious={Number(verdict24.malicious ?? 0)} height={210} />
              <div className="mt-2 grid grid-cols-3 gap-2 text-center">
                {[
                  { label: "Benign", value: verdict24.benign, color: CHART_COLORS.benign },
                  { label: "Suspicious", value: verdict24.suspicious, color: CHART_COLORS.suspicious },
                  { label: "Malicious", value: verdict24.malicious, color: CHART_COLORS.malicious },
                ].map((v) => (
                  <div key={v.label} className="rounded-lg border border-line bg-panel2 px-2 py-1.5">
                    <div className="text-[11px] text-muted">{v.label}</div>
                    <div className="text-sm font-semibold tabular-nums" style={{ color: v.color }}>
                      {fmtNum(Number(v.value ?? 0))}
                    </div>
                  </div>
                ))}
              </div>
            </Panel>
          </div>

          {/* Breakdown charts */}
          <div className="grid gap-4 lg:grid-cols-3">
            <Panel title="Flows by data source" subtitle="All persisted flows, labelled by origin">
              <RankBars data={bySource.map((s) => ({ name: sourceLabel(s.source), value: Number(s.count), sub: s.source, color: CHART_COLORS.accent }))} unit="flows" labelWidth={130} />
              <p className="mt-2 text-[11px] leading-relaxed text-muted">Synthetic sources are generated locally; dataset and PCAP rows come from real uploaded files; live capture is passive and authorized only.</p>
            </Panel>
            <Panel title="Top alert categories" subtitle="Last 7 days by alert count">
              <RankBars
                data={topCategories.map((c) => ({ name: String(c.category), value: Number(c.count), color: CHART_COLORS.suspicious }))}
                unit="alerts"
                labelWidth={130}
              />
              {topCategories.length === 0 && <p className="mt-1 text-[11px] text-muted">No alerts in the last 7 days.</p>}
            </Panel>
            <Panel title="Top flagged destination ports" subtitle="Non-benign flows, last 24h (excludes dataset rows)">
              <RankBars
                data={topPorts.map((p) => ({ name: `Port ${p.dst_port}`, value: Number(p.count), color: CHART_COLORS.malicious }))}
                unit="flagged flows"
                labelWidth={90}
              />
              {topPorts.length === 0 && <p className="mt-1 text-[11px] text-muted">No flagged flows with network endpoints in the last 24 hours.</p>}
            </Panel>
          </div>

          {/* Recent alerts + status */}
          <div className="grid gap-4 xl:grid-cols-3">
            <Panel
              className="xl:col-span-2"
              title="Recent alerts"
              subtitle="Highest last-seen time; click through for evidence, triage and MITRE context"
              actions={
                <Link to="/alerts" className="btn btn-sm">
                  All alerts <ArrowRight size={13} />
                </Link>
              }
              bodyClassName="p-0"
            >
              {recentAlerts.length === 0 ? (
                <EmptyState icon={ShieldCheck} title="No alerts have been raised">
                  Flows that cross the risk threshold or receive a malicious verdict create alerts. Try a malicious scenario in Simulation Lab.
                </EmptyState>
              ) : (
                <div className="table-wrap">
                  <table className="tbl">
                    <thead>
                      <tr>
                        <th>Last seen</th>
                        <th>Category</th>
                        <th>Severity</th>
                        <th>Status</th>
                        <th>Source → destination</th>
                        <th className="text-right">Risk</th>
                      </tr>
                    </thead>
                    <tbody>
                      {recentAlerts.map((a) => (
                        <tr key={a.id}>
                          <td className="whitespace-nowrap text-xs text-muted" title={fmtDateTime(a.last_seen_at)}>
                            {timeAgo(a.last_seen_at)}
                          </td>
                          <td>
                            <Link to={`/alerts/${a.id}`} className="link font-medium">
                              {a.category}
                            </Link>
                            <div className="text-[11px] text-muted">{a.occurrence_count} occurrence(s) · {a.flow_count} flow(s)</div>
                          </td>
                          <td>
                            <SeverityBadge severity={a.severity} />
                          </td>
                          <td>
                            <StatusBadge status={a.status} />
                          </td>
                          <td className="mono whitespace-nowrap">
                            {a.src_ip} → {a.dst_ip}:{a.dst_port}
                          </td>
                          <td className="text-right">
                            <span className="font-semibold tabular-nums" style={{ color: severityColor(a.severity) }}>
                              {fmtNum(a.risk_score, 1)}
                            </span>
                          </td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              )}
            </Panel>

            <div className="space-y-4">
              <Panel title="Monitoring status" subtitle="Live view of the active data source">
                <div className="space-y-3 text-sm">
                  <div className="flex items-start justify-between gap-2">
                    <span className="text-muted">Mode</span>
                    <Chip tone={modeTone}>{String(mode.label ?? "Idle")}</Chip>
                  </div>
                  <div className="flex items-start justify-between gap-2">
                    <span className="text-muted">Simulation</span>
                    <span className="text-right text-xs">
                      {sim.active ? (
                        <>
                          <span className="font-semibold text-violet-600 dark:text-violet-300">Active</span> · {String(sim.kind ?? "")} · {String(sim.progress ?? 0)}%
                          <div className="text-muted">{String(sim.stage ?? "")}</div>
                        </>
                      ) : (
                        <span className="text-muted">Not running</span>
                      )}
                    </span>
                  </div>
                  <div className="flex items-start justify-between gap-2">
                    <span className="text-muted">Live capture</span>
                    <span className="text-right text-xs">
                      {String(capture.status ?? "idle")}
                      {capture.error ? <div className="text-rose-600 dark:text-rose-300">{String(capture.error)}</div> : null}
                    </span>
                  </div>
                  {lastSim && (
                    <div className="rounded-lg border border-line bg-panel2 p-3 text-xs">
                      <div className="font-semibold text-ink">Last simulation run</div>
                      <div className="mt-1 text-muted">
                        {String(lastSim.scenario)} · {String(lastSim.status)} · {fmtNum(lastSim.flows_processed)} flows · {fmtNum(lastSim.alerts_created)} alerts
                      </div>
                      <div className="mt-0.5 text-muted">Started {fmtDateTime(lastSim.started_at)}</div>
                      <Link to="/simulation" className="link mt-1.5 inline-flex items-center gap-1">
                        Open Simulation Lab <ArrowRight size={12} />
                      </Link>
                    </div>
                  )}
                  <div className="flex flex-wrap gap-2 pt-1">
                    <Link to="/simulation" className="btn btn-sm">
                      <FlaskConical size={13} /> Simulation Lab
                    </Link>
                    <Link to="/topology" className="btn btn-sm">
                      <Network size={13} /> Topology
                    </Link>
                  </div>
                </div>
              </Panel>

              <Panel title="Top alerting sources" subtitle="Last 7 days (dataset placeholder excluded)" bodyClassName="p-3">
                {topSources.length === 0 ? (
                  <p className="px-1 py-2 text-xs text-muted">No alerting sources with network endpoints yet.</p>
                ) : (
                  <ul className="divide-y divide-line/60">
                    {topSources.map((s) => (
                      <li key={s.src_ip} className="flex items-center justify-between gap-2 py-2 text-xs">
                        <Link to={`/traffic?search=${encodeURIComponent(s.src_ip)}`} className="mono truncate text-accent hover:underline">
                          {s.src_ip}
                        </Link>
                        <span className="flex shrink-0 items-center gap-2">
                          <span className="text-muted">{fmtNum(s.alerts)} alerts</span>
                          <span className="rounded px-1.5 py-0.5 text-[11px] font-semibold tabular-nums" style={{ color: riskColor(Number(s.max_risk)) }}>
                            max {fmtNum(s.max_risk, 0)}
                          </span>
                        </span>
                      </li>
                    ))}
                  </ul>
                )}
              </Panel>
            </div>
          </div>

          {/* Recent flows */}
          <Panel
            title="Recent flows"
            subtitle="Click a row to open the flow inspector with stored evidence"
            actions={
              <>
                <Link to="/traffic" className="btn btn-sm">
                  Traffic Monitor <ArrowRight size={13} />
                </Link>
                <Link to="/reports" className="btn btn-sm">
                  <FileText size={13} /> Reports
                </Link>
              </>
            }
            bodyClassName="p-0"
          >
            {recentFlows.length === 0 ? (
              <EmptyState title="No flows" />
            ) : (
              <div className="table-wrap">
                <table className="tbl">
                  <thead>
                    <tr>
                      <th>Time</th>
                      <th>Source</th>
                      <th>Endpoints</th>
                      <th>Verdict</th>
                      <th>Predicted label</th>
                      <th className="text-right">Confidence</th>
                      <th className="text-right">Risk</th>
                      <th>Severity</th>
                    </tr>
                  </thead>
                  <tbody>
                    {recentFlows.map((f) => (
                      <tr key={f.id} className="cursor-pointer" onClick={() => setFlowId(f.id)}>
                        <td className="whitespace-nowrap text-xs text-muted">{fmtTime(f.timestamp)}</td>
                        <td className="whitespace-nowrap text-xs">{sourceLabel(f.source)}</td>
                        <td className="mono whitespace-nowrap">
                          {f.src_ip} → {f.dst_ip}:{f.dst_port} <span className="text-muted">({f.protocol_name})</span>
                        </td>
                        <td>
                          <VerdictBadge verdict={f.verdict} />
                        </td>
                        <td className="text-xs">{f.predicted_label}</td>
                        <td className="text-right text-xs tabular-nums">{fmtRatio(f.confidence)}</td>
                        <td className="text-right text-xs font-semibold tabular-nums" style={{ color: riskColor(Number(f.risk_score ?? 0)) }}>
                          {fmtNum(f.risk_score, 1)}
                        </td>
                        <td>
                          <SeverityBadge severity={f.severity} />
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            )}
          </Panel>
        </>
      )}

      <SectionLabel>Source honesty</SectionLabel>
      <p className="text-[11px] leading-relaxed text-muted">
        Synthetic simulation, dataset analysis, PCAP analysis and live capture are kept as distinct sources throughout the app. Ground-truth metrics shown for synthetic runs are measured only against synthetic scenario labels and do not establish real-world detection performance.
      </p>

      <FlowDrawer flowId={flowId} onClose={() => setFlowId(null)} />
    </div>
  );
}
