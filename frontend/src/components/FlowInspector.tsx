import { Link } from "react-router-dom";
import {
  Activity,
  AlertTriangle,
  ArrowRight,
  BrainCircuit,
  FileWarning,
  Gauge,
  Layers,
  ShieldAlert,
  Sparkles,
  X,
} from "lucide-react";
import { api } from "../lib/api";
import { useApi } from "../lib/hooks";
import {
  asArray,
  asRecord,
  fmtDateTime,
  fmtNum,
  fmtRatio,
  riskColor,
  severityTone,
  sourceLabel,
  titleCase,
} from "../lib/format";
import {
  Chip,
  EmptyState,
  ErrorBox,
  InfoNote,
  KeyValue,
  Loading,
  MeterBar,
  Panel,
  SectionLabel,
  SeverityBadge,
  StatusBadge,
  VerdictBadge,
} from "./ui";
import { KnowledgePanel } from "./KnowledgePanel";

const RISK_COMPONENT_LABELS: Record<string, string> = {
  supervised: "Supervised model",
  anomaly: "Anomaly detector (Isolation Forest)",
  rules: "Detection rules",
  repetition: "Repeated flagged activity",
};

function localPct(value: number | null | undefined, max: number): string {
  if (value === null || value === undefined) return "—";
  if (!max) return `${(value * 100).toFixed(1)}%`;
  return `${((value / max) * 100).toFixed(0)}%`;
}

function FlowInspectorBody({ data, onClose, variant }: { data: any; onClose?: () => void; variant: "page" | "drawer" }) {
  const flow = asRecord(data.flow);
  const pred = data.prediction ? asRecord(data.prediction) : null;
  const breakdown = asRecord(pred?.risk_breakdown);
  const components = asRecord(breakdown.components);
  const asset = asRecord(breakdown.asset_criticality);
  const thresholds = asRecord(breakdown.severity_thresholds);
  const explanation = asRecord(pred?.explanation);
  const topFeatures: any[] = asArray(pred?.top_features).length ? asArray(pred?.top_features) : asArray(explanation.top_features);
  const triggered: any[] = asArray(pred?.triggered_rules);
  const alerts: any[] = asArray(data.alerts);
  const features: any[] = asArray(data.features);
  const featureSummary: any[] = asArray(data.feature_summary);
  const limitations: string[] = asArray<string>(explanation.limitations);
  const knowledge = asRecord(data.knowledge);
  const risk = Number(flow.risk_score ?? breakdown.risk_score ?? 0);
  const maxContribution = Math.max(1e-9, ...topFeatures.map((t) => Number(t.contribution) || 0));

  return (
    <div>
      <div className="flex items-start justify-between gap-3 border-b border-line px-4 py-3">
        <div className="min-w-0">
          <div className="flex flex-wrap items-center gap-2">
            <span className="mono text-ink">{flow.id}</span>
            <VerdictBadge verdict={flow.verdict} />
            <SeverityBadge severity={flow.severity} />
            {flow.is_synthetic && <Chip tone="border-violet-500/40 bg-violet-500/10 text-violet-700 dark:text-violet-300">Synthetic</Chip>}
            {pred === null && <Chip tone="border-amber-500/40 bg-amber-500/10 text-amber-700 dark:text-amber-300">No stored prediction</Chip>}
          </div>
          <div className="mt-1 break-all text-xs text-muted">
            {flow.src_ip}:{flow.src_port} <ArrowRight size={11} className="inline" /> {flow.dst_ip}:{flow.dst_port} · {flow.protocol_name} ·{" "}
            {sourceLabel(flow.source)} · {fmtDateTime(flow.timestamp)}
          </div>
        </div>
        {onClose && (
          <button type="button" className="btn btn-ghost btn-sm shrink-0" onClick={onClose} aria-label="Close flow inspector">
            <X size={16} />
          </button>
        )}
      </div>

      <div className="space-y-4 p-4">
        {/* Key facts */}
        <div className="grid gap-3 sm:grid-cols-2 lg:grid-cols-4">
          <div className="panel-2 p-3">
            <div className="text-[11px] font-semibold uppercase tracking-wider text-muted">Risk score</div>
            <div className="mt-1 text-2xl font-semibold tabular-nums" style={{ color: riskColor(risk, thresholds as any) }}>
              {fmtNum(risk, 1)}
              <span className="text-sm font-normal text-muted"> / 100</span>
            </div>
            <div className="mt-0.5 text-xs text-muted">Heuristic composite · {titleCase(flow.severity)}</div>
          </div>
          <div className="panel-2 p-3">
            <div className="text-[11px] font-semibold uppercase tracking-wider text-muted">Supervised prediction</div>
            <div className="mt-1 truncate text-lg font-semibold text-ink">{flow.predicted_label ?? "—"}</div>
            <div className="mt-0.5 text-xs text-muted">Confidence {fmtRatio(flow.confidence)}</div>
          </div>
          <div className="panel-2 p-3">
            <div className="text-[11px] font-semibold uppercase tracking-wider text-muted">Anomaly score</div>
            <div className="mt-1 text-lg font-semibold tabular-nums text-ink">{fmtNum(flow.anomaly_score, 3)}</div>
            <div className="mt-0.5 text-xs text-muted">
              {pred?.anomaly_threshold !== null && pred?.anomaly_threshold !== undefined
                ? `Threshold ${Number(pred.anomaly_threshold).toFixed(2)} · ${pred.anomaly_flagged ? "flagged above threshold" : "below threshold"}`
                : "Anomaly detector unavailable"}
            </div>
          </div>
          <div className="panel-2 p-3">
            <div className="text-[11px] font-semibold uppercase tracking-wider text-muted">Ground truth</div>
            <div className="mt-1 truncate text-lg font-semibold text-ink">{flow.ground_truth ?? "—"}</div>
            <div className="mt-0.5 text-xs text-muted">{flow.ground_truth ? "Synthetic label · never used for inference" : "Not available for this source"}</div>
          </div>
        </div>

        {/* Explanation */}
        {pred && (
          <div className="panel-2 p-4">
            <div className="mb-2 flex items-center gap-2">
              <Sparkles size={15} className="text-accent" />
              <h3 className="text-sm font-semibold text-ink">Why this verdict? (deterministic evidence summary)</h3>
            </div>
            {explanation.summary ? (
              <p className="text-sm leading-relaxed text-ink/90">{String(explanation.summary)}</p>
            ) : (
              <p className="text-sm text-muted">No stored explanation summary for this flow.</p>
            )}
            {explanation.method_description && <p className="mt-3 text-xs leading-relaxed text-muted">{String(explanation.method_description)}</p>}
            {explanation.local_vs_global_note && <p className="mt-1 text-xs leading-relaxed text-muted">{String(explanation.local_vs_global_note)}</p>}
            {topFeatures.length > 0 && (
              <div className="mt-4">
                <SectionLabel>Top local feature contributions for the predicted class</SectionLabel>
                <div className="space-y-2">
                  {topFeatures.map((t: any, i: number) => (
                    <div key={`${t.feature}-${i}`} className="grid grid-cols-[minmax(0,1fr)_auto] items-center gap-x-3 gap-y-1">
                      <div className="min-w-0 text-xs">
                        <span className="font-medium text-ink">{t.label}</span>{" "}
                        <span className="mono text-muted">{t.display_value ?? t.value}</span>
                      </div>
                      <div className="text-right text-[11px] tabular-nums text-muted">
                        {localPct(t.contribution, maxContribution)} <span className="text-muted/70">(score {Number(t.contribution).toFixed(4)})</span>
                      </div>
                      <div className="col-span-2">
                        <MeterBar value={Number(t.contribution) || 0} max={maxContribution} color="#38bdf8" label={`${t.label} contribution`} />
                      </div>
                    </div>
                  ))}
                </div>
              </div>
            )}
            {limitations.length > 0 && (
              <details className="mt-4 text-xs text-muted">
                <summary className="cursor-pointer font-medium text-ink/80">Explanation limitations ({limitations.length})</summary>
                <ul className="mt-2 list-disc space-y-1 pl-5 leading-relaxed">
                  {limitations.map((l, i) => (
                    <li key={i}>{l}</li>
                  ))}
                </ul>
              </details>
            )}
          </div>
        )}

        {/* Risk breakdown */}
        {pred && (
          <div className="panel-2 p-4">
            <div className="mb-3 flex items-center gap-2">
              <Gauge size={15} className="text-accent" />
              <h3 className="text-sm font-semibold text-ink">Risk score breakdown</h3>
            </div>
            <div className="space-y-3">
              {Object.entries(components).map(([key, raw]) => {
                const c = asRecord(raw);
                const unavailable = !c.available;
                const points = Number(c.points) || 0;
                return (
                  <div key={key} className="rounded-lg border border-line bg-panel p-3">
                    <div className="flex flex-wrap items-center justify-between gap-2">
                      <div className="text-xs font-semibold text-ink">{RISK_COMPONENT_LABELS[key] ?? key}</div>
                      <div className="flex flex-wrap items-center gap-2 text-[11px] tabular-nums text-muted">
                        {unavailable ? (
                          <Chip tone="border-slate-500/40 bg-slate-500/10 text-slate-600 dark:text-slate-300">Unavailable</Chip>
                        ) : (
                          <>
                            <span>signal {Number(c.raw).toFixed(3)}</span>
                            <span>· weight {Number(c.effective_weight).toFixed(3)} (configured {Number(c.weight).toFixed(2)})</span>
                            <span className="font-semibold text-ink">· {points.toFixed(1)} pts</span>
                          </>
                        )}
                      </div>
                    </div>
                    <div className="mt-2">
                      <MeterBar value={unavailable ? 0 : points} max={100} color={unavailable ? "#64748b" : points >= 25 ? "#fb923c" : "#38bdf8"} label={`${key} points`} />
                    </div>
                    <p className="mt-1.5 text-[11px] leading-relaxed text-muted">{unavailable ? c.reason || "Signal unavailable for this flow." : c.detail}</p>
                    {key === "rules" && asArray(c.triggered).length > 0 && (
                      <div className="mt-1.5 flex flex-wrap gap-1">
                        {asArray(c.triggered).map((r: any) => (
                          <Chip key={r.rule_key} tone={severityTone(r.severity)}>
                            {r.name}
                          </Chip>
                        ))}
                      </div>
                    )}
                  </div>
                );
              })}
            </div>
            <div className="mt-3 grid gap-2 text-xs sm:grid-cols-2">
              <div className="rounded-lg border border-line bg-panel px-3 py-2">
                <span className="text-muted">Weighted base score:</span> <span className="font-semibold tabular-nums text-ink">{fmtNum(breakdown.base_score, 2)}</span>
                <span className="text-muted"> · available weight {fmtNum(breakdown.available_weight_total, 2)}</span>
              </div>
              <div className="rounded-lg border border-line bg-panel px-3 py-2">
                <span className="text-muted">Asset criticality bonus:</span>{" "}
                <span className="font-semibold tabular-nums text-ink">+{fmtNum(asset.bonus, 1)}</span>
                {asArray(asset.matched_assets).length > 0 ? (
                  <span className="text-muted"> · matched {asArray(asset.matched_assets).join(", ")}</span>
                ) : (
                  <span className="text-muted"> · {asset.reason || "no critical asset matched"}</span>
                )}
              </div>
            </div>
            <div className="mt-3">
              <InfoNote>{asArray<string>(breakdown.disclaimer).join(" ") || "Risk scores are heuristic triage aids, not calibrated probabilities."}</InfoNote>
            </div>
          </div>
        )}

        {/* Triggered rules */}
        <div>
          <div className="mb-2 flex items-center gap-2">
            <Layers size={15} className="text-accent" />
            <h3 className="text-sm font-semibold text-ink">Triggered detection rules ({triggered.length})</h3>
          </div>
          {triggered.length === 0 ? (
            <p className="text-xs text-muted">No detection rules triggered for this flow.</p>
          ) : (
            <div className="space-y-2">
              {triggered.map((r: any, i: number) => (
                <div key={`${r.rule_key}-${i}`} className="panel-2 p-3">
                  <div className="flex flex-wrap items-center gap-2">
                    <span className="text-xs font-semibold text-ink">{r.name}</span>
                    <Chip tone={severityTone(r.severity)}>{titleCase(r.severity)}</Chip>
                    <span className="text-[11px] text-muted">hint: {r.category_hint} · window {r.window_seconds}s · weight {Number(r.weight).toFixed(2)}</span>
                  </div>
                  <p className="mt-1 text-xs leading-relaxed text-ink/80">{r.evidence}</p>
                </div>
              ))}
            </div>
          )}
        </div>

        {/* Linked alerts */}
        <div>
          <div className="mb-2 flex items-center gap-2">
            <ShieldAlert size={15} className="text-accent" />
            <h3 className="text-sm font-semibold text-ink">Linked alerts ({alerts.length})</h3>
          </div>
          {alerts.length === 0 ? (
            <p className="text-xs text-muted">This flow is not linked to any alert.</p>
          ) : (
            <div className="flex flex-wrap gap-2">
              {alerts.map((a: any) => (
                <Link key={a.id} to={`/alerts/${a.id}`} className="panel-2 flex items-center gap-2 px-3 py-1.5 text-xs transition-colors hover:border-accent/50">
                  <span className="mono">{a.id}</span>
                  <span className="font-medium text-ink">{a.category}</span>
                  <SeverityBadge severity={a.severity} />
                  <StatusBadge status={a.status} />
                </Link>
              ))}
            </div>
          )}
        </div>

        {/* Feature summary */}
        {featureSummary.length > 0 && (
          <div>
            <div className="mb-2 flex items-center gap-2">
              <Activity size={15} className="text-accent" />
              <h3 className="text-sm font-semibold text-ink">Key flow measurements</h3>
            </div>
            <div className="grid grid-cols-2 gap-2 sm:grid-cols-4">
              {featureSummary.map((f: any) => (
                <div key={f.name} className="rounded-lg border border-line bg-panel2 px-3 py-2">
                  <div className="truncate text-[11px] text-muted" title={f.name}>
                    {titleCase(f.name)}
                  </div>
                  <div className="mt-0.5 truncate text-sm font-semibold text-ink">{f.display}</div>
                </div>
              ))}
            </div>
          </div>
        )}

        {/* All features */}
        <div>
          <div className="mb-2 flex items-center gap-2">
            <FileWarning size={15} className="text-accent" />
            <h3 className="text-sm font-semibold text-ink">Extracted feature vector ({features.length} schema features)</h3>
          </div>
          <div className="table-wrap rounded-lg border border-line">
            <table className="tbl tbl-compact">
              <thead>
                <tr>
                  <th>Feature</th>
                  <th>Value</th>
                  <th className="hidden md:table-cell">Group</th>
                  <th className="hidden lg:table-cell">Description</th>
                </tr>
              </thead>
              <tbody>
                {features.map((f: any) => (
                  <tr key={f.name} className={f.available ? "" : "opacity-60"}>
                    <td>
                      <div className="text-xs font-medium text-ink">{f.label}</div>
                      <div className="mono text-muted">{f.name}</div>
                    </td>
                    <td className="whitespace-nowrap text-xs tabular-nums text-ink">{f.display}</td>
                    <td className="hidden text-xs text-muted md:table-cell">{f.group}</td>
                    <td className="hidden max-w-md text-[11px] leading-relaxed text-muted lg:table-cell">{f.description}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>

        {/* Threat knowledge */}
        <div>
          <div className="mb-2 flex items-center gap-2">
            <BrainCircuit size={15} className="text-accent" />
            <h3 className="text-sm font-semibold text-ink">
              Threat knowledge · <span className="text-accent">{String(data.category ?? knowledge.category ?? "")}</span>
            </h3>
          </div>
          <div className="panel-2 p-4">
            <KnowledgePanel knowledge={data.knowledge} investigationSteps={data.investigation_steps} />
          </div>
        </div>

        {data.disclaimer && <p className="text-[11px] leading-relaxed text-muted">{String(data.disclaimer)}</p>}
        {variant === "page" && (
          <KeyValue
            items={[
              { label: "Source", value: sourceLabel(flow.source) },
              { label: "Flow timestamp", value: fmtDateTime(flow.timestamp) },
              { label: "Ingested at", value: fmtDateTime(flow.ingested_at) },
              { label: "Simulation run / dataset", value: flow.simulation_run_id || flow.dataset_id || "—" },
            ]}
          />
        )}
      </div>
    </div>
  );
}

function Drawer({ flowId, onClose }: { flowId: string; onClose: () => void }) {
  const { data, error, loading, reload } = useApi((signal) => api(`/traffic/${flowId}`, { signal }), [flowId]);
  return (
    <div
      className="fixed inset-0 z-40 flex justify-end bg-slate-950/60 backdrop-blur-sm"
      role="dialog"
      aria-modal="true"
      aria-label="Flow inspector"
      onMouseDown={(e) => {
        if (e.target === e.currentTarget) onClose();
      }}
    >
      <aside className="h-full w-full max-w-3xl overflow-y-auto border-l border-line bg-panel shadow-2xl">
        {loading && !data && <Loading label="Loading flow evidence…" className="py-20" />}
        {error && !data && (
          <div className="p-4">
            <ErrorBox message={error} onRetry={reload} />
          </div>
        )}
        {data && <FlowInspectorBody data={data} onClose={onClose} variant="drawer" />}
      </aside>
    </div>
  );
}

/** Page-level flow inspector (/flows/:flowId). */
export function FlowInspectorPage({ flowId }: { flowId: string }) {
  const { data, error, loading, reload } = useApi((signal) => api(`/traffic/${flowId}`, { signal }), [flowId]);
  return (
    <div className="space-y-4">
      {loading && !data && <Loading label="Loading flow evidence…" className="py-20" />}
      {error && !data && <ErrorBox message={error} onRetry={reload} />}
      {data && (
        <Panel bodyClassName="p-0">
          <FlowInspectorBody data={data} variant="page" />
        </Panel>
      )}
      {!loading && !error && !data && (
        <EmptyState icon={AlertTriangle} title="Flow not found">
          The flow may have been removed by data retention.
        </EmptyState>
      )}
    </div>
  );
}

/** Right-side drawer for inspecting a flow without leaving the current page. */
export function FlowDrawer({ flowId, onClose }: { flowId: string | null; onClose: () => void }) {
  if (!flowId) return null;
  return <Drawer flowId={flowId} onClose={onClose} />;
}
