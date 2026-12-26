import { useEffect, useMemo, useState } from "react";
import { Link, useNavigate, useParams } from "react-router-dom";
import {
  AlertTriangle,
  ArrowLeft,
  ArrowRight,
  BrainCircuit,
  CheckCircle2,
  Clock,
  FilePlus2,
  Layers,
  ListChecks,
  MessageSquarePlus,
  RefreshCw,
  ShieldAlert,
  UserCheck,
} from "lucide-react";
import { ApiError, api, errorMessage } from "../lib/api";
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
  timeAgo,
  titleCase,
} from "../lib/format";
import { useAuth } from "../context/AuthContext";
import { usePollMs, useSseVersion } from "../context/EventsContext";
import { useToast } from "../context/ToastContext";
import { KnowledgePanel } from "../components/KnowledgePanel";
import {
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
  SeverityBadge,
  StatusBadge,
  Tabs,
  VerdictBadge,
} from "../components/ui";

function humanizeStatus(s: string): string {
  return s.replace(/_/g, " ").replace(/\b\w/g, (c) => c.toUpperCase());
}

function DetectionMethodChips({ methods }: { methods: string[] }) {
  const entries: Array<{ key: string; label: string; tone: string }> = [];
  methods.forEach((m) => {
    const [kind, rest = ""] = String(m).split(":", 2);
    if (kind === "rules") {
      rest.split(",").filter(Boolean).forEach((r) => entries.push({ key: `rule-${r}`, label: `rule: ${r}`, tone: "border-amber-500/40 bg-amber-500/10 text-amber-700 dark:text-amber-300" }));
    } else if (kind === "supervised") {
      entries.push({ key: m, label: `supervised: ${titleCase(rest)}`, tone: "border-sky-500/40 bg-sky-500/10 text-sky-700 dark:text-sky-300" });
    } else if (kind === "anomaly") {
      entries.push({ key: m, label: `anomaly: ${titleCase(rest)}`, tone: "border-violet-500/40 bg-violet-500/10 text-violet-700 dark:text-violet-300" });
    } else {
      entries.push({ key: m, label: m, tone: "" });
    }
  });
  if (entries.length === 0) return <span className="text-xs text-muted">No detection methods recorded.</span>;
  return (
    <div className="flex flex-wrap gap-1.5">
      {entries.map((e) => (
        <Chip key={e.key} tone={e.tone || undefined}>
          {e.label}
        </Chip>
      ))}
    </div>
  );
}

export function AlertDetailPage() {
  const { alertId = "" } = useParams();
  const navigate = useNavigate();
  const toast = useToast();
  const { user } = useAuth();
  const sseVersion = useSseVersion(["alerts", "flows", "incidents"]);
  const pollMs = usePollMs(8000, 45000);
  const [tab, setTab] = useState<"overview" | "evidence" | "knowledge">("overview");
  const [selectedStatus, setSelectedStatus] = useState("");
  const [note, setNote] = useState("");
  const [assigned, setAssigned] = useState("");
  const [busy, setBusy] = useState(false);
  const [actionError, setActionError] = useState<string | null>(null);
  const [incidentOpen, setIncidentOpen] = useState(false);

  const { data: alert, error, loading, reload } = useApi((signal) => api(`/alerts/${alertId}`, { signal }), [alertId, sseVersion], {
    intervalMs: pollMs,
  });
  const { data: options } = useApi((signal) => api(`/alerts/${alertId}/triage-options`, { signal }), [alertId, alert?.status, sseVersion], {
    enabled: Boolean(alertId),
  });

  useEffect(() => {
    setSelectedStatus("");
    setNote("");
    setActionError(null);
  }, [alertId]);

  const alertAssignedTo = typeof alert?.assigned_to === "string" ? alert.assigned_to : "";
  useEffect(() => {
    setAssigned(alertAssignedTo);
  }, [alert?.id, alertAssignedTo]);

  const allowed: string[] = useMemo(() => asArray<string>(options?.allowed), [options]);
  const notes: any[] = asArray(alert?.notes);
  const evidence: string[] = asArray<string>(alert?.evidence);
  const methods: string[] = asArray<string>(alert?.detection_methods);
  const linkedIncidents: any[] = asArray(alert?.incidents);
  const recentFlows: any[] = asArray(alert?.recent_flows);
  const steps: string[] = asArray<string>(alert?.investigation_steps);
  const knowledge = asRecord(alert?.knowledge);

  if (loading && !alert) return <Loading label="Loading alert evidence…" className="py-24" />;
  if (error && !alert) {
    return (
      <div className="space-y-4">
        <Link to="/alerts" className="btn btn-sm">
          <ArrowLeft size={13} /> Back to alerts
        </Link>
        <ErrorBox message={error} onRetry={reload} />
      </div>
    );
  }
  if (!alert) {
    return (
      <EmptyState icon={AlertTriangle} title="Alert not found">
        It may have been removed by data retention. <Link to="/alerts" className="link">Return to Threat Detection</Link>.
      </EmptyState>
    );
  }

  async function applyTriage() {
    if (!alert) return;
    setBusy(true);
    setActionError(null);
    const patch: Record<string, unknown> = {};
    if (selectedStatus) patch.status = selectedStatus;
    if (note.trim()) patch.note = note.trim();
    if ((assigned.trim() || "") !== (alert.assigned_to || "")) patch.assigned_to = assigned.trim();
    if (Object.keys(patch).length === 0) {
      setActionError("Choose a status transition, add a note, or change the assignee first.");
      setBusy(false);
      return;
    }
    try {
      await api(`/alerts/${alert.id}`, { method: "PATCH", body: patch });
      toast.success(selectedStatus ? `Alert moved to ${humanizeStatus(selectedStatus)}.` : "Alert updated.");
      setSelectedStatus("");
      setNote("");
      reload();
    } catch (err) {
      setActionError(errorMessage(err));
      toast.error(errorMessage(err));
    } finally {
      setBusy(false);
    }
  }

  async function saveNote() {
    if (!alert || !note.trim()) return;
    setBusy(true);
    setActionError(null);
    try {
      await api(`/alerts/${alert.id}/notes`, { method: "POST", body: { note: note.trim() } });
      toast.success("Note added to the alert.");
      setNote("");
      reload();
    } catch (err) {
      setActionError(errorMessage(err));
      toast.error(errorMessage(err));
    } finally {
      setBusy(false);
    }
  }

  const risk = Number(alert.risk_score ?? 0);
  const flowCount = Number(alert.flow_count ?? 0);
  const occurrenceCount = Number(alert.occurrence_count ?? 0);
  const currentUser = user?.username || "";

  return (
    <div className="space-y-4">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <Link to="/alerts" className="btn btn-sm">
          <ArrowLeft size={13} /> Threat Detection
        </Link>
        <div className="flex flex-wrap items-center gap-2">
          <button type="button" className="btn btn-sm" onClick={reload} disabled={loading}>
            <RefreshCw size={13} className={loading ? "animate-spin" : ""} /> Refresh
          </button>
          <button type="button" className="btn btn-primary btn-sm" onClick={() => setIncidentOpen(true)}>
            <FilePlus2 size={14} /> Create incident from alert
          </button>
        </div>
      </div>

      <Panel bodyClassName="p-0">
        <div className="flex flex-wrap items-start justify-between gap-4 p-4">
          <div className="min-w-0 flex-1">
            <div className="flex flex-wrap items-center gap-2">
              <span className="mono text-muted">{alert.id}</span>
              <SeverityBadge severity={alert.severity} />
              <VerdictBadge verdict={alert.verdict} />
              <StatusBadge status={alert.status} />
            </div>
            <h1 className="mt-1.5 text-xl font-semibold text-ink">{alert.category}</h1>
            <div className="mt-1 break-all text-sm text-muted">
              <span className="mono text-ink">{alert.src_ip}</span> <ArrowRight size={13} className="inline" /> <span className="mono text-ink">{alert.dst_ip}:{alert.dst_port}</span>{" "}
              · {alert.protocol_name}
            </div>
          </div>
          <div className="text-right">
            <div className="text-[11px] font-semibold uppercase tracking-wider text-muted">Risk score</div>
            <div className="text-3xl font-semibold tabular-nums" style={{ color: riskColor(risk) }}>
              {fmtNum(risk, 1)}
              <span className="text-sm font-normal text-muted"> / 100</span>
            </div>
            <div className="mt-0.5 text-xs text-muted">Heuristic composite, not a calibrated probability</div>
          </div>
        </div>
        <div className="px-4 pb-3">
          <MeterBar value={risk} max={100} color={riskColor(risk)} label="Alert risk score" />
        </div>
        <div className="border-t border-line p-4">
          <KeyValue
            columns={4}
            items={[
              { label: "Data source", value: sourceLabel(alert.source) },
              { label: "First seen", value: fmtDateTime(alert.created_at) },
              { label: "Last seen", value: `${fmtDateTime(alert.last_seen_at)} (${timeAgo(alert.last_seen_at)})` },
              { label: "Occurrences / flows", value: `${fmtNum(occurrenceCount)} roll-up(s) · ${fmtNum(flowCount)} flow(s)` },
              { label: "Confidence", value: fmtRatio(alert.confidence) },
              { label: "Assigned to", value: alert.assigned_to || "Unassigned" },
              { label: "Resolved at", value: alert.resolved_at ? fmtDateTime(alert.resolved_at) : "—" },
              { label: "Deduplication key", value: <span className="mono break-all">{alert.dedup_key || "—"}</span> },
              { label: "Alert scope", value: alert.dedup_key ? String(alert.dedup_key).split("|").slice(2).join("|") || "—" : "—" },
            ]}
          />
        </div>
      </Panel>

      <Tabs
        value={tab}
        onChange={setTab}
        tabs={[
          { key: "overview", label: "Triage & evidence" },
          { key: "evidence", label: `Flows & detection (${recentFlows.length})` },
          { key: "knowledge", label: "Threat knowledge & MITRE" },
        ]}
      />

      {tab === "overview" && (
        <div className="grid gap-4 xl:grid-cols-3">
          <div className="space-y-4 xl:col-span-2">
            <Panel title="Why this alert fired" subtitle="Detection methods and stored evidence from the hybrid engine">
              <div className="space-y-4">
                <div>
                  <SectionLabel>Detection methods</SectionLabel>
                  <DetectionMethodChips methods={methods} />
                </div>
                <div>
                  <SectionLabel>Evidence</SectionLabel>
                  {evidence.length === 0 ? (
                    <p className="text-xs text-muted">No stored evidence lines for this alert.</p>
                  ) : (
                    <ul className="space-y-1.5">
                      {evidence.map((e, i) => (
                        <li key={i} className="flex items-start gap-2 rounded-lg border border-line bg-panel2 px-3 py-2 text-xs leading-relaxed text-ink/90">
                          <CheckCircle2 size={14} className="mt-0.5 shrink-0 text-accent" />
                          <span className="break-words">{e}</span>
                        </li>
                      ))}
                    </ul>
                  )}
                </div>
                {steps.length > 0 && (
                  <div>
                    <SectionLabel>Suggested investigation steps</SectionLabel>
                    <ol className="list-decimal space-y-1 pl-5 text-xs leading-relaxed text-ink/85">
                      {steps.map((s, i) => (
                        <li key={i}>{s}</li>
                      ))}
                    </ol>
                  </div>
                )}
                <InfoNote>
                  Alerts are deduplicated per source IP, category and scope within the configured window. Repeated flags roll up into this alert with an increased occurrence count;
                  the evidence above reflects the latest enrichment.
                </InfoNote>
              </div>
            </Panel>

            <Panel title="Linked incidents" subtitle="Case files that include this alert">
              {linkedIncidents.length === 0 ? (
                <EmptyState icon={FilePlus2} title="Not linked to an incident yet" className="py-6">
                  Create an incident from this alert to track investigation, containment and response.
                </EmptyState>
              ) : (
                <div className="space-y-2">
                  {linkedIncidents.map((inc) => (
                    <Link key={inc.id} to={`/incidents/${inc.id}`} className="panel-2 flex flex-wrap items-center gap-2 px-3 py-2 text-sm transition-colors hover:border-accent/50">
                      <span className="mono text-muted">{inc.id}</span>
                      <span className="font-medium text-ink">{inc.title}</span>
                      <span className="ml-auto flex items-center gap-1.5">
                        <SeverityBadge severity={inc.severity} />
                        <StatusBadge status={inc.status} />
                      </span>
                    </Link>
                  ))}
                </div>
              )}
            </Panel>
          </div>

          <div className="space-y-4">
            <Panel title="Triage workflow" subtitle={`Signed in as ${currentUser || "user"}`}>
              <div className="space-y-3">
                {allowed.length === 0 ? (
                  <p className="text-xs text-muted">No status transition is available for the current state.</p>
                ) : (
                  <Field label="Move alert to" htmlFor="alert-transition" hint="Only transitions permitted by the workflow are listed.">
                    <select id="alert-transition" className="input" value={selectedStatus} onChange={(e) => setSelectedStatus(e.target.value)}>
                      <option value="">Keep current status ({humanizeStatus(alert.status)})</option>
                      {allowed.map((s) => (
                        <option key={s} value={s}>
                          {humanizeStatus(s)}
                        </option>
                      ))}
                    </select>
                  </Field>
                )}
                <Field label="Assigned to" htmlFor="alert-assigned" hint="Leave blank to unassign. Acknowledging or investigating auto-assigns you when unassigned.">
                  <input id="alert-assigned" className="input" maxLength={64} placeholder="username" value={assigned} onChange={(e) => setAssigned(e.target.value)} />
                </Field>
                <Field label="Triage note (optional)" htmlFor="alert-note">
                  <textarea
                    id="alert-note"
                    className="input min-h-[84px]"
                    maxLength={2000}
                    placeholder={selectedStatus ? "Reason, findings, next action…" : "Add a note to the alert timeline…"}
                    value={note}
                    onChange={(e) => setNote(e.target.value)}
                  />
                </Field>
                {actionError && <ErrorBox message={actionError} />}
                <div className="flex flex-wrap gap-2">
                  <button type="button" className="btn btn-primary flex-1" onClick={applyTriage} disabled={busy || allowed.length === 0}>
                    <UserCheck size={14} /> {selectedStatus ? `Move to ${humanizeStatus(selectedStatus)}` : "Save triage update"}
                  </button>
                  <button type="button" className="btn" onClick={saveNote} disabled={busy || !note.trim()} title="Add this text as a note without changing status">
                    <MessageSquarePlus size={14} /> Note only
                  </button>
                </div>
                <p className="text-[11px] leading-relaxed text-muted">
                  Transitions and notes are written to the audit log. Status changes update the alert summary and notifications across the app.
                </p>
              </div>
            </Panel>

            <Panel title={`Timeline & notes (${notes.length})`} bodyClassName="p-0">
              {notes.length === 0 ? (
                <EmptyState icon={Clock} title="No notes yet" className="py-6">
                  Add triage notes to document your investigation.
                </EmptyState>
              ) : (
                <ul className="max-h-[420px] divide-y divide-line/60 overflow-y-auto">
                  {[...notes].reverse().map((n: any, i: number) => (
                    <li key={i} className="px-4 py-3">
                      <div className="flex flex-wrap items-center gap-2 text-xs">
                        <span className="font-semibold text-ink">{n.author || "system"}</span>
                        {n.action && n.action !== "note" && (
                          <Chip tone="border-violet-500/40 bg-violet-500/10 text-violet-700 dark:text-violet-300">{String(n.action).replace(" -> ", " → ")}</Chip>
                        )}
                        <span className="ml-auto text-[11px] text-muted" title={fmtDateTime(n.ts)}>
                          {fmtDateTime(n.ts)}
                        </span>
                      </div>
                      <p className="mt-1 whitespace-pre-wrap break-words text-sm leading-relaxed text-ink/90">{n.text}</p>
                    </li>
                  ))}
                </ul>
              )}
            </Panel>
          </div>
        </div>
      )}

      {tab === "evidence" && (
        <div className="space-y-4">
          <Panel
            title={`Recent linked flows (${recentFlows.length} of ${flowCount})`}
            subtitle="Most recent flows that contributed to this alert. Open the flow inspector for features, risk breakdown and local explanations."
            bodyClassName="p-0"
          >
            {recentFlows.length === 0 ? (
              <EmptyState icon={Layers} title="No linked flows available" className="py-8">
                Linked flows may have been removed by data retention.
              </EmptyState>
            ) : (
              <div className="table-wrap">
                <table className="tbl">
                  <thead>
                    <tr>
                      <th>Timestamp</th>
                      <th>Source</th>
                      <th>Endpoints</th>
                      <th>Verdict</th>
                      <th>Predicted label</th>
                      <th className="text-right">Confidence</th>
                      <th className="text-right">Risk</th>
                      <th>Severity</th>
                      <th />
                    </tr>
                  </thead>
                  <tbody>
                    {recentFlows.map((f) => (
                      <tr key={`${f.flow_id}-${f.prediction_id ?? "none"}`}>
                        <td className="whitespace-nowrap text-xs text-muted">{fmtDateTime(f.timestamp)}</td>
                        <td className="whitespace-nowrap text-xs">{sourceLabel(f.source)}</td>
                        <td className="mono whitespace-nowrap">
                          {f.src_ip}:{f.src_port} → {f.dst_ip}:{f.dst_port}
                          <div className="text-[11px] text-muted">{f.protocol_name}</div>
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
                        <td className="text-right">
                          <Link to={`/flows/${f.flow_id}`} className="btn btn-sm">
                            Inspect <ArrowRight size={12} />
                          </Link>
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            )}
          </Panel>
          <InfoNote>
            Showing at most the 20 most recent linked flows. The alert stores the complete flow ID list (capped by the backend) and roll-up evidence from the latest flagged flow.
          </InfoNote>
        </div>
      )}

      {tab === "knowledge" && (
        <Panel
          title={`Threat knowledge · ${String(knowledge.category ?? alert.category)}`}
          subtitle="Local, offline knowledge base aligned to MITRE ATT&CK. Associations are contextual, not attribution."
        >
          <div className="mb-4 flex items-start gap-2">
            <BrainCircuit size={16} className="mt-0.5 shrink-0 text-accent" />
            <p className="text-xs leading-relaxed text-muted">
              Use this reference to understand the category, validate the indicators against your own telemetry (DHCP, EDR, NetFlow, firewall logs), and follow the investigation steps before taking action.
            </p>
          </div>
          <KnowledgePanel knowledge={alert.knowledge} investigationSteps={steps} />
        </Panel>
      )}

      <div className="flex flex-wrap gap-2 text-xs text-muted">
        <Link to={`/traffic?search=${encodeURIComponent(String(alert.src_ip))}`} className="btn btn-sm">
          <ShieldAlert size={13} /> Flows from {alert.src_ip}
        </Link>
        <Link to={`/traffic?search=${encodeURIComponent(String(alert.category))}`} className="btn btn-sm">
          <ListChecks size={13} /> Flows with predicted category
        </Link>
        {alert.assigned_to && (
          <Chip className="self-center" tone={severityTone("low")}>
            Assigned to {alert.assigned_to}
          </Chip>
        )}
      </div>

      <CreateIncidentModal
        open={incidentOpen}
        onClose={() => setIncidentOpen(false)}
        alert={alert}
        onCreated={(id) => {
          setIncidentOpen(false);
          navigate(`/incidents/${id}`);
        }}
      />
    </div>
  );
}

function CreateIncidentModal({
  open,
  onClose,
  alert,
  onCreated,
}: {
  open: boolean;
  onClose: () => void;
  alert: any;
  onCreated: (incidentId: string) => void;
}) {
  const toast = useToast();
  const [title, setTitle] = useState("");
  const [description, setDescription] = useState("");
  const [severity, setSeverity] = useState("medium");
  const [assignedTo, setAssignedTo] = useState("");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    if (!open) return;
    setTitle(`${alert.category} from ${alert.src_ip}`);
    setDescription(`Alert ${alert.id} (${alert.category}, ${alert.severity}, risk ${fmtNum(alert.risk_score, 1)}) affecting ${alert.src_ip} → ${alert.dst_ip}:${alert.dst_port}.`);
    setSeverity(["low", "medium", "high", "critical"].includes(alert.severity) ? alert.severity : "medium");
    setAssignedTo("");
    setError(null);
  }, [open, alert]);

  async function submit() {
    if (title.trim().length < 3) {
      setError("Title must be at least 3 characters.");
      return;
    }
    setBusy(true);
    setError(null);
    try {
      const resp = await api("/incidents", {
        method: "POST",
        body: {
          title: title.trim(),
          description: description.trim() || null,
          severity,
          alert_ids: [alert.id],
          assigned_to: assignedTo.trim() || null,
        },
      });
      toast.success(`Incident ${resp.incident.id} created with this alert linked.`);
      onCreated(resp.incident.id);
    } catch (err) {
      if (err instanceof ApiError) setError(err.message);
      else setError(errorMessage(err));
    } finally {
      setBusy(false);
    }
  }

  return (
    <Modal
      open={open}
      onClose={onClose}
      title="Create incident from alert"
      footer={
        <>
          <button type="button" className="btn" onClick={onClose} disabled={busy}>
            Cancel
          </button>
          <button type="button" className="btn btn-primary" onClick={submit} disabled={busy}>
            {busy ? "Creating…" : "Create incident"}
          </button>
        </>
      }
    >
      <div className="space-y-3">
        {error && <ErrorBox message={error} />}
        <Field label="Incident title" htmlFor="incident-title">
          <input id="incident-title" className="input" maxLength={200} value={title} onChange={(e) => setTitle(e.target.value)} />
        </Field>
        <Field label="Description" htmlFor="incident-description">
          <textarea id="incident-description" className="input min-h-[96px]" maxLength={5000} value={description} onChange={(e) => setDescription(e.target.value)} />
        </Field>
        <div className="grid gap-3 sm:grid-cols-2">
          <Field label="Severity" htmlFor="incident-severity">
            <select id="incident-severity" className="input" value={severity} onChange={(e) => setSeverity(e.target.value)}>
              {["low", "medium", "high", "critical"].map((s) => (
                <option key={s} value={s}>
                  {titleCase(s)}
                </option>
              ))}
            </select>
          </Field>
          <Field label="Assigned to (optional)" htmlFor="incident-assignee" hint="Defaults to you.">
            <input id="incident-assignee" className="input" maxLength={64} value={assignedTo} onChange={(e) => setAssignedTo(e.target.value)} placeholder="username" />
          </Field>
        </div>
        <InfoNote>
          The alert is linked automatically and investigation steps for <strong>{alert.category}</strong> are added to the incident recommendations.
        </InfoNote>
      </div>
    </Modal>
  );
}
