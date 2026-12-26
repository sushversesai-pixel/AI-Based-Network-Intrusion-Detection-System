import { useEffect, useMemo, useState } from "react";
import { Link, useNavigate, useParams } from "react-router-dom";
import {
  AlertTriangle,
  ArrowLeft,
  ArrowRight,
  ExternalLink,
  FilePlus2,
  Link2,
  ListChecks,
  MessageSquarePlus,
  Pencil,
  RefreshCw,
  ShieldAlert,
  Trash2,
  Unlink,
  Users,
} from "lucide-react";
import { api, errorMessage } from "../lib/api";
import { useApi, useDebounced } from "../lib/hooks";
import { asArray, asRecord, fmtDateTime, fmtNum, riskColor, timeAgo, titleCase } from "../lib/format";
import { usePollMs, useSseVersion } from "../context/EventsContext";
import { useToast } from "../context/ToastContext";
import {
  Chip,
  EmptyState,
  ErrorBox,
  Field,
  InfoNote,
  KeyValue,
  Loading,
  Modal,
  Panel,
  SeverityBadge,
  StatusBadge,
  VerdictBadge,
} from "../components/ui";

function humanize(s: string): string {
  return s.replace(/_/g, " ").replace(/\b\w/g, (c) => c.toUpperCase());
}

export function IncidentDetailPage() {
  const { incidentId = "" } = useParams();
  const navigate = useNavigate();
  const toast = useToast();
  const sseVersion = useSseVersion(["incidents", "alerts"]);
  const pollMs = usePollMs(8000, 45000);
  const { data, error, loading, reload } = useApi((signal) => api(`/incidents/${incidentId}`, { signal }), [incidentId, sseVersion], {
    intervalMs: pollMs,
  });

  const [note, setNote] = useState("");
  const [busy, setBusy] = useState(false);
  const [actionError, setActionError] = useState<string | null>(null);
  const [editOpen, setEditOpen] = useState(false);
  const [linkOpen, setLinkOpen] = useState(false);
  const [deleteOpen, setDeleteOpen] = useState(false);

  useEffect(() => {
    setNote("");
    setActionError(null);
  }, [incidentId]);

  const incident = data ? asRecord(data.incident) : null;
  const alertsList: any[] = asArray(incident?.alerts);
  const linkedIds = useMemo(() => new Set(alertsList.map((a) => String(a.id))), [alertsList]);
  const availableTransitions: string[] = asArray<string>(incident?.available_transitions);
  const recommendations: string[] = asArray<string>(incident?.recommendations);
  const notes: any[] = asArray(incident?.notes);
  const events: any[] = asArray(incident?.events);
  const mitre: any[] = asArray(incident?.mitre_techniques);
  const assets: string[] = asArray<string>(incident?.affected_assets);
  const categories: string[] = asArray<string>(incident?.categories);

  if (loading && !incident) return <Loading label="Loading incident…" className="py-24" />;
  if (error && !incident) {
    return (
      <div className="space-y-4">
        <Link to="/incidents" className="btn btn-sm">
          <ArrowLeft size={13} /> Back to incidents
        </Link>
        <ErrorBox message={error} onRetry={reload} />
      </div>
    );
  }
  if (!incident) {
    return (
      <EmptyState icon={AlertTriangle} title="Incident not found">
        <Link to="/incidents" className="link">
          Return to Incident Center
        </Link>
      </EmptyState>
    );
  }

  async function changeStatus(target: string) {
    if (!incident) return;
    setActionError(null);
    if ((target === "resolved" || target === "closed") && !String(incident.resolution_summary || "").trim()) {
      setActionError("Add a resolution summary before resolving or closing the incident. Use “Edit case” to record it.");
      setEditOpen(true);
      return;
    }
    setBusy(true);
    try {
      await api(`/incidents/${incident.id}`, { method: "PATCH", body: { status: target } });
      toast.success(`Incident moved to ${humanize(target)}.`);
      reload();
    } catch (err) {
      setActionError(errorMessage(err));
      toast.error(errorMessage(err));
    } finally {
      setBusy(false);
    }
  }

  async function addNote() {
    if (!incident || !note.trim()) return;
    setBusy(true);
    setActionError(null);
    try {
      await api(`/incidents/${incident.id}/notes`, { method: "POST", body: { note: note.trim() } });
      setNote("");
      toast.success("Note added to the incident timeline.");
      reload();
    } catch (err) {
      setActionError(errorMessage(err));
      toast.error(errorMessage(err));
    } finally {
      setBusy(false);
    }
  }

  async function unlinkAlert(alertId: string) {
    if (!incident) return;
    setBusy(true);
    setActionError(null);
    try {
      await api(`/incidents/${incident.id}/alerts/${alertId}`, { method: "DELETE" });
      toast.success(`Alert ${alertId} unlinked from the incident.`);
      reload();
    } catch (err) {
      setActionError(errorMessage(err));
      toast.error(errorMessage(err));
    } finally {
      setBusy(false);
    }
  }

  async function deleteIncident() {
    if (!incident) return;
    setBusy(true);
    try {
      await api(`/incidents/${incident.id}`, { method: "DELETE" });
      toast.success("Incident deleted. Linked alerts and flows were kept.");
      navigate("/incidents");
    } catch (err) {
      toast.error(errorMessage(err));
      setDeleteOpen(false);
    } finally {
      setBusy(false);
    }
  }

  return (
    <div className="space-y-4">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <Link to="/incidents" className="btn btn-sm">
          <ArrowLeft size={13} /> Incident Center
        </Link>
        <div className="flex flex-wrap items-center gap-2">
          <button type="button" className="btn btn-sm" onClick={reload} disabled={loading}>
            <RefreshCw size={13} className={loading ? "animate-spin" : ""} /> Refresh
          </button>
          <button type="button" className="btn btn-sm" onClick={() => setLinkOpen(true)}>
            <Link2 size={13} /> Link alerts
          </button>
          <button type="button" className="btn btn-sm" onClick={() => setEditOpen(true)}>
            <Pencil size={13} /> Edit case
          </button>
          <button type="button" className="btn btn-danger btn-sm" onClick={() => setDeleteOpen(true)}>
            <Trash2 size={13} /> Delete
          </button>
        </div>
      </div>

      <Panel bodyClassName="p-0">
        <div className="flex flex-wrap items-start justify-between gap-4 p-4">
          <div className="min-w-0 flex-1">
            <div className="flex flex-wrap items-center gap-2">
              <span className="mono text-muted">{incident.id}</span>
              <SeverityBadge severity={incident.severity} />
              <StatusBadge status={incident.status} />
            </div>
            <h1 className="mt-1.5 text-xl font-semibold text-ink">{incident.title}</h1>
            {incident.description ? (
              <p className="mt-2 max-w-4xl whitespace-pre-wrap text-sm leading-relaxed text-ink/85">{incident.description}</p>
            ) : (
              <p className="mt-2 text-sm italic text-muted">No description recorded yet.</p>
            )}
            <div className="mt-3 flex flex-wrap gap-1.5">
              {categories.length === 0 ? (
                <span className="text-xs text-muted">No alert categories yet</span>
              ) : (
                categories.map((c) => (
                  <Chip key={c} tone="border-violet-500/40 bg-violet-500/10 text-violet-700 dark:text-violet-300">
                    {c}
                  </Chip>
                ))
              )}
            </div>
          </div>
          <div className="grid grid-cols-2 gap-2 text-center">
            <div className="rounded-lg border border-line bg-panel2 px-4 py-2.5">
              <div className="text-[11px] uppercase tracking-wide text-muted">Linked alerts</div>
              <div className="text-2xl font-semibold tabular-nums text-ink">{fmtNum(incident.alert_count)}</div>
            </div>
            <div className="rounded-lg border border-line bg-panel2 px-4 py-2.5">
              <div className="text-[11px] uppercase tracking-wide text-muted">Affected assets</div>
              <div className="text-2xl font-semibold tabular-nums text-ink">{fmtNum(assets.length)}</div>
            </div>
          </div>
        </div>
        <div className="border-t border-line p-4">
          <KeyValue
            columns={4}
            items={[
              { label: "Assigned to", value: incident.assigned_to || "Unassigned" },
              { label: "Created by", value: incident.created_by || "—" },
              { label: "Created", value: fmtDateTime(incident.created_at) },
              { label: "Last updated", value: `${fmtDateTime(incident.updated_at)} (${timeAgo(incident.updated_at)})` },
              { label: "Resolved at", value: incident.resolved_at ? fmtDateTime(incident.resolved_at) : "—" },
              { label: "Affected assets", value: assets.length ? <span className="mono break-all">{assets.join(", ")}</span> : "—" },
              { label: "Resolution summary", value: incident.resolution_summary || "—" },
              { label: "Timeline events", value: `${fmtNum(events.length)} recorded` },
            ]}
          />
        </div>
      </Panel>

      <div className="grid gap-4 xl:grid-cols-3">
        <div className="space-y-4 xl:col-span-2">
          {/* Workflow */}
          <Panel title="Response workflow" subtitle="Allowed transitions from the current state. Resolving or closing requires a resolution summary.">
            <div className="space-y-3">
              {actionError && <ErrorBox message={actionError} />}
              <div className="flex flex-wrap gap-2">
                {availableTransitions.length === 0 ? (
                  <span className="text-xs text-muted">No transitions available.</span>
                ) : (
                  availableTransitions.map((t) => (
                    <button
                      key={t}
                      type="button"
                      className={t === "closed" || t === "resolved" ? "btn btn-success btn-sm" : t === "open" ? "btn btn-sm" : "btn btn-primary btn-sm"}
                      disabled={busy}
                      onClick={() => changeStatus(t)}
                    >
                      Move to {humanize(t)}
                    </button>
                  ))
                )}
              </div>
              <div className="flex flex-wrap items-center gap-2 text-xs text-muted">
                {["open", "investigating", "contained", "resolved", "closed"].map((s, i) => (
                  <span key={s} className="flex items-center gap-2">
                    <span className={s === incident.status ? "font-semibold text-accent" : ""}>{humanize(s)}</span>
                    {i < 4 && <ArrowRight size={11} />}
                  </span>
                ))}
              </div>
              <InfoNote>
                Status changes, edits and links are recorded in the incident timeline and the system audit log. Alerts stay in their own triage workflow; closing an incident does not automatically close linked alerts.
              </InfoNote>
            </div>
          </Panel>

          {/* Linked alerts */}
          <Panel
            title={`Linked alerts (${alertsList.length})`}
            subtitle="Alerts grouped into this case"
            actions={
              <button type="button" className="btn btn-sm" onClick={() => setLinkOpen(true)}>
                <Link2 size={13} /> Link alerts
              </button>
            }
            bodyClassName="p-0"
          >
            {alertsList.length === 0 ? (
              <EmptyState icon={ShieldAlert} title="No alerts linked yet" className="py-8">
                Link alerts to capture evidence, affected assets and MITRE context in this case.
                <div className="mt-3">
                  <button type="button" className="btn btn-primary btn-sm" onClick={() => setLinkOpen(true)}>
                    <Link2 size={13} /> Link alerts
                  </button>
                </div>
              </EmptyState>
            ) : (
              <div className="table-wrap">
                <table className="tbl">
                  <thead>
                    <tr>
                      <th>Alert / category</th>
                      <th>Severity</th>
                      <th>Verdict</th>
                      <th>Status</th>
                      <th>Endpoints</th>
                      <th className="text-right">Risk</th>
                      <th />
                    </tr>
                  </thead>
                  <tbody>
                    {alertsList.map((a) => (
                      <tr key={a.id}>
                        <td>
                          <Link to={`/alerts/${a.id}`} className="link font-medium">
                            {a.category}
                          </Link>
                          <div className="mono text-muted">{a.id}</div>
                        </td>
                        <td>
                          <SeverityBadge severity={a.severity} />
                        </td>
                        <td>
                          <VerdictBadge verdict={a.verdict} />
                        </td>
                        <td>
                          <StatusBadge status={a.status} />
                        </td>
                        <td className="mono whitespace-nowrap">
                          {a.src_ip} → {a.dst_ip}:{a.dst_port}
                        </td>
                        <td className="text-right text-xs font-semibold tabular-nums" style={{ color: riskColor(Number(a.risk_score ?? 0)) }}>
                          {fmtNum(a.risk_score, 1)}
                        </td>
                        <td className="text-right">
                          <button type="button" className="btn btn-sm" disabled={busy} onClick={() => unlinkAlert(a.id)} title="Unlink this alert from the incident (the alert is kept)">
                            <Unlink size={12} /> Unlink
                          </button>
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            )}
          </Panel>

          {/* Recommendations and MITRE */}
          <div className="grid gap-4 lg:grid-cols-2">
            <Panel title="Recommendations" subtitle="Generated from linked alert categories; editable via “Edit case”">
              {recommendations.length === 0 ? (
                <p className="text-xs text-muted">No recommendations yet. Link an alert or add recommendations in “Edit case”.</p>
              ) : (
                <ol className="list-decimal space-y-2 pl-5 text-xs leading-relaxed text-ink/85">
                  {recommendations.map((r, i) => (
                    <li key={i}>{r}</li>
                  ))}
                </ol>
              )}
            </Panel>
            <Panel title="MITRE ATT&amp;CK context" subtitle="Contextual associations from linked alert categories — not attribution">
              {mitre.length === 0 ? (
                <p className="text-xs text-muted">No techniques associated with the linked alert categories.</p>
              ) : (
                <div className="space-y-2">
                  {mitre.map((m: any, i: number) => (
                    <div key={`${m.id ?? i}`} className="panel-2 p-2.5">
                      <div className="flex flex-wrap items-center gap-2">
                        <Chip tone="border-violet-500/40 bg-violet-500/10 text-violet-700 dark:text-violet-300">{m.id}</Chip>
                        <span className="text-xs font-semibold text-ink">{m.name}</span>
                        {m.url && (
                          <a href={m.url} target="_blank" rel="noreferrer noopener" className="link ml-auto inline-flex items-center gap-1 text-[11px]">
                            ATT&amp;CK <ExternalLink size={11} />
                          </a>
                        )}
                      </div>
                      {m.tactic && (
                        <div className="mt-0.5 text-[11px] text-muted">
                          Tactic: {m.tactic}
                          {m.tactic_id ? ` (${m.tactic_id})` : ""}
                        </div>
                      )}
                      {m.justification && <p className="mt-1 text-[11px] leading-relaxed text-muted">{m.justification}</p>}
                    </div>
                  ))}
                </div>
              )}
            </Panel>
          </div>

          {/* Notes */}
          <Panel title={`Investigation notes (${notes.length})`} subtitle="Running record of findings and decisions">
            <div className="space-y-3">
              <div className="flex flex-col gap-2 sm:flex-row">
                <textarea
                  className="input min-h-[64px] flex-1"
                  maxLength={4000}
                  placeholder="Add an investigation note (findings, evidence validated, actions taken)…"
                  value={note}
                  onChange={(e) => setNote(e.target.value)}
                  aria-label="Incident note"
                />
                <button type="button" className="btn btn-primary self-start sm:self-stretch" onClick={addNote} disabled={busy || !note.trim()}>
                  <MessageSquarePlus size={14} /> Add note
                </button>
              </div>
              {notes.length === 0 ? (
                <p className="text-xs text-muted">No notes yet.</p>
              ) : (
                <ul className="space-y-2">
                  {notes.map((n: any) => (
                    <li key={n.id} className="panel-2 p-3">
                      <div className="flex flex-wrap items-center gap-2 text-xs">
                        <span className="font-semibold text-ink">{n.author}</span>
                        <span className="ml-auto text-[11px] text-muted">{fmtDateTime(n.created_at)}</span>
                      </div>
                      <p className="mt-1 whitespace-pre-wrap break-words text-sm leading-relaxed text-ink/90">{n.note}</p>
                    </li>
                  ))}
                </ul>
              )}
            </div>
          </Panel>
        </div>

        {/* Timeline */}
        <div className="space-y-4">
          <Panel title="Case timeline" subtitle="Every change, link and note, oldest first">
            {events.length === 0 ? (
              <p className="text-xs text-muted">No timeline events.</p>
            ) : (
              <ol className="relative ml-2 space-y-4 border-l border-line pl-4">
                {events.map((e: any) => (
                  <li key={e.id} className="relative">
                    <span className="absolute -left-[22px] top-1 grid h-3.5 w-3.5 place-items-center rounded-full border border-accent/50 bg-panel">
                      <span className="h-1.5 w-1.5 rounded-full bg-accent" />
                    </span>
                    <div className="flex flex-wrap items-center gap-2">
                      <Chip tone="border-line bg-raised text-muted">{titleCase(e.event_type)}</Chip>
                      <span className="text-[11px] text-muted">{fmtDateTime(e.timestamp)}</span>
                    </div>
                    <p className="mt-1 break-words text-xs leading-relaxed text-ink/85">{e.message}</p>
                    {e.actor && <div className="mt-0.5 text-[11px] text-muted">by {e.actor}</div>}
                  </li>
                ))}
              </ol>
            )}
          </Panel>

          <Panel title="Quick links">
            <div className="flex flex-col gap-2">
              <Link to={`/alerts?search=${encodeURIComponent(String(incident.id))}`} className="btn btn-sm justify-start">
                <ShieldAlert size={13} /> Search alerts
              </Link>
              <Link to="/traffic" className="btn btn-sm justify-start">
                <ListChecks size={13} /> Traffic Monitor
              </Link>
              <button type="button" className="btn btn-sm justify-start" onClick={() => setLinkOpen(true)}>
                <Users size={13} /> Link more alerts
              </button>
            </div>
          </Panel>
        </div>
      </div>

      <EditIncidentModal
        open={editOpen}
        incident={incident}
        onClose={() => setEditOpen(false)}
        onUpdated={() => {
          setEditOpen(false);
          reload();
        }}
      />
      <LinkAlertsModal
        open={linkOpen}
        incidentId={String(incident.id)}
        linkedIds={linkedIds}
        onClose={() => setLinkOpen(false)}
        onLinked={(count) => {
          setLinkOpen(false);
          if (count > 0) toast.success(`Linked ${count} alert(s) to the incident.`);
          reload();
        }}
      />

      <Modal
        open={deleteOpen}
        onClose={() => setDeleteOpen(false)}
        title="Delete incident?"
        footer={
          <>
            <button type="button" className="btn" onClick={() => setDeleteOpen(false)} disabled={busy}>
              Cancel
            </button>
            <button type="button" className="btn btn-danger" onClick={deleteIncident} disabled={busy}>
              {busy ? "Deleting…" : "Delete incident"}
            </button>
          </>
        }
      >
        <div className="space-y-3 text-sm text-ink/85">
          <p>
            This permanently deletes case <span className="mono">{incident.id}</span> — <strong>{incident.title}</strong> — including its notes and timeline.
          </p>
          <InfoNote>Linked alerts, flows and reports are not deleted. This action cannot be undone and is recorded in the audit log.</InfoNote>
        </div>
      </Modal>
    </div>
  );
}

function EditIncidentModal({
  open,
  incident,
  onClose,
  onUpdated,
}: {
  open: boolean;
  incident: any;
  onClose: () => void;
  onUpdated: () => void;
}) {
  const toast = useToast();
  const [title, setTitle] = useState("");
  const [description, setDescription] = useState("");
  const [severity, setSeverity] = useState("medium");
  const [status, setStatus] = useState("open");
  const [assignedTo, setAssignedTo] = useState("");
  const [resolution, setResolution] = useState("");
  const [recommendations, setRecommendations] = useState("");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    if (!open) return;
    setTitle(String(incident.title ?? ""));
    setDescription(String(incident.description ?? ""));
    setSeverity(String(incident.severity ?? "medium"));
    setStatus(String(incident.status ?? "open"));
    setAssignedTo(String(incident.assigned_to ?? ""));
    setResolution(String(incident.resolution_summary ?? ""));
    setRecommendations(asArray<string>(incident.recommendations).join("\n"));
    setError(null);
  }, [open, incident]);

  const transitions: string[] = [String(incident.status ?? "open"), ...asArray<string>(incident.available_transitions)];
  const statusChanged = status !== String(incident.status ?? "open");

  async function save() {
    if (title.trim().length < 3) {
      setError("Title must be between 3 and 200 characters.");
      return;
    }
    if (statusChanged && (status === "resolved" || status === "closed") && !resolution.trim()) {
      setError("Add a resolution summary before resolving or closing the incident.");
      return;
    }
    setBusy(true);
    setError(null);
    try {
      const body: Record<string, unknown> = {
        title: title.trim(),
        description: description.trim() || null,
        severity,
        assigned_to: assignedTo.trim() || null,
        resolution_summary: resolution.trim() || null,
        recommendations: recommendations
          .split("\n")
          .map((r) => r.trim())
          .filter(Boolean),
      };
      if (statusChanged) body.status = status;
      await api(`/incidents/${incident.id}`, { method: "PATCH", body });
      toast.success("Incident updated.");
      onUpdated();
    } catch (err) {
      setError(errorMessage(err));
    } finally {
      setBusy(false);
    }
  }

  return (
    <Modal
      open={open}
      onClose={onClose}
      wide
      title={`Edit case ${incident.id}`}
      footer={
        <>
          <button type="button" className="btn" onClick={onClose} disabled={busy}>
            Cancel
          </button>
          <button type="button" className="btn btn-primary" onClick={save} disabled={busy}>
            {busy ? "Saving…" : "Save changes"}
          </button>
        </>
      }
    >
      <div className="space-y-3">
        {error && <ErrorBox message={error} />}
        <Field label="Title" htmlFor="edit-incident-title">
          <input id="edit-incident-title" className="input" maxLength={200} value={title} onChange={(e) => setTitle(e.target.value)} />
        </Field>
        <Field label="Description" htmlFor="edit-incident-description">
          <textarea id="edit-incident-description" className="input min-h-[90px]" maxLength={5000} value={description} onChange={(e) => setDescription(e.target.value)} />
        </Field>
        <div className="grid gap-3 sm:grid-cols-3">
          <Field label="Severity" htmlFor="edit-incident-severity">
            <select id="edit-incident-severity" className="input" value={severity} onChange={(e) => setSeverity(e.target.value)}>
              {["low", "medium", "high", "critical"].map((s) => (
                <option key={s} value={s}>
                  {titleCase(s)}
                </option>
              ))}
            </select>
          </Field>
          <Field label="Status" htmlFor="edit-incident-status" hint="Only valid transitions are offered.">
            <select id="edit-incident-status" className="input" value={status} onChange={(e) => setStatus(e.target.value)}>
              {transitions.map((s) => (
                <option key={s} value={s}>
                  {humanize(s)}
                  {s === incident.status ? " (current)" : ""}
                </option>
              ))}
            </select>
          </Field>
          <Field label="Assigned to" htmlFor="edit-incident-assignee">
            <input id="edit-incident-assignee" className="input" maxLength={64} value={assignedTo} onChange={(e) => setAssignedTo(e.target.value)} placeholder="username" />
          </Field>
        </div>
        <Field label="Resolution summary" htmlFor="edit-incident-resolution" hint="Required before moving an incident to resolved or closed.">
          <textarea id="edit-incident-resolution" className="input min-h-[80px]" maxLength={5000} value={resolution} onChange={(e) => setResolution(e.target.value)} placeholder="Root cause, containment, remediation and verification…" />
        </Field>
        <Field label="Recommendations (one per line)" htmlFor="edit-incident-recommendations" hint="Up to 30 items. Auto-generated from linked alert categories; edit freely.">
          <textarea id="edit-incident-recommendations" className="input min-h-[120px] font-mono text-xs" value={recommendations} onChange={(e) => setRecommendations(e.target.value)} />
        </Field>
      </div>
    </Modal>
  );
}

function LinkAlertsModal({
  open,
  incidentId,
  linkedIds,
  onClose,
  onLinked,
}: {
  open: boolean;
  incidentId: string;
  linkedIds: Set<string>;
  onClose: () => void;
  onLinked: (count: number) => void;
}) {
  const [search, setSearch] = useState("");
  const debounced = useDebounced(search, 300);
  const [selected, setSelected] = useState<Set<string>>(new Set());
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    if (open) {
      setSearch("");
      setSelected(new Set());
      setError(null);
    }
  }, [open]);

  const { data, error: loadError, loading, reload } = useApi(
    (signal) =>
      api("/alerts", {
        signal,
        params: { search: debounced.trim() || undefined, page_size: 25, sort: "last_seen_at", order: "desc" },
      }),
    [debounced, open],
    { enabled: open },
  );
  const candidates: any[] = asArray(data?.items).filter((a: any) => !linkedIds.has(String(a.id)));

  const toggle = (id: string) => {
    setSelected((prev) => {
      const next = new Set(prev);
      if (next.has(id)) next.delete(id);
      else next.add(id);
      return next;
    });
  };

  async function link() {
    if (selected.size === 0) return;
    setBusy(true);
    setError(null);
    try {
      await api(`/incidents/${incidentId}/alerts`, { method: "POST", body: { alert_ids: Array.from(selected) } });
      onLinked(selected.size);
    } catch (err) {
      setError(errorMessage(err));
    } finally {
      setBusy(false);
    }
  }

  return (
    <Modal
      open={open}
      onClose={onClose}
      wide
      title="Link alerts to incident"
      footer={
        <>
          <span className="mr-auto self-center text-xs text-muted">{selected.size} selected</span>
          <button type="button" className="btn" onClick={onClose} disabled={busy}>
            Cancel
          </button>
          <button type="button" className="btn btn-primary" onClick={link} disabled={busy || selected.size === 0}>
            <Link2 size={14} /> {busy ? "Linking…" : `Link ${selected.size || ""} alert${selected.size === 1 ? "" : "s"}`}
          </button>
        </>
      }
    >
      <div className="space-y-3">
        {error && <ErrorBox message={error} />}
        <Field label="Search alerts" htmlFor="link-alert-search" hint="Already linked alerts are hidden. Showing the 25 most recent matches.">
          <input id="link-alert-search" className="input" placeholder="IP, category, alert id, port…" value={search} onChange={(e) => setSearch(e.target.value)} autoFocus />
        </Field>
        {loadError && <ErrorBox message={loadError} onRetry={reload} />}
        {loading && !data && <Loading label="Searching alerts…" />}
        {data && candidates.length === 0 && (
          <EmptyState icon={ShieldAlert} title="No alerts to link" className="py-6">
            {search.trim() ? "No alerts match this search (or they are already linked)." : "There are no unlinked alerts. Run a simulation or analyze a dataset first."}
          </EmptyState>
        )}
        {candidates.length > 0 && (
          <div className="max-h-[46vh] space-y-1.5 overflow-y-auto pr-1">
            {candidates.map((a) => {
              const checked = selected.has(String(a.id));
              return (
                <label
                  key={a.id}
                  className={`flex cursor-pointer items-start gap-3 rounded-lg border px-3 py-2 transition-colors ${checked ? "border-accent/60 bg-accent/10" : "border-line bg-panel2 hover:border-accent/30"}`}
                >
                  <input type="checkbox" className="mt-1 h-4 w-4 accent-sky-500" checked={checked} onChange={() => toggle(String(a.id))} />
                  <span className="min-w-0 flex-1">
                    <span className="flex flex-wrap items-center gap-1.5">
                      <span className="text-sm font-semibold text-ink">{a.category}</span>
                      <SeverityBadge severity={a.severity} />
                      <StatusBadge status={a.status} />
                      <span className="mono text-muted">{a.id}</span>
                    </span>
                    <span className="mono mt-0.5 block truncate text-[11px] text-muted">
                      {a.src_ip} → {a.dst_ip}:{a.dst_port} · risk {fmtNum(a.risk_score, 1)} · {fmtNum(a.occurrence_count)} occurrence(s)
                    </span>
                  </span>
                </label>
              );
            })}
          </div>
        )}
        <div className="flex items-center gap-2 text-[11px] text-muted">
          <FilePlus2 size={12} /> Linking keeps the alert's own triage state unchanged.
        </div>
      </div>
    </Modal>
  );
}
