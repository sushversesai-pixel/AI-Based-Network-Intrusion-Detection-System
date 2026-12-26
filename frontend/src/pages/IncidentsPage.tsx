import { useMemo, useState } from "react";
import { useNavigate } from "react-router-dom";
import { FilePlus2, FilterX, FolderKanban, FolderOpen, RefreshCw, Search, ShieldCheck } from "lucide-react";
import { api, errorMessage } from "../lib/api";
import { useApi, useDebounced } from "../lib/hooks";
import { asArray, asRecord, fmtDateTime, fmtNum, timeAgo, titleCase } from "../lib/format";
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
  SeverityBadge,
  StatCard,
  StatusBadge,
  Toggle,
} from "../components/ui";

const STATUS_OPTIONS = ["open", "investigating", "contained", "resolved", "closed"];
const SEVERITY_OPTIONS = ["critical", "high", "medium", "low"];

function humanize(s: string): string {
  return s.replace(/_/g, " ").replace(/\b\w/g, (c) => c.toUpperCase());
}

export function IncidentsPage() {
  const navigate = useNavigate();
  const [search, setSearch] = useState("");
  const debouncedSearch = useDebounced(search, 350);
  const [status, setStatus] = useState("");
  const [severity, setSeverity] = useState("");
  const [openOnly, setOpenOnly] = useState(false);
  const [page, setPage] = useState(1);
  const [pageSize, setPageSize] = useState(25);
  const [createOpen, setCreateOpen] = useState(false);

  const params = useMemo(
    () => ({
      search: debouncedSearch.trim() || undefined,
      status: status || undefined,
      severity: severity || undefined,
      open_only: openOnly || undefined,
      page,
      page_size: pageSize,
    }),
    [debouncedSearch, status, severity, openOnly, page, pageSize],
  );
  const sseVersion = useSseVersion(["incidents", "alerts"]);
  const pollMs = usePollMs(8000, 45000);
  const summary = useApi((signal) => api("/incidents/summary", { signal }), [sseVersion], { intervalMs: pollMs });
  const list = useApi((signal) => api("/incidents", { signal, params }), [JSON.stringify(params), sseVersion], { intervalMs: pollMs });

  const items: any[] = asArray(list.data?.items);
  const total = Number(list.data?.total ?? 0);
  const sum = asRecord(summary.data);
  const anyFilter = Boolean(search || status || severity || openOnly);

  const reset = () => {
    setSearch("");
    setStatus("");
    setSeverity("");
    setOpenOnly(false);
    setPage(1);
  };

  return (
    <div className="space-y-4">
      <div className="flex flex-wrap items-end justify-between gap-3">
        <div>
          <h1 className="text-xl font-semibold text-ink">Incident Center</h1>
          <p className="mt-1 max-w-3xl text-sm text-muted">
            Track investigations from alert to resolution. Incidents group related alerts, record notes and a timeline, carry recommendations and MITRE ATT&amp;CK context, and require a resolution summary before closing.
          </p>
        </div>
        <div className="flex flex-wrap gap-2">
          <button type="button" className="btn btn-sm" onClick={() => { list.reload(); summary.reload(); }} disabled={list.loading}>
            <RefreshCw size={13} className={list.loading ? "animate-spin" : ""} /> Refresh
          </button>
          <button type="button" className="btn btn-primary btn-sm" onClick={() => setCreateOpen(true)}>
            <FilePlus2 size={14} /> New incident
          </button>
        </div>
      </div>

      <div className="grid gap-3 sm:grid-cols-2 xl:grid-cols-4">
        <StatCard
          label="Active incidents"
          value={fmtNum(sum.open_total ?? 0)}
          sub={`Open ${fmtNum(sum.open ?? 0)} · Investigating ${fmtNum(sum.investigating ?? 0)} · Contained ${fmtNum(sum.contained ?? 0)}`}
          icon={FolderOpen}
          iconClass="text-amber-500"
        />
        <StatCard label="Open" value={fmtNum(sum.open ?? 0)} sub="Newly created, not yet being investigated" icon={FolderKanban} iconClass="text-sky-500" />
        <StatCard
          label="Investigating / contained"
          value={fmtNum((Number(sum.investigating ?? 0) || 0) + (Number(sum.contained ?? 0) || 0))}
          sub="Work in progress or containment applied"
          icon={FolderKanban}
          iconClass="text-violet-500"
        />
        <StatCard
          label="Resolved / closed"
          value={fmtNum((Number(sum.resolved ?? 0) || 0) + (Number(sum.closed ?? 0) || 0))}
          sub={`Resolved ${fmtNum(sum.resolved ?? 0)} · Closed ${fmtNum(sum.closed ?? 0)} · Total ${fmtNum(sum.total ?? 0)}`}
          icon={ShieldCheck}
          iconClass="text-emerald-500"
        />
      </div>

      <Panel title="Filters">
        <div className="grid gap-3 sm:grid-cols-2 lg:grid-cols-5">
          <Field label="Search" htmlFor="incidents-search" className="lg:col-span-2">
            <div className="relative">
              <Search size={14} className="pointer-events-none absolute left-2.5 top-1/2 -translate-y-1/2 text-muted" />
              <input
                id="incidents-search"
                className="input pl-8"
                placeholder="Incident id, title, description…"
                value={search}
                onChange={(e) => {
                  setSearch(e.target.value);
                  setPage(1);
                }}
              />
            </div>
          </Field>
          <Field label="Status" htmlFor="incidents-status">
            <select id="incidents-status" className="input" value={status} onChange={(e) => { setStatus(e.target.value); setPage(1); }}>
              <option value="">All statuses</option>
              {STATUS_OPTIONS.map((s) => (
                <option key={s} value={s}>
                  {humanize(s)}
                </option>
              ))}
            </select>
          </Field>
          <Field label="Severity" htmlFor="incidents-severity">
            <select id="incidents-severity" className="input" value={severity} onChange={(e) => { setSeverity(e.target.value); setPage(1); }}>
              <option value="">All severities</option>
              {SEVERITY_OPTIONS.map((s) => (
                <option key={s} value={s}>
                  {humanize(s)}
                </option>
              ))}
            </select>
          </Field>
          <Field label="Rows per page" htmlFor="incidents-page-size">
            <select id="incidents-page-size" className="input" value={pageSize} onChange={(e) => { setPageSize(Number(e.target.value)); setPage(1); }}>
              {[10, 25, 50, 100].map((n) => (
                <option key={n} value={n}>
                  {n}
                </option>
              ))}
            </select>
          </Field>
          <div className="flex items-end gap-2 sm:col-span-2 lg:col-span-3">
            <label className="flex cursor-pointer items-center gap-2 text-sm text-ink">
              <Toggle checked={openOnly} onChange={(v) => { setOpenOnly(v); setPage(1); }} label="Active incidents only" />
              Active incidents only (open, investigating, contained)
            </label>
            <button type="button" className="btn ml-auto" onClick={reset} disabled={!anyFilter}>
              <FilterX size={14} /> Reset
            </button>
          </div>
        </div>
      </Panel>

      <Panel
        title={
          <span className="flex flex-wrap items-center gap-2">
            Incidents <Chip>{fmtNum(total)} matching</Chip>
          </span>
        }
        bodyClassName="p-0"
      >
        {list.error && !list.data && (
          <div className="p-4">
            <ErrorBox message={list.error} onRetry={list.reload} />
          </div>
        )}
        {list.loading && !list.data && <Loading label="Loading incidents…" />}
        {list.data && items.length === 0 && (
          <EmptyState icon={FolderKanban} title="No incidents match">
            {anyFilter ? (
              "Adjust or reset the filters."
            ) : (
              <>
                Create an incident manually or open an alert and choose <strong>Create incident from alert</strong> to preserve its evidence and investigation steps.
              </>
            )}
          </EmptyState>
        )}
        {list.data && items.length > 0 && (
          <>
            <div className="table-wrap">
              <table className="tbl">
                <thead>
                  <tr>
                    <th>Incident</th>
                    <th>Severity</th>
                    <th>Status</th>
                    <th className="text-right">Alerts</th>
                    <th>Categories / affected assets</th>
                    <th>Assigned</th>
                    <th>Updated</th>
                  </tr>
                </thead>
                <tbody>
                  {items.map((inc) => (
                    <tr key={inc.id} className="cursor-pointer" onClick={() => navigate(`/incidents/${inc.id}`)}>
                      <td>
                        <div className="font-semibold text-ink">{inc.title}</div>
                        <div className="mono text-muted">{inc.id} · created {fmtDateTime(inc.created_at)}</div>
                      </td>
                      <td>
                        <SeverityBadge severity={inc.severity} />
                      </td>
                      <td>
                        <StatusBadge status={inc.status} />
                      </td>
                      <td className="text-right text-sm font-semibold tabular-nums">{fmtNum(inc.alert_count)}</td>
                      <td className="max-w-xs">
                        <div className="flex flex-wrap gap-1">
                          {asArray<string>(inc.categories).length === 0 ? (
                            <span className="text-xs text-muted">No linked alert categories</span>
                          ) : (
                            asArray<string>(inc.categories).slice(0, 4).map((c) => (
                              <Chip key={c} tone="border-violet-500/40 bg-violet-500/10 text-violet-700 dark:text-violet-300">
                                {c}
                              </Chip>
                            ))
                          )}
                        </div>
                        {asArray<string>(inc.affected_assets).length > 0 && (
                          <div className="mono mt-1 truncate text-[11px] text-muted" title={asArray<string>(inc.affected_assets).join(", ")}>
                            {asArray<string>(inc.affected_assets).slice(0, 4).join(", ")}
                            {asArray<string>(inc.affected_assets).length > 4 ? ` +${asArray<string>(inc.affected_assets).length - 4}` : ""}
                          </div>
                        )}
                      </td>
                      <td className="whitespace-nowrap text-xs text-muted">{inc.assigned_to || "Unassigned"}</td>
                      <td className="whitespace-nowrap text-xs text-muted" title={fmtDateTime(inc.updated_at)}>
                        {timeAgo(inc.updated_at)}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
            <Pagination page={Number(list.data.page)} pageSize={Number(list.data.page_size)} total={total} onPage={setPage} />
          </>
        )}
      </Panel>

      <InfoNote>
        Analysts and administrators can create and update incidents. Deleting an incident (available on the incident detail page) removes the case file only; linked alerts and flows remain in the system.
      </InfoNote>

      <CreateIncidentModal
        open={createOpen}
        onClose={() => setCreateOpen(false)}
        onCreated={(id) => {
          setCreateOpen(false);
          navigate(`/incidents/${id}`);
        }}
      />
    </div>
  );
}

function CreateIncidentModal({ open, onClose, onCreated }: { open: boolean; onClose: () => void; onCreated: (id: string) => void }) {
  const toast = useToast();
  const [title, setTitle] = useState("");
  const [description, setDescription] = useState("");
  const [severity, setSeverity] = useState("medium");
  const [assignedTo, setAssignedTo] = useState("");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const submit = async () => {
    if (title.trim().length < 3) {
      setError("Title must be at least 3 characters long.");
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
          alert_ids: [],
          assigned_to: assignedTo.trim() || null,
        },
      });
      toast.success(`Incident ${resp.incident.id} created. Link alerts from the incident page.`);
      setTitle("");
      setDescription("");
      setSeverity("medium");
      setAssignedTo("");
      onCreated(resp.incident.id);
    } catch (err) {
      setError(errorMessage(err));
    } finally {
      setBusy(false);
    }
  };

  return (
    <Modal
      open={open}
      onClose={onClose}
      title="New incident"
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
        <Field label="Title" htmlFor="new-incident-title">
          <input id="new-incident-title" className="input" maxLength={200} value={title} onChange={(e) => setTitle(e.target.value)} placeholder="e.g. Suspected port scan against DMZ web tier" autoFocus />
        </Field>
        <Field label="Description (optional)" htmlFor="new-incident-description">
          <textarea id="new-incident-description" className="input min-h-[100px]" maxLength={5000} value={description} onChange={(e) => setDescription(e.target.value)} placeholder="What was observed, scope, initial hypothesis…" />
        </Field>
        <div className="grid gap-3 sm:grid-cols-2">
          <Field label="Severity" htmlFor="new-incident-severity">
            <select id="new-incident-severity" className="input" value={severity} onChange={(e) => setSeverity(e.target.value)}>
              {["low", "medium", "high", "critical"].map((s) => (
                <option key={s} value={s}>
                  {titleCase(s)}
                </option>
              ))}
            </select>
          </Field>
          <Field label="Assigned to (optional)" htmlFor="new-incident-assignee" hint="Defaults to you.">
            <input id="new-incident-assignee" className="input" maxLength={64} value={assignedTo} onChange={(e) => setAssignedTo(e.target.value)} placeholder="username" />
          </Field>
        </div>
        <InfoNote>You can link alerts to this incident after it is created. Recommendations are generated automatically from linked alert categories.</InfoNote>
      </div>
    </Modal>
  );
}
