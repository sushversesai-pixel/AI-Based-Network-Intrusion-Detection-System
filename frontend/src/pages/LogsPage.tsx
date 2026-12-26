import { useEffect, useMemo, useState } from "react";
import {
  Activity,
  AlertTriangle,
  Bug,
  FilterX,
  Radio,
  RefreshCw,
  ScrollText,
  Search,
  WifiOff,
} from "lucide-react";
import { api } from "../lib/api";
import { useApi, useDebounced } from "../lib/hooks";
import { asArray, asRecord, fmtCell, fmtDateTime, fmtNum, timeAgo, titleCase } from "../lib/format";
import { useAuth } from "../context/AuthContext";
import { useEvents, usePollMs, type StreamEvent } from "../context/EventsContext";
import {
  BoolChip,
  Chip,
  EmptyState,
  ErrorBox,
  Field,
  InfoNote,
  Loading,
  Pagination,
  Panel,
  StatCard,
  Tabs,
} from "../components/ui";

type LogTab = "audit" | "errors" | "stream";

const LEVELS = ["info", "warning", "error"];
const HOUR_OPTIONS = [
  { value: "", label: "All time" },
  { value: "1", label: "Last hour" },
  { value: "24", label: "Last 24 hours" },
  { value: "168", label: "Last 7 days" },
  { value: "720", label: "Last 30 days" },
];

function levelTone(level: string): string {
  if (level === "error") return "border-rose-500/40 bg-rose-500/10 text-rose-700 dark:text-rose-300";
  if (level === "warning") return "border-amber-500/40 bg-amber-500/10 text-amber-700 dark:text-amber-300";
  return "border-sky-500/40 bg-sky-500/10 text-sky-700 dark:text-sky-300";
}

function eventTone(type: string): string {
  if (type === "alerts" || type === "capture") return "border-rose-500/40 bg-rose-500/10 text-rose-700 dark:text-rose-300";
  if (type === "incidents" || type === "training" || type === "models") return "border-violet-500/40 bg-violet-500/10 text-violet-700 dark:text-violet-300";
  if (type === "flows" || type === "simulation") return "border-sky-500/40 bg-sky-500/10 text-sky-700 dark:text-sky-300";
  return "border-line bg-raised text-muted";
}

export function LogsPage() {
  const { isAdmin, user } = useAuth();
  const sse = useEvents();
  const subscribe = sse.subscribe;
  const [tab, setTab] = useState<LogTab>("audit");

  // Audit filters
  const [search, setSearch] = useState("");
  const debouncedSearch = useDebounced(search, 350);
  const [username, setUsername] = useState("");
  const debouncedUser = useDebounced(username, 350);
  const [action, setAction] = useState("");
  const [level, setLevel] = useState("");
  const [hours, setHours] = useState("24");
  const [page, setPage] = useState(1);
  const [pageSize, setPageSize] = useState(50);
  const [expandedId, setExpandedId] = useState<number | null>(null);

  // Stream buffer (client-side, resets on reload)
  const [streamEvents, setStreamEvents] = useState<StreamEvent[]>([]);
  useEffect(() => {
    return subscribe("*", (event) => {
      setStreamEvents((prev) => [event, ...prev].slice(0, 120));
    });
  }, [subscribe]);

  const auditParams = useMemo(
    () => ({
      search: debouncedSearch.trim() || undefined,
      user: debouncedUser.trim() || undefined,
      action: action || undefined,
      level: level || undefined,
      hours: hours || undefined,
      page,
      page_size: pageSize,
    }),
    [debouncedSearch, debouncedUser, action, level, hours, page, pageSize],
  );
  const pollMs = usePollMs(6000, 25000);
  const auditApi = useApi((signal) => api("/logs/audit", { signal, params: auditParams }), [JSON.stringify(auditParams)], {
    intervalMs: pollMs,
  });
  const errorsApi = useApi((signal) => api("/logs/errors", { signal }), [sse.lastEventAt ?? 0, tab], {
    enabled: isAdmin,
    intervalMs: tab === "errors" ? 8000 : 0,
  });

  const items: any[] = asArray(auditApi.data?.items);
  const total = Number(auditApi.data?.total ?? 0);
  const actions: string[] = asArray<string>(auditApi.data?.actions);
  const errors: any[] = asArray(errorsApi.data?.items);
  const anyFilter = Boolean(search || username || action || level || hours !== "24");

  const resetFilters = () => {
    setSearch("");
    setUsername("");
    setAction("");
    setLevel("");
    setHours("24");
    setPage(1);
  };

  const warningCount = items.filter((i) => i.level === "warning").length;
  const errorCount = items.filter((i) => i.level === "error").length;

  return (
    <div className="space-y-4">
      <div className="flex flex-wrap items-end justify-between gap-3">
        <div>
          <h1 className="text-xl font-semibold text-ink">System Logs</h1>
          <p className="mt-1 max-w-4xl text-sm text-muted">
            The audit trail records authentication, administrative changes, detections, triage actions and report activity. Server error logs and the live event stream help you verify that the backend and real-time updates are healthy.
          </p>
        </div>
        <button
          type="button"
          className="btn btn-sm"
          onClick={() => {
            auditApi.reload();
            if (isAdmin) errorsApi.reload();
          }}
          disabled={auditApi.loading}
        >
          <RefreshCw size={13} className={auditApi.loading ? "animate-spin" : ""} /> Refresh
        </button>
      </div>

      <div className="grid gap-3 sm:grid-cols-2 xl:grid-cols-4">
        <StatCard label="Audit entries in view" value={fmtNum(items.length)} sub={`${fmtNum(total)} entries match the current filters`} icon={ScrollText} iconClass="text-accent" />
        <StatCard label="Warnings / errors on this page" value={`${fmtNum(warningCount)} / ${fmtNum(errorCount)}`} sub="From the audit rows currently displayed" icon={AlertTriangle} iconClass={errorCount > 0 ? "text-rose-500" : "text-amber-500"} />
        <StatCard
          label="Real-time event stream (SSE)"
          value={sse.connected ? "Connected" : "Disconnected"}
          sub={sse.connected ? "Server-sent events are arriving; pages refresh automatically. Slow polling remains as a safety net." : "The stream is not connected right now; pages fall back to polling the REST API."}
          icon={sse.connected ? Radio : WifiOff}
          iconClass={sse.connected ? "text-emerald-500" : "text-amber-500"}
        />
        <StatCard
          label="Last stream event"
          value={sse.lastEventAt ? timeAgo(sse.lastEventAt) : "—"}
          sub={sse.lastEvent ? `Type: ${sse.lastEvent.type}` : "No event received since this page loaded"}
          icon={Activity}
          iconClass="text-violet-500"
        />
      </div>

      <Tabs
        value={tab}
        onChange={setTab}
        tabs={[
          { key: "audit", label: <span className="inline-flex items-center gap-1.5"><ScrollText size={13} /> Audit trail</span> },
          { key: "stream", label: <span className="inline-flex items-center gap-1.5"><Radio size={13} /> Live event stream{sse.connected ? "" : " (offline)"}</span> },
          { key: "errors", label: <span className="inline-flex items-center gap-1.5"><Bug size={13} /> Server errors {isAdmin ? `(${errors.length})` : "(admin)"}</span> },
        ]}
      />

      {tab === "audit" && (
        <>
          <Panel title="Filter audit trail" subtitle="Filters are applied by the backend. Search matches action, entity type, entity id and user.">
            <div className="grid gap-3 sm:grid-cols-2 lg:grid-cols-6">
              <Field label="Search" htmlFor="audit-search" className="lg:col-span-2">
                <div className="relative">
                  <Search size={14} className="pointer-events-none absolute left-2.5 top-1/2 -translate-y-1/2 text-muted" />
                  <input
                    id="audit-search"
                    className="input pl-8"
                    placeholder="action, entity, user…"
                    value={search}
                    onChange={(e) => {
                      setSearch(e.target.value);
                      setPage(1);
                    }}
                  />
                </div>
              </Field>
              <Field label="Action" htmlFor="audit-action">
                <select id="audit-action" className="input" value={action} onChange={(e) => { setAction(e.target.value); setPage(1); }}>
                  <option value="">All actions</option>
                  {actions.map((a) => (
                    <option key={a} value={a}>
                      {a}
                    </option>
                  ))}
                </select>
              </Field>
              <Field label="Level" htmlFor="audit-level">
                <select id="audit-level" className="input" value={level} onChange={(e) => { setLevel(e.target.value); setPage(1); }}>
                  <option value="">All levels</option>
                  {LEVELS.map((l) => (
                    <option key={l} value={l}>
                      {titleCase(l)}
                    </option>
                  ))}
                </select>
              </Field>
              <Field label="User" htmlFor="audit-user">
                <input id="audit-user" className="input" placeholder="exact username" value={username} onChange={(e) => { setUsername(e.target.value); setPage(1); }} />
              </Field>
              <Field label="Time window" htmlFor="audit-hours">
                <select id="audit-hours" className="input" value={hours} onChange={(e) => { setHours(e.target.value); setPage(1); }}>
                  {HOUR_OPTIONS.map((h) => (
                    <option key={h.value} value={h.value}>
                      {h.label}
                    </option>
                  ))}
                </select>
              </Field>
            </div>
            <div className="mt-3 flex flex-wrap items-center gap-2">
              <label className="flex items-center gap-2 text-xs text-muted">
                Rows per page
                <select
                  className="input w-auto py-1 text-xs"
                  value={pageSize}
                  onChange={(e) => {
                    setPageSize(Number(e.target.value));
                    setPage(1);
                  }}
                >
                  {[25, 50, 100, 200].map((n) => (
                    <option key={n} value={n}>
                      {n}
                    </option>
                  ))}
                </select>
              </label>
              <button type="button" className="btn btn-sm ml-auto" onClick={resetFilters} disabled={!anyFilter}>
                <FilterX size={13} /> Reset filters
              </button>
            </div>
          </Panel>

          <Panel
            title={
              <span className="flex flex-wrap items-center gap-2">
                Audit entries <Chip>{fmtNum(total)} matching</Chip>
              </span>
            }
            subtitle="Newest first. Click a row to expand its stored detail object."
            bodyClassName="p-0"
          >
            {auditApi.error && !auditApi.data && (
              <div className="p-4">
                <ErrorBox message={auditApi.error} onRetry={auditApi.reload} />
              </div>
            )}
            {auditApi.loading && !auditApi.data && <Loading label="Loading audit trail…" />}
            {auditApi.data && items.length === 0 && (
              <EmptyState icon={ScrollText} title="No audit entries match">
                {anyFilter ? "Adjust or reset the filters to see more events." : "Audit activity will appear here as users sign in and operate the system."}
              </EmptyState>
            )}
            {items.length > 0 && (
              <>
                <div className="table-wrap">
                  <table className="tbl">
                    <thead>
                      <tr>
                        <th>Timestamp</th>
                        <th>Level</th>
                        <th>Action</th>
                        <th>User</th>
                        <th>Entity</th>
                        <th>IP</th>
                        <th>Detail</th>
                      </tr>
                    </thead>
                    <tbody>
                      {items.map((row) => {
                        const detailKeys = Object.keys(asRecord(row.detail));
                        const open = expandedId === row.id;
                        return (
                          <tr key={row.id} className="cursor-pointer align-top" onClick={() => setExpandedId(open ? null : row.id)}>
                            <td className="whitespace-nowrap text-xs text-muted" title={fmtDateTime(row.timestamp)}>
                              {fmtDateTime(row.timestamp)}
                            </td>
                            <td>
                              <Chip tone={levelTone(row.level)}>{titleCase(row.level)}</Chip>
                            </td>
                            <td className="whitespace-nowrap text-xs font-medium text-ink">{row.action}</td>
                            <td className="whitespace-nowrap text-xs">{row.user || <span className="text-muted">—</span>}</td>
                            <td className="whitespace-nowrap text-xs text-muted">
                              {row.entity_type ? (
                                <>
                                  {row.entity_type}
                                  {row.entity_id ? <span className="mono"> · {row.entity_id}</span> : null}
                                </>
                              ) : (
                                "—"
                              )}
                            </td>
                            <td className="mono whitespace-nowrap text-[11px] text-muted">{row.ip_address || "—"}</td>
                            <td className="max-w-[360px]">
                              {open ? (
                                <pre className="mono whitespace-pre-wrap break-all rounded-md border border-line bg-app/70 p-2 text-[11px] text-ink/85">
                                  {JSON.stringify(row.detail ?? {}, null, 2)}
                                </pre>
                              ) : detailKeys.length === 0 ? (
                                <span className="text-[11px] text-muted">—</span>
                              ) : (
                                <span className="mono block truncate text-[11px] text-muted" title={JSON.stringify(row.detail)}>
                                  {detailKeys.map((k) => `${k}=${fmtCell(row.detail[k])}`).join(" · ")}
                                </span>
                              )}
                            </td>
                          </tr>
                        );
                      })}
                    </tbody>
                  </table>
                </div>
                <Pagination page={Number(auditApi.data.page ?? page)} pageSize={Number(auditApi.data.page_size ?? pageSize)} total={total} onPage={setPage} />
              </>
            )}
          </Panel>

          <InfoNote>
            Audit entries are appended by the backend for security-relevant actions such as logins, failed logins, setup completion, user and settings changes, rule edits, dataset/model/report changes, alert and incident triage, detection runs and report downloads. Retention is controlled from Settings. You are viewing the trail as <strong>{user?.username}</strong> ({isAdmin ? "administrator" : "analyst"}).
          </InfoNote>
        </>
      )}

      {tab === "stream" && (
        <Panel
          title="Real-time event stream (diagnostic)"
          subtitle="Server-Sent Events received by this browser since the page opened or the stream reconnected. The most recent 120 events are kept in memory only."
          actions={
            <button type="button" className="btn btn-sm" onClick={() => setStreamEvents([])} disabled={streamEvents.length === 0}>
              Clear buffer
            </button>
          }
          bodyClassName="p-0"
        >
          <div className="flex flex-wrap items-center gap-2 border-b border-line px-4 py-3 text-xs">
            <Chip tone={sse.connected ? "border-emerald-500/40 bg-emerald-500/10 text-emerald-700 dark:text-emerald-300" : "border-amber-500/40 bg-amber-500/10 text-amber-700 dark:text-amber-300"}>
              {sse.connected ? "Connected" : "Disconnected — automatic reconnect in progress"}
            </Chip>
            <Chip>Last event: {sse.lastEventAt ? `${fmtDateTime(new Date(sse.lastEventAt).toISOString())} (${timeAgo(sse.lastEventAt)})` : "none yet"}</Chip>
            <Chip>{streamEvents.length} buffered event(s)</Chip>
            <span className="ml-auto text-[11px] text-muted">
              Endpoint: <span className="mono">/api/v1/events</span> (JWT via query token)
            </span>
          </div>
          {streamEvents.length === 0 ? (
            <EmptyState icon={Radio} title={sse.connected ? "Listening for events…" : "Event stream is not connected"}>
              {sse.connected
                ? "Run a simulation, analyze a dataset, start a capture or change a setting in another tab to see events arrive here in real time."
                : "The browser is trying to reconnect. Meanwhile, data pages poll the REST API every few seconds so they stay up to date."}
            </EmptyState>
          ) : (
            <div className="table-wrap max-h-[520px] overflow-y-auto">
              <table className="tbl tbl-compact">
                <thead className="sticky top-0">
                  <tr>
                    <th>Received</th>
                    <th>Event type</th>
                    <th>Server timestamp</th>
                    <th>Payload</th>
                  </tr>
                </thead>
                <tbody>
                  {streamEvents.map((ev, i) => (
                    <tr key={`${ev.ts ?? "x"}-${i}`}>
                      <td className="whitespace-nowrap text-[11px] text-muted">{timeAgo(sse.lastEventAt)}</td>
                      <td>
                        <Chip tone={eventTone(ev.type)}>{ev.type}</Chip>
                      </td>
                      <td className="whitespace-nowrap text-[11px] text-muted">{ev.ts ? fmtDateTime(ev.ts) : "—"}</td>
                      <td className="mono max-w-[620px] break-all text-[11px] text-ink/85">{JSON.stringify(ev.data ?? {})}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}
        </Panel>
      )}

      {tab === "errors" && (
        <Panel
          title={
            <span className="flex flex-wrap items-center gap-2">
              Recent server errors <Chip>{isAdmin ? fmtNum(errors.length) : "admin only"}</Chip>
            </span>
          }
          subtitle="Bounded in-memory ring buffer (most recent 30) of unexpected backend errors. Expected validation and permission errors are not listed here."
          actions={
            isAdmin ? (
              <button type="button" className="btn btn-sm" onClick={errorsApi.reload} disabled={errorsApi.loading}>
                <RefreshCw size={13} className={errorsApi.loading ? "animate-spin" : ""} /> Refresh
              </button>
            ) : undefined
          }
          bodyClassName="p-0"
        >
          {!isAdmin ? (
            <EmptyState icon={Bug} title="Administrator access required">
              Server-side error details can reveal internal paths and stack context, so this view is restricted to administrators. The audit trail and live event stream remain available to all signed-in users.
            </EmptyState>
          ) : (
            <>
              {errorsApi.error && !errorsApi.data && (
                <div className="p-4">
                  <ErrorBox message={errorsApi.error} onRetry={errorsApi.reload} />
                </div>
              )}
              {errorsApi.loading && !errorsApi.data && <Loading label="Loading server errors…" />}
              {errorsApi.data && errors.length === 0 && (
                <EmptyState icon={Bug} title="No unhandled server errors recorded">
                  Nothing unexpected has failed in this backend process since it started. Background worker failures are still captured in the corresponding run records and audit entries.
                </EmptyState>
              )}
              {errors.length > 0 && (
                <ul className="divide-y divide-line/60">
                  {errors.map((e: any, i: number) => (
                    <li key={i} className="flex items-start gap-3 px-4 py-3">
                      <AlertTriangle size={15} className="mt-0.5 shrink-0 text-rose-500" />
                      <div className="min-w-0 flex-1">
                        <div className="flex flex-wrap items-center gap-2 text-xs">
                          <Chip tone="border-rose-500/40 bg-rose-500/10 text-rose-700 dark:text-rose-300">source: {String(e.source ?? "unknown")}</Chip>
                          <span className="text-muted">{fmtDateTime(e.timestamp)}</span>
                        </div>
                        <p className="mt-1 whitespace-pre-wrap break-words text-xs leading-relaxed text-ink/90">{String(e.message ?? "")}</p>
                      </div>
                    </li>
                  ))}
                </ul>
              )}
              <div className="border-t border-line p-4">
                <p className="text-[11px] leading-relaxed text-muted">
                  For full tracebacks, run the backend from a terminal and inspect its console output. This list is in-memory and resets when the backend restarts.
                </p>
              </div>
            </>
          )}
        </Panel>
      )}

      {tab === "audit" && (
        <Panel title="Stream health">
          <div className="grid gap-3 sm:grid-cols-3">
            <div className="rounded-lg border border-line bg-panel2 p-3">
              <div className="mb-1 text-[11px] font-semibold uppercase tracking-wide text-muted">SSE connection</div>
              <BoolChip value={sse.connected} yes="Connected" no="Disconnected" />
              <p className="mt-1.5 text-[11px] leading-relaxed text-muted">When connected, flows, alerts, incidents, training and capture updates are pushed instantly. Otherwise the UI polls every few seconds.</p>
            </div>
            <div className="rounded-lg border border-line bg-panel2 p-3">
              <div className="mb-1 text-[11px] font-semibold uppercase tracking-wide text-muted">Last event type</div>
              <div className="text-sm font-semibold text-ink">{sse.lastEvent ? sse.lastEvent.type : "—"}</div>
              <p className="mt-1.5 text-[11px] leading-relaxed text-muted">
                {sse.lastEventAt ? `Received ${fmtDateTime(new Date(sse.lastEventAt).toISOString())}` : "No stream events received yet in this session."}
              </p>
            </div>
            <div className="rounded-lg border border-line bg-panel2 p-3">
              <div className="mb-1 text-[11px] font-semibold uppercase tracking-wide text-muted">Buffered on this page</div>
              <div className="text-sm font-semibold text-ink">{fmtNum(streamEvents.length)} event(s)</div>
              <button type="button" className="link mt-1 text-xs" onClick={() => setTab("stream")}>
                Open live event stream
              </button>
            </div>
          </div>
        </Panel>
      )}
    </div>
  );
}
