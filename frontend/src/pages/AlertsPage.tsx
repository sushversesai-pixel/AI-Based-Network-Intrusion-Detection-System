import { useMemo, useState } from "react";
import { Link, useNavigate, useSearchParams } from "react-router-dom";
import { FilterX, RefreshCw, Search, ShieldAlert, ShieldCheck } from "lucide-react";
import { api } from "../lib/api";
import { useApi, useDebounced } from "../lib/hooks";
import { asArray, asRecord, fmtDateTime, fmtNum, riskColor, sourceLabel, timeAgo } from "../lib/format";
import { usePollMs, useSseVersion } from "../context/EventsContext";
import {
  Chip,
  EmptyState,
  ErrorBox,
  Field,
  Loading,
  Pagination,
  Panel,
  SeverityBadge,
  StatCard,
  StatusBadge,
  Toggle,
  VerdictBadge,
} from "../components/ui";

const STATUS_OPTIONS = ["new", "acknowledged", "investigating", "resolved", "false_positive"];
const SEVERITY_OPTIONS = ["critical", "high", "medium", "low", "informational"];

function humanize(s: string): string {
  return s.replace(/_/g, " ").replace(/\b\w/g, (c) => c.toUpperCase());
}

export function AlertsPage() {
  const navigate = useNavigate();
  const [searchParams] = useSearchParams();
  const [search, setSearch] = useState(searchParams.get("search") ?? "");
  const debouncedSearch = useDebounced(search, 350);
  const [status, setStatus] = useState(searchParams.get("status") ?? "");
  const [severity, setSeverity] = useState(searchParams.get("severity") ?? "");
  const [verdict, setVerdict] = useState(searchParams.get("verdict") ?? "");
  const [hours, setHours] = useState(searchParams.get("hours") ?? "");
  const [openOnly, setOpenOnly] = useState(searchParams.get("open_only") === "true");
  const [page, setPage] = useState(1);
  const [pageSize, setPageSize] = useState(25);

  const params = useMemo(
    () => ({
      search: debouncedSearch.trim() || undefined,
      status: status || undefined,
      severity: severity || undefined,
      verdict: verdict || undefined,
      hours: hours ? Number(hours) : undefined,
      open_only: openOnly || undefined,
      page,
      page_size: pageSize,
      sort: "last_seen_at",
      order: "desc",
    }),
    [debouncedSearch, status, severity, verdict, hours, openOnly, page, pageSize],
  );
  const sseVersion = useSseVersion(["alerts", "flows", "incidents"]);
  const pollMs = usePollMs(6000, 30000);
  const summary = useApi((signal) => api("/alerts/summary", { signal }), [sseVersion], { intervalMs: pollMs });
  const list = useApi((signal) => api("/alerts", { signal, params }), [JSON.stringify(params), sseVersion], { intervalMs: pollMs });

  const items: any[] = asArray(list.data?.items);
  const total = Number(list.data?.total ?? 0);
  const sum = asRecord(summary.data);
  const openBySev = asRecord(sum.open_by_severity);
  const byStatus = asRecord(sum.by_status);
  const anyFilter = Boolean(search || status || severity || verdict || hours || openOnly);

  const reset = () => {
    setSearch("");
    setStatus("");
    setSeverity("");
    setVerdict("");
    setHours("");
    setOpenOnly(false);
    setPage(1);
  };

  return (
    <div className="space-y-4">
      <div className="flex flex-wrap items-end justify-between gap-3">
        <div>
          <h1 className="text-xl font-semibold text-ink">Threat Detection</h1>
          <p className="mt-1 max-w-3xl text-sm text-muted">
            Alerts are created by the hybrid detection engine when a flow is flagged (malicious verdict, or suspicious with risk at or above the configured alert threshold). Repeated flags from the same source and category are deduplicated into one alert with an occurrence count.
          </p>
        </div>
        <button type="button" className="btn btn-sm" onClick={() => { list.reload(); summary.reload(); }} disabled={list.loading}>
          <RefreshCw size={13} className={list.loading ? "animate-spin" : ""} /> Refresh
        </button>
      </div>

      <div className="grid gap-3 sm:grid-cols-2 xl:grid-cols-4">
        <StatCard
          label="Open alerts"
          value={fmtNum(sum.open_total ?? 0)}
          sub={`Critical ${fmtNum(openBySev.critical ?? 0)} · High ${fmtNum(openBySev.high ?? 0)} · Medium ${fmtNum(openBySev.medium ?? 0)} · Low ${fmtNum(openBySev.low ?? 0)}`}
          icon={ShieldAlert}
          iconClass="text-rose-500"
        />
        <StatCard label="New (untriaged)" value={fmtNum(byStatus.new ?? 0)} sub="Awaiting acknowledgement or investigation" icon={ShieldAlert} iconClass="text-sky-500" />
        <StatCard label="In triage" value={fmtNum((Number(byStatus.acknowledged ?? 0) || 0) + (Number(byStatus.investigating ?? 0) || 0))} sub={`Acknowledged ${fmtNum(byStatus.acknowledged ?? 0)} · Investigating ${fmtNum(byStatus.investigating ?? 0)}`} icon={ShieldAlert} iconClass="text-violet-500" />
        <StatCard label="Closed alerts" value={fmtNum((Number(byStatus.resolved ?? 0) || 0) + (Number(byStatus.false_positive ?? 0) || 0))} sub={`Resolved ${fmtNum(byStatus.resolved ?? 0)} · False positive ${fmtNum(byStatus.false_positive ?? 0)} · Total ${fmtNum(sum.total ?? 0)}`} icon={ShieldCheck} iconClass="text-emerald-500" />
      </div>

      <Panel title="Filters">
        <div className="grid gap-3 sm:grid-cols-2 lg:grid-cols-4 xl:grid-cols-6">
          <Field label="Search" htmlFor="alerts-search" className="sm:col-span-2">
            <div className="relative">
              <Search size={14} className="pointer-events-none absolute left-2.5 top-1/2 -translate-y-1/2 text-muted" />
              <input
                id="alerts-search"
                className="input pl-8"
                placeholder="Alert id, IP, category, port…"
                value={search}
                onChange={(e) => {
                  setSearch(e.target.value);
                  setPage(1);
                }}
              />
            </div>
          </Field>
          <Field label="Status" htmlFor="alerts-status">
            <select id="alerts-status" className="input" value={status} onChange={(e) => { setStatus(e.target.value); setPage(1); }}>
              <option value="">All statuses</option>
              {STATUS_OPTIONS.map((s) => (
                <option key={s} value={s}>
                  {humanize(s)}
                </option>
              ))}
            </select>
          </Field>
          <Field label="Severity" htmlFor="alerts-severity">
            <select id="alerts-severity" className="input" value={severity} onChange={(e) => { setSeverity(e.target.value); setPage(1); }}>
              <option value="">All severities</option>
              {SEVERITY_OPTIONS.map((s) => (
                <option key={s} value={s}>
                  {humanize(s)}
                </option>
              ))}
            </select>
          </Field>
          <Field label="Verdict" htmlFor="alerts-verdict">
            <select id="alerts-verdict" className="input" value={verdict} onChange={(e) => { setVerdict(e.target.value); setPage(1); }}>
              <option value="">All verdicts</option>
              <option value="malicious">Malicious</option>
              <option value="suspicious">Suspicious</option>
            </select>
          </Field>
          <Field label="Time window" htmlFor="alerts-hours">
            <select id="alerts-hours" className="input" value={hours} onChange={(e) => { setHours(e.target.value); setPage(1); }}>
              <option value="">Any time</option>
              <option value="1">Last hour</option>
              <option value="24">Last 24 hours</option>
              <option value="168">Last 7 days</option>
              <option value="720">Last 30 days</option>
            </select>
          </Field>
          <Field label="Rows per page" htmlFor="alerts-page-size">
            <select id="alerts-page-size" className="input" value={pageSize} onChange={(e) => { setPageSize(Number(e.target.value)); setPage(1); }}>
              {[10, 25, 50, 100].map((n) => (
                <option key={n} value={n}>
                  {n}
                </option>
              ))}
            </select>
          </Field>
          <div className="flex items-end gap-2 sm:col-span-2">
            <label className="flex cursor-pointer items-center gap-2 text-sm text-ink">
              <Toggle checked={openOnly} onChange={(v) => { setOpenOnly(v); setPage(1); }} label="Open alerts only" />
              Open alerts only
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
            Alerts <Chip>{fmtNum(total)} matching</Chip>
          </span>
        }
        bodyClassName="p-0"
      >
        {list.error && !list.data && (
          <div className="p-4">
            <ErrorBox message={list.error} onRetry={list.reload} />
          </div>
        )}
        {list.loading && !list.data && <Loading label="Loading alerts…" />}
        {list.data && items.length === 0 && (
          <EmptyState icon={ShieldAlert} title="No alerts match">
            {anyFilter ? "Adjust or reset the filters." : "Alerts appear here after traffic is analyzed and the hybrid detector flags flows. Run a simulation or analyze a dataset to get started."}
            {!anyFilter && (
              <div className="mt-3">
                <Link to="/simulation" className="btn btn-primary btn-sm">
                  Open Simulation Lab
                </Link>
              </div>
            )}
          </EmptyState>
        )}
        {list.data && items.length > 0 && (
          <>
            <div className="table-wrap">
              <table className="tbl">
                <thead>
                  <tr>
                    <th>Last seen</th>
                    <th>Alert / category</th>
                    <th>Severity</th>
                    <th>Verdict</th>
                    <th>Status</th>
                    <th>Source → destination</th>
                    <th className="text-right">Occurrences</th>
                    <th className="text-right">Risk</th>
                    <th>Assigned</th>
                  </tr>
                </thead>
                <tbody>
                  {items.map((a) => (
                    <tr key={a.id} className="cursor-pointer" onClick={() => navigate(`/alerts/${a.id}`)}>
                      <td className="whitespace-nowrap text-xs text-muted" title={fmtDateTime(a.last_seen_at)}>
                        {timeAgo(a.last_seen_at)}
                        <div className="text-[10px]">{fmtDateTime(a.last_seen_at)}</div>
                      </td>
                      <td>
                        <div className="font-semibold text-ink">{a.category}</div>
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
                      <td className="whitespace-nowrap">
                        <div className="mono text-ink">
                          {a.src_ip} → {a.dst_ip}:{a.dst_port}
                        </div>
                        <div className="text-[11px] text-muted">
                          {a.protocol_name} · {fmtNum(a.flow_count)} flow(s) · {sourceLabel(a.source)}
                        </div>
                      </td>
                      <td className="text-right text-xs tabular-nums">{fmtNum(a.occurrence_count)}</td>
                      <td className="text-right text-sm font-semibold tabular-nums" style={{ color: riskColor(Number(a.risk_score ?? 0)) }}>
                        {fmtNum(a.risk_score, 1)}
                      </td>
                      <td className="whitespace-nowrap text-xs text-muted">{a.assigned_to || "Unassigned"}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
            <Pagination page={Number(list.data.page)} pageSize={Number(list.data.page_size)} total={total} onPage={setPage} />
          </>
        )}
      </Panel>
    </div>
  );
}
