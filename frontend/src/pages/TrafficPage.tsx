import { useEffect, useMemo, useState } from "react";
import { Link, useSearchParams } from "react-router-dom";
import { Activity, Download, FilterX, RefreshCw, Search } from "lucide-react";
import { api, downloadFromApi, errorMessage } from "../lib/api";
import { useApi, useDebounced } from "../lib/hooks";
import { asArray, fmtBytes, fmtDateTime, fmtNum, fmtRatio, riskColor, sourceLabel } from "../lib/format";
import { usePollMs, useSseVersion } from "../context/EventsContext";
import { useToast } from "../context/ToastContext";
import { FlowDrawer } from "../components/FlowInspector";
import {
  Chip,
  EmptyState,
  ErrorBox,
  Field,
  Loading,
  Pagination,
  Panel,
  SeverityBadge,
  VerdictBadge,
} from "../components/ui";

interface Filters {
  search: string;
  verdict: string;
  source: string;
  severity: string;
  label: string;
  hours: string;
  minRisk: string;
  maxRisk: string;
  sort: string;
  order: string;
}

const EMPTY_FILTERS: Filters = {
  search: "",
  verdict: "",
  source: "",
  severity: "",
  label: "",
  hours: "",
  minRisk: "",
  maxRisk: "",
  sort: "timestamp",
  order: "desc",
};

const HOURS_OPTIONS = [
  { value: "", label: "Any time" },
  { value: "1", label: "Last 1 hour" },
  { value: "24", label: "Last 24 hours" },
  { value: "168", label: "Last 7 days" },
  { value: "720", label: "Last 30 days" },
];

const SORT_OPTIONS = [
  { value: "timestamp", label: "Flow timestamp" },
  { value: "risk_score", label: "Risk score" },
  { value: "confidence", label: "Confidence" },
  { value: "ingested_at", label: "Ingested at" },
];

export function TrafficPage() {
  const [searchParams, setSearchParams] = useSearchParams();
  const toast = useToast();
  const [filters, setFilters] = useState<Filters>(() => ({
    ...EMPTY_FILTERS,
    search: searchParams.get("search") ?? "",
    verdict: searchParams.get("verdict") ?? "",
    source: searchParams.get("source") ?? "",
    severity: searchParams.get("severity") ?? "",
    label: searchParams.get("label") ?? "",
    hours: searchParams.get("hours") ?? "",
    minRisk: searchParams.get("min_risk") ?? "",
    maxRisk: searchParams.get("max_risk") ?? "",
    sort: searchParams.get("sort") ?? "timestamp",
    order: searchParams.get("order") ?? "desc",
  }));
  const [page, setPage] = useState(() => Math.max(1, Number(searchParams.get("page") ?? 1) || 1));
  const [pageSize, setPageSize] = useState(25);
  const [flowId, setFlowId] = useState<string | null>(null);
  const [exporting, setExporting] = useState(false);
  const debouncedSearch = useDebounced(filters.search, 350);

  const patch = (p: Partial<Filters>) => {
    setFilters((f) => ({ ...f, ...p }));
    setPage(1);
  };
  const reset = () => {
    setFilters(EMPTY_FILTERS);
    setPage(1);
  };

  const queryParams = useMemo(
    () => ({
      search: debouncedSearch.trim() || undefined,
      verdict: filters.verdict || undefined,
      source: filters.source || undefined,
      severity: filters.severity || undefined,
      label: filters.label || undefined,
      hours: filters.hours ? Number(filters.hours) : undefined,
      min_risk: filters.minRisk !== "" ? Number(filters.minRisk) : undefined,
      max_risk: filters.maxRisk !== "" ? Number(filters.maxRisk) : undefined,
      sort: filters.sort,
      order: filters.order,
      page,
      page_size: pageSize,
    }),
    [debouncedSearch, filters, page, pageSize],
  );
  const queryKey = JSON.stringify(queryParams);

  // Keep the URL shareable (replace so typing does not flood browser history).
  useEffect(() => {
    const sp = new URLSearchParams();
    for (const [k, v] of Object.entries(queryParams)) {
      if (k === "page_size" || k === "page" || k === "sort" || k === "order") continue;
      if (v !== undefined && v !== null && v !== "") sp.set(k, String(v));
    }
    if (filters.sort !== "timestamp") sp.set("sort", filters.sort);
    if (filters.order !== "desc") sp.set("order", filters.order);
    if (page > 1) sp.set("page", String(page));
    setSearchParams(sp, { replace: true });
  }, [queryParams, filters.sort, filters.order, page, setSearchParams]);

  const sseVersion = useSseVersion(["flows", "analysis"]);
  const pollMs = usePollMs(5000, 30000);
  const { data, error, loading, reload } = useApi(
    (signal) => api("/traffic", { signal, params: queryParams }),
    [queryKey, sseVersion],
    { intervalMs: pollMs },
  );

  const items: any[] = asArray(data?.items);
  const total = Number(data?.total ?? 0);
  const sources: string[] = asArray(data?.filters?.sources);
  const labels: string[] = asArray(data?.filters?.labels);
  const hasSynthetic = items.some((f) => f.is_synthetic);
  const hasFilters = Boolean(
    filters.search || filters.verdict || filters.source || filters.severity || filters.label || filters.hours || filters.minRisk !== "" || filters.maxRisk !== "",
  );

  async function onExport() {
    setExporting(true);
    try {
      const { page: _p, page_size: _ps, ...exportParams } = queryParams;
      await downloadFromApi("/traffic/export", exportParams, "nids_traffic_export.csv");
      toast.success("Export downloaded. The backend records exports in the audit log (capped at the configured row limit).");
    } catch (err) {
      toast.error(errorMessage(err));
    } finally {
      setExporting(false);
    }
  }

  return (
    <div className="space-y-4">
      <div className="flex flex-wrap items-end justify-between gap-3">
        <div>
          <h1 className="text-xl font-semibold text-ink">Traffic Monitor</h1>
          <p className="mt-1 max-w-3xl text-sm text-muted">
            Inspect every persisted flow from synthetic simulations, dataset analysis, PCAP analysis and live capture. Click a row to open the flow inspector with stored features, model contributions and rule evidence.
          </p>
        </div>
        <div className="flex flex-wrap items-center gap-2">
          <button type="button" className="btn btn-sm" onClick={reload} disabled={loading}>
            <RefreshCw size={13} className={loading ? "animate-spin" : ""} /> Refresh
          </button>
          <button type="button" className="btn btn-sm" onClick={onExport} disabled={exporting || total === 0}>
            <Download size={13} /> {exporting ? "Exporting…" : "Export CSV"}
          </button>
        </div>
      </div>

      <Panel title="Filters" subtitle="Filters are applied by the backend; the table never shows client-side fabrications.">
        <div className="grid gap-3 sm:grid-cols-2 lg:grid-cols-4 xl:grid-cols-6">
          <Field label="Search" htmlFor="traffic-search" className="sm:col-span-2">
            <div className="relative">
              <Search size={14} className="pointer-events-none absolute left-2.5 top-1/2 -translate-y-1/2 text-muted" />
              <input
                id="traffic-search"
                className="input pl-8"
                placeholder="IP, port, flow id, label, source…"
                value={filters.search}
                onChange={(e) => patch({ search: e.target.value })}
              />
            </div>
          </Field>
          <Field label="Verdict" htmlFor="traffic-verdict">
            <select id="traffic-verdict" className="input" value={filters.verdict} onChange={(e) => patch({ verdict: e.target.value })}>
              <option value="">All verdicts</option>
              <option value="benign">Benign</option>
              <option value="suspicious">Suspicious</option>
              <option value="malicious">Malicious</option>
            </select>
          </Field>
          <Field label="Data source" htmlFor="traffic-source">
            <select id="traffic-source" className="input" value={filters.source} onChange={(e) => patch({ source: e.target.value })}>
              <option value="">All sources</option>
              {sources.map((s) => (
                <option key={s} value={s}>
                  {sourceLabel(s)}
                </option>
              ))}
            </select>
          </Field>
          <Field label="Severity" htmlFor="traffic-severity">
            <select id="traffic-severity" className="input" value={filters.severity} onChange={(e) => patch({ severity: e.target.value })}>
              <option value="">All severities</option>
              <option value="informational">Informational</option>
              <option value="low">Low</option>
              <option value="medium">Medium</option>
              <option value="high">High</option>
              <option value="critical">Critical</option>
            </select>
          </Field>
          <Field label="Predicted label" htmlFor="traffic-label">
            <select id="traffic-label" className="input" value={filters.label} onChange={(e) => patch({ label: e.target.value })}>
              <option value="">All labels</option>
              {labels.map((l) => (
                <option key={l} value={l}>
                  {l}
                </option>
              ))}
            </select>
          </Field>
          <Field label="Time window" htmlFor="traffic-hours">
            <select id="traffic-hours" className="input" value={filters.hours} onChange={(e) => patch({ hours: e.target.value })}>
              {HOURS_OPTIONS.map((o) => (
                <option key={o.value} value={o.value}>
                  {o.label}
                </option>
              ))}
            </select>
          </Field>
          <Field label="Min risk" htmlFor="traffic-min-risk">
            <input
              id="traffic-min-risk"
              className="input"
              type="number"
              min={0}
              max={100}
              step={1}
              placeholder="0"
              value={filters.minRisk}
              onChange={(e) => patch({ minRisk: e.target.value })}
            />
          </Field>
          <Field label="Max risk" htmlFor="traffic-max-risk">
            <input
              id="traffic-max-risk"
              className="input"
              type="number"
              min={0}
              max={100}
              step={1}
              placeholder="100"
              value={filters.maxRisk}
              onChange={(e) => patch({ maxRisk: e.target.value })}
            />
          </Field>
          <Field label="Sort by" htmlFor="traffic-sort">
            <select id="traffic-sort" className="input" value={filters.sort} onChange={(e) => patch({ sort: e.target.value })}>
              {SORT_OPTIONS.map((o) => (
                <option key={o.value} value={o.value}>
                  {o.label}
                </option>
              ))}
            </select>
          </Field>
          <Field label="Order" htmlFor="traffic-order">
            <select id="traffic-order" className="input" value={filters.order} onChange={(e) => patch({ order: e.target.value })}>
              <option value="desc">Descending</option>
              <option value="asc">Ascending</option>
            </select>
          </Field>
          <Field label="Rows per page" htmlFor="traffic-page-size">
            <select
              id="traffic-page-size"
              className="input"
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
          </Field>
          <div className="flex items-end">
            <button type="button" className="btn w-full" onClick={reset} disabled={!hasFilters && filters.sort === "timestamp" && filters.order === "desc"}>
              <FilterX size={14} /> Reset filters
            </button>
          </div>
        </div>
      </Panel>

      <Panel
        title={
          <span className="flex flex-wrap items-center gap-2">
            Flows <Chip>{fmtNum(total)} matching</Chip>
          </span>
        }
        subtitle={data ? `Page ${data.page} · ${data.page_size} rows per page (server maximum ${data.max_page_size})` : undefined}
        actions={
          <Link to="/simulation" className="btn btn-sm">
            <Activity size={13} /> Generate traffic
          </Link>
        }
        bodyClassName="p-0"
      >
        {error && !data && (
          <div className="p-4">
            <ErrorBox message={error} onRetry={reload} />
          </div>
        )}
        {loading && !data && <Loading label="Loading flows…" />}
        {data && items.length === 0 && (
          <EmptyState icon={Activity} title="No flows match the current filters">
            {hasFilters ? "Adjust or reset the filters above." : "Run a simulation in Simulation Lab, analyze a dataset in Dataset Manager, or upload a PCAP to persist flows."}
          </EmptyState>
        )}
        {data && items.length > 0 && (
          <>
            <div className="table-wrap">
              <table className="tbl">
                <thead>
                  <tr>
                    <th>Timestamp (local)</th>
                    <th>Source</th>
                    <th>Endpoints</th>
                    <th className="text-right">Packets / bytes</th>
                    <th>Verdict</th>
                    <th>Predicted label</th>
                    <th className="text-right">Confidence</th>
                    <th className="text-right">Anomaly</th>
                    <th className="text-right">Risk</th>
                    <th>Severity</th>
                    {hasSynthetic && <th>Ground truth</th>}
                  </tr>
                </thead>
                <tbody>
                  {items.map((f) => (
                    <tr key={f.id} className="cursor-pointer" onClick={() => setFlowId(f.id)}>
                      <td className="whitespace-nowrap text-xs text-muted">{fmtDateTime(f.timestamp)}</td>
                      <td className="whitespace-nowrap text-xs">
                        <div>{sourceLabel(f.source)}</div>
                        {f.is_synthetic && <span className="text-[10px] font-medium uppercase tracking-wide text-violet-500">synthetic</span>}
                      </td>
                      <td className="whitespace-nowrap">
                        <div className="mono text-ink">
                          {f.src_ip}:{f.src_port} → {f.dst_ip}:{f.dst_port}
                        </div>
                        <div className="text-[11px] text-muted">
                          {f.protocol_name} · <span className="mono">{f.id}</span>
                        </div>
                      </td>
                      <td className="whitespace-nowrap text-right text-xs tabular-nums text-muted">
                        {fmtNum(f.packet_count)} pkts
                        <div>{fmtBytes(f.byte_count)}</div>
                      </td>
                      <td>
                        <VerdictBadge verdict={f.verdict} />
                      </td>
                      <td className="whitespace-nowrap text-xs font-medium text-ink">{f.predicted_label}</td>
                      <td className="text-right text-xs tabular-nums">{fmtRatio(f.confidence)}</td>
                      <td className="text-right text-xs tabular-nums">{f.anomaly_score === null || f.anomaly_score === undefined ? "—" : Number(f.anomaly_score).toFixed(3)}</td>
                      <td className="text-right text-xs font-semibold tabular-nums" style={{ color: riskColor(Number(f.risk_score ?? 0)) }}>
                        {fmtNum(f.risk_score, 1)}
                      </td>
                      <td>
                        <SeverityBadge severity={f.severity} />
                      </td>
                      {hasSynthetic && (
                        <td className="whitespace-nowrap text-xs">
                          {f.ground_truth ? (
                            <Chip tone={f.ground_truth === "Benign" ? "border-emerald-500/40 bg-emerald-500/10 text-emerald-700 dark:text-emerald-300" : "border-violet-500/40 bg-violet-500/10 text-violet-700 dark:text-violet-300"}>
                              {f.ground_truth}
                            </Chip>
                          ) : (
                            <span className="text-muted">—</span>
                          )}
                        </td>
                      )}
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
            <Pagination page={Number(data.page)} pageSize={Number(data.page_size)} total={total} onPage={setPage} />
          </>
        )}
      </Panel>

      <p className="text-[11px] leading-relaxed text-muted">
        Ground truth is available only for synthetic flows and is stored separately from model inputs; it is never used for inference. Confidence and anomaly scores are shown exactly as stored by the detection engine.
      </p>

      <FlowDrawer flowId={flowId} onClose={() => setFlowId(null)} />
    </div>
  );
}
