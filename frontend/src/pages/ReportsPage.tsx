import { useEffect, useMemo, useState } from "react";
import {
  Activity,
  BookOpenCheck,
  Clock,
  Download,
  FileBarChart2,
  FileSpreadsheet,
  FileText,
  FlaskConical,
  FolderKanban,
  Loader2,
  Radio,
  RefreshCw,
  ScrollText,
  ShieldAlert,
  Trash2,
} from "lucide-react";
import { api, downloadFromApi, errorMessage } from "../lib/api";
import { useApi } from "../lib/hooks";
import { asArray, asRecord, fmtBytes, fmtDateTime, fmtNum, timeAgo } from "../lib/format";
import { useAuth } from "../context/AuthContext";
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
  Pagination,
  Panel,
  SectionLabel,
  Tabs,
} from "../components/ui";

const TYPE_ICONS: Record<string, typeof FileText> = {
  executive: FileBarChart2,
  traffic: Activity,
  threat: ShieldAlert,
  incidents: FolderKanban,
  model: BookOpenCheck,
  simulation: FlaskConical,
  capture: Radio,
  audit: ScrollText,
};

const HOUR_OPTIONS = [
  { value: 1, label: "Last 1 hour" },
  { value: 6, label: "Last 6 hours" },
  { value: 24, label: "Last 24 hours" },
  { value: 72, label: "Last 3 days" },
  { value: 168, label: "Last 7 days" },
  { value: 720, label: "Last 30 days" },
  { value: 2160, label: "Last 90 days" },
];

function fmtType(type: string): string {
  return type.charAt(0).toUpperCase() + type.slice(1);
}

export function ReportsPage() {
  const toast = useToast();
  const { isAdmin } = useAuth();
  const sseVersion = useSseVersion(["alerts", "incidents", "flows", "analysis", "models", "capture", "simulation"]);
  const pollMs = usePollMs(10000, 60000);

  const [typeFilter, setTypeFilter] = useState("");
  const [page, setPage] = useState(1);
  const pageSize = 15;

  const [form, setForm] = useState({ type: "executive", format: "pdf", title: "", hours: "24" });
  const [generating, setGenerating] = useState(false);
  const [formError, setFormError] = useState<string | null>(null);
  const [downloadingId, setDownloadingId] = useState<string | null>(null);
  const [deleteRow, setDeleteRow] = useState<any | null>(null);
  const [deleting, setDeleting] = useState(false);
  const [selected, setSelected] = useState<any | null>(null);

  const metaApi = useApi((signal) => api("/reports/meta", { signal }), []);
  const listApi = useApi(
    (signal) => api("/reports", { signal, params: { type: typeFilter || undefined, page, page_size: pageSize } }),
    [typeFilter, page, sseVersion],
    { intervalMs: pollMs },
  );

  const types: any[] = asArray(metaApi.data?.types);
  const items: any[] = asArray(listApi.data?.items);
  const total = Number(listApi.data?.total ?? 0);
  const selectedType = types.find((t) => t.key === form.type);

  useEffect(() => {
    if (listApi.data && items.length === 0 && page > 1 && total > 0) setPage(Math.max(1, Math.ceil(total / pageSize)));
  }, [listApi.data, items.length, page, total]);

  async function generate() {
    setFormError(null);
    const hours = Number(form.hours);
    if (!Number.isInteger(hours) || hours < 1 || hours > 2160) {
      setFormError("Time window must be a whole number of hours between 1 and 2,160 (90 days).");
      return;
    }
    setGenerating(true);
    try {
      const resp = await api("/reports", {
        method: "POST",
        body: { type: form.type, format: form.format, title: form.title.trim() || null, hours },
      });
      const report = resp.report;
      toast.success(`Report generated: ${report.title} (${String(report.format).toUpperCase()}, ${fmtBytes(report.file_size_bytes)}).`);
      setSelected(report);
      setPage(1);
      listApi.reload();
    } catch (err) {
      setFormError(errorMessage(err));
    } finally {
      setGenerating(false);
    }
  }

  async function download(row: any) {
    setDownloadingId(row.id);
    try {
      await downloadFromApi(`/reports/${row.id}/download`, undefined, `nids_${row.type}_${row.id}.${row.format}`);
      toast.success(`Downloaded ${row.title}.`);
    } catch (err) {
      toast.error(errorMessage(err));
    } finally {
      setDownloadingId(null);
    }
  }

  async function confirmDelete() {
    if (!deleteRow) return;
    setDeleting(true);
    try {
      await api(`/reports/${deleteRow.id}`, { method: "DELETE" });
      toast.success(`Report “${deleteRow.title}” deleted.`);
      if (selected?.id === deleteRow.id) setSelected(null);
      setDeleteRow(null);
      listApi.reload();
    } catch (err) {
      toast.error(errorMessage(err));
    } finally {
      setDeleting(false);
    }
  }

  const listTitle = useMemo(() => (typeFilter ? `${fmtType(typeFilter)} reports` : "All reports"), [typeFilter]);

  return (
    <div className="space-y-4">
      <div className="flex flex-wrap items-end justify-between gap-3">
        <div>
          <h1 className="text-xl font-semibold text-ink">Reports</h1>
          <p className="mt-1 max-w-4xl text-sm text-muted">
            Generate PDF or CSV reports from persisted flows, alerts, incidents, models and audit activity. Reports are produced locally and state their data window, data sources and limitations; nothing is inferred beyond what is stored.
          </p>
        </div>
        <button type="button" className="btn btn-sm" onClick={listApi.reload} disabled={listApi.loading}>
          <RefreshCw size={13} className={listApi.loading ? "animate-spin" : ""} /> Refresh
        </button>
      </div>

      {metaApi.data?.disclaimer && <InfoNote>{String(metaApi.data.disclaimer)}</InfoNote>}
      {metaApi.error && <ErrorBox message={metaApi.error} onRetry={metaApi.reload} />}

      {/* Generate */}
      <Panel
        title="Generate a new report"
        subtitle="Pick a report type, output format and time window. Generation reads only local persisted data."
      >
        <div className="grid gap-4 xl:grid-cols-12">
          <div className="xl:col-span-5">
            <SectionLabel>Report type</SectionLabel>
            {metaApi.loading && !metaApi.data ? (
              <Loading label="Loading report types…" />
            ) : (
              <div className="space-y-1.5">
                {(types.length ? types : [{ key: "executive", label: "Executive Security Summary", description: "" }]).map((t) => {
                  const Icon = TYPE_ICONS[t.key] ?? FileText;
                  const active = form.type === t.key;
                  return (
                    <button
                      key={t.key}
                      type="button"
                      onClick={() => setForm({ ...form, type: t.key })}
                      className={`flex w-full items-start gap-3 rounded-lg border px-3 py-2.5 text-left transition-colors ${
                        active ? "border-accent/60 bg-accent/10" : "border-line bg-panel2 hover:border-accent/30"
                      }`}
                    >
                      <span className={`mt-0.5 rounded-md border border-line bg-raised p-1.5 ${active ? "text-accent" : "text-muted"}`}>
                        <Icon size={14} />
                      </span>
                      <span className="min-w-0">
                        <span className="block text-sm font-medium text-ink">{t.label}</span>
                        <span className="mt-0.5 block text-[11px] leading-relaxed text-muted">{t.description}</span>
                      </span>
                    </button>
                  );
                })}
              </div>
            )}
          </div>

          <div className="space-y-3 xl:col-span-4">
            <div>
              <SectionLabel>Format</SectionLabel>
              <Tabs
                value={form.format}
                onChange={(v) => setForm({ ...form, format: v })}
                tabs={[
                  { key: "pdf", label: <span className="inline-flex items-center gap-1.5"><FileText size={13} /> PDF document</span> },
                  { key: "csv", label: <span className="inline-flex items-center gap-1.5"><FileSpreadsheet size={13} /> CSV data export</span> },
                ]}
              />
              <p className="mt-1.5 text-[11px] leading-relaxed text-muted">
                {form.format === "pdf"
                  ? "A formatted report with summary sections, tables and interpretation notes. Suitable for sharing."
                  : "Tabular rows for the selected report type, UTF-8 with BOM and spreadsheet-formula neutralisation. Suitable for further analysis."}
              </p>
            </div>
            <Field label="Time window" htmlFor="report-hours" hint="Only data with timestamps inside this window is included.">
              <select id="report-hours" className="input" value={form.hours} onChange={(e) => setForm({ ...form, hours: e.target.value })}>
                {HOUR_OPTIONS.map((h) => (
                  <option key={h.value} value={h.value}>
                    {h.label}
                  </option>
                ))}
              </select>
            </Field>
            <Field label="Custom title (optional)" htmlFor="report-title" hint="Leave blank to use the default title for this report type.">
              <input id="report-title" className="input" maxLength={200} value={form.title} onChange={(e) => setForm({ ...form, title: e.target.value })} placeholder={selectedType?.label ?? "Report title"} />
            </Field>
          </div>

          <div className="flex flex-col justify-between gap-3 xl:col-span-3">
            <div className="rounded-lg border border-line bg-panel2 p-3">
              <SectionLabel>Summary of selection</SectionLabel>
              <KeyValue
                columns={1}
                items={[
                  { label: "Type", value: selectedType?.label ?? fmtType(form.type) },
                  { label: "Format", value: form.format.toUpperCase() },
                  { label: "Window", value: HOUR_OPTIONS.find((h) => String(h.value) === form.hours)?.label ?? `${form.hours} hours` },
                  { label: "Title", value: form.title.trim() || <span className="italic text-muted">Default for type</span> },
                ]}
              />
            </div>
            {formError && <ErrorBox message={formError} />}
            <button type="button" className="btn btn-primary w-full" onClick={generate} disabled={generating || metaApi.loading}>
              {generating ? <Loader2 size={15} className="animate-spin" /> : <FileText size={15} />}
              {generating ? "Generating report…" : "Generate report"}
            </button>
          </div>
        </div>
      </Panel>

      {/* Selected / most recent report summary */}
      {selected && (
        <Panel
          title={
            <span className="flex flex-wrap items-center gap-2">
              <FileBarChart2 size={16} className="text-accent" /> Latest generated report
              <Chip tone={selected.format === "pdf" ? "border-rose-500/40 bg-rose-500/10 text-rose-700 dark:text-rose-300" : "border-emerald-500/40 bg-emerald-500/10 text-emerald-700 dark:text-emerald-300"}>
                {String(selected.format).toUpperCase()}
              </Chip>
            </span>
          }
          subtitle={`${selected.title} · ${fmtBytes(selected.file_size_bytes)} · generated ${fmtDateTime(selected.created_at)} by ${selected.created_by || "—"}`}
          actions={
            <>
              <button type="button" className="btn btn-primary btn-sm" onClick={() => download(selected)} disabled={downloadingId !== null}>
                {downloadingId === selected.id ? <Loader2 size={13} className="animate-spin" /> : <Download size={13} />} Download
              </button>
              <button type="button" className="btn btn-ghost btn-sm" onClick={() => setSelected(null)}>
                Dismiss
              </button>
            </>
          }
        >
          <div className="space-y-3">
            <KeyValue
              columns={4}
              items={[
                { label: "Report id", value: <span className="mono">{selected.id}</span> },
                { label: "Type", value: selected.type_label || fmtType(selected.type) },
                { label: "Window", value: `${fmtDateTime(selected.time_from)} → ${fmtDateTime(selected.time_to)}` },
                { label: "Data window (hours)", value: String(asRecord(selected.parameters).hours ?? "—") },
              ]}
            />
            {selected.summary && (
              <div>
                <SectionLabel>Report summary</SectionLabel>
                <p className="whitespace-pre-wrap rounded-lg border border-line bg-panel2 px-3 py-2 text-xs leading-relaxed text-ink/85">{String(selected.summary)}</p>
              </div>
            )}
            {selected.data_source && (
              <p className="text-[11px] text-muted">
                Data source: <strong className="text-ink">{String(selected.data_source)}</strong>. Download the report to review full sections, tables and caveats.
              </p>
            )}
          </div>
        </Panel>
      )}

      {/* Stored reports */}
      <Panel
        title={
          <span className="flex flex-wrap items-center gap-2">
            {listTitle} <Chip>{fmtNum(total)} stored</Chip>
          </span>
        }
        subtitle="Generated report files are stored under reports/ on this host. Any signed-in user can generate and download reports; deletion requires an administrator."
        actions={
          <Field label="" htmlFor="report-type-filter">
            <select
              id="report-type-filter"
              className="input py-1 text-xs"
              value={typeFilter}
              onChange={(e) => {
                setTypeFilter(e.target.value);
                setPage(1);
              }}
              aria-label="Filter reports by type"
            >
              <option value="">All report types</option>
              {types.map((t) => (
                <option key={t.key} value={t.key}>
                  {t.label}
                </option>
              ))}
            </select>
          </Field>
        }
        bodyClassName="p-0"
      >
        {listApi.error && !listApi.data && (
          <div className="p-4">
            <ErrorBox message={listApi.error} onRetry={listApi.reload} />
          </div>
        )}
        {listApi.loading && !listApi.data && <Loading label="Loading reports…" />}
        {listApi.data && items.length === 0 && (
          <EmptyState icon={FileText} title="No reports generated yet">
            Choose a report type above and click <strong>Generate report</strong>. Reports are built from whatever data is persisted — if the selected window has no flows or alerts, the report will say so rather than invent content.
          </EmptyState>
        )}
        {items.length > 0 && (
          <>
            <div className="table-wrap">
              <table className="tbl">
                <thead>
                  <tr>
                    <th>Report</th>
                    <th>Type</th>
                    <th>Format</th>
                    <th>Data window</th>
                    <th className="text-right">Size</th>
                    <th>Generated</th>
                    <th className="text-right">Actions</th>
                  </tr>
                </thead>
                <tbody>
                  {items.map((r) => {
                    const Icon = TYPE_ICONS[r.type] ?? FileText;
                    return (
                      <tr key={r.id} className={`cursor-pointer ${selected?.id === r.id ? "bg-accent/5" : ""}`} onClick={() => setSelected(r)}>
                        <td className="max-w-[330px]">
                          <div className="flex items-center gap-2">
                            <Icon size={14} className="shrink-0 text-accent" />
                            <span className="truncate font-medium text-ink" title={r.title}>{r.title}</span>
                          </div>
                          <div className="mono text-muted">{r.id}</div>
                        </td>
                        <td className="whitespace-nowrap text-xs">{r.type_label || fmtType(r.type)}</td>
                        <td>
                          <Chip tone={r.format === "pdf" ? "border-rose-500/40 bg-rose-500/10 text-rose-700 dark:text-rose-300" : "border-emerald-500/40 bg-emerald-500/10 text-emerald-700 dark:text-emerald-300"}>
                            {String(r.format).toUpperCase()}
                          </Chip>
                        </td>
                        <td className="whitespace-nowrap text-[11px] text-muted" title={`${fmtDateTime(r.time_from)} → ${fmtDateTime(r.time_to)}`}>
                          <span className="inline-flex items-center gap-1"><Clock size={11} /> {fmtDateTime(r.time_from)}</span>
                          <div>→ {fmtDateTime(r.time_to)}</div>
                        </td>
                        <td className="text-right text-xs tabular-nums">{fmtBytes(r.file_size_bytes)}</td>
                        <td className="whitespace-nowrap text-xs text-muted" title={fmtDateTime(r.created_at)}>
                          {timeAgo(r.created_at)}
                          <div className="text-[10px]">{r.created_by || "—"}</div>
                        </td>
                        <td className="text-right" onClick={(e) => e.stopPropagation()}>
                          <div className="flex justify-end gap-1.5">
                            <button type="button" className="btn btn-primary btn-sm" onClick={() => download(r)} disabled={downloadingId !== null} title="Download report file">
                              {downloadingId === r.id ? <Loader2 size={12} className="animate-spin" /> : <Download size={12} />} Download
                            </button>
                            {isAdmin && (
                              <button type="button" className="btn btn-danger btn-sm" onClick={() => setDeleteRow(r)} title="Delete report (administrator)">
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
            <Pagination page={Number(listApi.data?.page ?? page)} pageSize={Number(listApi.data?.page_size ?? pageSize)} total={total} onPage={setPage} />
          </>
        )}
      </Panel>

      <InfoNote>
        Reports reflect only data inside the chosen time window at generation time. Model reports use the measured test metrics of the active (or most recent) model and include its dataset context, including whether it was trained on synthetic data. Audit reports list recorded administrative and authentication events. Report downloads are recorded in the audit log.
      </InfoNote>

      <Modal
        open={Boolean(deleteRow)}
        onClose={() => setDeleteRow(null)}
        title="Delete report?"
        footer={
          <>
            <button type="button" className="btn" onClick={() => setDeleteRow(null)} disabled={deleting}>
              Cancel
            </button>
            <button type="button" className="btn btn-danger" onClick={confirmDelete} disabled={deleting}>
              {deleting ? "Deleting…" : "Delete report"}
            </button>
          </>
        }
      >
        <div className="space-y-3 text-sm text-ink/85">
          <p>
            This permanently deletes the report <strong>{deleteRow?.title}</strong> (<span className="mono">{deleteRow?.id}</span>) and its stored file. Data referenced by the report (flows, alerts, incidents) is not affected.
          </p>
          <InfoNote>Report deletion requires an administrator and is recorded in the audit log.</InfoNote>
        </div>
      </Modal>
    </div>
  );
}
