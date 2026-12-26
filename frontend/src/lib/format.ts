/** Formatting and label helpers shared by every page. Pure functions, unit-tested. */

export function isNil(v: unknown): v is null | undefined {
  return v === null || v === undefined || (typeof v === "number" && Number.isNaN(v));
}

/** Format an ISO timestamp in the viewer's local timezone as YYYY-MM-DD HH:mm:ss. */
export function fmtDateTime(iso: string | null | undefined): string {
  if (!iso) return "—";
  const d = new Date(iso);
  if (Number.isNaN(d.getTime())) return String(iso);
  const p = (n: number) => String(n).padStart(2, "0");
  return `${d.getFullYear()}-${p(d.getMonth() + 1)}-${p(d.getDate())} ${p(d.getHours())}:${p(d.getMinutes())}:${p(d.getSeconds())}`;
}

/** Short local time (HH:mm:ss) for dense tables and charts. */
export function fmtTime(iso: string | null | undefined): string {
  if (!iso) return "—";
  const d = new Date(iso);
  if (Number.isNaN(d.getTime())) return String(iso);
  const p = (n: number) => String(n).padStart(2, "0");
  return `${p(d.getHours())}:${p(d.getMinutes())}:${p(d.getSeconds())}`;
}

export function fmtDate(iso: string | null | undefined): string {
  if (!iso) return "—";
  const d = new Date(iso);
  if (Number.isNaN(d.getTime())) return String(iso);
  const p = (n: number) => String(n).padStart(2, "0");
  return `${d.getFullYear()}-${p(d.getMonth() + 1)}-${p(d.getDate())}`;
}

/** Relative "x ago" text based on the user's clock. */
export function timeAgo(iso: string | number | null | undefined, nowMs: number = Date.now()): string {
  if (iso === null || iso === undefined || iso === "") return "—";
  const t = typeof iso === "number" ? iso : new Date(iso).getTime();
  if (!Number.isFinite(t)) return String(iso);
  const diff = Math.max(0, Math.round((nowMs - t) / 1000));
  if (diff < 5) return "just now";
  if (diff < 60) return `${diff}s ago`;
  if (diff < 3600) return `${Math.floor(diff / 60)}m ago`;
  if (diff < 86400) return `${Math.floor(diff / 3600)}h ago`;
  return `${Math.floor(diff / 86400)}d ago`;
}

export function fmtBytes(n: number | null | undefined): string {
  if (isNil(n)) return "—";
  const abs = Math.abs(n);
  if (abs < 1024) return `${Math.round(n)} B`;
  if (abs < 1024 ** 2) return `${(n / 1024).toFixed(1)} KB`;
  if (abs < 1024 ** 3) return `${(n / 1024 ** 2).toFixed(2)} MB`;
  if (abs < 1024 ** 4) return `${(n / 1024 ** 3).toFixed(2)} GB`;
  return `${(n / 1024 ** 4).toFixed(2)} TB`;
}

export function fmtNum(n: number | null | undefined, digits = 0): string {
  if (isNil(n)) return "—";
  if (!Number.isFinite(n)) return "—";
  return n.toLocaleString(undefined, { minimumFractionDigits: digits, maximumFractionDigits: digits });
}

/** Format a 0..1 ratio as a percentage. */
export function fmtRatio(v: number | null | undefined, digits = 1): string {
  if (isNil(v) || !Number.isFinite(v)) return "—";
  return `${(v * 100).toFixed(digits)}%`;
}

export function fmtMs(v: number | null | undefined, digits = 2): string {
  if (isNil(v) || !Number.isFinite(v)) return "—";
  return `${v.toFixed(digits)} ms`;
}

export function titleCase(s: string | null | undefined): string {
  if (!s) return "";
  return s
    .replace(/[_-]+/g, " ")
    .replace(/\b\w/g, (c) => c.toUpperCase());
}

export function truncate(s: string, max = 80): string {
  if (s.length <= max) return s;
  return `${s.slice(0, Math.max(0, max - 1))}…`;
}

export function fmtCell(v: unknown): string {
  if (v === null || v === undefined) return "—";
  if (typeof v === "number") {
    if (!Number.isFinite(v)) return "—";
    return Number.isInteger(v) ? v.toLocaleString() : v.toFixed(4);
  }
  if (typeof v === "boolean") return v ? "yes" : "no";
  if (typeof v === "object") return JSON.stringify(v);
  return String(v);
}

// ---------------------------------------------------------------------------
// Tones (Tailwind class strings; the JIT compiler sees them literally here).
// ---------------------------------------------------------------------------
export const VERDICT_TONES: Record<string, string> = {
  benign: "border-emerald-500/40 bg-emerald-500/10 text-emerald-700 dark:text-emerald-300",
  suspicious: "border-amber-500/40 bg-amber-500/10 text-amber-700 dark:text-amber-300",
  malicious: "border-rose-500/40 bg-rose-500/10 text-rose-700 dark:text-rose-300",
};

export const SEVERITY_TONES: Record<string, string> = {
  informational: "border-slate-500/40 bg-slate-500/10 text-slate-600 dark:text-slate-300",
  low: "border-sky-500/40 bg-sky-500/10 text-sky-700 dark:text-sky-300",
  medium: "border-amber-500/40 bg-amber-500/10 text-amber-700 dark:text-amber-300",
  high: "border-orange-500/40 bg-orange-500/10 text-orange-700 dark:text-orange-300",
  critical: "border-rose-500/50 bg-rose-500/15 text-rose-700 dark:text-rose-300",
};

export const STATUS_TONES: Record<string, string> = {
  new: "border-sky-500/40 bg-sky-500/10 text-sky-700 dark:text-sky-300",
  acknowledged: "border-violet-500/40 bg-violet-500/10 text-violet-700 dark:text-violet-300",
  investigating: "border-amber-500/40 bg-amber-500/10 text-amber-700 dark:text-amber-300",
  resolved: "border-emerald-500/40 bg-emerald-500/10 text-emerald-700 dark:text-emerald-300",
  false_positive: "border-slate-500/40 bg-slate-500/10 text-slate-600 dark:text-slate-300",
  open: "border-sky-500/40 bg-sky-500/10 text-sky-700 dark:text-sky-300",
  contained: "border-violet-500/40 bg-violet-500/10 text-violet-700 dark:text-violet-300",
  closed: "border-slate-500/40 bg-slate-500/10 text-slate-600 dark:text-slate-300",
};

export const SOURCE_LABELS: Record<string, string> = {
  synthetic_simulation: "Synthetic simulation",
  synthetic_monitoring: "Synthetic monitoring",
  dataset_analysis: "Dataset analysis",
  pcap_analysis: "PCAP analysis",
  live_capture: "Live capture",
  api: "API",
};

export function sourceLabel(source: string | null | undefined): string {
  if (!source) return "—";
  return SOURCE_LABELS[source] ?? titleCase(source);
}

export function isSyntheticSource(source: string | null | undefined): boolean {
  return source === "synthetic_simulation" || source === "synthetic_monitoring";
}

export function verdictTone(v: string | null | undefined): string {
  return VERDICT_TONES[v ?? ""] ?? "border-line bg-raised text-muted";
}

export function severityTone(s: string | null | undefined): string {
  return SEVERITY_TONES[s ?? ""] ?? "border-line bg-raised text-muted";
}

export function statusTone(s: string | null | undefined): string {
  return STATUS_TONES[s ?? ""] ?? "border-line bg-raised text-muted";
}

export const CHART_COLORS = {
  benign: "#34d399",
  suspicious: "#fbbf24",
  malicious: "#fb7185",
  accent: "#38bdf8",
  accent2: "#a78bfa",
  orange: "#fb923c",
  muted: "#64748b",
};

export function severityColor(sev: string | null | undefined): string {
  switch (sev) {
    case "critical":
      return "#fb7185";
    case "high":
      return "#fb923c";
    case "medium":
      return "#fbbf24";
    case "low":
      return "#38bdf8";
    default:
      return "#64748b";
  }
}

/** Risk-band colour keyed to the default severity thresholds (used for topology nodes). */
export function riskColor(risk: number, thresholds?: { low?: number; medium?: number; high?: number; critical?: number }): string {
  const t = { low: 25, medium: 50, high: 70, critical: 85, ...(thresholds ?? {}) };
  if (risk >= t.critical) return "#f43f5e";
  if (risk >= t.high) return "#fb923c";
  if (risk >= t.medium) return "#f59e0b";
  if (risk >= t.low) return "#38bdf8";
  return "#22c55e";
}

export function asRecord(v: unknown): Record<string, any> {
  return v && typeof v === "object" && !Array.isArray(v) ? (v as Record<string, any>) : {};
}

export function asArray<T = any>(v: unknown): T[] {
  return Array.isArray(v) ? (v as T[]) : [];
}

/** Build a query string, skipping empty values. */
export function qs(params: Record<string, string | number | boolean | null | undefined>): string {
  const sp = new URLSearchParams();
  for (const [k, v] of Object.entries(params)) {
    if (v === null || v === undefined || v === "") continue;
    sp.set(k, String(v));
  }
  const s = sp.toString();
  return s ? `?${s}` : "";
}

export function pct(part: number, total: number): number {
  if (!total) return 0;
  return Math.round((part / total) * 1000) / 10;
}
